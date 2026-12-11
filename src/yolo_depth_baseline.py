"""
Main baseline: Ultralytics YOLO26n-depth fine-tuned on the CARLA highway dataset, unchanged.

Steps (run in order, e.g. on Kaggle):
  prepare  CARLA export -> Ultralytics depth layout (images/{split}, depth/{split}) via symlinks + data.yaml
  train    fine-tune yolo26n-depth.pt (loss untouched unless --loss_gamma / --loss_alpha are set)
  predict  save predicted metric depth maps for the val or test split as .npy
  eval     per-vehicle distance from the depth maps (ld_baseline.py eval-depthmap) + depth-range diagnostics

Expected CARLA export (see the collection prompt):
  <src>/images/<seq>_<frame>.jpg, <src>/depth/<seq>_<frame>.png (uint16, centimetres),
  <src>/splits/{train,val,test}.txt (sequence ids), <src>/vehicles.csv
"""
import argparse, math, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _m in ("depth_p2", "depth_bins"):   # needed to unpickle checkpoints trained with --arch p2 / bins
    try:
        __import__(_m)
    except ImportError:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))


def seq_of(stem):
    return stem.rsplit("_", 1)[0]


def install_depth_mask(max_depth):
    """Treat depth beyond max_depth (CARLA sky = 655 m) as invalid (0) when Ultralytics loads a depth map.
    Patching the loader avoids rewriting thousands of PNGs (Kaggle /kaggle/working is ~20 GB)."""
    import ultralytics.data.dataset as ds
    if getattr(ds.load_depth, "_masked", False):
        return
    orig = ds.load_depth

    def load_depth(path, scale=1000):
        d = orig(path, scale)
        d[d > max_depth] = 0
        return d
    load_depth._masked = True
    ds.load_depth = load_depth          # dataloader workers are forked, so they inherit the patch


# Balanced distance weighting (--loss_balance): per-pixel weight = inverse pixel frequency of its distance bin,
# measured on 300 train depth maps (seed 0): pixel share 74.2 / 13.0 / 8.2 / 3.7 / 0.9 %  ->  every bin 20 % of the loss.
# Weights average to 1 over train pixels, so the overall loss scale is unchanged.
BAL_EDGES = [40.0, 80.0, 150.0, 250.0]
BAL_W = [0.27, 1.54, 2.45, 5.41, 22.24]


def install_weighted_silog(gamma, alpha, d0=40.0, bin_ce=0.0, balance=False):
    """Replace the SILog term of Ultralytics DepthLoss26 with a distance-weighted, asymmetric version.

    Baseline (DepthLoss26):  e_i = log(pred_i) - log(gt_i),  m = mean(e)
                             SILog = sqrt( mean((e - m)^2) + (1 - lam) m^2 + 1e-6 )
    Weighted (this patch):   g_i = max(1, gt_i / d0)^gamma                    distance weight
                             m_w = sum(g e) / sum(g)                          weighted mean
                             w_i = g_i * (alpha if e_i - m_w > 0 else 1)      penalise relatively-far predictions
                             SILog' = sqrt( sum(w (e - m_w)^2) / sum(w) + (1 - lam) m_w^2 + 1e-6 )
    gamma = 0 and alpha = 1 reproduce the baseline exactly. The gradient-matching term is untouched.
    bin_ce > 0 (only with the DepthBins head, --arch bins) adds bin_ce * CE to the SILog term: soft cross-entropy
    between the predicted bin distribution and a Gaussian around the GT log-depth shifted by the weighted mean log
    offset (the loss is scale-invariant), weighted per pixel by g_i.
    The patch is applied to the class itself, so the trainer's DepthLoss26 instance picks it up.
    """
    import torch
    import torch.nn.functional as F
    from ultralytics.utils.loss import DepthLoss26
    if not hasattr(DepthLoss26, "_orig_call"):
        DepthLoss26._orig_call = DepthLoss26.__call__
    DepthLoss26._gamma, DepthLoss26._alpha, DepthLoss26._d0 = float(gamma), float(alpha), float(d0)
    DepthLoss26._bin_ce = float(bin_ce)
    DepthLoss26._balance = bool(balance)
    if gamma == 0 and alpha == 1 and bin_ce == 0 and not balance:
        DepthLoss26.__call__ = DepthLoss26._orig_call
        return

    def dist_weight(self, gt):
        """g_i: balanced bin weights (--loss_balance) or max(1, gt/d0)^gamma. No gradient flows through weights."""
        if self._balance:
            edges = torch.tensor(BAL_EDGES, device=gt.device, dtype=gt.dtype)
            table = torch.tensor(BAL_W, device=gt.device, dtype=gt.dtype)
            return table[torch.bucketize(gt, edges, right=True)]
        return (gt / self._d0).clamp(min=1.0) ** self._gamma

    def weighted_silog(self, pred_valid, gt_valid):
        e = torch.log(pred_valid) - torch.log(gt_valid)
        g = dist_weight(self, gt_valid)
        m_w = (g * e).sum() / g.sum()
        w = g * torch.where((e - m_w).detach() > 0, torch.full_like(e, self._alpha), torch.ones_like(e))
        return torch.sqrt((w * (e - m_w) ** 2).sum() / w.sum() + (1.0 - self.silog_lambda) * m_w ** 2 + 1e-6)

    def bin_cross_entropy(self, preds, gt_depth):
        logits, centers = preds["bin_logits"], preds["bin_centers"]
        gt_s = F.interpolate(gt_depth, size=logits.shape[-2:], mode="nearest")
        vs = (gt_s > 0.001).squeeze(1)                                   # (B, h, w)
        if vs.sum() < 10:
            return logits.sum() * 0.0
        lg = torch.log(gt_s.squeeze(1)[vs])
        rs = torch.log(preds["depth"].clamp(min=1e-6)).squeeze(1)[vs]
        g = dist_weight(self, gt_s.squeeze(1)[vs])
        m = ((g * (rs - lg)).sum() / g.sum()).detach()                     # scale offset, as in SILog
        target = (lg + m).clamp(float(centers[0]), float(centers[-1]))
        s2 = float(centers[1] - centers[0]) ** 2
        q = torch.softmax(-(centers.view(1, -1) - target.view(-1, 1)) ** 2 / (2 * s2), dim=1)   # soft GT bins
        logp = torch.log_softmax(logits, dim=1).permute(0, 2, 3, 1)[vs]     # (N, K)
        ce = -(q * logp).sum(1)
        return (g * ce).sum() / g.sum()

    def call(self, preds, batch):
        # identical to DepthLoss26.__call__ except for the SILog line
        loss = torch.zeros(2, device=self.device)
        pred_depth = preds["depth"] if isinstance(preds, dict) else preds
        gt_depth = batch["depth"].to(self.device)
        if gt_depth.ndim == 3:
            gt_depth = gt_depth.unsqueeze(1)
        if gt_depth.shape[-2:] != pred_depth.shape[-2:]:
            pred_depth = F.interpolate(pred_depth, size=gt_depth.shape[-2:], mode="bilinear", align_corners=True)
        valid = gt_depth > 0.001
        if valid.sum() < 10:
            return pred_depth.sum() * 0.0, dict(zip(self.loss_names, loss.detach()))
        pred_valid = pred_depth[valid].clamp(min=0.001)
        gt_valid = gt_depth[valid]
        loss[0] = weighted_silog(self, pred_valid, gt_valid) * self.silog_weight
        if self._bin_ce > 0 and isinstance(preds, dict) and "bin_logits" in preds:
            loss[0] = loss[0] + self._bin_ce * bin_cross_entropy(self, preds, gt_depth)
        pred_log = torch.log(pred_depth.clamp(min=0.001))
        gt_log = torch.log(gt_depth.clamp(min=0.001))
        valid_f = valid.float()
        grad_loss = self._grad_l1(pred_log, gt_log, valid_f)
        for _ in range(1, max(self.grad_scales, 1)):
            if pred_log.shape[-1] < 4 or pred_log.shape[-2] < 4:
                break
            vp = F.avg_pool2d(valid_f, 2)
            occupied = vp > 0
            keep = (vp.sum(dim=(1, 2, 3)) > 0.7 * occupied.sum(dim=(1, 2, 3))).view(-1, 1, 1, 1)
            if not keep.any():
                break
            denom = vp.clamp(min=1e-6)
            pred_log = F.avg_pool2d(pred_log * valid_f, 2) / denom
            gt_log = F.avg_pool2d(gt_log * valid_f, 2) / denom
            valid_f = occupied.float() * keep
            grad_loss = grad_loss + self._grad_l1(pred_log, gt_log, valid_f)
        loss[1] = grad_loss * self.grad_weight
        return loss * pred_depth.shape[0], dict(zip(self.loss_names, loss.detach()))

    DepthLoss26.__call__ = call
    if balance:
        print(f"weighted SILog installed: balanced bin weights {BAL_W} (edges {BAL_EDGES} m), alpha={alpha}")
    else:
        print(f"weighted SILog installed: gamma={gamma}, alpha={alpha}, d0={d0} m")


def prepare(args):
    import yaml
    for split in ["train", "val", "test"]:
        seqs = set(open(os.path.join(args.src, "splits", f"{split}.txt")).read().split())
        for sub in ["images", "depth"]:
            os.makedirs(os.path.join(args.dst, sub, split), exist_ok=True)
        n = missing = 0
        for f in sorted(os.listdir(os.path.join(args.src, "images"))):
            stem = os.path.splitext(f)[0]
            if seq_of(stem) not in seqs:
                continue
            if split == "train" and int(stem.rsplit("_", 1)[1]) % args.train_stride:
                continue  # consecutive frames are ~5 m apart and nearly identical; val/test keep every frame
            dsrc = os.path.join(args.src, "depth", stem + ".png")
            if not os.path.exists(dsrc):
                missing += 1; continue
            for src, dst in [(os.path.join(args.src, "images", f), os.path.join(args.dst, "images", split, f)),
                             (dsrc, os.path.join(args.dst, "depth", split, stem + ".png"))]:
                if not os.path.lexists(dst):
                    os.symlink(os.path.abspath(src), dst)
            n += 1
        print(f"{split}: {n} images from {len(seqs)} sequences" + (f", {missing} without depth (skipped)" if missing else ""))
    cfg = dict(path=os.path.abspath(args.dst), train="images/train", val="images/val", test="images/test",
               max_depth=args.max_depth, depth_scale=args.depth_scale, nc=1, names={0: "depth"}, channels=3)
    yaml.safe_dump(cfg, open(os.path.join(args.dst, "data.yaml"), "w"), sort_keys=False)
    print("wrote", os.path.join(args.dst, "data.yaml"), f"(depth > {args.max_depth} m is masked as invalid at load time)")


def head_range(model):
    """Output range of the Depth head: exp(cal_a * clamp(raw, -4, 5) + cal_b)."""
    h = model.model.model[-1]
    a, b = float(h.cal_a), float(h.cal_b)
    return math.exp(a * -4 + b), math.exp(a * 5 + b)


def train(args):
    import yaml
    from ultralytics import YOLO
    install_depth_mask(yaml.safe_load(open(args.data))["max_depth"])
    install_weighted_silog(args.loss_gamma, args.loss_alpha, args.loss_d0, args.bin_ce if args.arch == "bins" else 0.0,
                           balance=args.loss_balance)
    extra = {}
    if args.arch == "p2":   # S1a: P2 skip connection (see depth_p2.py); pretrained weights loaded by name
        import depth_p2
        depth_p2.install()
        scale = os.path.basename(args.weights).split("-")[0][-1]          # 'n' from yolo26n-depth.pt
        model = YOLO(depth_p2.write_yaml(scale), task="depth")
        extra["pretrained"] = args.weights
        print(f"architecture: P2 skip (yolo26{scale}-depth-p2.yaml), pretrained from {args.weights}")
    elif args.arch == "bins":  # B: log-depth bin classification head (see depth_bins.py), warm-started
        import depth_bins
        depth_bins.install(args.bins)
        scale = os.path.basename(args.weights).split("-")[0][-1]
        model = YOLO(depth_bins.write_yaml(scale), task="depth")
        extra["pretrained"] = args.weights
        print(f"architecture: {args.bins} log-depth bins, bin CE weight {args.bin_ce}, pretrained from {args.weights}")
    else:
        model = YOLO(args.weights)
        lo, hi = head_range(model)
        print(f"pretrained head range: {lo:.3f} - {hi:.1f} m")
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, optimizer="AdamW",
                lr0=args.lr, warmup_bias_lr=args.lr, project=args.project, name=args.name, exist_ok=True,
                workers=args.workers, device=args.device, seed=args.seed, plots=False, **extra)


def predict(args):
    import yaml
    from ultralytics import YOLO
    model = YOLO(args.weights)
    lo, hi = head_range(model)
    print(f"head range after calibration: {lo:.3f} - {hi:.1f} m")
    cfg = yaml.safe_load(open(args.data))
    img_dir = os.path.join(cfg["path"], cfg[args.split])
    os.makedirs(args.out, exist_ok=True)
    files = sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir))
    out_of = lambda p: os.path.join(args.out, os.path.splitext(os.path.basename(p))[0] + ".npy")
    todo = [p for p in files if not os.path.exists(out_of(p))]   # resume: skip maps already saved
    print(f"{len(files)} images, {len(files) - len(todo)} already done, {len(todo)} to predict")
    import gc, resource, torch
    # NOTE: Ultralytics stacks a whole list source into ONE batch (it ignores batch=), so pass `batch` files at a time.
    for c in range(0, len(todo), args.chunk):   # memory cleanup / progress every `chunk` images
        part = todo[c:c + args.chunk]
        for i in range(0, len(part), args.batch):
            for r in model.predict(source=part[i:i + args.batch], imgsz=args.imgsz, stream=True, verbose=False,
                                   device=args.device, batch=args.batch):
                d = r.depth.data.cpu().numpy().astype(np.float32)
                if args.down > 1:  # save disk; eval-depthmap rescales boxes to the map size
                    d = d[::args.down, ::args.down]
                np.save(out_of(r.path), d.astype(np.float16))
                del r, d
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  {min(c + args.chunk, len(todo))}/{len(todo)}  peak RAM "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB", flush=True)
    json_path = os.path.join(args.out, "head_range.txt")
    open(json_path, "w").write(f"{lo} {hi}\n")
    print(f"saved {len(files)} depth maps to {args.out}")


def evaluate(args):
    import pandas as pd
    v = pd.read_csv(args.vehicles)
    test = set(open(os.path.join(args.src, "splits", f"{args.split}.txt")).read().split())
    v = v[v.scene.astype(str).isin(test)]
    test_csv = os.path.join(args.pred, f"{args.split}_vehicles.csv")
    v.to_csv(test_csv, index=False)
    subprocess.run([sys.executable, os.path.join(HERE, "ld_baseline.py"), "eval-depthmap", "--test", test_csv,
                    "--img_root", args.src, "--depth_dir", args.pred, "--percentile", str(args.percentile),
                    "--out", os.path.join(args.pred, "pred_yolo_depth.csv")], check=True)
    # depth-range diagnostics: how many test vehicles lie beyond what the head can output at all
    p = os.path.join(args.pred, "head_range.txt")
    if os.path.exists(p):
        hi = float(open(p).read().split()[1])
        vv = v[v.visible == 1] if "visible" in v.columns else v
        print(f"head ceiling {hi:.1f} m: {np.mean(vv.dist > hi):.1%} of visible test vehicles are farther "
              f"(unreachable by construction)")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("prepare"); a.add_argument("--src", required=True); a.add_argument("--dst", required=True)
    a.add_argument("--depth_scale", type=float, default=100, help="PNG units per metre (cm = 100)")
    a.add_argument("--max_depth", type=float, default=300, help="depth beyond this (sky) is invalid")
    a.add_argument("--train_stride", type=int, default=1, help="keep every n-th frame of each training sequence")
    a = sp.add_parser("train"); a.add_argument("--data", required=True); a.add_argument("--weights", default="yolo26n-depth.pt")
    a.add_argument("--epochs", type=int, default=30); a.add_argument("--imgsz", type=int, default=1024)
    a.add_argument("--batch", type=int, default=8); a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--project", default="runs_depth"); a.add_argument("--name", default="baseline")
    a.add_argument("--workers", type=int, default=4); a.add_argument("--device", default=None); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--loss_gamma", type=float, default=0.0, help="distance weight exponent (0 = baseline)")
    a.add_argument("--loss_alpha", type=float, default=1.0, help="penalty for relatively-far predictions (1 = baseline)")
    a.add_argument("--loss_balance", action="store_true",
                   help="balanced inverse-frequency distance-bin weights instead of gamma (each bin 20%% of the loss)")
    a.add_argument("--loss_d0",type=float, default=40.0, help="distance weighting starts beyond d0 metres")
    a.add_argument("--arch", default="base", choices=["base", "p2", "bins"],
                   help="base = official head, p2 = S1a P2 skip, bins = B log-depth bin classification")
    a.add_argument("--bins", type=int, default=64, help="number of log-depth bins (--arch bins)")
    a.add_argument("--bin_ce", type=float, default=0.1, help="weight of the bin cross-entropy term (--arch bins)")
    a = sp.add_parser("predict"); a.add_argument("--data", required=True); a.add_argument("--weights", required=True)
    a.add_argument("--out", default="pred_depth"); a.add_argument("--imgsz", type=int, default=1024)
    a.add_argument("--batch", type=int, default=4); a.add_argument("--down", type=int, default=2); a.add_argument("--device", default=None)
    a.add_argument("--split", default="val", choices=["val", "test"])
    a.add_argument("--chunk", type=int, default=200, help="images per predict call")
    a = sp.add_parser("eval"); a.add_argument("--src", required=True); a.add_argument("--vehicles", required=True)
    a.add_argument("--pred", default="pred_depth"); a.add_argument("--percentile", type=float, default=10)
    a.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()
    {"prepare": prepare, "train": train, "predict": predict, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()