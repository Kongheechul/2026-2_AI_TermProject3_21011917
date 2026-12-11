"""
Long-range vehicle distance estimation: data conversion, baselines, evaluation.

All datasets are converted into one CSV format (one row per vehicle):
  dataset, scene, image, x1, y1, x2, y2, cls, dist, lat, h3d, fx, fy, cx, cy, cam_h
    dist : forward distance (camera z, metres) to the NEAREST point of the 3D box
    lat  : lateral offset (camera x, metres) of the box centre (ego lane ~ |lat| < 2)
    h3d  : 3D box height (metres), used by the size-prior baseline
    fx.. : intrinsics in pixels of the ORIGINAL image
    cam_h: camera height above ground (metres), used by the ground-plane baseline

Sub-commands
  convert-kitti  KITTI 3D object labels  -> records CSV
  geom           training-free baselines (pinhole size prior, ground plane / IPM)
  train          learned baseline (Zhu & Fang 2019 style: backbone + RoIAlign + MLP)
  eval-depthmap  zero-shot dense depth model (e.g. Depth Anything V2 / Metric3D) via saved .npy maps

Every command that produces predictions writes them to CSV and prints the same metric table,
so all methods are compared on exactly the same objects.
"""
import argparse, math, os, random, sys, json
import numpy as np
import pandas as pd

CANON_F = 1000.0            # canonical focal length (Metric3D CSTM_label)
BINS = [0, 40, 80, 150, 250, 1e9]  # distance bins in metres
STOP_DIST = 100.0           # ~stopping distance at 100 km/h (1.5 s reaction + 7 m/s^2 braking)
EGO_LANE = 2.0              # |lat| < 2 m counts as the ego lane
KITTI_CLS = {"Car": "car", "Van": "van", "Truck": "truck"}


# ----------------------------------------------------------------------------- data conversion
def kitti_corners(h, w, l, x, y, z, ry):
    """8 corners of a KITTI box (location = bottom centre, camera rect coords)."""
    xs = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    ys = np.array([0, 0, 0, 0, -h, -h, -h, -h])
    zs = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    c, s = math.cos(ry), math.sin(ry)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    pts = R @ np.vstack([xs, ys, zs])
    return pts + np.array([[x], [y], [z]])


def read_kitti_calib(path):
    for line in open(path):
        if line.startswith("P2:"):
            P = np.array([float(v) for v in line.split()[1:]]).reshape(3, 4)
            return P[0, 0], P[1, 1], P[0, 2], P[1, 2]
    raise ValueError(f"P2 not found in {path}")


def convert_kitti(args):
    root = args.root
    ids = sorted(f[:-4] for f in os.listdir(os.path.join(root, "label_2")) if f.endswith(".txt"))
    split = None
    if args.split_file:  # e.g. the common 3712/3769 train/val split (Chen et al. 3DOP)
        split = set(open(args.split_file).read().split())
        ids = [i for i in ids if i in split]
    rows = []
    for i in ids:
        fx, fy, cx, cy = read_kitti_calib(os.path.join(root, "calib", i + ".txt"))
        for line in open(os.path.join(root, "label_2", i + ".txt")):
            p = line.split()
            if p[0] not in KITTI_CLS:
                continue
            trunc, occ = float(p[1]), int(float(p[2]))
            if trunc > args.max_trunc or occ > args.max_occ:
                continue
            x1, y1, x2, y2 = map(float, p[4:8])
            h, w, l, x, y, z, ry = map(float, p[8:15])
            corners = kitti_corners(h, w, l, x, y, z, ry)
            dist = float(corners[2].min())
            if dist <= 0.5:
                continue
            rows.append(dict(dataset="kitti", scene=i, image=os.path.join(root, "image_2", i + ".png"),
                             x1=x1, y1=y1, x2=x2, y2=y2, cls=KITTI_CLS[p[0]], dist=dist, lat=x,
                             h3d=h, fx=fx, fy=fy, cx=cx, cy=cy, cam_h=1.65))
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} vehicles from {df.image.nunique()} images -> {args.out}")
    print(df.groupby(pd.cut(df.dist, BINS)).size().rename("count").to_string())


def load_records(path, img_root=None):
    """Read a records CSV; relative image paths are resolved against img_root (default: the CSV's folder)."""
    df = pd.read_csv(path)
    root = img_root or os.path.dirname(os.path.abspath(path))
    df["image"] = [p if os.path.isabs(p) else os.path.join(root, p) for p in df.image]
    if "visible" in df.columns:          # CARLA export: keep only vehicles that are actually visible
        df = df[df.visible == 1]
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------- metrics
def metrics(df, pred_col="pred"):
    """Distance-binned metrics plus safety metrics. Returns a DataFrame and prints it."""
    out = []
    groups = [("all", df)] + [(f"{int(a)}-{int(b) if b < 1e8 else 'inf'}m", df[(df.dist >= a) & (df.dist < b)])
                              for a, b in zip(BINS[:-1], BINS[1:])]
    for name, g in groups:
        g = g[np.isfinite(g[pred_col])]
        if len(g) == 0:
            out.append(dict(bin=name, n=0)); continue
        d, p = g.dist.values, g[pred_col].values
        ratio = np.maximum(p / d, d / p)
        out.append(dict(bin=name, n=len(g),
                        AbsRel=np.mean(np.abs(p - d) / d),
                        RMSE=np.sqrt(np.mean((p - d) ** 2)),
                        d125=np.mean(ratio < 1.25),
                        over10=np.mean(p > 1.10 * d),   # dangerous direction: farther than reality
                        bias=np.mean((p - d) / d)))     # signed relative error (+ = overestimation)
    res = pd.DataFrame(out)
    # Late-warning proxy: ego-lane vehicles closer than the stopping distance but predicted beyond it.
    # Ego lane: use the simulator's same_lane label when present (lat is camera-relative and drifts on curves).
    if "same_lane" in df.columns and df.same_lane.notna().any():
        lane = df.same_lane == 1
    else:
        lane = df.lat.abs() < EGO_LANE
    ego = df[lane & (df.dist < STOP_DIST) & (df.dist > 40) & np.isfinite(df[pred_col])]
    late = float(np.mean(ego[pred_col] > STOP_DIST)) if len(ego) else float("nan")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print(res.to_string(index=False))
    print(f"late-warning rate (ego lane, 40-{STOP_DIST:.0f} m, predicted > {STOP_DIST:.0f} m): "
          f"{late:.3f}  (n={len(ego)})")
    return res, late


# ----------------------------------------------------------------------------- training-free baselines
def geom(args):
    tr, te = load_records(args.train, args.img_root), load_records(args.test, args.img_root)
    h_cls = tr.groupby("cls").h3d.mean().to_dict()      # class mean 3D height from TRAIN only
    hp = (te.y2 - te.y1).clip(lower=1.0)
    te["pred_size"] = te.fy * te.cls.map(h_cls) / hp     # pinhole: d = f * H / h_px
    below = te.y2 - te.cy
    te["pred_ground"] = np.where(below > 1.0, te.fy * te.cam_h / below.clip(lower=1.0), np.nan)  # flat road, zero pitch
    for col, name in [("pred_size", "pinhole size prior"), ("pred_ground", "ground plane (IPM-like)")]:
        print(f"\n=== {name} ===")
        metrics(te, col)
    te.to_csv(args.out, index=False)


# ----------------------------------------------------------------------------- learned baseline
def build_model(args):
    import torch, torch.nn as nn, torchvision
    from torchvision.ops import roi_align

    class DistNet(nn.Module):
        """Backbone -> RoIAlign on one feature level -> MLP -> softplus (canonical-focal distance)."""
        def __init__(self, arch, level, pretrained, geo):
            super().__init__()
            weights = "DEFAULT" if pretrained else None
            net = getattr(torchvision.models, arch)(weights=weights)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
            self.layer3, self.layer4 = net.layer3, net.layer4
            self.level, self.geo = level, geo
            ch = {"resnet18": (256, 512), "resnet34": (256, 512), "resnet50": (1024, 2048)}[arch]
            c = ch[0] if level == 3 else ch[1]
            self.stride = 16 if level == 3 else 32
            gdim = 4 if geo else 0
            self.head = nn.Sequential(nn.Linear(c + gdim, 512), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))
            # ImageNet normalisation, as in the course transfer-learning labs
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, img, boxes, geo_feat):
            x = self.stem((img - self.mean) / self.std)
            x = self.layer3(x)
            if self.level == 4:
                x = self.layer4(x)
            r = roi_align(x, boxes, output_size=(7, 7), spatial_scale=1.0 / self.stride, aligned=True)
            r = r.mean(dim=(2, 3))
            if self.geo:
                r = torch.cat([r, geo_feat], 1)
            # predict log-distance; bias starts at log(40 m * CANON_F / ~720 px) so training starts in range
            return torch.exp(self.head(r).squeeze(1).clamp(-6, 6) + math.log(55.0))  # canonical-focal metres

    return DistNet(args.arch, args.level, not args.no_pretrained, args.geo)


class ImageDataset:
    """One item = one image with all its vehicles. Images are resized to a fixed width;
    boxes and focal lengths are scaled with them so the canonical normalisation stays exact."""
    def __init__(self, df, img_w, train, canon=True):
        self.groups = [g for _, g in df.groupby("image")]
        self.img_w, self.train, self.canon = img_w, train, canon

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        g = self.groups[i]
        im = Image.open(g.image.iloc[0]).convert("RGB")
        s = self.img_w / im.width
        im = im.resize((self.img_w, max(32, round(im.height * s))), Image.BILINEAR)
        boxes = g[["x1", "y1", "x2", "y2"]].values * s
        fy, cy = g.fy.values * s, g.cy.values * s
        img = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
        if self.train and random.random() < 0.5:   # horizontal flip: distance unchanged
            img = img.flip(2)
            boxes = boxes.copy(); boxes[:, [0, 2]] = self.img_w - boxes[:, [2, 0]]
        H = img.shape[1]
        geo = np.stack([(boxes[:, 3] - boxes[:, 1]) / fy * 10,       # box height / focal
                        (boxes[:, 3] - cy) / fy * 10,               # bottom edge below horizon / focal
                        (boxes[:, 0] + boxes[:, 2]) / 2 / self.img_w - 0.5,
                        boxes[:, 3] / H], 1)
        f_scale = CANON_F / fy if self.canon else np.full_like(fy, 1.0)  # dist_canon = dist * CANON_F / f
        return dict(img=img, boxes=torch.tensor(boxes, dtype=torch.float32),
                    geo=torch.tensor(geo, dtype=torch.float32),
                    target=torch.tensor(g.dist.values * f_scale, dtype=torch.float32),
                    dist=torch.tensor(g.dist.values, dtype=torch.float32),
                    f_scale=torch.tensor(f_scale, dtype=torch.float32),
                    idx=torch.tensor(g.index.values))


def loss_fn(pred, target, dist, args):
    import torch
    if args.loss == "smoothl1":                      # Zhu & Fang 2019
        base = torch.nn.functional.smooth_l1_loss(pred, target, reduction="none")
    else:                                            # log-space (scale-free) error
        e = torch.log(pred) - torch.log(target)
        base = e.abs()
        if args.loss == "asym":                      # penalise overestimation (pred farther than truth)
            base = torch.where(e > 0, args.alpha * base, base)
    w = torch.ones_like(dist)
    if args.drop_far > 0:                            # MonoDLE-style: ignore far samples
        w = (dist <= args.drop_far).float()
    if args.far_gamma > 0:                           # emphasise far samples
        w = w * (dist / 40.0).clamp(min=1.0) ** args.far_gamma
    return (w * base).sum() / w.sum().clamp(min=1.0)


def train(args):
    import torch
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, te = load_records(args.train, args.img_root), load_records(args.test, args.img_root)
    model = build_model(args).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    collate = lambda b: b
    dl = torch.utils.data.DataLoader(ImageDataset(tr, args.img_w, True, not args.no_canon), batch_size=args.bs, shuffle=True,
                                     num_workers=args.workers, collate_fn=collate)
    dl_te = torch.utils.data.DataLoader(ImageDataset(te, args.img_w, False, not args.no_canon), batch_size=args.bs,
                                        num_workers=args.workers, collate_fn=collate)
    for ep in range(args.epochs):
        model.train(); tot = n = 0
        for batch in dl:
            img = torch.stack([b["img"] for b in batch]).to(dev) if len({b["img"].shape for b in batch}) == 1 else None
            if img is None:  # mixed image sizes in a batch -> run one by one
                loss = sum(loss_fn(model(b["img"][None].to(dev), [b["boxes"].to(dev)], b["geo"].to(dev)),
                                   b["target"].to(dev), b["dist"].to(dev), args) for b in batch) / len(batch)
            else:
                pred = model(img, [b["boxes"].to(dev) for b in batch], torch.cat([b["geo"] for b in batch]).to(dev))
                loss = loss_fn(pred, torch.cat([b["target"] for b in batch]).to(dev),
                               torch.cat([b["dist"] for b in batch]).to(dev), args)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        sched.step()
        print(f"epoch {ep + 1}/{args.epochs}  loss {tot / max(n, 1):.4f}", flush=True)
    model.eval(); te["pred"] = np.nan
    with torch.no_grad():
        for batch in dl_te:
            for b in batch:
                p = model(b["img"][None].to(dev), [b["boxes"].to(dev)], b["geo"].to(dev)).cpu()
                te.loc[b["idx"].numpy(), "pred"] = (p / b["f_scale"]).numpy()   # back to metres
    print(f"\n=== learned: {args.arch} L{args.level} loss={args.loss} geo={args.geo} "
          f"drop_far={args.drop_far} far_gamma={args.far_gamma} canon={not args.no_canon} ===")
    res, late = metrics(te)
    te.to_csv(args.out, index=False)
    if args.save:
        torch.save(model.state_dict(), args.save)
    json.dump(dict(vars(args), late_warning=late, table=res.to_dict("records")),
              open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1, default=str)


# ----------------------------------------------------------------------------- zero-shot depth maps
def eval_depthmap(args):
    """Each image needs <depth_dir>/<image stem>.npy holding a METRIC depth map (any resolution).
    Object distance = low percentile of depth inside the box (Zhu & Fang use the 10th percentile)."""
    te = load_records(args.test, args.img_root); te["pred"] = np.nan
    from PIL import Image
    for img_path, g in te.groupby("image"):
        f = os.path.join(args.depth_dir, os.path.splitext(os.path.basename(img_path))[0] + ".npy")
        if not os.path.exists(f):
            continue
        D = np.load(f).astype(np.float32); W, H = Image.open(img_path).size  # maps may be saved as float16
        sx, sy = D.shape[1] / W, D.shape[0] / H
        for i, r in g.iterrows():
            # tight (visible-pixel) box when available, otherwise the amodal 3D-box projection
            if args.box == "tight" and "tx1" in r and pd.notna(r.tx1):
                x1, y1, x2, y2 = r.tx1, r.ty1, r.tx2, r.ty2
            else:
                x1, y1, x2, y2 = r.x1, r.y1, r.x2, r.y2
            patch = D[int(y1 * sy):max(int(y2 * sy), int(y1 * sy) + 1),
                      int(x1 * sx):max(int(x2 * sx), int(x1 * sx) + 1)]
            patch = patch[np.isfinite(patch) & (patch > 0)]
            if patch.size:
                te.loc[i, "pred"] = np.percentile(patch, args.percentile)
    print(f"\n=== depth-map baseline ({args.depth_dir}, box p{args.percentile}) ===")
    metrics(te); te.to_csv(args.out, index=False)


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("convert-kitti"); a.add_argument("--root", required=True); a.add_argument("--out", required=True)
    a.add_argument("--split_file"); a.add_argument("--max_trunc", type=float, default=0.5); a.add_argument("--max_occ", type=int, default=2)
    a = sp.add_parser("geom"); a.add_argument("--train", required=True); a.add_argument("--test", required=True); a.add_argument("--out", default="pred_geom.csv")
    a = sp.add_parser("train")
    a.add_argument("--train", required=True); a.add_argument("--test", required=True); a.add_argument("--out", default="pred_learned.csv")
    a.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
    a.add_argument("--level", type=int, default=4, choices=[3, 4], help="feature level for RoIAlign (stride 16 or 32)")
    a.add_argument("--loss", default="smoothl1", choices=["smoothl1", "log", "asym"])
    a.add_argument("--alpha", type=float, default=2.0, help="overestimation penalty for --loss asym")
    a.add_argument("--drop_far", type=float, default=0, help="MonoDLE: zero weight beyond this distance (m)")
    a.add_argument("--far_gamma", type=float, default=0, help="weight (d/40)^gamma for d > 40 m")
    a.add_argument("--geo", action="store_true", help="append box-geometry features to the head")
    a.add_argument("--img_w", type=int, default=1242); a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--bs", type=int, default=4); a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--workers", type=int, default=2); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--no_pretrained", action="store_true"); a.add_argument("--save")
    a.add_argument("--no_canon", action="store_true", help="ablation: disable canonical-focal normalisation")
    a = sp.add_parser("eval-depthmap"); a.add_argument("--test", required=True); a.add_argument("--depth_dir", required=True)
    a.add_argument("--percentile", type=float, default=10); a.add_argument("--out", default="pred_depthmap.csv")
    a.add_argument("--box", default="tight", choices=["tight", "amodal"], help="which 2D box to pool depth in")
    for name in ["geom", "train", "eval-depthmap"]:
        sp.choices[name].add_argument("--img_root", help="folder that relative image paths are relative to")
    args = ap.parse_args()
    {"convert-kitti": convert_kitti, "geom": geom, "train": train, "eval-depthmap": eval_depthmap}[args.cmd](args)


if __name__ == "__main__":
    main()