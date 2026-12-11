"""
B: YOLO26-depth head with log-depth bin classification (DORN / AdaBins style).

Original Depth head ends with a 1x1 conv that regresses one raw log-depth value per pixel:
    raw = W . f + b,   depth = exp(clamp(raw, -4, 5))
Regression is pulled towards the mean when the cue is weak, which matches the range compression we measured
(near -> too far, far -> too near; log slope 0.83-0.86).

DepthBins replaces that last 1x1 conv by K logits over fixed bin centres c_k spanning the same raw range [-4, 5]:
    p_k = softmax_k(V_k . f + u_k),   raw = sum_k p_k c_k,   depth = exp(raw)
so each depth range has its own output unit. Everything before the last layer (and its pretrained weights) is unchanged.

Exact warm start from the pretrained regression layer:
    choose  V_k = (c_k / s^2) W,  u_k = (c_k / s^2) b - c_k^2 / (2 s^2)
    then    softmax_k(...) = softmax_k( -(c_k - raw_reg)^2 / (2 s^2) )   (the raw_reg^2 term cancels in softmax)
i.e. a discretised Gaussian centred on the pretrained prediction; with s = bin spacing its mean equals raw_reg to
~1e-8 inside the range. Fine-tuning therefore starts from the pretrained function.

Training also returns the bin logits so the loss can add a cross-entropy term towards the GT bin (see
yolo_depth_baseline.install_weighted_silog, --bin_ce). The loss is scale-invariant, so the GT is first shifted by the
(weighted) mean log offset between prediction and GT, exactly as SILog does.

Usage:
    import depth_bins
    depth_bins.install(k=64)                    # YAML name "Depth" builds DepthBins; warm start after weight load
    yaml_path = depth_bins.write_yaml("n")
    YOLO(yaml_path, task="depth").train(..., pretrained="yolo26n-depth.pt")
"""
import os
import torch
import torch.nn as nn
from ultralytics.nn.modules.head import Depth

RAW_MIN, RAW_MAX = -4.0, 5.0      # same range as the original clamp
N_BINS = 64                        # set by install(); stored on each head instance


class DepthBins(Depth):
    def __init__(self, c_mid: int = 256, ch=()):
        super().__init__(c_mid, ch)                     # identical modules/names; head[3] keeps the pretrained 1x1 conv
        k = N_BINS
        self.n_bins = k
        self.register_buffer("bin_centers", torch.linspace(RAW_MIN, RAW_MAX, k))
        self.bin_logits = nn.Conv2d(c_mid // 4, k, kernel_size=1, bias=True)
        self.register_buffer("bins_ready", torch.zeros(1))  # 1 after warm start from head[3]

    @torch.no_grad()
    def init_from_regression(self):
        """Warm start: discretised Gaussian around the pretrained regression output (see module docstring)."""
        w = self.head[3].weight.data.view(1, -1)        # (1, C)
        b = self.head[3].bias.data.view(1)              # (1,)
        c = self.bin_centers.view(-1, 1)                # (K, 1)
        s2 = float(self.bin_centers[1] - self.bin_centers[0]) ** 2
        self.bin_logits.weight.data.copy_((c / s2 * w).view(self.n_bins, -1, 1, 1))
        self.bin_logits.bias.data.copy_((c.view(-1) / s2) * b - c.view(-1) ** 2 / (2 * s2))
        self.bins_ready.fill_(1.0)

    def _features(self, x):
        feats = [self.proj[i](x[i]) for i in range(self.nl)]
        out = feats[-1]
        for i in range(self.nl - 2, -1, -1):
            out = torch.nn.functional.interpolate(out, scale_factor=2, mode="bilinear", align_corners=True)
            out = out + feats[i]
            out = self.refine[i](out)
        return self.head[2](self.head[1](self.head[0](out)))   # (B, c_mid//4, H/4, W/4)

    def forward(self, x):
        f = self._features(x)
        logits = self.bin_logits(f)                                    # (B, K, H/4, W/4)
        prob = logits.softmax(dim=1)
        raw = (prob * self.bin_centers.view(1, -1, 1, 1)).sum(1, keepdim=True).clamp(RAW_MIN, RAW_MAX)
        if self.training:
            return {"depth": torch.exp(raw), "bin_logits": logits, "bin_centers": self.bin_centers}
        depth = torch.exp(self.cal_a * raw + self.cal_b)
        if self.export:
            depth = torch.nn.functional.interpolate(depth, scale_factor=4.0, mode="bilinear", align_corners=True)
            if self.format == "litert":
                depth = depth.relu()
        return depth


def install(k: int = 64):
    """Make the YAML name 'Depth' build DepthBins, and warm-start the bins right after pretrained weights load."""
    global N_BINS
    N_BINS = int(k)
    import ultralytics.nn.tasks as tasks
    from ultralytics.models.yolo.depth import train as dtrain
    tasks.Depth = DepthBins
    if not hasattr(dtrain.DepthTrainer, "_orig_get_model"):
        dtrain.DepthTrainer._orig_get_model = dtrain.DepthTrainer.get_model

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = dtrain.DepthTrainer._orig_get_model(self, cfg=cfg, weights=weights, verbose=verbose)
            for m in model.modules():
                if isinstance(m, DepthBins) and float(m.bins_ready) == 0:
                    m.init_from_regression()
                    print(f"DepthBins warm start: {m.n_bins} bins over raw log-depth [{RAW_MIN}, {RAW_MAX}]")
            return model
        dtrain.DepthTrainer.get_model = get_model


def write_yaml(scale: str = "n", out_dir: str = ".") -> str:
    """Copy the official yolo26-depth.yaml (architecture before the last layer is unchanged)."""
    import ultralytics
    src = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "models", "26", "yolo26-depth.yaml")
    path = os.path.join(out_dir, f"yolo26{scale}-depth-bins.yaml")
    open(path, "w").write(open(src).read())
    return path