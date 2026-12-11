"""
S1a: YOLO26-depth head with a P2 (stride-4) skip connection.

Original Depth head (Ultralytics 8.4.210):
    P5 -> x2 -> +P4 -> refine -> x2 -> +P3 (stride 8) -> refine
       -> head[0] Conv -> head[1] ConvTranspose x2 (stride 4) -> head[2] Conv -> head[3] 1x1 -> log-depth
The finest feature the head ever sees is stride 8, so a 250 m car (~12 px tall) covers 1-2 cells.

DepthP2 adds the backbone's stride-4 feature (YAML layer 2) right after the learned x2 upsample:
    ... head[1] (stride 4) + p2_out(p2_proj(P2)) -> head[2] -> head[3]
p2_out is zero-initialised, so at the start of fine-tuning the network computes exactly the pretrained function;
all original module names are kept, so the official yolo26n-depth.pt weights load unchanged.

Usage:
    import depth_p2
    depth_p2.install()                         # makes the YAML name "Depth" build DepthP2
    yaml_path = depth_p2.write_yaml("n")       # yolo26n-depth-p2.yaml with Depth fed [2, 16, 19, 22]
    YOLO(yaml_path).train(..., pretrained="yolo26n-depth.pt")
"""
import os
import torch
import torch.nn as nn
from ultralytics.nn.modules import Conv
from ultralytics.nn.modules.head import Depth

P2_LAYER = 2  # backbone C3k2 output at stride 4 in yolo26-depth.yaml


class DepthP2(Depth):
    def __init__(self, c_mid: int = 256, ch=()):
        ch = list(ch)
        if len(ch) == 4:          # [P2, P3, P4, P5]
            c_p2, ch_rest = ch[0], ch[1:]
        else:                     # plain [P3, P4, P5] (e.g. building the original model in the same process)
            c_p2, ch_rest = None, ch
        super().__init__(c_mid, ch_rest)   # identical modules/names to the original head
        self.use_p2 = c_p2 is not None
        if self.use_p2:
            c = c_mid // 2         # channels of head[1] output (ConvTranspose)
            self.p2_proj = Conv(c_p2, c, k=3)
            self.p2_out = nn.Conv2d(c, c, kernel_size=1, bias=True)
            nn.init.zeros_(self.p2_out.weight)
            nn.init.zeros_(self.p2_out.bias)

    def forward(self, x):
        p2 = None
        if self.use_p2:
            p2, x = x[0], x[1:]
        feats = [self.proj[i](x[i]) for i in range(self.nl)]
        out = feats[-1]
        for i in range(self.nl - 2, -1, -1):
            out = torch.nn.functional.interpolate(out, scale_factor=2, mode="bilinear", align_corners=True)
            out = out + feats[i]
            out = self.refine[i](out)
        out = self.head[1](self.head[0](out))                 # stride 4
        if p2 is not None:
            out = out + self.p2_out(self.p2_proj(p2))        # S1a: high-resolution skip
        out = self.head[3](self.head[2](out)).clamp(-4.0, 5.0)
        if self.training:
            return {"depth": torch.exp(out)}
        depth = torch.exp(self.cal_a * out + self.cal_b)
        if self.export:
            depth = torch.nn.functional.interpolate(depth, scale_factor=4.0, mode="bilinear", align_corners=True)
            if self.format == "litert":
                depth = depth.relu()
        return depth


def install():
    """Make Ultralytics' YAML parser build DepthP2 for the module name 'Depth'."""
    import ultralytics.nn.tasks as tasks
    tasks.Depth = DepthP2


def write_yaml(scale: str = "n", out_dir: str = ".") -> str:
    """Copy the official yolo26-depth.yaml and feed the Depth head [P2, P3, P4, P5]."""
    import ultralytics
    src = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "models", "26", "yolo26-depth.yaml")
    text = open(src).read()
    old = "- [[16, 19, 22], 1, Depth, [256]]"
    assert old in text, "unexpected yolo26-depth.yaml layout"
    text = text.replace(old, f"- [[{P2_LAYER}, 16, 19, 22], 1, Depth, [256]]")
    path = os.path.join(out_dir, f"yolo26{scale}-depth-p2.yaml")
    open(path, "w").write(text)
    return path