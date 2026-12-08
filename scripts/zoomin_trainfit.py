"""Does the model trained at full resolution explain the LOW-resolution training images better than the model that was
trained on them? Render only.

Per scene, the 100 training views: render at 1/1, box-downsample by 8, compare with the box-downsampled training image
(exactly the data term of the exact-area training, config C). Reported: PSNR and L1 at 1/8 on the training views, and
the PSNR at 1/1 on the same views.

Rule fixed before running: the gap C -> Full is a SEARCH problem (the optimizer misses a solution that its own objective
prefers) if Full has the lower low-resolution training L1 on the 8-scene mean. Otherwise the low-resolution objective
itself prefers C's solution.

    python scripts/zoomin_trainfit.py --root <runs>/zoomin_20261202 --ms8 <runs>/run_20261130_ms8 --out <file.md>
"""
import argparse
import json
import math
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from prune_hidden import pipe  # noqa: E402

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ms8", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cfgs", nargs="+", default=["C"])
    a = ap.parse_args()
    white = torch.ones(3, device="cuda")
    res = {}
    with torch.no_grad():
        for s in SCENES:
            fm = a.ms8 / f"{s}_nu1e4" / "model"
            if not (fm / "cfg_args").exists():
                fm = a.ms8.parent / "run_20261128_fixed_nu" / f"{s}_nu1e4" / "model"
            cfg = eval((fm / "cfg_args").read_text())
            cfg.data_device = "cpu"
            pc = NTModel(cfg.sh_degree, cfg.nu_degree)
            scene = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
            cams = [c for c in scene.getTrainCameras() if c.image_width == 800]
            assert len(cams) == 100, len(cams)
            res[s] = {}
            for key in a.cfgs + ["Full"]:
                if key == "Full":
                    q = pc
                else:
                    q = NTModel(cfg.sh_degree, cfg.nu_degree)
                    q.load_ply(str(a.root / f"{s}_{key}" / "model" / "point_cloud" / "iteration_30000" / "point_cloud.ply"))
                m8 = l8 = p8 = p1 = 0.0
                for c in cams:
                    g = c.original_image[:3].cuda()
                    r = render(c, q, pipe(), white)["render"].clamp(0, 1)
                    e8 = F.avg_pool2d(r[None], 8)[0] - F.avg_pool2d(g[None], 8)[0]
                    l8 += e8.abs().mean().item() / len(cams)
                    p8 += -10 * math.log10((e8 ** 2).mean().item()) / len(cams)
                    p1 += -10 * math.log10(((r - g) ** 2).mean().item()) / len(cams)
                res[s][key] = {"psnr8": p8, "l1_8": l8, "psnr1": p1}
                print(s, key, res[s][key], flush=True)
            del pc, scene
            torch.cuda.empty_cache()
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    keys = a.cfgs + ["Full"]
    L = ["# Fit to the low-resolution training images (100 training views, render at 1/1, box-downsampled by 8)", "",
         "| scene | " + " | ".join(f"{k}: PSNR 1/8, L1 x 1e3, PSNR 1/1" for k in keys) + " |", "| --- | " + " | ".join("---" for _ in keys) + " |"]
    for s in SCENES + ("mean",):
        f = (lambda k, m: sum(res[x][k][m] for x in SCENES) / 8) if s == "mean" else (lambda k, m: res[s][k][m])
        L.append(f"| {s} | " + " | ".join(f"{f(k, 'psnr8'):.2f}, {1e3 * f(k, 'l1_8'):.3f}, {f(k, 'psnr1'):.2f}" for k in keys) + " |")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
