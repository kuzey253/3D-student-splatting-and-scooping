"""PSNR / SSIM / LPIPS (VGG) of one SSS model on multi-scale Blender under several CUDA render modes.

Modes as in window_eval.py: point (plain SSS), mip (2D filter, s = 0.1), w1 / w4 (in-pixel windows). Renders are
quantized to 8 bit. Each metric is reported per scale against the official GT and against the corrected GT
(full-resolution GT composited on white, then box-downsampled); at 1/1 the two are the same image.

    python scripts/compare_eval.py --model <run>/model --out <file.json> [--modes point mip w1 w4] [--step 1]
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpipsPyTorch.modules.lpips import LPIPS  # noqa: E402
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from utils.loss_utils import ssim  # noqa: E402
from window_eval import PIPES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["point", "mip", "w1", "w4"])
    ap.add_argument("--step", type=int, default=1)
    a = ap.parse_args()
    cfg = eval((a.model / "cfg_args").read_text())
    cfg.data_device = "cpu"
    net = LPIPS("vgg", "0.1").cuda().eval()
    acc = {m: {ref: [[] for _ in range(4)] for ref in ("official", "corrected")} for m in a.modes}

    def met(x, g):
        return (-10 * torch.log10(((x - g) ** 2).mean()).item(), ssim(x[None], g[None]).item(), net(x[None], g[None]).item())

    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
        cams = scene.getTestCameras()
        bg = torch.ones(3, device="cuda")
        for v in range(0, len(cams) // 4, a.step):
            gt0 = cams[4 * v].original_image[:3].cuda().clamp(0, 1)
            for lv in range(4):
                cam = cams[4 * v + lv]
                gt = cam.original_image[:3].cuda().clamp(0, 1)
                assert gt.shape[-1] * 2 ** lv == gt0.shape[-1]
                gt2 = F.avg_pool2d(gt0[None], 2 ** lv)[0]
                for m in a.modes:
                    img = (render(cam, pc, PIPES[m], bg)["render"].clamp(0, 1) * 255).round() / 255
                    o = met(img, gt)
                    acc[m]["official"][lv].append(o)
                    acc[m]["corrected"][lv].append(o if lv == 0 else met(img, gt2))
    res = {m: {ref: [[sum(r[k] for r in rows) / len(rows) for k in range(3)] for rows in acc[m][ref]] for ref in acc[m]} for m in a.modes}
    res["_views"] = len(acc[a.modes[0]]["official"][0])
    res["_metrics"] = ["PSNR", "SSIM", "LPIPS"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for m in a.modes:
        print(m, " | ".join("%.2f %.4f %.4f" % tuple(x) for x in res[m]["corrected"]), flush=True)
    print("COMPARE_EVAL=OK")


if __name__ == "__main__":
    main()
