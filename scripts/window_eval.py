"""Multi-scale Blender evaluation of one trained model under several CUDA render modes (fast; all test views).

Modes: point (plain SSS), mip (2D filter, s = 0.1), w1 / w2 / w4 (in-pixel windows, M7), ss (full-resolution plain
render, box-downsampled). PSNR per scale against the official GT and against the corrected GT (full-resolution GT
composited on white, then box-downsampled; the official low scales are RGBA-downsampled first, which darkens edges).

    python scripts/window_eval.py --model <run>/model --out <dir> [--modes point mip w1 w4 ss] [--step 1]
"""
import argparse
import json
import sys
import time
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402


def pipe(kernel_size=0.0, window=0):
    return SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_kernel_size=kernel_size,
                           mip_filter_3d=False, mip_filter_3d_variance=0.2, mip_option_b=False, mip_exact_nu_grad=False,
                           mip_window=window)


PIPES = {"point": pipe(), "mip": pipe(0.1), "w1": pipe(window=1), "w2": pipe(window=2), "w4": pipe(window=4)}


def mse(a, b):
    return ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--modes", nargs="+", default=["point", "mip", "w1", "w2", "w4", "ss"])
    ap.add_argument("--step", type=int, default=1, help="use every step-th test view")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = eval((a.model / "cfg_args").read_text())
    import math
    acc = {m: {lv: {"official": [], "corrected": []} for lv in range(4)} for m in a.modes}
    secs = {m: 0.0 for m in a.modes}
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
        cams = scene.getTestCameras()
        bg = torch.ones(3, device="cuda")
        n = len(cams) // 4
        for v in range(0, n, a.step):
            gt0 = cams[4 * v].original_image[:3].cuda().clamp(0, 1)
            full = render(cams[4 * v], pc, PIPES["point"], bg)["render"].clamp(0, 1) if "ss" in a.modes else None
            for lv in range(4):
                cam = cams[4 * v + lv]
                gt = cam.original_image[:3].cuda().clamp(0, 1)
                assert gt.shape[-1] * 2 ** lv == gt0.shape[-1], (gt.shape, gt0.shape)
                gt2 = F.avg_pool2d(gt0[None], 2 ** lv)[0]
                for m in a.modes:
                    if m == "ss":
                        img = F.avg_pool2d(full[None], 2 ** lv)[0]
                    else:
                        torch.cuda.synchronize()
                        t0 = time.time()
                        img = render(cam, pc, PIPES[m], bg)["render"].clamp(0, 1)
                        torch.cuda.synchronize()
                        secs[m] += time.time() - t0
                    acc[m][lv]["official"].append(mse(img, gt))
                    acc[m][lv]["corrected"].append(mse(img, gt2))
    psnr = lambda xs: sum(-10.0 * math.log10(max(x, 1e-12)) for x in xs) / len(xs)
    res = {m: {ref: [psnr(acc[m][lv][ref]) for lv in range(4)] for ref in ("official", "corrected")} for m in a.modes}
    res["_views"] = len(acc[a.modes[0]][0]["official"])
    res["_render_seconds"] = secs
    (a.out / "window_eval.json").write_text(json.dumps(res, indent=1))
    lines = [f"# Render modes, `{a.model}`, {res['_views']} test views per scale", "",
             "PSNR (dB), mean over views: official GT / corrected GT.", "",
             "| mode | 1/1 | 1/2 | 1/4 | 1/8 |", "| --- | --- | --- | --- | --- |"]
    for m in a.modes:
        lines.append(f"| {m} | " + " | ".join(f"{res[m]['official'][lv]:.2f} / {res[m]['corrected'][lv]:.2f}" for lv in range(4)) + " |")
    (a.out / "window_eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("WINDOW_EVAL=OK")


if __name__ == "__main__":
    main()
