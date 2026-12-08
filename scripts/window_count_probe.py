"""Where is the gap between four in-pixel windows and the supersampling ceiling?

Slow PyTorch reference on a trained model (no training, no CUDA changes); imports blend_probe.py unchanged.
At one scale it renders 1, 4 and 16 Gaussian-moment windows per pixel and the supersampling reference (full-resolution
plain render, box-downsampled), and reports
  - PSNR against the official GT and against the corrected GT (full-resolution GT composited, then box-downsampled),
  - the squared error against the corrected GT split by region: background (alpha < 0.02), silhouette, interior (alpha > 0.98),
    alpha = box-downsampled alpha of the full-resolution GT file.

    python scripts/window_count_probe.py --model <run>/model --out <dir> --views 0 80 160 --level 3
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend_probe as bp  # noqa: E402
from blend_probe import NTModel, Scene_nt, pipe, psnr, render  # noqa: E402

bp.STRATA["gms16"] = [(ox, oy, 1.0 / 192.0, 1.0 / 192.0) for oy in (-0.375, -0.125, 0.125, 0.375)
                      for ox in (-0.375, -0.125, 0.125, 0.375)]
KEYS = ("gm", "gms4", "gms16", "ss")
REGIONS = ("background", "silhouette", "interior")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, nargs="+", default=[0, 80, 160])
    ap.add_argument("--level", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = eval((a.model / "cfg_args").read_text())
    lv, f = a.level, 2 ** a.level
    rows = []
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
        cams = scene.getTestCameras()
        bg = torch.ones(3, device="cuda")
        for v in a.views:
            cam, cam0 = cams[4 * v + lv], cams[4 * v]
            gt = cam.original_image[:3].clamp(0, 1)
            gt2 = F.avg_pool2d(cam0.original_image[:3].clamp(0, 1)[None], f)[0]
            png = Path(cfg.source_path) / "images_test" / f"{getattr(cam0, 'image_name', f'{v:03d}_d0')}.png"
            rgba = torch.from_numpy(np.asarray(Image.open(png), dtype=np.float32) / 255.0).cuda()
            assert rgba.shape[0] == cam0.original_image.shape[1] and rgba.shape[2] == 4, (png, rgba.shape)
            alpha = F.avg_pool2d(rgba[None, None, :, :, 3], f)[0, 0]
            region = {"background": alpha < 0.02, "silhouette": (alpha >= 0.02) & (alpha <= 0.98), "interior": alpha > 0.98}
            out, _, _ = bp.run_models(bp.project(pc, cam), ["gm", "gms4", "gms16"], {"gm": 1.0 / 12.0})
            imgs = dict(out, ss=F.avg_pool2d(render(cam0, pc, pipe(0.0), bg)["render"].clamp(0, 1)[None], f)[0])
            row = {"view": v, "level": lv, "share": {r: m.float().mean().item() for r, m in region.items()},
                   "psnr": {k: psnr(imgs[k], gt) for k in KEYS}, "psnr_fix": {k: psnr(imgs[k], gt2) for k in KEYS},
                   "vs_ss": {k: psnr(imgs[k], imgs["ss"]) for k in KEYS if k != "ss"}, "sse": {}}
            for k in KEYS:
                e = ((imgs[k].clamp(0, 1) - gt2) ** 2).mean(0)
                row["sse"][k] = {r: (e * m).sum().item() / e.numel() for r, m in region.items()}
            rows.append(row)
            print(json.dumps(row), flush=True)
            (a.out / "rows.json").write_text(json.dumps(rows))
    mean = lambda g: sum(g(x) for x in rows) / len(rows)
    lines = ["# Window count and error by region", "", f"Model `{a.model}`, views {a.views}, scale 1/{f}.", "",
             "| render | PSNR official GT | PSNR corrected GT | PSNR vs ss | MSE share: " + " / ".join(REGIONS) + " |", "| --- | --- | --- | --- | --- |"]
    for k in KEYS:
        tot = mean(lambda x: sum(x["sse"][k].values()))
        sh = " / ".join(f"{100 * mean(lambda x, r=r: x['sse'][k][r]) / tot:.0f}%" for r in REGIONS)
        vs = f"{mean(lambda x: x['vs_ss'][k]):.2f}" if k != "ss" else ""
        lines.append(f"| {k} | {mean(lambda x: x['psnr'][k]):.2f} | {mean(lambda x: x['psnr_fix'][k]):.2f} | {vs} | {sh} |")
    lines += ["", "Pixel share: " + ", ".join(f"{r} {100 * mean(lambda x, r=r: x['share'][r]):.0f}%" for r in REGIONS), ""]
    (a.out / "window_count_probe.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("WINDOW_COUNT_PROBE=OK")


if __name__ == "__main__":
    main()
