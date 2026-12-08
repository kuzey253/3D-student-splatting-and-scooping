"""How many point samples per pixel does a single-pass window model equal at zoom-out?

k x k supersampling built from CUDA renders at finer levels of the same test camera (box-downsampled), with and
without the 2D filter, against the ground truth at each scale and against the full supersampling reference.

    python scripts/ss_equiv.py --model <run>/model --out <dir>
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_probe import pipe, psnr  # noqa: E402
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, nargs="+", default=list(range(0, 200, 10)))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = eval((a.model / "cfg_args").read_text())
    acc = {}
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
        cams = scene.getTestCameras()
        bg = torch.ones(3, device="cuda")
        for v in a.views:
            r = {(lv, ks): render(cams[4 * v + lv], pc, pipe(ks), bg)["render"].clamp(0, 1) for lv in range(4) for ks in (0.0, 0.1)}
            for lv in (1, 2, 3):
                gt = cams[4 * v + lv].original_image[:3].clamp(0, 1)
                ss = F.avg_pool2d(r[(0, 0.0)][None], 2 ** lv)[0]
                for j in range(0, lv + 1):
                    for ks in (0.0, 0.1):
                        img = F.avg_pool2d(r[(lv - j, ks)][None], 2 ** j)[0]
                        key = (lv, 2 ** j, "mip" if ks else "point")
                        acc.setdefault(key, []).append((psnr(img, gt), psnr(img, ss)))
    rows = [{"level": k[0], "k": k[1], "filter": k[2], "psnr": sum(x[0] for x in v) / len(v), "vs_ss": sum(x[1] for x in v) / len(v)} for k, v in acc.items()]
    (a.out / "ss_equiv.json").write_text(json.dumps(rows, indent=1))
    L = ["# Supersampling equivalence", "", f"Model `{a.model}`, {len(a.views)} views. PSNR (dB) against the ground truth; in brackets against full supersampling.", "",
         "| samples per pixel | filter | 1/2 | 1/4 | 1/8 |", "| --- | --- | --- | --- | --- |"]
    for k in (1, 2, 4, 8):
        for f in ("point", "mip"):
            c = []
            for lv in (1, 2, 3):
                x = acc.get((lv, k, f))
                c.append("" if x is None else f"{sum(t[0] for t in x) / len(x):.2f} [{sum(t[1] for t in x) / len(x):.2f}]")
            L.append(f"| {k}×{k} | {f} | " + " | ".join(c) + " |")
    (a.out / "ss_equiv.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
