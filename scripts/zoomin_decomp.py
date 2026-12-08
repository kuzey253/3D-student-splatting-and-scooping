"""Where is the full-resolution error of the zoom-in models? Render only.

Per scene, 25 test views at 1/1 (every 8th), CUDA point render against the GT. The squared error is split exactly
(block means are orthogonal to the within-block residual) into scale bands:
  > 8 px   error of the 8 x 8 block means (what a 1/8 image of the test view would show)
  4-8 px   4 x 4 block means minus 8 x 8 block means
  2-4 px, 1-2 px likewise
and by region, from the coverage alpha of the model trained at full resolution (same masks for every model):
  background (alpha < 0.02 in a 9 x 9 neighbourhood), edge (within 4 px of an alpha 0.5 crossing), interior (rest).

    python scripts/zoomin_decomp.py --root <runs>/zoomin_20261202 --ms8 <runs>/run_20261130_ms8 --out <file.md>
"""
import argparse
import json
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
CFGS = (("A", "A: point-sampled, 1/8"), ("P", "P: one sharp pixel per block, 1/8"), ("C", "C: exact area model, 1/8"), ("Full", "Full: trained at 1/1"))
BANDS = ("1-2 px", "2-4 px", "4-8 px", "> 8 px")
REG = ("background", "edge", "interior")


def bands(e):
    m = [(F.avg_pool2d(e[None], b)[0] ** 2).mean().item() if b > 1 else (e ** 2).mean().item() for b in (1, 2, 4, 8)]
    return [m[0] - m[1], m[1] - m[2], m[2] - m[3], m[3]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ms8", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cfgs", nargs="+", help="run suffixes to use instead of A P C (C must be among them)")
    a = ap.parse_args()
    global CFGS
    if a.cfgs:
        CFGS = tuple((c, c) for c in a.cfgs) + (CFGS[-1],)
    white, black = torch.ones(3, device="cuda"), torch.zeros(3, device="cuda")
    res = {}
    with torch.no_grad():
        for s in SCENES:
            fm = a.ms8 / f"{s}_nu1e4" / "model"
            if not (fm / "cfg_args").exists():  # lego: the full-resolution model of the earlier fixed-nu run
                fm = a.ms8.parent / "run_20261128_fixed_nu" / f"{s}_nu1e4" / "model"
            cfg = eval((fm / "cfg_args").read_text())
            cfg.data_device = "cpu"
            pc = NTModel(cfg.sh_degree, cfg.nu_degree)
            scene = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
            cams = scene.getTestCameras()[::4][::8]
            assert all(c.image_width == 800 for c in cams)
            gts = [c.original_image[:3].cuda() for c in cams]
            masks = []
            for c in cams:
                al = 1.0 - render(c, pc, pipe(), white, override_color=torch.zeros_like(pc.get_xyz))["render"][0].clamp(0, 1)
                hi, lo = F.max_pool2d(al[None, None], 9, 1, 4)[0, 0], -F.max_pool2d(-al[None, None], 9, 1, 4)[0, 0]
                edge = (hi > 0.5) & (lo < 0.5)
                bg = (hi < 0.02) & ~edge
                masks.append(torch.stack([bg, edge, ~bg & ~edge]))
            res[s] = {"share_px": [sum(m[k].float().mean().item() for m in masks) / len(masks) for k in range(3)]}
            for key, _ in CFGS:
                if key == "Full":
                    q = pc
                else:
                    q = NTModel(cfg.sh_degree, cfg.nu_degree)
                    q.load_ply(str(a.root / f"{s}_{key}" / "model" / "point_cloud" / "iteration_30000" / "point_cloud.ply"))
                B, Rg = torch.zeros(4), torch.zeros(3)
                for c, g, m in zip(cams, gts, masks):
                    e = render(c, q, pipe(), white)["render"].clamp(0, 1) - g
                    B += torch.tensor(bands(e))
                    Rg += torch.tensor([((e ** 2).mean(0) * m[k]).mean().item() for k in range(3)])
                res[s][key] = {"bands": (B / len(cams)).tolist(), "regions": (Rg / len(cams)).tolist()}
                print(s, key, res[s][key], flush=True)
                del q
            del pc, scene
            torch.cuda.empty_cache()
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = ["# Zoom-in: where is the error at full resolution?", "",
         "8 scenes x 25 test views, point render at 1/1. MSE x 1e4 (mean of the per-scene means). Bands and regions each sum to the total.", "",
         "| model | total | " + " | ".join(BANDS) + " | " + " | ".join(REG) + " |", "| --- | --- | " + " | ".join("---" for _ in range(7)) + " |"]
    mean = {}
    for key, name in CFGS:
        b = [sum(res[s][key]["bands"][k] for s in SCENES) / 8 * 1e4 for k in range(4)]
        r = [sum(res[s][key]["regions"][k] for s in SCENES) / 8 * 1e4 for k in range(3)]
        mean[key] = (b, r)
        L.append(f"| {name} | {sum(b):.2f} | " + " | ".join(f"{x:.2f}" for x in b + r) + " |")
    px = [sum(res[s]["share_px"][k] for s in SCENES) / 8 for k in range(3)]
    L += ["", "Share of pixels: " + ", ".join(f"{n} {100 * x:.1f}%" for n, x in zip(REG, px)), "",
          "Excess over Full (MSE x 1e4) and its split:", "", "| model | excess | " + " | ".join(BANDS) + " | " + " | ".join(REG) + " |",
          "| --- | --- | " + " | ".join("---" for _ in range(7)) + " |"]
    for key, name in CFGS[:-1]:
        d = [x - y for x, y in zip(mean[key][0] + mean[key][1], mean["Full"][0] + mean["Full"][1])]
        t = sum(d[:4])
        L.append(f"| {name} | {t:.2f} | " + " | ".join(f"{x:.2f} ({100 * x / t:.0f}%)" for x in d) + " |")
    L += ["", "Per scene, C minus Full, share of the excess per band and region:", "",
          "| scene | " + " | ".join(BANDS) + " | " + " | ".join(REG) + " |", "| --- | " + " | ".join("---" for _ in range(7)) + " |"]
    for s in SCENES:
        d = [x - y for x, y in zip(res[s]["C"]["bands"] + res[s]["C"]["regions"], res[s]["Full"]["bands"] + res[s]["Full"]["regions"])]
        t = sum(d[:4])
        L.append(f"| {s} | " + " | ".join(f"{100 * x / t:.0f}%" for x in d) + " |")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
