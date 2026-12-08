"""Full-resolution model: is its test error a fitting error or a generalisation gap, and where does it sit? Render only.

Per scene, the model trained at 1/1 is rendered at 1/1 on 25 training views and 25 test views. The squared error against
the GT is split exactly into scale bands (block means, as in zoomin_decomp.py) and, per band, into regions taken from
the model's own coverage alpha (background / edge = within 4 px of an alpha 0.5 crossing / interior). Also reported:
the MSE of the coverage alpha against the GT alpha (a colour-free measure of the geometry).

    python scripts/fullres_gap.py --ms8 <runs>/run_20261130_ms8 --data <blender_ms> --out <file.md>
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from prune_hidden import pipe  # noqa: E402

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
BANDS = ("1-2 px", "2-4 px", "4-8 px", "> 8 px")
REG = ("background", "edge", "interior")


def comps(e):
    """Orthogonal band components of the error image e (3, H, W): they sum to e."""
    m = [e] + [F.interpolate(F.avg_pool2d(e[None], b), scale_factor=b, mode="nearest")[0] for b in (2, 4, 8)]
    return [m[0] - m[1], m[1] - m[2], m[2] - m[3], m[3]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms8", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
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
            tr = sorted([c for c in scene.getTrainCameras() if c.image_width == 800], key=lambda c: c.image_name)
            sets = {"train": (tr[::4], "images_train"), "test": (scene.getTestCameras()[::4][::8], "images_test")}
            res[s] = {"n_train_full": len(tr)}
            for split, (cams, folder) in sets.items():
                assert len(cams) == 25 and all(c.image_width == 800 for c in cams), (s, split, len(cams))
                T = torch.zeros(4, 3, dtype=torch.float64)
                am, ps, px = 0.0, 0.0, torch.zeros(3, dtype=torch.float64)
                for c in cams:
                    g = c.original_image[:3].cuda()
                    e = render(c, pc, pipe(), white)["render"].clamp(0, 1) - g
                    al = 1.0 - render(c, pc, pipe(), white, override_color=torch.zeros_like(pc.get_xyz))["render"][0].clamp(0, 1)
                    hi, lo = F.max_pool2d(al[None, None], 9, 1, 4)[0, 0], -F.max_pool2d(-al[None, None], 9, 1, 4)[0, 0]
                    edge = (hi > 0.5) & (lo < 0.5)
                    bg = (hi < 0.02) & ~edge
                    masks = [bg, edge, ~bg & ~edge]
                    for k, comp in enumerate(comps(e)):
                        for r in range(3):
                            T[k, r] += ((comp ** 2).mean(0) * masks[r]).mean().item()
                    px += torch.tensor([m.float().mean().item() for m in masks], dtype=torch.float64)
                    ga = torch.from_numpy(np.asarray(Image.open(a.data / s / folder / f"{c.image_name}.png"))[..., 3].astype(np.float32) / 255).cuda()
                    am += ((al - ga) ** 2).mean().item()
                    ps += -10 * torch.log10((e ** 2).mean()).item()
                n = len(cams)
                res[s][split] = {"band_region": (T / n).tolist(), "alpha_mse": am / n, "psnr": ps / n, "share_px": (px / n).tolist()}
                print(s, split, f"psnr {ps / n:.2f} mse {1e4 * (T / n).sum().item():.2f} alpha_mse {1e4 * am / n:.2f}", flush=True)
            del pc, scene
            torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))

    def tab(split, s=None):
        ss = SCENES if s is None else (s,)
        return torch.tensor([res[x][split]["band_region"] for x in ss], dtype=torch.float64).mean(0) * 1e4

    L = ["# Full-resolution model: training views vs test views", "",
         "8 scenes x 25 views per split, point render at 1/1, model trained at 1/1. MSE x 1e4, mean of the per-scene means.", ""]
    for split in ("train", "test"):
        t = tab(split)
        L += [f"## {split} views: total {t.sum():.2f}", "", "| band | " + " | ".join(REG) + " | all |", "| --- | --- | --- | --- | --- |"]
        L += [f"| {BANDS[k]} | " + " | ".join(f"{t[k, r]:.2f}" for r in range(3)) + f" | {t[k].sum():.2f} |" for k in range(4)]
        L += ["| all | " + " | ".join(f"{t[:, r].sum():.2f}" for r in range(3)) + f" | {t.sum():.2f} |", ""]
    d = tab("test") - tab("train")
    L += [f"## gap (test - train): {d.sum():.2f} = {100 * d.sum() / tab('test').sum():.0f}% of the test error", "",
          "| band | " + " | ".join(REG) + " | all | share of gap |", "| --- | --- | --- | --- | --- | --- |"]
    L += [f"| {BANDS[k]} | " + " | ".join(f"{d[k, r]:.2f}" for r in range(3)) + f" | {d[k].sum():.2f} | {100 * d[k].sum() / d.sum():.0f}% |" for k in range(4)]
    L += ["| all | " + " | ".join(f"{d[:, r].sum():.2f}" for r in range(3)) + f" | {d.sum():.2f} | |",
          "| share of gap | " + " | ".join(f"{100 * d[:, r].sum() / d.sum():.0f}%" for r in range(3)) + " | | |", "",
          "## per scene", "",
          "| scene | PSNR train | PSNR test | MSE train | MSE test | gap share of test | gap: > 8 px | gap: edge | gap: interior | alpha MSE train | alpha MSE test |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in SCENES:
        a_, b_ = tab("train", s), tab("test", s)
        g = b_ - a_
        L.append(f"| {s} | {res[s]['train']['psnr']:.2f} | {res[s]['test']['psnr']:.2f} | {a_.sum():.2f} | {b_.sum():.2f} | {100 * g.sum() / b_.sum():.0f}% | "
                 f"{100 * g[3].sum() / g.sum():.0f}% | {100 * g[:, 1].sum() / g.sum():.0f}% | {100 * g[:, 2].sum() / g.sum():.0f}% | "
                 f"{1e4 * res[s]['train']['alpha_mse']:.2f} | {1e4 * res[s]['test']['alpha_mse']:.2f} |")
    L.append(f"| mean | {sum(res[s]['train']['psnr'] for s in SCENES) / 8:.2f} | {sum(res[s]['test']['psnr'] for s in SCENES) / 8:.2f} | {tab('train').sum():.2f} | {tab('test').sum():.2f} | | | | | "
             f"{1e4 * sum(res[s]['train']['alpha_mse'] for s in SCENES) / 8:.2f} | {1e4 * sum(res[s]['test']['alpha_mse'] for s in SCENES) / 8:.2f} |")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
