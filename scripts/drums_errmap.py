"""Error maps of the full-resolution model on training and test views of one scene (render only).

Per view: GT | render | squared-error heat map (and the > 8 px part of the error). Also splits the error by the GT
alpha: background (alpha < 0.02), solid (alpha > 0.98), partial far from a solid/background boundary ("see-through":
0.02 <= alpha <= 0.98 and not within 4 px of both a solid and a background pixel), and silhouette (the rest).

    python scripts/drums_errmap.py --scene drums --ms8 <runs>/run_20261130_ms8 --data <blender_ms> --out <dir>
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

CLS = ("background", "solid", "see-through", "silhouette")


def heat(x, vmax):
    x = (x / vmax).clamp(0, 1)
    return torch.stack([(3 * x).clamp(0, 1), (3 * x - 1).clamp(0, 1), (3 * x - 2).clamp(0, 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="drums")
    ap.add_argument("--ms8", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fm = a.ms8 / f"{a.scene}_nu1e4" / "model"
    if not (fm / "cfg_args").exists():
        fm = a.ms8.parent / "run_20261128_fixed_nu" / f"{a.scene}_nu1e4" / "model"
    cfg = eval((fm / "cfg_args").read_text())
    cfg.data_device = "cpu"
    white = torch.ones(3, device="cuda")
    res = {}
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
        tr = sorted([c for c in scene.getTrainCameras() if c.image_width == 800], key=lambda c: c.image_name)
        for split, cams, folder in (("train", tr[::4], "images_train"), ("test", scene.getTestCameras()[::4][::8], "images_test")):
            tot = torch.zeros(4, dtype=torch.float64)
            px = torch.zeros(4, dtype=torch.float64)
            aerr = torch.zeros(4, dtype=torch.float64)
            for i, c in enumerate(cams):
                g = c.original_image[:3].cuda()
                r = render(c, pc, pipe(), white)["render"].clamp(0, 1)
                al = 1.0 - render(c, pc, pipe(), white, override_color=torch.zeros_like(pc.get_xyz))["render"][0].clamp(0, 1)
                ga = torch.from_numpy(np.asarray(Image.open(a.data / a.scene / folder / f"{c.image_name}.png"))[..., 3].astype(np.float32) / 255).cuda()
                e = ((r - g) ** 2).mean(0)
                solid, bgm = ga > 0.98, ga < 0.02
                near_s = F.max_pool2d(solid.float()[None, None], 9, 1, 4)[0, 0] > 0
                near_b = F.max_pool2d(bgm.float()[None, None], 9, 1, 4)[0, 0] > 0
                part = ~solid & ~bgm
                sil = part & near_s & near_b
                masks = [bgm, solid, part & ~sil, sil]
                for k, m in enumerate(masks):
                    tot[k] += (e * m).mean().item()
                    px[k] += m.float().mean().item()
                    aerr[k] += (((al - ga) ** 2) * m).mean().item()
                if i % 6 == 0:
                    co = F.interpolate(F.avg_pool2d((r - g)[None], 8), scale_factor=8, mode="nearest")[0]
                    cls = torch.zeros(3, *e.shape, device="cuda")
                    cls[0][masks[2]] = 1.0  # see-through = red
                    cls[1][masks[1]] = 0.6  # solid = green
                    cls[2][masks[3]] = 1.0  # silhouette = blue
                    row = torch.cat([g, r, heat(e, 0.02), heat((co ** 2).mean(0), 0.005), cls], 2)
                    Image.fromarray((row.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).resize((2000, 400)).save(a.out / f"{split}_{c.image_name}.png")
            n = len(cams)
            res[split] = {"mse": (tot / n).tolist(), "px": (px / n).tolist(), "alpha_mse": (aerr / n).tolist()}
    (a.out / "errmap.json").write_text(json.dumps(res, indent=1))
    L = [f"# {a.scene}: where is the error (full-resolution model)", "", "| split | class | share of pixels | share of error | MSE x 1e4 inside the class | alpha MSE x 1e4 inside the class |", "| --- | --- | --- | --- | --- | --- |"]
    for split in res:
        d = res[split]
        t = sum(d["mse"])
        for k in range(4):
            L.append(f"| {split} | {CLS[k]} | {100 * d['px'][k]:.1f}% | {100 * d['mse'][k] / t:.0f}% | {1e4 * d['mse'][k] / max(d['px'][k], 1e-9):.1f} | {1e4 * d['alpha_mse'][k] / max(d['px'][k], 1e-9):.1f} |")
        L.append(f"| {split} | all | 100% | 100% | {1e4 * t:.2f} | {1e4 * sum(d['alpha_mse']):.2f} |")
    (a.out / "errmap.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
