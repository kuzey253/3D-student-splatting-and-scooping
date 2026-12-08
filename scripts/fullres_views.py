"""Full-resolution model, render only: (1) does the test error grow with the angle to the nearest training view,
(2) what happens when the view-dependent colour is cut to a lower SH degree at render time (no retraining).

Per scene: 100 test views (every 2nd) and 25 training views at 1/1. Bands as in zoomin_decomp.py, here fine (< 8 px)
and coarse (> 8 px). Angle = angle between camera-centre directions (all Blender cameras look at the origin).

    python scripts/fullres_views.py --ms8 <runs>/run_20261130_ms8 --out <file.md>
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


def fc(e):
    tot, co = (e ** 2).mean().item(), (F.avg_pool2d(e[None], 8) ** 2).mean().item()
    return tot - co, co


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms8", type=Path, required=True)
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
            te = scene.getTestCameras()[::4][::2]
            assert len(tr) == 100 and len(te) == 100
            D = F.normalize(torch.stack([c.camera_center for c in tr]).float().cuda(), dim=1)
            full = pc.active_sh_degree
            res[s] = {"test": [], "train": []}
            for split, cams in (("test", te), ("train", tr[::4])):
                for c in cams:
                    g = c.original_image[:3].cuda()
                    d = F.normalize(c.camera_center.float().cuda(), dim=0)
                    cos = (D @ d).clamp(-1, 1)
                    if split == "train":
                        cos = cos[cos < 1 - 1e-7]
                    row = {"angle": torch.rad2deg(torch.acos(cos.max())).item(), "elev": torch.rad2deg(torch.asin(d[2])).item()}
                    for deg in range(full, -1, -1):
                        pc.active_sh_degree = deg
                        row[f"sh{deg}"] = fc(render(c, pc, pipe(), white)["render"].clamp(0, 1) - g)
                    pc.active_sh_degree = full
                    res[s][split].append(row)
            t = res[s]["test"]
            print(s, "test angle min/median/max", [round(x, 1) for x in (min(r["angle"] for r in t), sorted(r["angle"] for r in t)[50], max(r["angle"] for r in t))], flush=True)
            del pc, scene
            torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res))

    def m(rows, key, k):
        return 1e4 * sum(r[key][k] for r in rows) / len(rows)

    def corr(x, y):
        x, y = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
        rx, ry = x.argsort().argsort().double(), y.argsort().argsort().double()
        return torch.corrcoef(torch.stack([rx, ry]))[0, 1].item()

    L = ["# Full-resolution model: view distance and view-dependent colour (render only)", "",
         "## 1. Test error vs angle to the nearest training view", "",
         "100 test views per scene, split at the scene's median angle. MSE x 1e4. rho = Spearman rank correlation of angle and error over the 100 views.", "",
         "| scene | median angle | fine: near | fine: far | rho fine | coarse: near | coarse: far | rho coarse |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    acc = torch.zeros(6, dtype=torch.float64)
    for s in SCENES:
        t = sorted(res[s]["test"], key=lambda r: r["angle"])
        near, far = t[:50], t[50:]
        v = [m(near, "sh3", 0), m(far, "sh3", 0), corr([r["angle"] for r in t], [r["sh3"][0] for r in t]),
             m(near, "sh3", 1), m(far, "sh3", 1), corr([r["angle"] for r in t], [r["sh3"][1] for r in t])]
        acc += torch.tensor(v, dtype=torch.float64)
        L.append(f"| {s} | {t[50]['angle']:.1f} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:+.2f} | {v[3]:.2f} | {v[4]:.2f} | {v[5]:+.2f} |")
    acc /= 8
    L += [f"| mean | | {acc[0]:.2f} | {acc[1]:.2f} | {acc[2]:+.2f} | {acc[3]:.2f} | {acc[4]:.2f} | {acc[5]:+.2f} |", "",
          "## 2. View-dependent colour cut at render time (SH degree 3 = as trained)", "",
          "MSE x 1e4, total (fine + coarse), 8-scene mean, and per scene.", "",
          "| scene | train sh3 | train sh2 | train sh1 | train sh0 | test sh3 | test sh2 | test sh1 | test sh0 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    tot = torch.zeros(8, dtype=torch.float64)
    for s in SCENES:
        v = [m(res[s][sp], f"sh{d}", 0) + m(res[s][sp], f"sh{d}", 1) for sp in ("train", "test") for d in (3, 2, 1, 0)]
        tot += torch.tensor(v, dtype=torch.float64)
        L.append(f"| {s} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    L.append("| mean | " + " | ".join(f"{x:.2f}" for x in (tot / 8).tolist()) + " |")
    L += ["", "Coarse band (> 8 px) only, 8-scene mean: " + ", ".join(
        f"{sp} sh{d} {sum(m(res[s][sp], f'sh{d}', 1) for s in SCENES) / 8:.2f}" for sp in ("train", "test") for d in (3, 2, 1, 0))]
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
