"""Are the edges of the models trained at low resolution softer than the true edges? Render only.

A straight edge that is blurred symmetrically covers the same fraction of a large pixel as the sharp edge, so
low-resolution images cannot tell a sharp edge from a soft one. Hypothesis (H5): the model trained at 1/8 keeps soft
edges, and that is its edge error at full resolution.

Per scene, 25 test views at 1/1. Coverage alpha of a model = 1 - render with black colours on a white background. GT
alpha = alpha channel of the test image. Reported: the number of soft pixels (0.1 < alpha < 0.9) relative to the GT
alpha's own count, and the MSE of alpha against the GT alpha.

Rule fixed before running: H5 passes if the soft-pixel count of C is at least 1.5 x that of Full on the mean of the 8
per-scene ratios, and larger than Full's in at least 6 of 8 scenes.

    python scripts/zoomin_edge.py --root <runs>/zoomin_20261202 --ms8 <runs>/run_20261130_ms8 --data <blender_ms> --out <file.md>
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from prune_hidden import pipe  # noqa: E402

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")


def soft(a):
    return ((a > 0.1) & (a < 0.9)).float().sum().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ms8", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cfgs", nargs="+", default=["A", "C", "V100R4"])
    a = ap.parse_args()
    white = torch.ones(3, device="cuda")
    keys = a.cfgs + ["Full"]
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
            cams = scene.getTestCameras()[::4][::8]
            gts = []
            for c in cams:
                assert c.image_name.endswith("_d0"), c.image_name
                im = np.asarray(Image.open(a.data / s / "images_test" / f"{c.image_name}.png"))
                assert im.shape == (800, 800, 4), im.shape
                gts.append(torch.from_numpy(im[..., 3].astype(np.float32) / 255.0).cuda())
            res[s] = {"gt_soft": sum(soft(g) for g in gts) / len(gts)}
            for key in keys:
                if key == "Full":
                    q = pc
                else:
                    q = NTModel(cfg.sh_degree, cfg.nu_degree)
                    q.load_ply(str(a.root / f"{s}_{key}" / "model" / "point_cloud" / "iteration_30000" / "point_cloud.ply"))
                n = mse = 0.0
                for c, g in zip(cams, gts):
                    al = 1.0 - render(c, q, pipe(), white, override_color=torch.zeros_like(q.get_xyz))["render"][0].clamp(0, 1)
                    n += soft(al) / len(cams)
                    mse += ((al - g) ** 2).mean().item() / len(cams)
                res[s][key] = {"soft": n, "alpha_mse": mse}
                print(s, key, res[s][key], res[s]["gt_soft"], flush=True)
            del pc, scene
            torch.cuda.empty_cache()
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = ["# Edge softness at full resolution (8 scenes x 25 test views)", "",
         "Soft pixels (0.1 < alpha < 0.9) relative to the GT alpha's count / MSE of alpha against the GT alpha x 1e4.", "",
         "| scene | GT soft pixels per view | " + " | ".join(keys) + " |", "| --- | --- | " + " | ".join("---" for _ in keys) + " |"]
    for s in SCENES:
        L.append(f"| {s} | {res[s]['gt_soft']:.0f} | " + " | ".join(f"{res[s][k]['soft'] / res[s]['gt_soft']:.2f}x / {1e4 * res[s][k]['alpha_mse']:.2f}" for k in keys) + " |")
    L.append("| mean | | " + " | ".join(f"{sum(res[s][k]['soft'] / res[s]['gt_soft'] for s in SCENES) / 8:.2f}x / {1e4 * sum(res[s][k]['alpha_mse'] for s in SCENES) / 8:.2f}" for k in keys) + " |")
    ratio = [res[s]["C"]["soft"] / res[s]["Full"]["soft"] for s in SCENES]
    ok = sum(ratio) / 8 >= 1.5 and sum(r > 1 for r in ratio) >= 6
    L += ["", f"C / Full soft-pixel ratio per scene: " + ", ".join(f"{s} {r:.2f}" for s, r in zip(SCENES, ratio)) + f"; mean {sum(ratio) / 8:.2f}",
          f"H5 (rule: mean ratio >= 1.5 and > 1 in at least 6 of 8 scenes): {'PASSES' if ok else 'FAILS'}"]
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
