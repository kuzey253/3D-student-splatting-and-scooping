"""Convergence check for hole_probe.py: is the full-resolution point render a fine enough reference?

The reference images (box SS, Gaussian-footprint SS) are rebuilt from a point render at TWICE the full resolution and
compared with the ones from the full-resolution render. Rule (fixed before running): 8-scene mean PSNR(gss from 1x,
gss from 2x) >= 50 dB at a scale, else no verdict at that scale. The T2 decomposition is also recomputed against the
2x reference (total = gm vs ss2, footprint = gss2 vs ss2, update = gm vs gss2).

    python scripts/hole_check_fine.py --model <run>/model --out <dir> --views 0 40 80 120 160 --levels 3 2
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend_probe as bp  # noqa: E402
from blend_probe import NTModel, Scene_nt, project, psnr  # noqa: E402
from hole_probe import WINDOWS, gauss_ref, point_tiles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, nargs="+", default=[0, 40, 80, 120, 160])
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 2])
    ap.add_argument("--tile", type=int, default=800)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = eval((a.model / "cfg_args").read_text())
    cfg.data_device = "cpu"
    rows = []
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
        cams = scene.getTestCameras()
        for v in a.views:
            t0 = time.time()
            cam0 = cams[4 * v]
            cam2 = SimpleNamespace(**vars(cam0))
            cam2.image_width, cam2.image_height = 2 * cam0.image_width, 2 * cam0.image_height
            pt0, pt2 = point_tiles(pc, cam0, a.tile), point_tiles(pc, cam2, a.tile)
            assert pt2.shape[-1] == 2 * pt0.shape[-1], (pt0.shape, pt2.shape)
            for lv in a.levels:
                f = 2 ** lv
                S = project(pc, cams[4 * v + lv])
                out, _, _ = bp.run_models(S, ["gm", "gms4"], {"gm": 1.0 / 12.0})
                img = {"gm": out["gm"], "gm4": out["gms4"],
                       "ss0": F.avg_pool2d(pt0[None], f)[0], "ss2": F.avg_pool2d(pt2[None], 2 * f)[0],
                       "gss0": gauss_ref(pt0, f, WINDOWS["1"]), "gss2": gauss_ref(pt2, 2 * f, WINDOWS["1"]),
                       "gss40": gauss_ref(pt0, f, WINDOWS["4"]), "gss42": gauss_ref(pt2, 2 * f, WINDOWS["4"])}
                row = {"view": v, "level": lv, "psnr": {f"{x}|{y}": psnr(img[x], img[y]) for x, y in (
                    ("gss0", "gss2"), ("ss0", "ss2"), ("gss40", "gss42"),
                    ("gm", "ss2"), ("gss2", "ss2"), ("gm", "gss2"), ("gm4", "ss2"), ("gss42", "ss2"), ("gm4", "gss42"))}}
                row["seconds"] = round(time.time() - t0, 1)
                rows.append(row)
                print(json.dumps(row), flush=True)
                (a.out / "rows.json").write_text(json.dumps(rows))
    print("HOLE_CHECK_FINE=OK")


if __name__ == "__main__":
    main()
