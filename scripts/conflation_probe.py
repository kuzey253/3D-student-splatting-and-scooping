"""Conflation hypothesis, tests A and B on trained models (render-only, slow PyTorch reference).

Hypothesis: a 3DGS surface is a stack of semi-transparent layers that end at the same edge, so inside a pixel their
coverage is correlated; compositing treats each layer's coverage as independent and over-counts it at edges.

Coverage = 1 - transmittance left in the pixel (colours set to 0). Each method is compared with supersampling through
ITS OWN footprint, so only the compositing error is left (no footprint-shape error):
  mip   scalar compositing of Mip-filtered alphas (s = 0.1)  vs  point render weighted with a Gaussian of variance 0.1
  gm    one moment-matched Gaussian window (1/12)              vs  point render weighted with the same Gaussian
  gm4   four quadrant windows (1/48 each)                       vs  point render weighted with the four Gaussians
The point render is at full resolution with the window's conventions (blend_probe gm with s0 = 1e-6, Gaussian kernel,
no 1/255 skip). Silhouette pixels: hole_probe.pixel_classes (surface and empty background, one surface).

Layers at a pixel: primitives whose window-integrated coverage |o| * sqrt(|Sigma|/|Sigma + S0|) * exp(-d'(Sigma+S0)^-1 d / 2)
exceeds 0.05 and whose depth is within 2% of the front-most such primitive.

Rules fixed before running (1 window; 8 scenes pooled; at 1/8 and at 1/4):
  A  among silhouette pixels with |error| > 0.01, at least 70% are over-coverage.
  B  mean signed error at >= 4 layers is > 0 and at least 3x the mean signed error at 1 layer.
  (C, the synthetic stack test, is conflation_synth.py.)

    python scripts/conflation_probe.py --model <run>/model --out <dir> --views 0 40 80 120 160 --levels 3 2
"""
import argparse
import json
import sys
import time
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend_probe as bp  # noqa: E402
from blend_probe import DT, NTModel, Scene_nt, build_lists, project  # noqa: E402
from hole_probe import WINDOWS, gauss_ref, pixel_classes  # noqa: E402

FOOT = {"mip": [(0.0, 0.0, 0.1, 0.1)], "gm": WINDOWS["1"], "gm4": WINDOWS["4"]}
BINS = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 10 ** 9))


def dark(S):
    T = SimpleNamespace(**vars(S))
    T.col = torch.zeros_like(S.col)
    return T


def point_coverage(pc, cam, tile=800):
    S = dark(project(pc, cam))
    W, H = S.W, S.H
    cov = torch.zeros(H, W, device="cuda")
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            T = SimpleNamespace(**vars(S))
            T.mu = S.mu - torch.tensor([x0, y0], device=S.mu.device, dtype=DT)
            T.W, T.H = min(tile, W - x0), min(tile, H - y0)
            try:
                out, _, _ = bp.run_models(T, ["gm0"], {"gm0": 1e-6})
            except RuntimeError as e:
                if "non-empty list" not in str(e):
                    raise
                continue
            cov[y0:y0 + T.H, x0:x0 + T.W] = 1.0 - out["gm0"][0]
    return cov


def layer_count(S, s0=1.0 / 12.0, thr=0.05, band=0.02):
    W, H = S.W, S.H
    pix, spl, _ = build_lists(S)
    xs, ys = (pix % W).to(DT), (pix // W).to(DT)
    a, b, c = S.cov[spl, 0] + s0, S.cov[spl, 1], S.cov[spl, 2] + s0
    det = a * c - b * b
    dx, dy = S.mu[spl, 0] - xs, S.mu[spl, 1] - ys
    q = (c * dx * dx - 2 * b * dx * dy + a * dy * dy) / det
    w = S.oc[spl].abs() * torch.sqrt(S.det[spl] / det) * torch.exp(-0.5 * q)
    sig = w > thr
    z = S.depth[spl].to(DT)
    z0 = torch.full((W * H,), float("inf"), device=z.device, dtype=DT)
    z0 = z0.scatter_reduce(0, pix[sig], z[sig], reduce="amin")
    near = sig & (z <= z0[pix] * (1.0 + band))
    n = torch.zeros(W * H, device=z.device, dtype=torch.long).index_add_(0, pix[near], torch.ones_like(pix[near]))
    return n.reshape(H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, nargs="+", default=[0, 40, 80, 120, 160])
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 2])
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
            cam0 = cams[4 * v]
            pcov = point_coverage(pc, cam0)[None].repeat(3, 1, 1)
            for lv in a.levels:
                t0 = time.time()
                f = 2 ** lv
                S = project(pc, cams[4 * v + lv])
                out, _, _ = bp.run_models(dark(S), ["mip", "gms4", "gm"], {"gm": 1.0 / 12.0})
                cov = {"mip": 1.0 - out["mip"][0], "gm": 1.0 - out["gm"][0], "gm4": 1.0 - out["gms4"][0]}
                sil = pixel_classes(cam0, pc, f) == 2
                layers = layer_count(S)
                row = {"view": v, "level": lv, "silhouette_pixels": int(sil.sum()), "methods": {}}
                for m in cov:
                    ref = gauss_ref(pcov, f, FOOT[m])[0]
                    err = (cov[m] - ref)[sil]
                    big = err.abs() > 0.01
                    nl = layers[sil]
                    row["methods"][m] = {
                        "n_big": int(big.sum()), "n_big_over": int((big & (err > 0)).sum()),
                        "sum_err": err.sum().item(), "sum_abs": err.abs().sum().item(),
                        "bins": {f"{lo}-{hi}": {"n": int(((nl >= lo) & (nl <= hi)).sum()),
                                                "sum_err": err[(nl >= lo) & (nl <= hi)].sum().item()} for lo, hi in BINS}}
                row["seconds"] = round(time.time() - t0, 1)
                rows.append(row)
                print(json.dumps(row), flush=True)
                (a.out / "rows.json").write_text(json.dumps(rows))
    print("CONFLATION_PROBE=OK")


if __name__ == "__main__":
    main()
