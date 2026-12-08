"""Conflation hypothesis, test C: the same disc built from K identical stacked layers (screen space, no 3D model).

A disc of radius 90 px (full resolution 256 x 256) is tiled with small isotropic Gaussians (spacing 1 px, jitter
+-0.3 px, variance 0.5 px^2). K layers use the SAME positions (perfectly correlated coverage) at depths 1 + 1e-3 k, with
per-layer opacity 1 - (1 - 0.9)^(1/K), so a point inside the stack is covered as by one layer of opacity 0.9.
Each method's coverage at 1/f is compared with the full-resolution point render (window conventions) weighted through
that method's own footprint (as in conflation_probe.py), over edge pixels (reference coverage in (0.02, 0.98)).

Rule fixed before running (1 window, at f = 8 and f = 4): mean |error| grows with K = 1, 2, 4, 8 and K = 8 is at least
3x K = 1.

    python scripts/conflation_synth.py --out <dir>
"""
import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend_probe as bp  # noqa: E402
from blend_probe import DT  # noqa: E402
from conflation_probe import FOOT  # noqa: E402
from hole_probe import gauss_ref  # noqa: E402

N, R, VAR = 256, 90.0, 0.5


def stack(K, f, dev):
    g = torch.Generator().manual_seed(0)
    ys, xs = torch.meshgrid(torch.arange(N, dtype=DT), torch.arange(N, dtype=DT), indexing="ij")
    p = torch.stack([xs.reshape(-1), ys.reshape(-1)], 1) + (torch.rand(N * N, 2, generator=g, dtype=DT) - 0.5) * 0.6
    p = p[((p - N / 2) ** 2).sum(1) <= R * R]
    n = p.shape[0]
    mu = p.repeat(K, 1)
    depth = torch.cat([torch.full((n,), 1.0 + 1e-3 * k, dtype=torch.float32) for k in range(K)])
    alpha = 1.0 - (1.0 - 0.9) ** (1.0 / K)
    mu = (mu - 0.5 * (f - 1)) / f                         # full-resolution pixel coordinates -> 1/f pixel coordinates
    var = VAR / (f * f)
    S = SimpleNamespace(mu=mu.to(dev), cov=torch.tensor([var, 0.0, var], dtype=DT).repeat(K * n, 1).to(dev),
                        o=torch.full((K * n,), alpha, dtype=DT, device=dev), col=torch.zeros(K * n, 3, dtype=DT, device=dev),
                        nu=torch.full((K * n,), 1e4, dtype=DT, device=dev), depth=depth.to(dev), W=N // f, H=N // f)
    S.det = S.cov[:, 0] * S.cov[:, 2] - S.cov[:, 1] ** 2
    S.oc = S.o.clamp(-0.99, 0.99)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    rows = []
    with torch.no_grad():
        for K in (1, 2, 4, 8):
            full, _, _ = bp.run_models(stack(K, 1, dev), ["gm0"], {"gm0": 1e-6})
            pcov = 1.0 - full["gm0"]
            for f in (8, 4):
                out, _, _ = bp.run_models(stack(K, f, dev), ["mip", "gms4", "gm"], {"gm": 1.0 / 12.0})
                cov = {"mip": 1.0 - out["mip"][0], "gm": 1.0 - out["gm"][0], "gm4": 1.0 - out["gms4"][0]}
                row = {"K": K, "f": f, "methods": {}}
                for m in cov:
                    ref = gauss_ref(pcov, f, FOOT[m])[0]
                    edge = (ref > 0.02) & (ref < 0.98)
                    err = (cov[m] - ref)[edge]
                    row["methods"][m] = {"edge_pixels": int(edge.sum()), "mean_abs": err.abs().mean().item(),
                                         "mean_signed": err.mean().item(), "psnr_cov": -10 * math.log10(max((err ** 2).mean().item(), 1e-12))}
                rows.append(row)
                print(json.dumps(row), flush=True)
    (a.out / "rows.json").write_text(json.dumps(rows))
    print("CONFLATION_SYNTH=OK")


if __name__ == "__main__":
    main()
