"""Re-covering hypothesis, synthetic dose test.

Hypothesis: approximate in-pixel compositing forgets (scalar) or blurs (window) WHERE the pixel is already covered, so
every primitive that lands on an already covered part removes transmittance again. The over-coverage at an edge should
then grow with the amount of re-covering, i.e. with the optical depth L of the surface (L = sum over primitives of
-log(1 - alpha) at an interior point), and not with how that depth is built.

A disc (radius 90 px at 256 x 256) is tiled with isotropic Gaussians of variance 0.5 px^2 and opacity O. Two routes to
the same L:
  depth    K identical layers (same positions, depths 1 + 1e-3 k), spacing 1 px
  lateral  one layer, spacing 1 / sqrt(K) px (K times as many primitives)
K = 1, 2, 5, 9, 18 with O chosen so that K = 1 gives L ~ 0.5. L is computed analytically at 400 interior points.
Coverage error = method minus the full-resolution point render weighted through the method's own footprint, mean over
edge pixels (reference coverage between 2% and 98% of the interior coverage).

Rules fixed before running (Mip filter and 1 window, at 1/8 and 1/4):
  (a) along each route the mean signed error increases monotonically with L;
  (b) the error at the largest L is at least 3x the error at the smallest L;
  (c) at the same K the two routes agree within 25% (K >= 2).
All three must hold for the hypothesis to pass.

    python scripts/recover_synth.py --out <dir>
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

N, R, VAR, O = 256, 90.0, 0.5, 0.16
KS = (1, 2, 5, 9, 18)


def positions(route, K):
    g = torch.Generator().manual_seed(0)
    sp = 1.0 if route == "depth" else 1.0 / math.sqrt(K)
    n = int(round(N / sp))
    ax = (torch.arange(n, dtype=DT) + 0.5) * sp - 0.5
    ys, xs = torch.meshgrid(ax, ax, indexing="ij")
    p = torch.stack([xs.reshape(-1), ys.reshape(-1)], 1)
    p = p + (torch.rand(p.shape[0], 2, generator=g, dtype=DT) - 0.5) * 0.6 * sp
    p = p[((p - N / 2) ** 2).sum(1) <= R * R]
    reps = K if route == "depth" else 1
    depth = torch.cat([torch.full((p.shape[0],), 1.0 + 1e-3 * k, dtype=torch.float32) for k in range(reps)])
    return p.repeat(reps, 1), depth


def stack(mu, depth, f, dev):
    n = mu.shape[0]
    var = VAR / (f * f)
    S = SimpleNamespace(mu=((mu - 0.5 * (f - 1)) / f).to(dev), cov=torch.tensor([var, 0.0, var], dtype=DT).repeat(n, 1).to(dev),
                        o=torch.full((n,), O, dtype=DT, device=dev), col=torch.zeros(n, 3, dtype=DT, device=dev),
                        nu=torch.full((n,), 1e4, dtype=DT, device=dev), depth=depth.to(dev), W=N // f, H=N // f)
    S.det = S.cov[:, 0] * S.cov[:, 2] - S.cov[:, 1] ** 2
    S.oc = S.o.clamp(-0.99, 0.99)
    return S


def optical_depth(mu, dev):
    g = torch.Generator().manual_seed(1)
    q = (N / 2 + (torch.rand(400, 2, generator=g, dtype=DT) - 0.5) * 40).to(dev)
    m = mu.to(dev)
    m = m[((m - N / 2).abs() < 28).all(1)]
    d2 = ((q[:, None, :] - m[None]) ** 2).sum(-1)
    return (-torch.log1p(-O * torch.exp(-0.5 * d2 / VAR))).sum(1).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    rows = []
    with torch.no_grad():
        for route in ("depth", "lateral"):
            for K in KS:
                mu, depth = positions(route, K)
                L = optical_depth(mu, dev)
                full, _, _ = bp.run_models(stack(mu, depth, 1, dev), ["gm0"], {"gm0": 1e-6})
                pcov = 1.0 - full["gm0"]
                for f in (8, 4):
                    out, _, _ = bp.run_models(stack(mu, depth, f, dev), ["mip", "gms4", "gm"], {"gm": 1.0 / 12.0})
                    cov = {"mip": 1.0 - out["mip"][0], "gm": 1.0 - out["gm"][0], "gm4": 1.0 - out["gms4"][0]}
                    row = {"route": route, "K": K, "L": L, "f": f, "primitives": int(mu.shape[0]), "methods": {}}
                    for m in cov:
                        ref = gauss_ref(pcov, f, FOOT[m])[0]
                        c = N // f // 2
                        inner = ref[c - 2:c + 2, c - 2:c + 2].mean().item()
                        edge = (ref > 0.02 * inner) & (ref < 0.98 * inner)
                        err = (cov[m] - ref)[edge]
                        row["methods"][m] = {"edge_pixels": int(edge.sum()), "interior_coverage": inner,
                                             "mean_signed": err.mean().item(), "mean_abs": err.abs().mean().item()}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    (a.out / "rows.json").write_text(json.dumps(rows))
    L_ = ["# Re-covering hypothesis: synthetic dose test", "",
          "Mean signed coverage error on edge pixels (method minus supersampling through the method's own footprint).", ""]
    ok_all = True
    for f in (8, 4):
        L_ += [f"## Scale 1/{f}", "", "| method | route | " + " | ".join(f"K = {k}" for k in KS) + " | (a) monotone | (b) last / first |",
               "| --- | --- | " + " | ".join("---" for _ in KS) + " | --- | --- |"]
        for m, name in (("mip", "Mip filter"), ("gm", "1 window"), ("gm4", "4 windows")):
            v = {}
            for route in ("depth", "lateral"):
                v[route] = [next(r for r in rows if r["route"] == route and r["K"] == k and r["f"] == f)["methods"][m]["mean_signed"] for k in KS]
                mono = all(x < y for x, y in zip(v[route], v[route][1:]))
                ratio = v[route][-1] / v[route][0] if v[route][0] > 0 else float("nan")
                L_.append(f"| {name} | {route} | " + " | ".join(f"{x:+.4f}" for x in v[route]) + f" | {'yes' if mono else 'NO'} | {ratio:.1f}x |")
                if m in ("mip", "gm"):
                    ok_all &= mono and ratio >= 3
            agree = [abs(x - y) / max(abs(x), abs(y), 1e-9) for x, y in zip(v["depth"][1:], v["lateral"][1:])]
            L_.append(f"| {name} | (c) route difference, K >= 2 | | " + " | ".join(f"{100 * d:.0f}%" for d in agree) + " | | |")
            if m in ("mip", "gm"):
                ok_all &= all(d <= 0.25 for d in agree)
        Ls = [next(r for r in rows if r["route"] == route and r["K"] == k and r["f"] == f)["L"] for route in ("depth", "lateral") for k in KS]
        L_ += ["", "Optical depth L, depth route then lateral route: " + ", ".join(f"{x:.2f}" for x in Ls), ""]
    L_.append(f"Verdict (rules a, b, c for Mip filter and 1 window at both scales): {'PASS' if ok_all else 'FAIL'}")
    (a.out / "report.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
