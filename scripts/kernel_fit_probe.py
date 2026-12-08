"""2D image-fitting probe for candidate splat kernels (a pre-screen before any CUDA work).

Fits an image with a sum of N anisotropic 2D primitives, color_i * k(q_i(x)), q = d^T Sigma^-1 d, at an equal
PARAMETER budget across kernels (N is scaled by the parameters per primitive). Additive blending, no compositing:
this only asks whether a kernel family is a better basis per parameter, not how it behaves in a 3D renderer.

Kernels (all reduce to, or contain, the Gaussian):
  gauss     exp(-q/2)
  student   (1 + q/nu)^(-(nu+2)/2), nu learned per primitive (SSS)
  rayleigh  q * exp(-q/2) * e/2                 a ring with a hole at the centre (peak 1 at q = 2)
  hermite1  (1 + b q) exp(-q/2)                 b learned: b = 0 Gaussian, b > 0 flat top -> ring, b < 0 sharpened
  hermite2  (1 + b1 q + b2 q^2) exp(-q/2)

    python scripts/kernel_fit_probe.py --images a.png b.jpg --out results/ideas/kernel_fit_probe.md
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PARAMS = {"gauss": 8, "student": 9, "rayleigh": 8, "hermite1": 9, "hermite2": 10}  # 2 mean + 3 cov + 3 color + shape


def load(path, size):
    im = Image.open(path)
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    s = min(im.size)
    l, t = (im.size[0] - s) // 2, (im.size[1] - s) // 2
    im = im.crop((l, t, l + s, t + s)).resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)


def fit(target, kernel, n, iters, seed, device):
    g = torch.Generator().manual_seed(seed)
    size = target.shape[0]
    ys, xs = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    grid = torch.stack([xs, ys], -1).reshape(-1, 2).to(device)                   # P x 2
    tgt = target.reshape(-1, 3).to(device)
    mean = torch.rand(n, 2, generator=g).to(device).requires_grad_(True)
    s0 = math.log(0.7 / math.sqrt(n))
    logs = torch.full((n, 2), s0, device=device).requires_grad_(True)             # log std along the two axes
    rot = (torch.rand(n, generator=g) * math.pi).to(device).requires_grad_(True)
    color = (torch.randn(n, 3, generator=g) * 0.05).to(device).requires_grad_(True)
    bias = torch.full((3,), float(target.mean()), device=device).requires_grad_(True)
    shape = None
    if kernel == "student":
        shape = torch.full((n,), 4.0, device=device).requires_grad_(True)        # nu = 1 + softplus(.)
    elif kernel == "hermite1":
        shape = torch.zeros(n, 1, device=device).requires_grad_(True)
    elif kernel == "hermite2":
        shape = torch.zeros(n, 2, device=device).requires_grad_(True)
    groups = [{"params": [mean], "lr": 2e-3}, {"params": [logs], "lr": 1e-2}, {"params": [rot], "lr": 1e-2},
              {"params": [color, bias], "lr": 1e-2}]
    if shape is not None:
        groups.append({"params": [shape], "lr": 1e-2})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(0.05) ** (1.0 / iters))

    def render():
        d = grid[None] - mean[:, None]                                            # N x P x 2
        c, s = torch.cos(rot)[:, None], torch.sin(rot)[:, None]
        u = (c * d[..., 0] + s * d[..., 1]) / torch.exp(logs[:, 0:1])
        v = (-s * d[..., 0] + c * d[..., 1]) / torch.exp(logs[:, 1:2])
        q = u * u + v * v
        if kernel == "gauss":
            k = torch.exp(-0.5 * q)
        elif kernel == "student":
            nu = 1.0 + torch.nn.functional.softplus(shape)[:, None]
            k = torch.exp(-0.5 * (nu + 2.0) * torch.log1p(q / nu))
        elif kernel == "rayleigh":
            k = q * torch.exp(-0.5 * q) * (math.e / 2.0)
        elif kernel == "hermite1":
            k = (1.0 + shape[:, 0:1] * q) * torch.exp(-0.5 * q)
        else:
            k = (1.0 + shape[:, 0:1] * q + shape[:, 1:2] * q * q) * torch.exp(-0.5 * q)
        return k.t() @ color + bias                                               # P x 3

    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        loss = ((render() - tgt) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        mse = ((render().clamp(0, 1) - tgt) ** 2).mean().item()
        extra = ""
        if kernel == "student":
            nu = 1.0 + torch.nn.functional.softplus(shape)
            extra = f"median ν {nu.median().item():.1f}"
        elif kernel == "hermite1":
            b = shape[:, 0]
            extra = f"b: {100 * (b > 0.05).float().mean().item():.0f}% > 0.05, {100 * (b < -0.05).float().mean().item():.0f}% < −0.05"
    return -10.0 * math.log10(mse), extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--budgets", type=int, nargs="+", default=[4000, 16000])     # parameters, = 500 and 2000 Gaussians
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kernels = list(PARAMS)
    out = ["# Kernel 2D fitting probe", "",
           f"Generated by `scripts/kernel_fit_probe.py`. {a.size}×{a.size} images, additive blending, {a.iters} Adam steps, "
           f"equal parameter budget per column group, PSNR in dB, mean over seeds {a.seeds}.", ""]
    for path in a.images:
        target = load(path, a.size)
        out += [f"## {Path(path).name}", "", "| kernel | params/primitive | " + " | ".join(f"budget {b} (N, PSNR)" for b in a.budgets) + " | note |",
                "| --- | --- | " + " | ".join("---" for _ in a.budgets) + " | --- |"]
        for k in kernels:
            cells, note = [], ""
            for b in a.budgets:
                n = b // PARAMS[k]
                t0 = time.time()
                res = [fit(target, k, n, a.iters, s, device) for s in a.seeds]
                ps = [r[0] for r in res]
                note = res[0][1]
                cells.append(f"{n}, {np.mean(ps):.2f} ± {np.std(ps):.2f}")
                print(Path(path).name, k, b, cells[-1], note, f"{time.time() - t0:.0f}s", flush=True)
            out.append(f"| {k} | {PARAMS[k]} | " + " | ".join(cells) + f" | {note} |")
        out.append("")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("\n".join(out))
    print("KERNEL_FIT=OK", a.out)


if __name__ == "__main__":
    main()
