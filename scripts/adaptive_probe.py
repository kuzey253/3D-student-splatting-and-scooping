"""Adaptive in-pixel windows: can a quantity computed DURING the one-window render tell which pixels need four?

Slow PyTorch reference on a trained model (no training, no CUDA changes); imports blend_probe.py unchanged.
For each test view and scale it renders one Gaussian-moment window per pixel (gm) and four (gms4), then replaces gm by
gms4 on the top share of pixels ranked by an indicator and reports PSNR against the ground truth.

Indicators (all but `oracle` are available without the four-window render):
  kl      sum over primitives of (transmittance left) x KL(window after || window before): how far moment matching
          had to deform the window, i.e. how non-uniform the transmittance became inside the pixel
  dc      the same with the distance the window centre moved (pixels)
  sub     contribution-weighted share of primitives smaller than the pixel
  grad    largest colour difference to the 4 neighbours in the one-window image (classic adaptive supersampling)
  dmip    colour difference between the one-window image and the 2D-filter image
  dpoint  colour difference between the one-window image and the plain (unfiltered) image
  dmip+grad  mean of the ranks of dmip and grad
  rand    random pixels
  oracle  |gms4 - gm| (needs the answer; upper bound)

Also: gb_ss2x2 / gm_ss2x2 = Gaussian Blending / one window rendered at twice the resolution and box-downsampled.

    python scripts/adaptive_probe.py --model <run>/model --out <dir> --views 0 80 160 --levels 3 2
"""
import argparse
import json
import math
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend_probe as bp  # noqa: E402
from blend_probe import DT, NTModel, Scene_nt, pipe, psnr, render  # noqa: E402

FRACS = (0.05, 0.1, 0.2)
INDS = ("kl", "dc", "sub", "grad", "dmip", "dpoint", "dmip+grad", "rand", "oracle")


def gm_with_indicators(S):
    W, H = S.W, S.H
    P = W * H
    dev = S.mu.device
    pix, spl, sizes = bp.build_lists(S)
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=DT), torch.arange(W, device=dev, dtype=DT), indexing="ij")
    centre = torch.stack([xs.reshape(-1), ys.reshape(-1)], 1)
    d = {"C": torch.zeros(P, 3, device=dev, dtype=DT), "done": torch.zeros(P, device=dev, dtype=torch.bool),
         "m": torch.ones(P, device=dev, dtype=DT), "c": centre.clone(),
         "S": torch.tensor([1.0 / 12.0, 0.0, 1.0 / 12.0], device=dev, dtype=DT).repeat(P, 1)}
    ind = {k: torch.zeros(P, device=dev, dtype=DT) for k in ("kl", "dc", "sub")}
    at = 0
    for size in sizes:
        pk, sk = pix[at:at + size], spl[at:at + size]
        at += size
        m = ~d["done"][pk]
        p, s = pk[m], sk[m]
        if p.numel() == 0:
            continue
        m0, c0, S0 = d["m"][p], d["c"][p], d["S"][p]
        bp.gm_step(d, p, s, S, S.col[s])
        m1, c1, S1 = d["m"][p], d["c"][p], d["S"][p]
        det0 = S0[:, 0] * S0[:, 2] - S0[:, 1] ** 2
        det1 = S1[:, 0] * S1[:, 2] - S1[:, 1] ** 2
        dx, dy = c1[:, 0] - c0[:, 0], c1[:, 1] - c0[:, 1]
        tr = (S0[:, 2] * S1[:, 0] - 2.0 * S0[:, 1] * S1[:, 1] + S0[:, 0] * S1[:, 2]) / det0
        maha = (S0[:, 2] * dx * dx - 2.0 * S0[:, 1] * dx * dy + S0[:, 0] * dy * dy) / det0
        kl = 0.5 * (tr + maha - 2.0 + torch.log(det0 / det1))
        left = m1.clamp_min(0)
        ind["kl"][p] += left * kl.clamp_min(0)
        ind["dc"][p] += left * torch.sqrt(dx * dx + dy * dy)
        ind["sub"][p] += (m0 - m1).abs() / (1.0 + 2.0 * math.pi * torch.sqrt(S.det[s]))
    rest = torch.where(d["done"], torch.zeros_like(d["m"]), d["m"])
    img = (d["C"] + rest[:, None]).t().reshape(3, H, W).float()
    return img, {k: v.float() for k, v in ind.items()}


def neighbour_contrast(img):
    g = torch.zeros_like(img[0])
    dxm = (img[:, :, 1:] - img[:, :, :-1]).abs().mean(0)
    dym = (img[:, 1:, :] - img[:, :-1, :]).abs().mean(0)
    g[:, 1:] = torch.maximum(g[:, 1:], dxm)
    g[:, :-1] = torch.maximum(g[:, :-1], dxm)
    g[1:, :] = torch.maximum(g[1:, :], dym)
    g[:-1, :] = torch.maximum(g[:-1, :], dym)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, nargs="+", default=[0, 80, 160])
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 2])
    ap.add_argument("--no_fine", action="store_true", help="skip the renders at twice the resolution")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = eval((a.model / "cfg_args").read_text())
    gm_s0 = {"gm": 1.0 / 12.0}
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows = []
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
        cams = scene.getTestCameras()
        bg = torch.ones(3, device="cuda")
        for v in a.views:
            for lv in a.levels:
                cam = cams[4 * v + lv]
                gt = cam.original_image[:3].clamp(0, 1)
                # official low-scale GT = RGBA box-downsampled, then composited on white (straight alpha, darkens edges);
                # gt2 = the full-resolution GT composited first, then box-downsampled (what the pixel really integrates)
                gt2 = F.avg_pool2d(cams[4 * v].original_image[:3].clamp(0, 1)[None], 2 ** lv)[0]
                S = bp.project(pc, cam)
                gm, ind = gm_with_indicators(S)
                out, _, _ = bp.run_models(S, ["gb", "gm", "gms4"], gm_s0)
                mip = render(cam, pc, pipe(0.1), bg)["render"].clamp(0, 1)
                ss = F.avg_pool2d(render(cams[4 * v], pc, pipe(0.0), bg)["render"].clamp(0, 1)[None], 2 ** lv)[0]
                imgs = {"mip": mip, "gb": out["gb"], "gm": out["gm"], "gms4": out["gms4"], "ss": ss}
                if not a.no_fine and lv >= 1:
                    fine, _, _ = bp.run_models(bp.project(pc, cams[4 * v + lv - 1]), ["gb", "gm"], gm_s0)
                    imgs["gb_ss2x2"] = F.avg_pool2d(fine["gb"][None], 2)[0]
                    imgs["gm_ss2x2"] = F.avg_pool2d(fine["gm"][None], 2)[0]
                n = gm[0].numel()
                maps = {"kl": ind["kl"], "dc": ind["dc"], "sub": ind["sub"],
                        "grad": neighbour_contrast(gm).flatten(),
                        "dmip": (gm - mip).abs().mean(0).flatten(),
                        "dpoint": (gm - render(cam, pc, pipe(0.0), bg)["render"].clamp(0, 1)).abs().mean(0).flatten(),
                        "rand": torch.rand(n, device="cuda", generator=gen),
                        "oracle": (out["gms4"] - out["gm"]).abs().mean(0).flatten()}
                rk = lambda x: torch.argsort(torch.argsort(x)).float()
                maps["dmip+grad"] = rk(maps["dmip"]) + rk(maps["grad"])
                row = {"view": v, "level": lv, "check_gm": psnr(gm, out["gm"]),
                       "fg": (gt.min(0).values < 0.98).float().mean().item(),
                       "psnr": {k: psnr(x, gt) for k, x in imgs.items()},
                       "psnr_fix": {k: psnr(x, gt2) for k, x in imgs.items()}, "gt_ceiling": psnr(gt2, gt),
                       "adaptive": {}, "adaptive_fix": {}}
                for k in INDS:
                    order = torch.argsort(maps[k], descending=True)
                    row["adaptive"][k], row["adaptive_fix"][k] = {}, {}
                    for frac in FRACS:
                        sel = torch.zeros(n, dtype=torch.bool, device="cuda")
                        sel[order[: int(frac * n)]] = True
                        mix = torch.where(sel.reshape(1, *gm.shape[1:]), out["gms4"], out["gm"])
                        row["adaptive"][k][str(frac)] = psnr(mix, gt)
                        row["adaptive_fix"][k][str(frac)] = psnr(mix, gt2)
                rows.append(row)
                print(json.dumps(row), flush=True)
                (a.out / "rows.json").write_text(json.dumps(rows))
    lvls = sorted(a.levels)

    def mean(f, lv):
        r = [f(x) for x in rows if x["level"] == lv and f(x) is not None]
        return f"{sum(r) / len(r):.2f}" if r else ""

    lines = ["# Adaptive in-pixel windows", "", f"Model `{a.model}`, views {a.views}. PSNR (dB) against ground truth, mean over views.", "",
             "Each cell: official GT / corrected GT (full-resolution GT composited, then box-downsampled).", "",
             "| render | " + " | ".join(f"1/{2 ** lv}" for lv in lvls) + " |", "| --- |" + " --- |" * len(lvls)]
    for k in ("mip", "gb", "gm", "gms4", "gb_ss2x2", "gm_ss2x2", "ss"):
        lines.append(f"| {k} | " + " | ".join(mean(lambda x, k=k: x["psnr"].get(k), lv) + " / " + mean(lambda x, k=k: x["psnr_fix"].get(k), lv)
                                              for lv in lvls) + " |")
    lines.append("| corrected GT itself vs official GT | " + " | ".join(mean(lambda x: x["gt_ceiling"], lv) for lv in lvls) + " |")
    for lv in lvls:
        lines += ["", f"Scale 1/{2 ** lv}: four windows on the top share of pixels by indicator, one window elsewhere "
                      f"(non-background pixels: {mean(lambda x: 100 * x['fg'], lv)}%)", "",
                  "| indicator | " + " | ".join(f"{100 * f:.0f}%" for f in FRACS) + " |", "| --- |" + " --- |" * len(FRACS)]
        for k in INDS:
            lines.append(f"| {k} | " + " | ".join(mean(lambda x, k=k, f=f: x["adaptive"][k][str(f)], lv) + " / "
                                                  + mean(lambda x, k=k, f=f: x["adaptive_fix"][k][str(f)], lv) for f in FRACS) + " |")
    lines += ["", f"Check: my one-window loop against blend_probe's, min PSNR {min(x['check_gm'] for x in rows):.1f} dB", ""]
    (a.out / "adaptive_probe.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("ADAPTIVE_PROBE=OK")


if __name__ == "__main__":
    main()
