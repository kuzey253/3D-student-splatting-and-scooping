"""Why is one in-pixel Gaussian window worth about 2x2 supersampling? Hole vs footprint (tests T1, T2).

Slow PyTorch reference on a trained model; no training, no CUDA changes. Reuses blend_probe.py unchanged.

A window keeps the transmittance left inside the pixel as one Gaussian (mass, mean, 2x2 covariance) and re-fits it after
every primitive (moment matching). Two competing explanations of its error against box supersampling:

  hole       a primitive that covers part of the window leaves "window minus covered part"; one Gaussian cannot hold that
             hole, so moment matching smears it and primitives behind get the wrong visibility.
  footprint  a Gaussian window is not the square pixel; the error is the footprint's shape, not the update.

They are separated with the exact answer for a Gaussian footprint: the window result is the footprint-weighted
integral of the point-sampled image over the pixel plane, so weighting the full-resolution render with the Gaussian
footprint (gss) gives what the window would give if no hole were smeared.

  gm / gms4   moment-matched window, 1 Gaussian or 4 quadrant Gaussians (blend_probe)
  pt          full-resolution point render with the window's own conventions (gm with s0 = 1e-6: Gaussian kernel,
              opacity clamp, no 1/255 skip), computed in 200 x 200 tiles. The CUDA render is NOT used as the reference:
              its 1/255 skip alone differs from these conventions by ~42 dB on lego 1/8, as large as the effects measured.
  ss          pt box-downsampled (box supersampling)
  gss / gss4  pt weighted with the Gaussian footprint(s) instead of the box
  quadrature check: gss from the half-resolution point render (pt at level 1) must agree with gss from pt

  footprint error = gss vs ss;  update (hole) error = gm vs gss

(An exact signed-Gaussian-mixture window, kept to the M largest terms, failed: behind opaque surfaces the terms cancel,
and truncation breaks the cancellation; on lego 1/8 it gave 16 dB against ss.)

T1: pixels are classed from the full-resolution alpha and depth inside each low-resolution pixel: background, interior
(one opaque surface), silhouette (surface and empty background, one surface), occlusion edge (opaque samples at depths
more than 5% apart), other.

Rules fixed before running (8-scene means):
  validity:  quadrature check PSNR >= 50 dB (8-scene mean at each scale), else stop.
  T2:        the hole explanation is the main cause only if MSE(gm, gss) > MSE(gss, ss) at 1/8 and at 1/4.
  T1:        predicted: hole error per pixel at silhouettes < 0.2 x at occlusion edges.

    python scripts/hole_probe.py --model <run>/model --out <dir> --views 0 40 80 120 160 --levels 3 2
"""
import argparse
import json
import math
import sys
import time
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend_probe as bp  # noqa: E402
from blend_probe import DT, NTModel, Scene_nt, build_lists, pipe, project, psnr, render  # noqa: E402

WINDOWS = {"1": [(0.0, 0.0, 1.0 / 12.0, 1.0 / 12.0)],
           "4": [(sx * 0.25, sy * 0.25, 1.0 / 48.0, 1.0 / 48.0) for sy in (-1, 1) for sx in (-1, 1)]}
CLASSES = ("background", "interior", "silhouette", "occlusion", "other")


def point_tiles(pc, cam, tile=200):
    """Point render with the window's conventions (gm, s0 = 1e-6), whole image in tiles."""
    S = project(pc, cam)
    W, H = S.W, S.H
    img = torch.ones(3, H, W, device="cuda")
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            T = SimpleNamespace(**vars(S))
            T.mu = S.mu - torch.tensor([x0, y0], device=S.mu.device, dtype=DT)
            T.W, T.H = min(tile, W - x0), min(tile, H - y0)
            r = torch.sqrt(12.5 * (torch.maximum(T.cov[:, 0], T.cov[:, 2]) + 0.35))  # build_lists' reach, generous
            hit = ((T.mu[:, 0] + r >= 0) & (T.mu[:, 0] - r <= T.W - 1) & (T.mu[:, 1] + r >= 0) & (T.mu[:, 1] - r <= T.H - 1)).any()
            if not bool(hit):  # no primitive reaches this tile: plain background (build_lists needs at least one pair)
                continue
            try:
                out, _, _ = bp.run_models(T, ["gm0"], {"gm0": 1e-6})
            except RuntimeError as e:  # bounding boxes overlap but no pixel passes build_lists' q test
                if "non-empty list" not in str(e):
                    raise
                continue
            img[:, y0:y0 + T.H, x0:x0 + T.W] = out["gm0"]
    return img


def gauss_ref(full, f, wins):
    """Full-resolution render weighted with Gaussian footprint(s) centred like the low-resolution pixels."""
    _, Hf, Wf = full.shape
    H, W = Hf // f, Wf // f
    out = 0.0
    for ox, oy, vx, vy in wins:
        def mat(n, nf, off, var):
            i = torch.arange(n, device=full.device, dtype=DT)
            k = torch.arange(nf, device=full.device, dtype=DT)
            ctr = f * (i + off) + 0.5 * (f - 1)
            w = torch.exp(-0.5 * (k[None, :] - ctr[:, None]) ** 2 / (var * f * f))
            return w / w.sum(1, keepdim=True)
        out = out + torch.einsum("yk,ckl,xl->cyx", mat(H, Hf, oy, vy), full.to(DT), mat(W, Wf, ox, vx)) / len(wins)
    return out.float()


def pixel_classes(cam0, pc, f):
    n = pc.get_xyz.shape[0]
    black = torch.zeros(3, device="cuda")
    alpha = render(cam0, pc, pipe(0.0), black, override_color=torch.ones(n, 3, device="cuda"))["render"][0]
    ph = torch.cat([pc.get_xyz, torch.ones(n, 1, device="cuda")], 1)
    z = (ph @ cam0.world_view_transform)[:, 2]
    dsum = render(cam0, pc, pipe(0.0), black, override_color=z[:, None].repeat(1, 3).contiguous())["render"][0]
    depth = dsum / alpha.clamp_min(1e-6)
    Hf, Wf = alpha.shape
    blk = lambda t: t.view(Hf // f, f, Wf // f, f).permute(0, 2, 1, 3).reshape(Hf // f, Wf // f, f * f)
    A, D = blk(alpha), blk(depth)
    fg, bgm = A > 0.5, A < 0.02
    inf = torch.full_like(D, float("inf"))
    dmin = torch.where(fg, D, inf).min(-1).values
    dmax = torch.where(fg, D, -inf).max(-1).values
    nfg, nbg = fg.sum(-1), bgm.sum(-1)
    occ = (nfg >= 2) & ((dmax - dmin) > 0.05 * dmin)
    sil = ~occ & (nfg > 0) & (nbg > 0)
    inter = ~occ & (nfg == f * f) & (A.min(-1).values > 0.98)
    back = (nfg == 0) & (A.mean(-1) < 0.02)
    cls = torch.full(A.shape[:2], 4, dtype=torch.long, device=A.device)
    for k, msk in enumerate((back, inter, sil, occ)):
        cls = torch.where(msk & (cls == 4), torch.full_like(cls, k), cls)
    return cls


def sqerr(x, y):
    return ((x.clamp(0, 1) - y.clamp(0, 1)) ** 2).mean(0)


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
        bg = torch.ones(3, device="cuda")
        for v in a.views:
            cam0 = cams[4 * v]
            pt0, pt1 = point_tiles(pc, cam0), point_tiles(pc, cams[4 * v + 1])
            cuda0 = render(cam0, pc, pipe(0.0), bg)["render"].clamp(0, 1)
            for lv in a.levels:
                t0 = time.time()
                f = 2 ** lv
                cam = cams[4 * v + lv]
                assert cam.image_width * f == pt0.shape[-1], (cam.image_width, pt0.shape)
                S = project(pc, cam)
                out, _, _ = bp.run_models(S, ["gm", "gms4"], {"gm": 1.0 / 12.0})
                img = {"gm": out["gm"], "gm4": out["gms4"], "ss": F.avg_pool2d(pt0[None], f)[0],
                       "gss": gauss_ref(pt0, f, WINDOWS["1"]), "gss4": gauss_ref(pt0, f, WINDOWS["4"])}
                row = {"view": v, "level": lv,
                       "psnr": {f"{x}|{y}": psnr(img[x], img[y]) for x, y in (
                           ("gm", "ss"), ("gss", "ss"), ("gm", "gss"), ("gm4", "ss"), ("gss4", "ss"), ("gm4", "gss4"))},
                       "check_quadrature": psnr(img["gss"], gauss_ref(pt1, f // 2, WINDOWS["1"])),
                       "info_pt_vs_cuda_full": psnr(pt0, cuda0)}
                cls = pixel_classes(cam0, pc, f)
                row["classes"] = {}
                for k, name in enumerate(CLASSES):
                    msk = cls == k
                    n = int(msk.sum())
                    e = {key: (sqerr(img[x], img[y]) * msk).sum().item() for key, (x, y) in {
                        "gm_ss": ("gm", "ss"), "gss_ss": ("gss", "ss"), "gm_gss": ("gm", "gss"),
                        "gm4_ss": ("gm4", "ss"), "gss4_ss": ("gss4", "ss"), "gm4_gss4": ("gm4", "gss4")}.items()}
                    row["classes"][name] = {"pixels": n, **e}
                row["seconds"] = round(time.time() - t0, 1)
                rows.append(row)
                print(json.dumps(row), flush=True)
                (a.out / "rows.json").write_text(json.dumps(rows))
    print("HOLE_PROBE=OK")


if __name__ == "__main__":
    main()
