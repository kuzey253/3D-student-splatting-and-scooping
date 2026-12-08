"""Exposure (motion-blur) integration in ONE pass, measured on a trained model (PyTorch reference, no training).

The camera moves during the exposure. Ground truth = the mean of N sharp CUDA renders along the motion. Single-pass
models, all with the screen-linear motion model mu(tau) = mu0 + v tau, tau in [-1/2, 1/2]:
  static    sharp render at the mid pose (how large the blur is)
  smear     per-primitive analytic time integral of alpha, then scalar compositing (RoMo-GS, arXiv 2610.24605, Eq. 4)
  smear_ns  the same without the |alpha| < 1/255 skip
  gmt       transmittance = one Gaussian window over (x, y, tau), moment-matched after each primitive; a moving
            primitive is a sheared Gaussian tube in (x, y, tau), so every step is a closed-form Gaussian product
  lin_ms    mean of K point-sampled renders with the same screen-linear motion (what any such model can reach)

    python scripts/blur_probe.py --model <run>/model --out <dir>
"""
import argparse
import json
import math
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_probe import DT, build_lists, i012, pipe, project, psnr, scalar_step  # noqa: E402
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402


def moved(cam, kind, amount, s):
    """Camera at exposure time s in [-1/2, 1/2]. kind 'trans': shift along the camera x axis by amount (world units);
    'pan': rotation about the camera y axis by amount (radians)."""
    V = cam.world_view_transform.clone()
    if kind == "trans":
        V[3, 0] -= amount * s
    else:
        th = amount * s
        R = torch.eye(4, device=V.device)
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = math.cos(th), -math.sin(th), math.sin(th), math.cos(th)
        V = V @ R
    return SimpleNamespace(FoVx=cam.FoVx, FoVy=cam.FoVy, image_height=cam.image_height, image_width=cam.image_width,
                           world_view_transform=V, full_proj_transform=V @ cam.projection_matrix,
                           camera_center=torch.inverse(V)[3, :3])


def screen_xy(pc, cam):
    xyz = pc.get_xyz
    hom = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ cam.full_proj_transform
    pw = 1.0 / (hom[:, 3] + 1e-7)
    return torch.stack([((hom[:, 0] * pw + 1.0) * cam.image_width - 1.0) * 0.5,
                        ((hom[:, 1] * pw + 1.0) * cam.image_height - 1.0) * 0.5], 1)


def gmt_step(st, p, s, S, col):
    m, c, Sw = st["m"][p], st["c"][p], st["S"][p]                      # n, n x 3, n x 3 x 3
    cov, mu, o, v = S.cov[s], S.mu[s], S.oc[s], S.v[s]
    n = p.shape[0]
    B = torch.zeros(n, 2, 3, device=p.device, dtype=DT)
    B[:, 0, 0] = 1.0
    B[:, 1, 1] = 1.0
    B[:, 0, 2] = -v[:, 0]
    B[:, 1, 2] = -v[:, 1]
    BS = B @ Sw                                                       # n x 2 x 3
    A = BS @ B.transpose(1, 2)
    a, b, cc = A[:, 0, 0] + cov[:, 0], A[:, 0, 1] + cov[:, 1], A[:, 1, 1] + cov[:, 2]
    detA = a * cc - b * b
    d = mu - (B @ c[:, :, None])[:, :, 0]
    Ainv = torch.stack([cc, -b, -b, a], 1).view(n, 2, 2) / detA[:, None, None]
    e = (Ainv @ d[:, :, None])[:, :, 0]
    w = m * o * torch.sqrt(S.det[s] / detA) * torch.exp(-0.5 * (d * e).sum(1))
    K = BS.transpose(1, 2) @ Ainv                                     # n x 3 x 2
    q = (K @ d[:, :, None])[:, :, 0]                                  # posterior mean, relative to c
    Pm = Sw - K @ BS
    mn = m - w
    stop = mn < 1e-4
    go = ~stop
    mns = torch.where(go, mn, torch.ones_like(mn))
    cr = -(w / mns)[:, None] * q
    Sn = (m[:, None, None] * Sw - w[:, None, None] * (Pm + q[:, :, None] * q[:, None, :])) / mns[:, None, None] \
        - cr[:, :, None] * cr[:, None, :]
    Sn = 0.5 * (Sn + Sn.transpose(1, 2))
    dg = torch.diagonal(Sn, dim1=1, dim2=2).clamp_min(1e-10)
    lim = 0.9995 * torch.sqrt(dg[:, :, None] * dg[:, None, :])
    Sn = torch.maximum(torch.minimum(Sn, lim), -lim)
    Sn = Sn - torch.diag_embed(torch.diagonal(Sn, dim1=1, dim2=2)) + torch.diag_embed(dg)
    st["C"][p] += (go * w)[:, None] * col
    st["m"][p] = torch.where(go, mn, m)
    st["c"][p] = torch.where(go[:, None], c + cr, c).detach()
    st["S"][p] = torch.where(go[:, None, None], Sn, Sw).detach()
    st["done"][p] |= stop


def gbt_step(st, p, s, S, col, centre):
    """Uniform window over tau (1D), space point-sampled: at a pixel a moving primitive is a 1D Gaussian in tau."""
    t, l, tc = st["t"][p], st["l"][p], st["tc"][p]
    cov, mu, o, v = S.cov[s], S.mu[s], S.oc[s], S.v[s]
    det = S.det[s]
    dx, dy = mu[:, 0] - centre[p, 0], mu[:, 1] - centre[p, 1]
    i00, i01, i11 = cov[:, 2] / det, -cov[:, 1] / det, cov[:, 0] / det
    c_ = i00 * dx * dx + 2.0 * i01 * dx * dy + i11 * dy * dy
    a_ = (i00 * v[:, 0] ** 2 + 2.0 * i01 * v[:, 0] * v[:, 1] + i11 * v[:, 1] ** 2).clamp_min(1e-12)
    b_ = i00 * v[:, 0] * dx + i01 * (v[:, 0] * dy + v[:, 1] * dx) + i11 * v[:, 1] * dy
    ts, sig = -b_ / a_, 1.0 / torch.sqrt(a_)
    op = o * torch.exp(-0.5 * (c_ - b_ * b_ / a_))                    # peak of the 1D profile
    u = tc - ts
    fb = (l < 0.1 * sig) | (l > 1e6 * sig)
    i0, i1, i2 = i012(sig, u - 0.5 * l, u + 0.5 * l)
    mass = t * l
    ac = op * torch.exp(-0.5 * (u / sig) ** 2)
    w = torch.where(fb, mass * ac, t * op * i0)
    M0 = mass - w
    stop = M0 < 1e-4
    go = ~stop
    M0s = torch.where(go, M0, torch.ones_like(M0))
    mean = (mass * u - t * op * i1) / M0s
    var = ((mass * (u * u + l * l / 12.0) - t * op * i2) / M0s - mean ** 2).clamp_min(1e-14)
    ln = torch.sqrt(12.0 * var)
    upd = go & ~fb
    st["C"][p] += (go * w)[:, None] * col
    st["t"][p] = torch.where(upd, M0s / ln, torch.where(go & fb, t * (1.0 - ac), t))
    st["l"][p] = torch.where(upd, ln, l)
    st["tc"][p] = torch.where(upd, ts + mean, tc)
    st["done"][p] |= stop


def run(S, names, s0, lists=None):
    W, H = S.W, S.H
    P, dev = W * H, S.mu.device
    with torch.no_grad():
        pix, spl, sizes = lists if lists is not None else build_lists(S)
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=DT), torch.arange(W, device=dev, dtype=DT), indexing="ij")
    centre = torch.stack([xs.reshape(-1), ys.reshape(-1)], 1)
    st = {}
    for nme in names:
        d = {"C": torch.zeros(P, 3, device=dev, dtype=DT), "done": torch.zeros(P, device=dev, dtype=torch.bool)}
        if nme == "gmt":
            d.update(m=torch.ones(P, device=dev, dtype=DT), c=torch.cat([centre, torch.zeros(P, 1, device=dev, dtype=DT)], 1),
                     S=torch.diag(torch.tensor([s0, s0, 1.0 / 12.0], device=dev, dtype=DT)).repeat(P, 1, 1))
        elif nme == "gbt":
            d.update(t=torch.ones(P, device=dev, dtype=DT), l=torch.ones(P, device=dev, dtype=DT), tc=torch.zeros(P, device=dev, dtype=DT))
        else:
            d.update(T=torch.ones(P, device=dev, dtype=DT))
        st[nme] = d
    at = 0
    for size in sizes:
        pk, sk = pix[at:at + size], spl[at:at + size]
        at += size
        for nme in names:
            d = st[nme]
            mk = ~d["done"][pk]
            p, s = pk[mk], sk[mk]
            if p.numel() == 0:
                continue
            col = S.col[s]
            if nme == "gmt":
                gmt_step(d, p, s, S, col)
                continue
            if nme == "gbt":
                gbt_step(d, p, s, S, col, centre)
                continue
            cov, mu, o = S.cov[s], S.mu[s], S.o[s]
            det = S.det[s]
            dx, dy = mu[:, 0] - centre[p, 0], mu[:, 1] - centre[p, 1]         # delta = mu' - x
            i00, i01, i11 = cov[:, 2] / det, -cov[:, 1] / det, cov[:, 0] / det  # Sigma^-1
            c_ = i00 * dx * dx + 2.0 * i01 * dx * dy + i11 * dy * dy
            if nme == "point":
                scalar_step(d, p, o * torch.exp(-0.5 * c_), col, True, c_ > 0)
                continue
            v = S.v[s]
            a_ = (i00 * v[:, 0] ** 2 + 2.0 * i01 * v[:, 0] * v[:, 1] + i11 * v[:, 1] ** 2).clamp_min(1e-12)
            b_ = i00 * v[:, 0] * dx + i01 * (v[:, 0] * dy + v[:, 1] * dx) + i11 * v[:, 1] * dy
            ts = -b_ / a_
            ra = torch.sqrt(0.5 * a_)
            integ = torch.sqrt(math.pi / (2.0 * a_)) * torch.exp(-0.5 * (c_ - b_ * b_ / a_)) * (torch.erf(ra * (0.5 - ts)) - torch.erf(ra * (-0.5 - ts)))
            alpha = torch.where(a_ > 1e-8, o * integ, o * torch.exp(-0.5 * c_))
            scalar_step(d, p, alpha, col, nme == "smear")
    out = {}
    for nme in names:
        d = st[nme]
        if nme == "gmt":
            rest = torch.where(d["done"], torch.zeros_like(d["m"]), d["m"])
        elif nme == "gbt":
            rest = torch.where(d["done"], torch.zeros_like(d["t"]), d["t"] * d["l"])
        else:
            rest = d["T"]
        out[nme] = (d["C"] + rest[:, None]).t().reshape(3, H, W).float()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, nargs="+", default=[0, 40, 80, 120, 160])
    ap.add_argument("--kinds", nargs="+", default=["trans", "pan"])
    ap.add_argument("--lengths", type=float, nargs="+", default=[4.0, 8.0, 16.0])   # blur length in pixels at the scene centre
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--n_gt", type=int, default=32)
    ap.add_argument("--n_lin", type=int, nargs="+", default=[2, 3, 4, 8, 16])
    ap.add_argument("--s0", type=float, default=1e-3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = eval((a.model / "cfg_args").read_text())
    rows = []
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
        cams = scene.getTestCameras()
        bg = torch.ones(3, device="cuda")
        xyz = pc.get_xyz
        for v in a.views:
            cam = cams[4 * v]
            W, H = int(cam.image_width), int(cam.image_height)
            fx = W / (2.0 * math.tan(cam.FoVx * 0.5))
            zc = cam.camera_center.norm().item()                     # Blender scenes sit at the origin
            x0, y0 = (W - a.crop) // 2, (H - a.crop) // 2
            sl = (slice(None), slice(y0, y0 + a.crop), slice(x0, x0 + a.crop))
            S = project(pc, cam)
            cand = S.keep
            off = torch.tensor([x0, y0], device=S.mu.device, dtype=DT)
            for kind in a.kinds:
                for L in a.lengths:
                    amount = L * zc / fx if kind == "trans" else L / fx
                    gt = torch.stack([render(moved(cam, kind, amount, (k + 0.5) / a.n_gt - 0.5), pc, pipe(0.0), bg)["render"].clamp(0, 1)
                                      for k in range(a.n_gt)]).mean(0)[sl]
                    vel = (screen_xy(pc, moved(cam, kind, amount, 0.5)) - screen_xy(pc, moved(cam, kind, amount, -0.5)))[cand].to(DT)
                    Sm = SimpleNamespace(**vars(S))
                    Sm.mu, Sm.W, Sm.H, Sm.v = S.mu - off, a.crop, a.crop, vel
                    Sl = SimpleNamespace(**vars(Sm))
                    Sl.cov = torch.stack([Sm.cov[:, 0] + 0.25 * vel[:, 0] ** 2, Sm.cov[:, 1] + 0.25 * vel[:, 0] * vel[:, 1],
                                          Sm.cov[:, 2] + 0.25 * vel[:, 1] ** 2], 1)
                    lists = build_lists(Sl)
                    out = run(Sm, ["point", "smear", "gbt", "gmt"], a.s0, lists)
                    out["static"] = out.pop("point")
                    for nl in a.n_lin:
                        acc = 0.0
                        for k in range(nl):
                            Sk = SimpleNamespace(**vars(Sm))
                            Sk.mu = Sm.mu + vel * ((k + 0.5) / nl - 0.5)
                            acc = acc + run(Sk, ["point"], a.s0, lists)["point"]
                        out[f"ms{nl}"] = acc / nl
                    out["lin_ms"] = out[f"ms{max(a.n_lin)}"]
                    cuda_static = render(cam, pc, pipe(0.0), bg)["render"].clamp(0, 1)[sl]
                    row = {"view": v, "kind": kind, "L": L, "pairs": int(lists[0].shape[0]), "vel_med": vel.norm(dim=1).median().item(),
                           "check_static": psnr(out["static"], cuda_static),
                           "psnr": {k: psnr(x, gt) for k, x in out.items()},
                           "vs_lin": {k: psnr(x, out["lin_ms"]) for k, x in out.items() if k != "lin_ms"}}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if v == a.views[0]:
                        import torchvision
                        torchvision.utils.save_image(torch.cat([out["static"], out["smear"], out["gbt"], out["gmt"], out["lin_ms"], gt], 2).clamp(0, 1),
                                                     a.out / f"v{v:03d}_{kind}_{int(L)}.png")
                    (a.out / "rows.json").write_text(json.dumps(rows))
                    del lists, out, acc, Sm, Sl, Sk, gt, vel
                    torch.cuda.empty_cache()
    lines = ["# Single-pass exposure integration", "",
             f"Model `{a.model}`, views {a.views}, central {a.crop}×{a.crop} crop at full resolution. PSNR (dB) against the mean of "
             f"{a.n_gt} sharp CUDA renders along the camera motion; in brackets: against the largest `msN` (N point-sampled renders, screen-linear motion).", ""]
    names = ["static", "smear", "gbt", "gmt"] + [f"ms{n}" for n in a.n_lin]
    for kind in a.kinds:
        lines += [f"## {kind}", "", "| model | " + " | ".join(f"{L:g} px" for L in a.lengths) + " |", "| --- |" + " --- |" * len(a.lengths)]
        for nme in names:
            cells = []
            for L in a.lengths:
                r = [x for x in rows if x["kind"] == kind and x["L"] == L]
                c = f"{sum(x['psnr'][nme] for x in r) / len(r):.2f}"
                if nme != f"ms{max(a.n_lin)}":
                    c += f" [{sum(x['vs_lin'][nme] for x in r) / len(r):.2f}]"
                cells.append(c)
            lines.append(f"| {nme} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [f"Reference check (static vs CUDA): min {min(x['check_static'] for x in rows):.1f} dB", ""]
    (a.out / "blur_probe.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("BLUR_PROBE=OK")


if __name__ == "__main__":
    main()
