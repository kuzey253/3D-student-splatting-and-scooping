"""In-pixel transmittance models measured on a trained model (slow PyTorch reference; no training, no CUDA changes).

Question: when a model trained at full resolution is rendered at 1/2, 1/4, 1/8, how much of the gap between
per-primitive filtering and supersampling does each model of the transmittance INSIDE a pixel close?

Models (all on the same depth-sorted per-pixel primitive lists, Gaussian kernel, white background):
  point     scalar blending, alpha sampled at the pixel centre            (check: must match the CUDA render)
  mip       scalar blending, Sigma + sI filter, s = 0.1                   (check: must match CUDA, kernel_size 0.1)
  mip_ns    the same without the |alpha| < 1/255 skip
  box       scalar blending, alpha integrated over the pixel box         (Analytic-Splatting-like)
  gb        Gaussian Blending (arXiv 2511.15102, Eq. 8-11, 18 and B.1): transmittance = one uniform window,
            updated by moment matching after each primitive
  gm        transmittance = one Gaussian window (mass, mean, full 2x2 covariance), updated by moment matching;
            every step is closed form (Gaussian product), the first step equals the mip filter with s = s0
  ss        CUDA render at full resolution, box-downsampled (the supersampling reference)

    python scripts/blend_probe.py --model <run>/model --out <dir> --views 0 20 40
"""
import argparse
import json
import math
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from utils.sh_utils import eval_sh  # noqa: E402

DT = torch.float64
SQ2 = math.sqrt(2.0)


def pipe(kernel_size):
    return SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False,
                           mip_kernel_size=kernel_size, mip_filter_3d=False, mip_filter_3d_variance=0.2,
                           mip_option_b=False, mip_exact_nu_grad=False)


def project(pc, cam):
    """Per-primitive screen-space quantities, following cuda_rasterizer/forward.cu (preprocessCUDA)."""
    xyz = pc.get_xyz
    n = xyz.shape[0]
    V, P = cam.world_view_transform, cam.full_proj_transform
    W, H = int(cam.image_width), int(cam.image_height)
    ph = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1)
    t = (ph @ V)[:, :3]
    hom = ph @ P
    pw = 1.0 / (hom[:, 3] + 1e-7)
    px = ((hom[:, 0] * pw + 1.0) * W - 1.0) * 0.5
    py = ((hom[:, 1] * pw + 1.0) * H - 1.0) * 0.5
    tanx, tany = math.tan(cam.FoVx * 0.5), math.tan(cam.FoVy * 0.5)
    fx, fy = W / (2.0 * tanx), H / (2.0 * tany)
    tz = t[:, 2]
    tx = torch.clamp(t[:, 0] / tz, -1.3 * tanx, 1.3 * tanx) * tz
    ty = torch.clamp(t[:, 1] / tz, -1.3 * tany, 1.3 * tany) * tz
    J = torch.zeros(n, 2, 3, device=xyz.device)
    J[:, 0, 0] = fx / tz
    J[:, 0, 2] = -fx * tx / (tz * tz)
    J[:, 1, 1] = fy / tz
    J[:, 1, 2] = -fy * ty / (tz * tz)
    c6 = pc.get_covariance(1.0)
    S3 = torch.stack([c6[:, 0], c6[:, 1], c6[:, 2], c6[:, 1], c6[:, 3], c6[:, 4], c6[:, 2], c6[:, 4], c6[:, 5]], 1).view(n, 3, 3)
    R = V[:3, :3].t()
    M = J @ R
    cov = M @ S3 @ M.transpose(1, 2)
    shs = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
    d = xyz - cam.camera_center[None]
    col = torch.clamp_min(eval_sh(pc.active_sh_degree, shs, d / d.norm(dim=1, keepdim=True)) + 0.5, 0.0)
    o = (pc.get_opacity.reshape(-1) * pc.get_negative.reshape(-1))
    nu = pc.get_nu_degree.reshape(-1)
    a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    det = a * c - b * b
    keep = (tz > 0.2) & (det > 0) & (nu >= 1.0)
    k = keep.nonzero()[:, 0]
    S = SimpleNamespace(
        mu=torch.stack([px, py], 1)[k].to(DT), cov=torch.stack([a, b, c], 1)[k].to(DT), o=o[k].to(DT),
        col=col[k].to(DT), nu=nu[k].to(DT), depth=tz[k], W=W, H=H, keep=k)
    S.det = S.cov[:, 0] * S.cov[:, 2] - S.cov[:, 1] ** 2
    S.oc = S.o.clamp(-0.99, 0.99)
    # principal frame, turned by at most 45 degrees from the screen axes (Gaussian Blending, Sec. 3.3)
    a, b, c = S.cov[:, 0], S.cov[:, 1], S.cov[:, 2]
    mid, rad = 0.5 * (a + c), torch.sqrt((0.5 * (a - c)) ** 2 + b * b)
    l_major, l_minor = mid + rad, (mid - rad).clamp_min(1e-12)
    th = 0.5 * torch.atan2(2.0 * b, a - c)                     # major axis angle in (-90, 90]
    swap = th.abs() > math.pi / 4
    phi = torch.where(swap, th - torch.sign(th) * math.pi / 2, th)
    S.cs, S.sn = torch.cos(phi), torch.sin(phi)
    S.su = torch.sqrt(torch.where(swap, l_minor, l_major))
    S.sv = torch.sqrt(torch.where(swap, l_major, l_minor))
    return S


def build_lists(S, infl=0.35, qmax=12.5, chunk_pairs=30_000_000):
    """(pixel, primitive) pairs sorted by depth inside each pixel, regrouped by position in the pixel's list."""
    W, H, n = S.W, S.H, S.mu.shape[0]
    a, b, c = S.cov[:, 0] + infl, S.cov[:, 1], S.cov[:, 2] + infl
    det = a * c - b * b
    rx, ry = torch.sqrt(qmax * a), torch.sqrt(qmax * c)
    x0 = torch.ceil(S.mu[:, 0] - rx).clamp(0, W).long()
    x1 = torch.floor(S.mu[:, 0] + rx).clamp(-1, W - 1).long()
    y0 = torch.ceil(S.mu[:, 1] - ry).clamp(0, H).long()
    y1 = torch.floor(S.mu[:, 1] + ry).clamp(-1, H - 1).long()
    w, h = (x1 - x0 + 1).clamp_min(0), (y1 - y0 + 1).clamp_min(0)
    cnt = w * h
    csum = torch.cumsum(cnt, 0)
    pix_all, spl_all = [], []
    start = 0
    while start < n:
        base = csum[start - 1].item() if start > 0 else 0
        end = int(torch.searchsorted(csum, torch.tensor(base + chunk_pairs, device=csum.device)).item())
        end = max(end, start + 1)
        ids = torch.arange(start, min(end, n), device=cnt.device)
        rep = cnt[ids]
        if rep.sum() > 0:
            s = torch.repeat_interleave(ids, rep)
            first = torch.cumsum(rep, 0) - rep
            off = torch.arange(s.shape[0], device=s.device) - torch.repeat_interleave(first, rep)
            x = x0[s] + off % w[s]
            y = y0[s] + off // w[s]
            dx, dy = x.to(DT) - S.mu[s, 0], y.to(DT) - S.mu[s, 1]
            q = (c[s] * dx * dx - 2.0 * b[s] * dx * dy + a[s] * dy * dy) / det[s]
            m = q <= qmax
            pix_all.append((y * W + x)[m])
            spl_all.append(s[m])
        start = min(end, n)
    pix, spl = torch.cat(pix_all), torch.cat(spl_all)
    rank = torch.empty(n, dtype=torch.long, device=pix.device)
    rank[torch.argsort(S.depth, stable=True)] = torch.arange(n, device=pix.device)
    order = torch.argsort(pix * n + rank[spl])
    pix, spl = pix[order], spl[order]
    counts = torch.bincount(pix, minlength=W * H)
    first = torch.cumsum(counts, 0) - counts
    pos = torch.arange(pix.shape[0], device=pix.device) - first[pix]
    order = torch.argsort(pos, stable=True)
    sizes = torch.bincount(pos)
    return pix[order], spl[order], sizes.tolist()


def i012(sig, a, b):
    """0th, 1st, 2nd moments of exp(-x^2 / 2 sig^2) over [a, b] (Gaussian Blending, Eq. 13)."""
    ea, eb = torch.exp(-0.5 * (a / sig) ** 2), torch.exp(-0.5 * (b / sig) ** 2)
    i0 = math.sqrt(math.pi / 2.0) * sig * (torch.erf(b / (SQ2 * sig)) - torch.erf(a / (SQ2 * sig)))
    i1 = sig * sig * (ea - eb)
    i2 = sig * sig * (i0 + a * ea - b * eb)
    return i0, i1, i2


def scalar_step(st, p, alpha, col, skip, valid=None):
    T = st["T"][p]
    alpha = alpha.clamp(-0.99, 0.99)
    use = (alpha.abs() >= 1.0 / 255.0) if skip else torch.ones_like(alpha, dtype=torch.bool)
    if valid is not None:
        use &= valid
    test = T * (1.0 - alpha)
    stop = use & (test < 1e-4)
    go = use & ~stop
    st["C"][p] += (go * alpha * T)[:, None] * col
    st["T"][p] = torch.where(go, test, T)
    st["done"][p] |= stop


def frame(S, s, centre):
    rel = centre - S.mu[s]
    u = rel[:, 0] * S.cs[s] + rel[:, 1] * S.sn[s]
    v = -rel[:, 0] * S.sn[s] + rel[:, 1] * S.cs[s]
    return u, v


def gb_step(st, p, s, S, col):
    t, l, xc = st["t"][p], st["l"][p], st["xc"][p]
    su, sv, o = S.su[s], S.sv[s], S.oc[s]
    u, v = frame(S, s, xc)
    l1, l2 = l[:, 0], l[:, 1]
    mass = t * l1 * l2
    fb = (l1 < 0.1 * su) | (l1 > 1e6 * su) | (l2 < 0.1 * sv) | (l2 > 1e6 * sv)
    i0u, i1u, i2u = i012(su, u - 0.5 * l1, u + 0.5 * l1)
    i0v, i1v, i2v = i012(sv, v - 0.5 * l2, v + 0.5 * l2)
    w = t * o * i0u * i0v
    ac = o * torch.exp(-0.5 * ((u / su) ** 2 + (v / sv) ** 2))
    w = torch.where(fb, mass * ac, w)
    M0 = mass - w
    stop = M0 < 1e-4
    go = ~stop
    M0s = torch.where(go, M0, torch.ones_like(M0))
    mu_ = (mass * u - t * o * i1u * i0v) / M0s
    mv_ = (mass * v - t * o * i0u * i1v) / M0s
    var_u = ((mass * (u * u + l1 * l1 / 12.0) - t * o * i2u * i0v) / M0s - mu_ ** 2).clamp_min(1e-12)
    var_v = ((mass * (v * v + l2 * l2 / 12.0) - t * o * i0u * i2v) / M0s - mv_ ** 2).clamp_min(1e-12)
    l1n, l2n = torch.sqrt(12.0 * var_u), torch.sqrt(12.0 * var_v)
    mu = S.mu[s]
    xcn = torch.stack([mu[:, 0] + S.cs[s] * mu_ - S.sn[s] * mv_, mu[:, 1] + S.sn[s] * mu_ + S.cs[s] * mv_], 1)
    tn = M0s / (l1n * l2n).detach()
    upd = go & ~fb
    st["C"][p] += (go * w)[:, None] * col
    st["t"][p] = torch.where(upd, tn, torch.where(go & fb, t * (1.0 - ac), t))
    st["l"][p] = torch.where(upd[:, None], torch.stack([l1n, l2n], 1), l).detach()
    st["xc"][p] = torch.where(upd[:, None], xcn, xc).detach()
    st["done"][p] |= stop


def gm_step(st, p, s, S, col):
    m, c, Sw = st["m"][p], st["c"][p], st["S"][p]
    cov, mu, o = S.cov[s], S.mu[s], S.oc[s]
    s0, s1, s2 = Sw[:, 0], Sw[:, 1], Sw[:, 2]
    a, b, cc = cov[:, 0] + s0, cov[:, 1] + s1, cov[:, 2] + s2
    detA = a * cc - b * b
    dx, dy = mu[:, 0] - c[:, 0], mu[:, 1] - c[:, 1]
    ex, ey = (cc * dx - b * dy) / detA, (-b * dx + a * dy) / detA
    w = m * o * torch.sqrt(S.det[s] / detA) * torch.exp(-0.5 * (dx * ex + dy * ey))
    qx, qy = s0 * ex + s1 * ey, s1 * ex + s2 * ey                      # mean of window x alpha, relative to c
    k00, k01 = (s0 * cc - s1 * b) / detA, (-s0 * b + s1 * a) / detA    # S A^-1
    k10, k11 = (s1 * cc - s2 * b) / detA, (-s1 * b + s2 * a) / detA
    p00, p01, p11 = s0 - (k00 * s0 + k01 * s1), s1 - (k00 * s1 + k01 * s2), s2 - (k10 * s1 + k11 * s2)
    mn = m - w
    stop = mn < st.get("thr", 1e-4)
    go = ~stop
    mns = torch.where(go, mn, torch.ones_like(mn))
    cx, cy = -w * qx / mns, -w * qy / mns
    n00 = ((m * s0 - w * (p00 + qx * qx)) / mns - cx * cx).clamp_min(1e-9)
    n11 = ((m * s2 - w * (p11 + qy * qy)) / mns - cy * cy).clamp_min(1e-9)
    n01 = (m * s1 - w * (p01 + qx * qy)) / mns - cx * cy
    lim = 0.999 * torch.sqrt(n00 * n11)
    n01 = torch.maximum(torch.minimum(n01, lim), -lim)
    st["C"][p] += (go * w)[:, None] * col
    st["m"][p] = torch.where(go, mn, m)
    st["c"][p] = torch.where(go[:, None], torch.stack([c[:, 0] + cx, c[:, 1] + cy], 1), c).detach()
    st["S"][p] = torch.where(go[:, None], torch.stack([n00, n01, n11], 1), Sw).detach()
    st["done"][p] |= stop


# Stratified Gaussian-moment windows: the pixel box is split into K parts, each an independent window
# (offset x, offset y, variance x, variance y). The transmittance update is linear over the parts, so no coupling.
STRATA = {"gms2": [(-0.25, 0.0, 1.0 / 48.0, 1.0 / 12.0), (0.25, 0.0, 1.0 / 48.0, 1.0 / 12.0)],
          "gms4": [(sx * 0.25, sy * 0.25, 1.0 / 48.0, 1.0 / 48.0) for sy in (-1, 1) for sx in (-1, 1)]}


def run_models(S, names, gm_s0):
    names = [x for n in names for x in ([f"{n}#{j}" for j in range(len(STRATA[n]))] if n in STRATA else [n])]
    W, H = S.W, S.H
    P = W * H
    dev = S.mu.device
    with torch.no_grad():
        pix, spl, sizes = build_lists(S)
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=DT), torch.arange(W, device=dev, dtype=DT), indexing="ij")
    centre = torch.stack([xs.reshape(-1), ys.reshape(-1)], 1)
    st = {}
    for nme in names:
        d = {"C": torch.zeros(P, 3, device=dev, dtype=DT), "done": torch.zeros(P, device=dev, dtype=torch.bool)}
        if nme == "gb":
            d.update(t=torch.ones(P, device=dev, dtype=DT), l=torch.ones(P, 2, device=dev, dtype=DT), xc=centre.clone())
        elif "#" in nme:
            ox, oy, vx, vy = STRATA[nme.split("#")[0]][int(nme.split("#")[1])]
            K = len(STRATA[nme.split("#")[0]])
            d.update(m=torch.full((P,), 1.0 / K, device=dev, dtype=DT), c=centre + torch.tensor([ox, oy], device=dev, dtype=DT),
                     S=torch.tensor([vx, 0.0, vy], device=dev, dtype=DT).repeat(P, 1), thr=1e-4 / K)
        elif nme.startswith("gm"):
            d.update(m=torch.ones(P, device=dev, dtype=DT), c=centre.clone(),
                     S=torch.tensor([gm_s0[nme], 0.0, gm_s0[nme]], device=dev, dtype=DT).repeat(P, 1))
        else:
            d.update(T=torch.ones(P, device=dev, dtype=DT))
        st[nme] = d
    at = 0
    for size in sizes:
        pk, sk = pix[at:at + size], spl[at:at + size]
        at += size
        alive = torch.zeros_like(pk, dtype=torch.bool)
        for nme in names:
            alive |= ~st[nme]["done"][pk]
        if not bool(alive.any()):
            continue
        for nme in names:
            d = st[nme]
            m = ~d["done"][pk]
            p, s = pk[m], sk[m]
            if p.numel() == 0:
                continue
            col = S.col[s]
            if nme == "gb":
                gb_step(d, p, s, S, col)
                continue
            if nme.startswith("gm"):
                gm_step(d, p, s, S, col)
                continue
            cov, mu, o = S.cov[s], S.mu[s], S.o[s]
            dx, dy = mu[:, 0] - centre[p, 0], mu[:, 1] - centre[p, 1]
            if nme == "point":
                det = S.det[s]
                base = (cov[:, 2] * dx * dx - 2.0 * cov[:, 1] * dx * dy + cov[:, 0] * dy * dy) / det
                nu = S.nu[s]
                alpha = o * torch.exp(-0.5 * (nu + 2.0) * torch.log1p(base.clamp_min(0) / nu))
                scalar_step(d, p, alpha, col, True, base > 0)
            elif nme in ("mip", "mip_ns"):
                a, b, c = cov[:, 0] + 0.1, cov[:, 1], cov[:, 2] + 0.1
                det1 = a * c - b * b
                base = (c * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / det1
                nu = S.nu[s]
                alpha = o * torch.sqrt(S.det[s] / det1) * torch.exp(-0.5 * (nu + 2.0) * torch.log1p(base.clamp_min(0) / nu))
                scalar_step(d, p, alpha, col, nme == "mip", base > 0)
            elif nme == "box":
                u, v = frame(S, s, centre[p])
                i0u = i012(S.su[s], u - 0.5, u + 0.5)[0]
                i0v = i012(S.sv[s], v - 0.5, v + 0.5)[0]
                scalar_step(d, p, S.oc[s] * i0u * i0v, col, False)
    out = {}
    for nme in names:
        d = st[nme]
        if nme == "gb":
            rest = d["t"] * d["l"][:, 0] * d["l"][:, 1]
        elif nme.startswith("gm"):
            rest = d["m"]
        else:
            rest = d["T"]
        rest = torch.where(d["done"], torch.zeros_like(rest), rest) if nme in ("gb",) or nme.startswith("gm") else rest
        img = (d["C"] + rest[:, None]).t().reshape(3, H, W).float()
        key = nme.split("#")[0]
        out[key] = out[key] + img if key in out else img
    return out, len(sizes), int(pix.shape[0])


def psnr(a, b):
    return -10.0 * math.log10(max(((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean().item(), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, nargs="+", default=list(range(0, 200, 10)))
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 2, 1])
    ap.add_argument("--models", nargs="+", default=["point", "mip", "mip_ns", "box", "gb", "gm"])
    ap.add_argument("--save_images", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = eval((a.model / "cfg_args").read_text())
    gm_s0 = {"gm": 1.0 / 12.0, "gm01": 0.1}
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
        cams = scene.getTestCameras()
        bg = torch.ones(3, device="cuda")
        rows = []
        for vi, v in enumerate(a.views):
            full = render(cams[4 * v], pc, pipe(0.0), bg)["render"].clamp(0, 1)
            for lv in a.levels:
                cam = cams[4 * v + lv]
                gt = cam.original_image[:3].clamp(0, 1)
                assert gt.shape[-1] * 2 ** lv == full.shape[-1], (gt.shape, full.shape)
                ref = {"ss": F.avg_pool2d(full[None], 2 ** lv)[0],
                       "cuda_point": render(cam, pc, pipe(0.0), bg)["render"].clamp(0, 1),
                       "cuda_mip": render(cam, pc, pipe(0.1), bg)["render"].clamp(0, 1)}
                for j in (1, 2):  # k x k supersampling of the 2D-filtered render, from the finer levels of the same camera
                    if lv - j >= 0:
                        fine = render(cams[4 * v + lv - j], pc, pipe(0.1), bg)["render"].clamp(0, 1)
                        ref[f"mip_ss{2 ** j}x{2 ** j}"] = F.avg_pool2d(fine[None], 2 ** j)[0]
                S = project(pc, cam)
                out, steps, pairs = run_models(S, a.models, gm_s0)
                row = {"view": v, "level": lv, "steps": steps, "pairs": pairs,
                       "psnr": {k: psnr(x, gt) for k, x in {**ref, **out}.items()},
                       "vs_ss": {k: psnr(x, ref["ss"]) for k, x in {**ref, **out}.items() if k != "ss"}}
                if "point" in out:
                    row["check_point"] = psnr(out["point"], ref["cuda_point"])
                if "mip" in out:
                    row["check_mip"] = psnr(out["mip"], ref["cuda_mip"])
                if "gm" in out and "gms4" in out:  # oracle: 4 windows only where they change the pixel most
                    diff = (out["gms4"] - out["gm"]).abs().mean(0).flatten()
                    order = torch.argsort(diff, descending=True)
                    row["adaptive"] = {"fg": (gt.min(0).values < 0.98).float().mean().item()}
                    for frac in (0.05, 0.1, 0.2, 0.4):
                        sel = torch.zeros_like(diff, dtype=torch.bool)
                        sel[order[: int(frac * diff.numel())]] = True
                        mix = torch.where(sel.reshape(1, *out["gm"].shape[1:]), out["gms4"], out["gm"])
                        row["adaptive"][str(frac)] = psnr(mix, gt)
                rows.append(row)
                print(json.dumps(row), flush=True)
                if vi < a.save_images:
                    import torchvision
                    names = ["cuda_mip"] + [k for k in ("gb", "gm") if k in out] + ["ss"]
                    strip = torch.cat([({**ref, **out})[k].clamp(0, 1) for k in names] + [gt], 2)
                    torchvision.utils.save_image(strip, a.out / f"v{v:03d}_l{lv}.png")
                (a.out / "rows.json").write_text(json.dumps(rows))
    lines = ["# In-pixel transmittance models", "",
             f"Model `{a.model}`, views {a.views}. PSNR (dB) against the ground-truth image at each scale, mean over views; "
             "in brackets: PSNR against the supersampling reference `ss`.", ""]
    keys = list(dict.fromkeys(k for x in rows for k in x["psnr"]))
    lines += ["| model | " + " | ".join(f"1/{2 ** lv}" for lv in sorted(a.levels)) + " |", "| --- |" + " --- |" * len(a.levels)]
    for k in keys:
        cells = []
        for lv in sorted(a.levels):
            r = [x for x in rows if x["level"] == lv and k in x["psnr"]]
            if not r:
                cells.append("")
                continue
            c = f"{sum(x['psnr'][k] for x in r) / len(r):.2f}"
            if k != "ss":
                c += f" [{sum(x['vs_ss'][k] for x in r) / len(r):.2f}]"
            cells.append(c)
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    if any("adaptive" in x for x in rows):
        lines += ["", "Oracle adaptive (4 windows on the given share of pixels, 1 window elsewhere), PSNR vs ground truth:", "",
                  "| share of pixels | " + " | ".join(f"1/{2 ** lv}" for lv in sorted(a.levels)) + " |", "| --- |" + " --- |" * len(a.levels)]
        for frac in ("0.05", "0.1", "0.2", "0.4"):
            cs = []
            for lv in sorted(a.levels):
                r = [x for x in rows if x["level"] == lv and "adaptive" in x]
                cs.append(f"{sum(x['adaptive'][frac] for x in r) / len(r):.2f}" if r else "")
            lines.append(f"| {float(frac) * 100:.0f}% | " + " | ".join(cs) + " |")
        fgs = []
        for lv in sorted(a.levels):
            r = [x for x in rows if x["level"] == lv and "adaptive" in x]
            fgs.append(f"{100 * sum(x['adaptive']['fg'] for x in r) / len(r):.0f}%" if r else "")
        lines.append("| (non-background pixels) | " + " | ".join(fgs) + " |")
    chk = [f"{name}: min {min(x[name] for x in rows if name in x):.1f} dB" for name in ("check_point", "check_mip") if any(name in x for x in rows)]
    lines += ["", "Reference-renderer checks against CUDA (PSNR between the two renders): " + "; ".join(chk), ""]
    (a.out / "blend_probe.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("BLEND_PROBE=OK")


if __name__ == "__main__":
    main()
