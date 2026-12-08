"""Float64 PyTorch re-implementation of SSS's CUDA rasterizer, for CUDA parity tests (M2+).

Follows diff-t-rasterization step by step: frustum test (z > 0.2), projection with the 3DGS
view/projection matrices, EWA 2D covariance with the 1.3·tan(fov) clamp, the Mip-SSS 2D filter
(Option A) when kernel_size > 0, SSS's culling radius and 16x16 tile rectangles, the t kernel
evaluated at integer pixel coordinates, and front-to-back compositing (render.composite).

Inputs are the rasterizer's own: means3D (N,3), cov3D (N,3,3) (the precomputed-covariance path),
colors (N,3), opacity (N,) already activated (signed), nu (N,), and the camera's
world_view_transform / full_proj_transform exactly as SSS stores them (transposed, row-major).
"""
import math

import torch

from .kernels import det2, sss_radius
from .render import composite

BLOCK = 16


def _ewa_cov2d(t, cov3, R, fx, fy, tan_fovx, tan_fovy):
    """forward.cu computeCov2D: J R Σ Rᵀ Jᵀ with the screen-space clamp on t."""
    limx, limy = 1.3 * tan_fovx, 1.3 * tan_fovy
    tz = t[:, 2]
    tx = torch.clamp(t[:, 0] / tz, -limx, limx) * tz
    ty = torch.clamp(t[:, 1] / tz, -limy, limy) * tz
    zero = torch.zeros_like(tz)
    J = torch.stack([torch.stack([fx / tz, zero, -fx * tx / tz ** 2], -1),
                     torch.stack([zero, fy / tz, -fy * ty / tz ** 2], -1)], 1)
    T = J @ R
    return T @ cov3 @ T.transpose(1, 2)


class _ConicGradDamping(torch.autograd.Function):
    """Identity in the forward pass; scales the incoming gradient by D²/(D² + 1e-7).

    backward.cu turns conic gradients into 2D-covariance gradients with denom2inv =
    1/(D² + 1e-7) instead of 1/D² (D = det Σ'). Harmless with 3DGS's 0.3 px² dilation, but SSS
    removed it, so the gradients of sub-pixel components (D² ≲ 1e-7) are damped.
    """

    @staticmethod
    def forward(ctx, cov, scale):
        ctx.save_for_backward(scale)
        return cov.clone()

    @staticmethod
    def backward(ctx, grad):
        (scale,) = ctx.saved_tensors
        return grad * scale[:, None, None], None


def rasterize(means3D, cov3D, colors, opacity, nu, world_view, full_proj, tan_fovx, tan_fovy,
              H, W, bg, kernel_size=0.0, sss_nu_grad=True, sss_conic_grad=True):
    """Image (3, H, W) as SSS's CUDA renders it.

    sss_nu_grad=True reproduces SSS's ν gradient as written in backward.cu (which omits the
    −½·ln(1 + b/ν)·G term); sss_conic_grad=True reproduces its 1e-7 damping of conic gradients
    (see _ConicGradDamping). Both make the gradients comparable with the CUDA kernel as written.
    """
    dt = means3D.dtype
    n = means3D.shape[0]
    ones = torch.ones(n, 1, dtype=dt, device=means3D.device)
    ph = torch.cat([means3D, ones], 1)
    p_view = ph @ world_view[:, :3]
    p_hom = ph @ full_proj
    p_proj = p_hom[:, :3] / (p_hom[:, 3:4] + 1e-7)
    visible = p_view[:, 2] > 0.2

    fx, fy = W / (2 * tan_fovx), H / (2 * tan_fovy)
    R = world_view[:3, :3].T  # world-to-camera rotation: R[i][j] = view[4j + i]
    cov = _ewa_cov2d(p_view, cov3D, R, fx, fy, tan_fovx, tan_fovy)
    coef = torch.ones(n, dtype=dt, device=means3D.device)
    if kernel_size > 0:
        det0 = det2(cov)
        cov = cov + kernel_size * torch.eye(2, dtype=dt, device=means3D.device)
        coef = torch.where(det0 > 0, torch.sqrt(det0.clamp(min=0) / det2(cov)), torch.zeros_like(det0))
    det = det2(cov)
    cov_c = cov
    if sss_conic_grad:
        d2 = det.detach() ** 2
        cov_c = _ConicGradDamping.apply(cov, d2 / (d2 + 1e-7))
    conic = torch.stack([cov_c[:, 1, 1], -cov_c[:, 0, 1], cov_c[:, 0, 0]], 1) / det2(cov_c)[:, None]

    radius = sss_radius(cov.detach(), nu.detach())
    xy = torch.stack([((p_proj[:, 0] + 1) * W - 1) * 0.5, ((p_proj[:, 1] + 1) * H - 1) * 0.5], 1)
    gx, gy = (W + BLOCK - 1) // BLOCK, (H + BLOCK - 1) // BLOCK
    xyd = xy.detach()
    rmin_x = ((xyd[:, 0] - radius) / BLOCK).trunc().clamp(0, gx)
    rmax_x = ((xyd[:, 0] + radius + BLOCK - 1) / BLOCK).trunc().clamp(0, gx)
    rmin_y = ((xyd[:, 1] - radius) / BLOCK).trunc().clamp(0, gy)
    rmax_y = ((xyd[:, 1] + radius + BLOCK - 1) / BLOCK).trunc().clamp(0, gy)
    active = visible & (det != 0) & ((rmax_x - rmin_x) * (rmax_y - rmin_y) > 0)

    py, px = torch.meshgrid(torch.arange(H, dtype=dt, device=means3D.device),
                            torch.arange(W, dtype=dt, device=means3D.device), indexing="ij")
    px, py = px.reshape(-1), py.reshape(-1)
    tx, ty = (px // BLOCK)[None], (py // BLOCK)[None]
    in_rect = ((tx >= rmin_x[:, None]) & (tx < rmax_x[:, None])
               & (ty >= rmin_y[:, None]) & (ty < rmax_y[:, None]))

    d_x = xy[:, 0:1] - px[None]
    d_y = xy[:, 1:2] - py[None]
    base = conic[:, 0:1] * d_x * d_x + conic[:, 2:3] * d_y * d_y + 2 * conic[:, 1:2] * d_x * d_y
    nu_c = nu[:, None]
    nu_pow = nu_c.detach() if sss_nu_grad else nu_c
    G = torch.exp(-(nu_pow + 2) / 2 * torch.log1p(base.clamp(min=0) / nu_c))
    alpha = (opacity * coef)[:, None] * G
    keep = active[:, None] & in_rect & (base > 0) & (nu_c >= 1)
    alpha = torch.where(keep, alpha, torch.zeros_like(alpha))

    order = torch.argsort(p_view[:, 2].detach())
    color, _ = composite(alpha[order], colors[order], bg)
    return color.T.reshape(3, H, W)


def _projection(p_view, R, fx, fy, tan_fovx, tan_fovy):
    """T = J W (N, 2, 3), with computeCov2D's screen-space clamp (mip_optionb.h optb_projection)."""
    limx, limy = 1.3 * tan_fovx, 1.3 * tan_fovy
    tz = p_view[:, 2]
    tx = torch.clamp(p_view[:, 0] / tz, -limx, limx) * tz
    ty = torch.clamp(p_view[:, 1] / tz, -limy, limy) * tz
    zero = torch.zeros_like(tz)
    J = torch.stack([torch.stack([fx / tz, zero, -fx * tx / tz ** 2], -1),
                     torch.stack([zero, fy / tz, -fy * ty / tz ** 2], -1)], 1)
    return J @ R


def optb_radius_bound(pre, nu, opacity, s, alpha_min=1 / 255):
    """The alpha-safe radius bound of an Option B component, as mip_optionb.h optb_fill."""
    from .optionb_staged import K
    hp = float(torch.exp(pre["loghp"]))
    absop, nterms = abs(float(opacity)), 2 * K + 1
    lmax_covp = float(torch.linalg.eigvalsh(pre["covp"])[-1])
    ratio_t = max(1.0, absop * hp * nterms / alpha_min)
    r2 = float(nu) * lmax_covp * (ratio_t ** (2 / (float(nu) + 2)) - 1)
    for nd in pre["nodes"]:
        rg = absop * float(torch.exp(nd["logg0"])) * nterms / alpha_min
        if rg > 1:
            r2 = max(r2, 2 * (1 / float(torch.linalg.eigvalsh(nd["Q"])[0])) * math.log(rg))
        rh = absop * float(nd["w"]) * hp * nterms / alpha_min
        if rh > 1:
            r2 = max(r2, 2 * lmax_covp / float(nd["lam"]) * math.log(rh))
    return math.sqrt(max(r2, 0.0))


def rasterize_option_b(means3D, cov3D, colors, opacity, nu, sigma3, world_view, full_proj,
                       tan_fovx, tan_fovy, H, W, bg, kernel_size):
    """Image (3, H, W) as the CUDA rasterizer renders it in Option B mode (M4).

    Every component: covp = Σ2 + P + sI with peak hp (the 3D + 2D Option A term). Fast-path
    components render hp·t(covp) through SSS's own kernel and backward, so their ν gradient and
    conic damping follow SSS (sss_nu_grad, _ConicGradDamping). Option B components render
    mip_sss.optionb_staged.direct, with exact gradients.
    """
    from . import optionb_staged as ob
    dt = means3D.dtype
    n = means3D.shape[0]
    ph = torch.cat([means3D, torch.ones(n, 1, dtype=dt, device=means3D.device)], 1)
    p_view = ph @ world_view[:, :3]
    p_hom = ph @ full_proj
    p_proj = p_hom[:, :3] / (p_hom[:, 3:4] + 1e-7)
    visible = p_view[:, 2] > 0.2
    fx, fy = W / (2 * tan_fovx), H / (2 * tan_fovy)
    R = world_view[:3, :3].T
    Tproj = _projection(p_view, R, fx, fy, tan_fovx, tan_fovy)
    xy = torch.stack([((p_proj[:, 0] + 1) * W - 1) * 0.5, ((p_proj[:, 1] + 1) * H - 1) * 0.5], 1)

    py, px = torch.meshgrid(torch.arange(H, dtype=dt, device=means3D.device),
                            torch.arange(W, dtype=dt, device=means3D.device), indexing="ij")
    pix = torch.stack([px.reshape(-1), py.reshape(-1)], 1)
    gx, gy = (W + BLOCK - 1) // BLOCK, (H + BLOCK - 1) // BLOCK
    I2 = torch.eye(2, dtype=dt, device=means3D.device)
    alphas, fast_flags = [], []
    for i in range(n):
        zero = torch.zeros(H * W, dtype=dt, device=means3D.device)
        if not bool(visible[i]):
            alphas.append(zero)
            fast_flags.append(True)
            continue
        S3, Ti, nui, sig = cov3D[i], Tproj[i], nu[i], float(sigma3[i])
        pre = ob.preprocess(S3.detach(), torch.tensor(sig, dtype=dt), Ti.detach(), nui.detach(), kernel_size)
        fast_flags.append(pre["fast"])
        d = xy[i][None] - pix
        S2 = Ti @ S3 @ Ti.T
        covp = S2 + sig ** 2 * (Ti @ Ti.T) + kernel_size * I2
        if pre["fast"]:
            D, m, tr = ob.invariants(S3)
            S2f = covp - kernel_size * I2
            det3f = D + sig ** 2 * m + sig ** 4 * tr + sig ** 6
            loghp = 0.5 * (ob.logdet2(S2f) - ob.logdet2(covp))
            if sig > 0:  # at σ = 0, D cancels (and a flat component is kept, as in CUDA)
                loghp = loghp + 0.5 * (torch.log(D) - torch.log(det3f))
            hp = torch.exp(loghp)
            dc = ob.logdet2(covp).exp().detach()
            covp_c = _ConicGradDamping.apply(covp[None], (dc ** 2 / (dc ** 2 + 1e-7))[None])[0]
            Qp = ob.sym_inv(covp_c)
            base = ((d @ Qp) * d).sum(1)
            G = hp * torch.exp(-(nui.detach() + 2) / 2 * torch.log1p(base.clamp(min=0) / nui))
        else:
            G = ob.direct(S3, torch.tensor(sig, dtype=dt), Ti, nui, kernel_size, d)
            base = ((d @ ob.sym_inv(covp.detach())) * d).sum(1)
        # radius: SSS's rule on covp, widened to the alpha-safe bound for Option B
        r = float(sss_radius(covp.detach()[None], nui.detach()[None])[0])
        xyd = xy[i].detach()
        def rect(rad):
            return [((xyd[0] - rad) / BLOCK).trunc().clamp(0, gx), ((xyd[0] + rad + BLOCK - 1) / BLOCK).trunc().clamp(0, gx),
                    ((xyd[1] - rad) / BLOCK).trunc().clamp(0, gy), ((xyd[1] + rad + BLOCK - 1) / BLOCK).trunc().clamp(0, gy)]
        x0, x1, y0, y1 = rect(r)
        if (x1 - x0) * (y1 - y0) == 0:
            alphas.append(zero)
            continue
        if not pre["fast"]:
            r = max(r, math.ceil(optb_radius_bound(pre, nui, opacity[i], kernel_size)))
            x0, x1, y0, y1 = rect(r)
        tx, ty = pix[:, 0] // BLOCK, pix[:, 1] // BLOCK
        in_rect = (tx >= x0) & (tx < x1) & (ty >= y0) & (ty < y1)
        alpha = opacity[i] * G
        keep = in_rect & (base > 0) & (nui >= 1)
        alphas.append(torch.where(keep, alpha, zero))
    alpha = torch.stack(alphas)
    order = torch.argsort(p_view[:, 2].detach())
    color, _ = composite(alpha[order], colors[order], bg)
    return color.T.reshape(3, H, W), torch.tensor(fast_flags)


WIN_VAR0 = 1.0 / 12.0  # variance of a unit pixel box (mip_window.h)


def _window_parts(K, dt, device):
    """(offset x, offset y, variance x, variance y) of the K parts of the pixel box (mip_window.h win_init)."""
    if K == 1:
        parts = [(0.0, 0.0, WIN_VAR0, WIN_VAR0)]
    elif K == 2:
        parts = [(-0.25, 0.0, 1 / 48, WIN_VAR0), (0.25, 0.0, 1 / 48, WIN_VAR0)]
    elif K == 4:
        parts = [(sx * 0.25, sy * 0.25, 1 / 48, 1 / 48) for sy in (-1, 1) for sx in (-1, 1)]
    else:
        raise ValueError("K must be 1, 2 or 4")
    return torch.tensor(parts, dtype=dt, device=device)


def rasterize_window(means3D, cov3D, colors, opacity, nu, world_view, full_proj, tan_fovx, tan_fovy,
                     H, W, bg, K=1, sss_nu_grad=True):
    """Image (3, H, W) as the CUDA window mode (M7, mip_window.h) renders it, in the caller's dtype.

    The transmittance left in a pixel is K Gaussian windows (mass T, centre c, covariance S). A
    component gives window k the alpha o·sqrt(|Σ|/|Σ+S|)·(1 + dᵀ(Σ+S)⁻¹d/ν)^(−(ν+2)/2), d = μ − c,
    and the window is re-fitted by moment matching to what is left. c and S carry no gradient.
    Culling radius and tiles use Σ + the pixel box variance; Σ itself must have a positive determinant.
    """
    dt, dev = means3D.dtype, means3D.device
    n = means3D.shape[0]
    ph = torch.cat([means3D, torch.ones(n, 1, dtype=dt, device=dev)], 1)
    p_view = ph @ world_view[:, :3]
    p_hom = ph @ full_proj
    p_proj = p_hom[:, :3] / (p_hom[:, 3:4] + 1e-7)
    visible = p_view[:, 2] > 0.2

    fx, fy = W / (2 * tan_fovx), H / (2 * tan_fovy)
    R = world_view[:3, :3].T
    cov = _ewa_cov2d(p_view, cov3D, R, fx, fy, tan_fovx, tan_fovy)
    det = det2(cov)
    cov_r = cov.detach() + WIN_VAR0 * torch.eye(2, dtype=dt, device=dev)
    radius = sss_radius(cov_r, nu.detach())
    xy = torch.stack([((p_proj[:, 0] + 1) * W - 1) * 0.5, ((p_proj[:, 1] + 1) * H - 1) * 0.5], 1)
    gx, gy = (W + BLOCK - 1) // BLOCK, (H + BLOCK - 1) // BLOCK
    xyd = xy.detach()
    rmin_x = ((xyd[:, 0] - radius) / BLOCK).trunc().clamp(0, gx)
    rmax_x = ((xyd[:, 0] + radius + BLOCK - 1) / BLOCK).trunc().clamp(0, gx)
    rmin_y = ((xyd[:, 1] - radius) / BLOCK).trunc().clamp(0, gy)
    rmax_y = ((xyd[:, 1] + radius + BLOCK - 1) / BLOCK).trunc().clamp(0, gy)
    active = visible & (det > 0) & (det2(cov_r) != 0) & ((rmax_x - rmin_x) * (rmax_y - rmin_y) > 0) & (nu >= 1)

    py, px = torch.meshgrid(torch.arange(H, dtype=dt, device=dev), torch.arange(W, dtype=dt, device=dev), indexing="ij")
    px, py = px.reshape(-1), py.reshape(-1)
    P = px.shape[0]
    tx, ty = px // BLOCK, py // BLOCK

    parts = _window_parts(K, dt, dev)
    T = [torch.full((P,), 1.0 / K, dtype=dt, device=dev) for _ in range(K)]
    cx = [px + parts[k, 0] for k in range(K)]
    cy = [py + parts[k, 1] for k in range(K)]
    s0 = [torch.full((P,), float(parts[k, 2]), dtype=dt, device=dev) for k in range(K)]
    s1 = [torch.zeros(P, dtype=dt, device=dev) for _ in range(K)]
    s2 = [torch.full((P,), float(parts[k, 3]), dtype=dt, device=dev) for k in range(K)]
    done = [torch.zeros(P, dtype=torch.bool, device=dev) for _ in range(K)]
    thr = 1e-4 / K
    color = torch.zeros(P, colors.shape[1], dtype=dt, device=dev)

    for i in torch.argsort(p_view[:, 2].detach(), stable=True).tolist():
        if not bool(active[i]):
            continue
        in_rect = (tx >= rmin_x[i]) & (tx < rmax_x[i]) & (ty >= rmin_y[i]) & (ty < rmax_y[i])
        a, b, c = cov[i, 0, 0], cov[i, 0, 1], cov[i, 1, 1]
        nu_pow = nu[i].detach() if sss_nu_grad else nu[i]
        for k in range(K):
            A0, A1, A2 = a + s0[k], b + s1[k], c + s2[k]
            detA = A0 * A2 - A1 * A1
            dx, dy = xy[i, 0] - cx[k], xy[i, 1] - cy[k]
            ex, ey = (A2 * dx - A1 * dy) / detA, (A0 * dy - A1 * dx) / detA
            base = dx * ex + dy * ey
            G = torch.exp(-(nu_pow + 2) / 2 * torch.log1p(base.clamp(min=0) / nu[i]))
            alpha = (opacity[i] * torch.sqrt(det[i] / detA) * G).clamp(-0.99, 0.99)
            use = in_rect & ~done[k] & (detA > 0) & (base >= 0) & ~((alpha > -1 / 255) & (alpha < 1 / 255))
            mn = T[k] * (1 - alpha)
            stop = use & (mn < thr)
            go = use & ~stop
            w = T[k] * alpha
            color = color + torch.where(go[:, None], w[:, None] * colors[i][None, :], 0.0)
            # moment matching, without gradient: q = S A⁻¹ d, P = S A⁻¹ Σ
            with torch.no_grad():
                qx, qy = s0[k] * ex + s1[k] * ey, s1[k] * ex + s2[k] * ey
                k00, k01 = (s0[k] * A2 - s1[k] * A1) / detA, (s1[k] * A0 - s0[k] * A1) / detA
                k10, k11 = (s1[k] * A2 - s2[k] * A1) / detA, (s2[k] * A0 - s1[k] * A1) / detA
                p00, p01, p11 = k00 * a + k01 * b, k00 * b + k01 * c, k10 * b + k11 * c
                mns = torch.where(go, mn, torch.ones_like(mn))
                ncx, ncy = -w * qx / mns, -w * qy / mns
                n00 = ((T[k] * s0[k] - w * (p00 + qx * qx)) / mns - ncx * ncx).clamp(min=1e-9)
                n11 = ((T[k] * s2[k] - w * (p11 + qy * qy)) / mns - ncy * ncy).clamp(min=1e-9)
                n01 = (T[k] * s1[k] - w * (p01 + qx * qy)) / mns - ncx * ncy
                lim = 0.999 * torch.sqrt(n00 * n11)
                n01 = torch.maximum(torch.minimum(n01, lim), -lim)
                cx[k] = torch.where(go, cx[k] + ncx, cx[k])
                cy[k] = torch.where(go, cy[k] + ncy, cy[k])
                s0[k], s1[k], s2[k] = torch.where(go, n00, s0[k]), torch.where(go, n01, s1[k]), torch.where(go, n11, s2[k])
            T[k] = torch.where(go, mn, T[k])
            done[k] = done[k] | stop

    color = color + sum(T)[:, None] * bg[None, :]
    return color.T.reshape(3, H, W)


def rasterize_twindow(means3D, cov3D, colors, opacity, nu, vel, world_view, full_proj, tan_fovx, tan_fovy,
                      H, W, bg, sss_nu_grad=True):
    """Image (3, H, W) as the CUDA temporal window (mip_window.h, twin_*) renders it, in the caller's dtype.

    One window per pixel over (x, y, τ): mass T, centre c, 3×3 covariance S, starting as the pixel box
    times the exposure (τ uniform on [−½, ½], S = I/12). Component i has screen velocity vel[i] (px over
    the exposure): the window point (x, τ) sees it at A (x, τ), A = [I, −v]. Its alpha is the 2D window
    formula with centre A c and covariance A S Aᵀ; the window is then re-fitted by moment matching in 3D.
    c and S carry no gradient. Culling radius and tiles use Σ + (I + v vᵀ)/12.
    """
    dt, dev = means3D.dtype, means3D.device
    n = means3D.shape[0]
    ph = torch.cat([means3D, torch.ones(n, 1, dtype=dt, device=dev)], 1)
    p_view = ph @ world_view[:, :3]
    p_hom = ph @ full_proj
    p_proj = p_hom[:, :3] / (p_hom[:, 3:4] + 1e-7)
    visible = p_view[:, 2] > 0.2

    fx, fy = W / (2 * tan_fovx), H / (2 * tan_fovy)
    R = world_view[:3, :3].T
    cov = _ewa_cov2d(p_view, cov3D, R, fx, fy, tan_fovx, tan_fovy)
    det = det2(cov)
    vd = vel.detach()
    cov_r = cov.detach() + WIN_VAR0 * (torch.eye(2, dtype=dt, device=dev) + vd[:, :, None] * vd[:, None, :])
    radius = sss_radius(cov_r, nu.detach())
    xy = torch.stack([((p_proj[:, 0] + 1) * W - 1) * 0.5, ((p_proj[:, 1] + 1) * H - 1) * 0.5], 1)
    gx, gy = (W + BLOCK - 1) // BLOCK, (H + BLOCK - 1) // BLOCK
    xyd = xy.detach()
    rmin_x = ((xyd[:, 0] - radius) / BLOCK).trunc().clamp(0, gx)
    rmax_x = ((xyd[:, 0] + radius + BLOCK - 1) / BLOCK).trunc().clamp(0, gx)
    rmin_y = ((xyd[:, 1] - radius) / BLOCK).trunc().clamp(0, gy)
    rmax_y = ((xyd[:, 1] + radius + BLOCK - 1) / BLOCK).trunc().clamp(0, gy)
    active = visible & (det > 0) & (det2(cov_r) != 0) & ((rmax_x - rmin_x) * (rmax_y - rmin_y) > 0) & (nu >= 1)

    py, px = torch.meshgrid(torch.arange(H, dtype=dt, device=dev), torch.arange(W, dtype=dt, device=dev), indexing="ij")
    px, py = px.reshape(-1), py.reshape(-1)
    P = px.shape[0]
    tx, ty = px // BLOCK, py // BLOCK

    full = lambda v: torch.full((P,), v, dtype=dt, device=dev)
    T = full(1.0)
    cx, cy, ct = px.clone(), py.clone(), full(0.0)
    sxx, syy, stt = full(WIN_VAR0), full(WIN_VAR0), full(WIN_VAR0)
    sxy, sxt, syt = full(0.0), full(0.0), full(0.0)
    done = torch.zeros(P, dtype=torch.bool, device=dev)
    color = torch.zeros(P, colors.shape[1], dtype=dt, device=dev)

    for i in torch.argsort(p_view[:, 2].detach(), stable=True).tolist():
        if not bool(active[i]):
            continue
        in_rect = (tx >= rmin_x[i]) & (tx < rmax_x[i]) & (ty >= rmin_y[i]) & (ty < rmax_y[i])
        a, b, c = cov[i, 0, 0], cov[i, 0, 1], cov[i, 1, 1]
        vx, vy = vel[i, 0], vel[i, 1]
        nu_pow = nu[i].detach() if sss_nu_grad else nu[i]
        # B = S Aᵀ (rows x, y, τ); window seen through A: centre A c, covariance A S Aᵀ
        bx0, bx1 = sxx - vx * sxt, sxy - vy * sxt
        by0, by1 = sxy - vx * syt, syy - vy * syt
        bt0, bt1 = sxt - vx * stt, syt - vy * stt
        A0, A1, A2 = a + bx0 - vx * bt0, b + bx1 - vx * bt1, c + by1 - vy * bt1
        detA = A0 * A2 - A1 * A1
        dx, dy = xy[i, 0] - (cx - vx * ct), xy[i, 1] - (cy - vy * ct)
        ex, ey = (A2 * dx - A1 * dy) / detA, (A0 * dy - A1 * dx) / detA
        base = dx * ex + dy * ey
        G = torch.exp(-(nu_pow + 2) / 2 * torch.log1p(base.clamp(min=0) / nu[i]))
        alpha = opacity[i] * torch.sqrt(det[i] / detA) * G
        alpha = alpha + (alpha.clamp(-0.99, 0.99) - alpha).detach()  # the CUDA backward passes the gradient through the clamp
        use = in_rect & ~done & (detA > 0) & (base >= 0) & ~((alpha > -1 / 255) & (alpha < 1 / 255))
        mn = T * (1 - alpha)
        stop = use & (mn < 1e-4)
        go = use & ~stop
        w = T * alpha
        color = color + torch.where(go[:, None], w[:, None] * colors[i][None, :], 0.0)
        with torch.no_grad():  # moment matching (twin_update)
            qx, qy, qt = bx0 * ex + bx1 * ey, by0 * ex + by1 * ey, bt0 * ex + bt1 * ey
            gx0, gx1 = (bx0 * A2 - bx1 * A1) / detA, (bx1 * A0 - bx0 * A1) / detA
            gy0, gy1 = (by0 * A2 - by1 * A1) / detA, (by1 * A0 - by0 * A1) / detA
            gt0, gt1 = (bt0 * A2 - bt1 * A1) / detA, (bt1 * A0 - bt0 * A1) / detA
            pxt = sxt - (gx0 * bt0 + gx1 * bt1)
            pyt = syt - (gy0 * bt0 + gy1 * bt1)
            ptt = stt - (gt0 * bt0 + gt1 * bt1)
            p00 = gx0 * a + gx1 * b + pxt * vx
            p01 = gx0 * b + gx1 * c + pxt * vy
            p11 = gy0 * b + gy1 * c + pyt * vy
            mns = torch.where(go, mn, torch.ones_like(mn))
            ncx, ncy, nct = -w * qx / mns, -w * qy / mns, -w * qt / mns
            n00 = ((T * sxx - w * (p00 + qx * qx)) / mns - ncx * ncx).clamp(min=1e-9)
            n11 = ((T * syy - w * (p11 + qy * qy)) / mns - ncy * ncy).clamp(min=1e-9)
            ntt = ((T * stt - w * (ptt + qt * qt)) / mns - nct * nct).clamp(min=1e-9)
            n01 = (T * sxy - w * (p01 + qx * qy)) / mns - ncx * ncy
            n0t = (T * sxt - w * (pxt + qx * qt)) / mns - ncx * nct
            n1t = (T * syt - w * (pyt + qy * qt)) / mns - ncy * nct
            lim = 0.999 * torch.sqrt(n00 * n11)
            n01 = torch.maximum(torch.minimum(n01, lim), -lim)
            r = (n11 * n0t * n0t - 2 * n01 * n0t * n1t + n00 * n1t * n1t) / (n00 * n11 - n01 * n01)
            rlim = 0.999 * 0.999 * ntt
            f = torch.where(r > rlim, torch.sqrt(rlim / r.clamp(min=1e-300)), torch.ones_like(r))
            n0t, n1t = n0t * f, n1t * f
            cx, cy, ct = torch.where(go, cx + ncx, cx), torch.where(go, cy + ncy, cy), torch.where(go, ct + nct, ct)
            sxx, sxy, syy = torch.where(go, n00, sxx), torch.where(go, n01, sxy), torch.where(go, n11, syy)
            sxt, syt, stt = torch.where(go, n0t, sxt), torch.where(go, n1t, syt), torch.where(go, ntt, stt)
        T = torch.where(go, mn, T)
        done = done | stop

    color = color + T[:, None] * bg[None, :]
    return color.T.reshape(3, H, W)
