"""Training from blurry images with an UNKNOWN camera motion per image (the deblurring benchmarks), train.py unchanged.

Per training image two small camera-space pose offsets (start and end of the exposure; rotation vector + translation)
are learned jointly with the scene (by default one offset d per image, start = -d, end = +d, so the mid-exposure pose
stays at the dataset pose; POSE_FREE=1 frees both ends, which let the scene drift away from the test poses in the first
run). The pose at exposure time s in [0, 1] is the linear blend of the two; the offset
is applied to the primitives (positions and rotations) so that ordinary autograd reaches the pose parameters.
Image-formation model (ARM):
  ms<N>   mean of N sharp renders along the motion (N = 1: no blur model; this is the BAD-Gaussians construction)
  tw      ONE pass at the mid pose with the temporal transmittance window; per-primitive screen velocity =
          projection at the end pose minus projection at the start pose (needs the ext_twindow rasterizer build)
Test views are rendered sharp at their dataset poses.

    ARM=ms5 HOLD=8 python scripts/deblur_train.py -s <scene> -m <out> --config <cfg.json> --eval [--images images_1]
"""
import math
import os
import random
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import scene as scene_mod  # noqa: E402
import scene.dataset_readers as readers  # noqa: E402
import t_renderer  # noqa: E402
import utils.general_utils as g  # noqa: E402

ARM = os.environ["ARM"]
HOLD = int(os.environ.get("HOLD", "8"))
ITERS = int(os.environ.get("POSE_ITERS", "30000"))
LR0, LR1 = float(os.environ.get("POSE_LR", "1e-3")), 1e-5
SYM = os.environ.get("POSE_FREE", "") != "1"
POSE_K = int(os.environ.get("POSE_K", "2"))  # control offsets per image (free poses only); 4 = cubic Bezier
GAMMA = os.environ.get("GAMMA", "") == "1"
POSE_NET = os.environ.get("POSE_NET", "") == "1"
PIXW = os.environ.get("PIX_W", "") == "1"  # learned per-pixel weights over the passes (shallow CNN, softmax), as CoMoGaussian / CRiM-GS, instead of the plain mean
ANCHOR = os.environ.get("POSE_ANCHOR", "") == "1"  # with POSE_FREE=1: K control offsets, mid point pinned to the dataset pose
assert not (SYM and POSE_K != 2) and not (ANCHOR and SYM)
TW_PX, TW_MAX = float(os.environ.get("TW_PX", "5")), int(os.environ.get("TW_MAX", "8"))
_safe_state, _cam_list, _render, _colmap = g.safe_state, scene_mod.cameraList_from_camInfos, t_renderer.render, readers.sceneLoadTypeCallbacks["Colmap"]
S = {"calls": 0, "xi": None, "opt": None, "step": 0, "radius": 1.0, "pending": False}


class Moved:
    """The model with every primitive moved by a rigid world transform (rotation quaternion q, matrix R, translation t)."""

    def __init__(self, pc, q, R, t):
        object.__setattr__(self, "_pc", pc)
        object.__setattr__(self, "_m", (q, R, t))

    def __getattr__(self, k):
        return getattr(self._pc, k)

    @property
    def get_xyz(self):
        q, R, t = self._m
        return self._pc.get_xyz @ R.T + t

    @property
    def get_rotation(self):
        q, R, t = self._m
        r = self._pc.get_rotation
        w1, x1, y1, z1 = q
        w2, x2, y2, z2 = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
        return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def world_transform(cam, xi):
    """Camera-space offset xi = (rotation vector, translation / scene radius), p_cam' = R(w) p_cam + t, as a world transform."""
    Vc = cam.world_view_transform.T
    Rc, tc = Vc[:3, :3], Vc[:3, 3]
    w, td = xi[:3], xi[3:] * S["radius"]
    th = torch.sqrt((w * w).sum() + 1e-20)
    n = w / th
    qc = torch.cat([torch.cos(th / 2)[None], torch.sin(th / 2) * n])  # camera-space rotation
    a, b, c, d = qc
    Rd = torch.stack([torch.stack([1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)]),
                      torch.stack([2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)]),
                      torch.stack([2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)])])
    R = Rc.T @ Rd @ Rc
    t = Rc.T @ (Rd @ tc + td - tc)
    q = torch.cat([qc[:1], Rc.T @ qc[1:]])  # same rotation about the axis expressed in world coordinates
    return q, R, t


def moved(cam, pc, xi):
    return Moved(pc, *world_transform(cam, xi))


def pix(cam, xyz):
    h = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ cam.full_proj_transform
    w = 1.0 / (h[:, 3:4] + 1e-7)
    return torch.cat([((h[:, 0:1] * w + 1.0) * cam.image_width - 1.0) * 0.5, ((h[:, 1:2] * w + 1.0) * cam.image_height - 1.0) * 0.5], 1)


def curve(xi, s):
    """Camera offset at exposure time s in [0, 1]: Bezier curve through the K control offsets of the image (K = 2: a line)."""
    K = xi.shape[0]
    return sum(math.comb(K - 1, k) * (1 - s) ** (K - 1 - k) * s ** k * xi[k] for k in range(K))


def blend(imgs):
    """Mean of the passes, or (PIX_W=1) a per-pixel softmax-weighted sum: one shared shallow CNN sees each pass, the mean of
    all passes and the pass time (inputs detached) and gives that pass's logit map; zero-initialised = the plain mean."""
    n = len(imgs)
    if not PIXW or n == 1:
        return sum(imgs) / n
    mean = (sum(imgs) / n).detach()
    x = torch.stack([torch.cat([im.detach(), mean, torch.full_like(mean[:1], (i + 0.5) / n)]) for i, im in enumerate(imgs)])
    w = torch.softmax(S["wnet"](x), 0)  # (n, 1, H, W)
    return (w * torch.stack(imgs)).sum(0)


def form(cam, pc, pipe, bg, xi):
    if ARM.startswith("ms"):
        n = int(ARM[2:])
        imgs, pkg = [], None
        for i in range(n):
            s = i / (n - 1) if n > 1 else 0.5
            pkg = _render(cam, moved(cam, pc, curve(xi, s)), pipe, bg)
            imgs.append(pkg["render"])
        pkg["render"] = blend(imgs)
        return pkg
    assert ARM.startswith("tw"), ARM
    from types import SimpleNamespace
    p = SimpleNamespace(**{k: getattr(pipe, k) for k in dir(pipe) if not k.startswith("_")})
    p.mip_twindow, p.mip_window, p.mip_kernel_size = True, 0, 0.0
    if ARM == "twa":  # adaptive: as many windows as keep the blur per window at or below TW_PX pixels (median over primitives)
        with torch.no_grad():  # path length along the curve, measured on 8 chords
            pts = [pix(cam, moved(cam, pc, curve(xi, j / 8)).get_xyz) for j in range(9)]
            med = sum((pts[j + 1] - pts[j]).norm(dim=1) for j in range(8)).median().item()
        n = int(min(TW_MAX, max(1, math.ceil(med / TW_PX))))
        S["npass"] = S.get("npass", 0) + n
        S["ncall"] = S.get("ncall", 0) + 1
        if S["ncall"] % 5000 == 0:
            print(f"DEBLUR: twa mean passes so far {S['npass'] / S['ncall']:.2f} (this view: {med:.1f} px -> {n})", flush=True)
    else:
        n = int(ARM[2:] or 1)  # tw<N>: the exposure cut into N equal parts, one temporal window each (N passes)
    imgs, pkg = [], None
    for i in range(n):
        a, b = curve(xi, i / n), curve(xi, (i + 1) / n)
        v = pix(cam, moved(cam, pc, b).get_xyz) - pix(cam, moved(cam, pc, a).get_xyz)
        pkg = _render(cam, moved(cam, pc, curve(xi, (i + 0.5) / n)), p, bg, velocities2D=v)
        imgs.append(pkg["render"])
    pkg["render"] = blend(imgs)
    return pkg


def _cams(cam_infos, resolution_scale, args):
    out = _cam_list(cam_infos, resolution_scale, args)
    S["calls"] += 1
    if S["calls"] == 1:  # scene/__init__.py builds the training cameras first
        for i, c in enumerate(out):
            c.blur_id = i
        S["names"] = [c.image_name for c in out]  # order of the learned poses (the scene shuffles the cameras)
        C = torch.stack([c.camera_center for c in out])
        S["radius"] = (C - C.mean(0)).norm(dim=1).max().item()
        S["xi"] = torch.nn.Parameter(1e-4 * torch.randn(len(out), POSE_K, 6, device="cuda"))
        if POSE_NET:  # trajectory from a small network on a per-image embedding (as CoMoGaussian's MLP estimator) instead of free control offsets
            S["emb"] = torch.nn.Embedding(len(out), 64).cuda()
            S["net"] = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, POSE_K * 6)).cuda()
            torch.nn.init.uniform_(S["net"][-1].weight, -1e-5, 1e-5)
            torch.nn.init.zeros_(S["net"][-1].bias)
            S["opt"] = torch.optim.Adam(list(S["emb"].parameters()) + list(S["net"].parameters()), lr=LR0)
        else:
            S["opt"] = torch.optim.Adam([S["xi"]], lr=LR0)
        if PIXW:
            C2 = torch.nn.Conv2d
            S["wnet"] = torch.nn.Sequential(C2(7, 32, 5, padding=2), torch.nn.ReLU(), C2(32, 32, 5, padding=2), torch.nn.ReLU(), C2(32, 1, 5, padding=2)).cuda()
            torch.nn.init.zeros_(S["wnet"][-1].weight)
            torch.nn.init.zeros_(S["wnet"][-1].bias)
            S["opt"].add_param_group({"params": list(S["wnet"].parameters()), "lr": LR0})
        print(f"DEBLUR: {len(out)} training views, arm {ARM}, hold {HOLD}, camera radius {S['radius']:.3f}", flush=True)
        with torch.no_grad():  # the primitive transform must equal moving the camera
            pass
    return out


def _tone(pkg):
    """GAMMA=1: the scene holds LINEAR radiance and the image is gamma-encoded after the exposure average (blur happens in
    linear light; Deblur-NeRF synthetic images were averaged in linear space, then gamma 2.2)."""
    if GAMMA:
        pkg["render"] = pkg["render"].clamp_min(1e-6) ** (1 / 2.2)
    return pkg


def _render_arm(cam, pc, pipe, bg, *a, **k):
    if getattr(cam, "blur_id", None) is None or not torch.is_grad_enabled() or ARM == "ms1":
        return _tone(_render(cam, pc, pipe, bg, *a, **k))
    if S["pending"]:
        S["opt"].step()
        S["opt"].zero_grad(set_to_none=True)
    S["pending"] = True
    S["step"] += 1
    for gp in S["opt"].param_groups:
        gp["lr"] = LR0 * (LR1 / LR0) ** min(S["step"] / ITERS, 1.0)
    if POSE_NET:
        xi = S["net"](S["emb"].weight[cam.blur_id]).view(POSE_K, 6)
        if S["step"] % 1000 == 0:
            with torch.no_grad():
                S["xi"].data.copy_(S["net"](S["emb"].weight).view(-1, POSE_K, 6))  # for the log line and blur_poses.pt
    else:
        xi = S["xi"][cam.blur_id]
    if ANCHOR:  # curve shifted so that its mid-exposure point is the dataset pose (protocol of CoMoGaussian / CRiM-GS: test views scored at the given poses)
        xi = xi - curve(xi, 0.5)
    elif SYM:  # offsets symmetric about the dataset pose: the mid-exposure pose stays where COLMAP put it (no drift of the scene)
        xi = torch.stack([-xi[0], xi[0]])
    if S["step"] % 5000 == 0 or S["step"] == 1:
        with torch.no_grad():
            d = (pix(cam, moved(cam, pc, xi[-1]).get_xyz) - pix(cam, moved(cam, pc, xi[0]).get_xyz)).norm(dim=1)
            print(f"DEBLUR: step {S['step']} view {cam.blur_id} median blur length {d.median().item():.2f} px, "
                  f"mean |rotation| {S['xi'][:, :, :3].norm(dim=2).mean().item():.5f} rad, mean |translation| {S['xi'][:, :, 3:].norm(dim=2).mean().item() * S['radius']:.5f}", flush=True)
    if S["step"] % 1000 == 0 and S.get("out"):
        torch.save(S["xi"].detach().cpu(), os.path.join(S["out"], "blur_poses.pt"))
        with open(os.path.join(S["out"], "blur_pose_names.txt"), "w") as f:
            f.write("\n".join(S["names"]))
    return _tone(form(cam, pc, pipe, bg, xi))


def _colmap_hold(path, images, eval, **k):
    return _colmap(path, images, eval, llffhold=HOLD, **k)


def _seeded(silent):
    _safe_state(silent)
    s = int(os.environ.get("SEED", "0"))
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


if "-m" in sys.argv:
    S["out"] = sys.argv[sys.argv.index("-m") + 1]
    os.makedirs(S["out"], exist_ok=True)
g.safe_state = _seeded
readers.sceneLoadTypeCallbacks["Colmap"] = _colmap_hold
scene_mod.cameraList_from_camInfos = _cams
t_renderer.render = _render_arm
if os.environ.get("SELFTEST"):
    pass
runpy.run_path("train.py", run_name="__main__")
