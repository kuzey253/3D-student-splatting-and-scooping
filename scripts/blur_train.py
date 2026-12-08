"""Training from motion-blurred images with a known blur (controlled test), train.py itself unchanged.

World: a trained full-resolution model (TEACHER) is the scene. Each full-resolution training view is blurred by a
sensor shift of BLUR_LEN pixels during the exposure, along image x for even views and along y for odd views; across
the blur the pixel is a 1 px box. Blurry GT = mean of 32 shifts x 4 cross offsets of sharp teacher renders. A student
is trained from scratch on the blurry images with one of these image-formation models (ARM):
  ms<N>   mean of N sharp point renders along the shift (N = 1: no blur model), random cross offset per sample
  w1, w2  ONE pass with the in-pixel transmittance window(s): the camera gets pixels BLUR_LEN px long along the blur,
          so the Gaussian-moment window covers shift x pixel box; w2 = two windows along the blur
  smear   ONE pass, per-primitive integration over the same footprint (2D filter, variance 1/12 of the long pixel),
          then ordinary scalar compositing (the RoMo-GS / Mip-filter construction with a Gaussian footprint)
The one-pass arms render every BLUR_LEN-th column (row) with a random phase per iteration and are compared with the
same columns (rows) of the blurry GT. All arms have the teacher as an exact solution up to their model error.

    TEACHER=<model dir> ARM=w1 BLUR_LEN=8 python scripts/blur_train.py -s <scene> -m <out> --config <cfg.json> --eval --data_device cpu
"""
import os
import random
import runpy
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import scene as scene_mod  # noqa: E402
import t_renderer  # noqa: E402
import utils.general_utils as g  # noqa: E402
from scene.cameras import Camera  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from utils.general_utils import PILtoTorch  # noqa: E402

ARM = os.environ["ARM"]
L = int(os.environ.get("BLUR_LEN", "8"))
TEACHER = Path(os.environ["TEACHER"])
N_GT, CROSS = 32, (-0.375, -0.125, 0.125, 0.375)
_safe_state, _cam_list, _render = g.safe_state, scene_mod.cameraList_from_camInfos, t_renderer.render
WHITE = None


def PIPE(kernel=0.0, window=0):
    return SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_kernel_size=kernel, mip_filter_3d=False,
                           mip_filter_3d_variance=0.2, mip_option_b=False, mip_exact_nu_grad=False, mip_window=window)


def shifted(cam, dx=0.0, dy=0.0, long_axis=None):
    """Camera whose pixel (i, j) looks at (j + dx, i + dy) of cam's pixel grid. long_axis 0 / 1: pixels L px long in x / y."""
    W, H = cam.image_width, cam.image_height
    P = cam.full_proj_transform.clone()
    P[:, 0] = P[:, 0] - (2.0 * dx / W) * P[:, 3]
    P[:, 1] = P[:, 1] - (2.0 * dy / H) * P[:, 3]
    return SimpleNamespace(FoVx=cam.FoVx, FoVy=cam.FoVy, image_height=H // L if long_axis == 1 else H, image_width=W // L if long_axis == 0 else W,
                           world_view_transform=cam.world_view_transform, full_proj_transform=P, camera_center=cam.camera_center)


def sh2(ax, along, cross):
    return (along, cross) if ax == 0 else (cross, along)


def form(cam, pc, arm, bg, phase=0, rand=True):
    """Blurry image of camera cam under image-formation model arm. One-pass arms return every L-th column / row."""
    ax = cam.blur_axis
    if arm.startswith("ms"):
        n = int(arm[2:])
        out, pkg = 0.0, None
        for i in range(n):
            u = ((i + 0.5) / n - 0.5) * L if n > 1 else 0.0
            c = (random.random() - 0.5) if rand else 0.0
            pkg = _render(shifted(cam, *sh2(ax, u, c)), pc, PIPE(), bg)
            out = out + pkg["render"] / n
        pkg["render"] = out
        return pkg
    d = phase - (L - 1) / 2.0  # long pixel j is centred on column L j + phase
    lo = shifted(cam, *sh2(ax, d, 0.0), long_axis=ax)
    return _render(lo, pc, PIPE(kernel=1.0 / 12.0) if arm == "smear" else PIPE(window=int(arm[1:])), bg)


def pick(img, ax, phase):
    return img[:, :, phase::L] if ax == 0 else img[:, phase::L, :]


def psnr(a, b):
    return -10.0 * torch.log10(((a - b) ** 2).mean()).item()


def _cams(cam_infos, resolution_scale, args):
    global WHITE
    if not cam_infos or "train" not in str(cam_infos[0].image_path):
        return _cam_list(cam_infos, resolution_scale, args)
    WHITE = torch.ones(3, device="cuda")
    cfg = eval((TEACHER / "cfg_args").read_text())
    teacher = NTModel(cfg.sh_degree, cfg.nu_degree)
    teacher.load_ply(str(TEACHER / "point_cloud" / "iteration_30000" / "point_cloud.ply"))
    teacher.active_sh_degree = cfg.sh_degree
    infos = sorted([c for c in cam_infos if c.image.size[0] == 800], key=lambda c: c.image_name)
    out, acc = [], {}
    with torch.no_grad():
        for i, c in enumerate(infos):
            cam = Camera(colmap_id=c.uid, R=c.R, T=c.T, FoVx=c.FovX, FoVy=c.FovY, image=PILtoTorch(c.image, c.image.size)[:3],
                         gt_alpha_mask=None, image_name=c.image_name, uid=i, data_device="cuda")
            cam.blur_axis = i % 2
            b = 0.0
            for k in range(N_GT):
                for cr in CROSS:
                    b = b + _render(shifted(cam, *sh2(cam.blur_axis, ((k + 0.5) / N_GT - 0.5) * L, cr)), teacher, PIPE(), WHITE)["render"].clamp(0, 1)
            cam.blur_gt = (b / (N_GT * len(CROSS))).half()
            cam.original_image = cam.blur_gt.float()
            if i == 0:  # sign check of the shift: a shift by one pixel is the image moved by one pixel
                a0 = _render(cam, teacher, PIPE(), WHITE)["render"]
                a1 = _render(shifted(cam, 1.0, 0.0), teacher, PIPE(), WHITE)["render"]
                a2 = _render(shifted(cam, 0.0, 1.0), teacher, PIPE(), WHITE)["render"]
                print(f"BLUR: shift check PSNR x {psnr(a1[:, :, :-1], a0[:, :, 1:]):.1f} dB, y {psnr(a2[:, :-1, :], a0[:, 1:, :]):.1f} dB "
                      f"(wrong sign: {psnr(a1[:, :, 1:], a0[:, :, :-1]):.1f})", flush=True)
            if i < 8:  # how well each image-formation model reproduces the blurry GT when given the true scene
                gt = cam.blur_gt.float()
                for arm in ("ms1", "ms2", "ms3", "ms4", "ms8", "smear", "w1", "w2"):
                    if arm.startswith("ms"):
                        v = psnr(form(cam, teacher, arm, WHITE, rand=False)["render"].clamp(0, 1), gt)
                    else:
                        v = sum(psnr(form(cam, teacher, arm, WHITE, phase=p)["render"].clamp(0, 1), pick(gt, cam.blur_axis, p)) for p in (0, 3, 6)) / 3
                    acc.setdefault(arm, []).append(v)
            out.append(cam)
    print("BLUR: forward-model PSNR vs blurry GT (teacher, 8 views): " + ", ".join(f"{k} {sum(v) / len(v):.2f}" for k, v in acc.items()), flush=True)
    print(f"BLUR: {len(out)} training views, blur {L} px, arm {ARM}", flush=True)
    del teacher
    torch.cuda.empty_cache()
    return out


def _render_arm(cam, pc, pipe, bg, *a, **k):
    if getattr(cam, "blur_axis", None) is None:
        return _render(cam, pc, pipe, bg, *a, **k)
    if not torch.is_grad_enabled():  # train.py's own evaluation: sharp render against the full blurry image
        cam.original_image = cam.blur_gt.float()
        return _render(cam, pc, pipe, bg, *a, **k)
    if ARM.startswith("ms"):
        cam.original_image = cam.blur_gt.float()
        return form(cam, pc, ARM, bg)
    phase = random.randrange(L)
    cam.original_image = pick(cam.blur_gt, cam.blur_axis, phase).float().contiguous()
    return form(cam, pc, ARM, bg, phase=phase)


def _seeded(silent):
    _safe_state(silent)
    s = int(os.environ.get("SEED", "0"))
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


g.safe_state = _seeded
scene_mod.cameraList_from_camInfos = _cams
t_renderer.render = _render_arm
runpy.run_path("train.py", run_name="__main__")
