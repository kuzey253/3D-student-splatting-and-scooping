"""Zoom-in training: run sss/train.py unchanged on LOW-resolution training images (run from the SSS root).

  TRAIN_DOWN=<f>   training images = the full-resolution training images (composited on the background), box-downsampled
                   by f (the correctly composited low-resolution image; the official multi-scale low levels are
                   RGBA-downsampled first, which darkens edges). Test cameras are untouched.
  SS_TRAIN=1       exact pixel-area forward model: every training render is made at f times the training resolution and
                   box-downsampled by f before the loss (the "sub-pixel constraint" of SRGS, arXiv 2404.10318).
  DECIMATE=1       (with SS_TRAIN=1) no pixel averaging: the training image keeps ONE full-resolution pixel per f x f
                   block and the full-resolution render is sampled at the same pixels. Same number of measurements as
                   the box-downsampled image, but without the blur; the point-sampled forward model is exact for it.
  EDGE_W=<w>       (with SS_TRAIN=1) edge-sharpness term: w x mean over the FULL-resolution pixels of 4 a (1 - a), where
                   a = coverage alpha of the high-resolution render (second render with black colours). Low-resolution
                   pixels cannot tell a sharp edge from a soft one; this term prefers the sharp one. Active from
                   training step EDGE_FROM (default 7000, the end of burn-in).
  VIEW_STEP=<k>    keep every k-th training view only (needs TRAIN_DOWN > 1)
  SEED=<int>       seed after safe_state (train.py hard-codes 0)
  INIT_PTS=<n>     keep only the first n of the 100,000 random initial points (cap_max below 100,000 does not remove
                   components by itself: the model starts with 100,000 and is never pruned)

    TRAIN_DOWN=8 SS_TRAIN=1 python scripts/zoomin_train.py -s <scene> -m <out> --config <cfg.json> --eval --data_device cpu
"""
import os
import random
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
import scene as scene_mod  # noqa: E402
import t_renderer  # noqa: E402
import utils.general_utils as g  # noqa: E402
import utils.loss_utils as lu  # noqa: E402
from scene.cameras import Camera  # noqa: E402
from utils.general_utils import PILtoTorch  # noqa: E402

DOWN = int(os.environ.get("TRAIN_DOWN", "1"))
SS = os.environ.get("SS_TRAIN", "") == "1"
DECIMATE = os.environ.get("DECIMATE", "") == "1"
assert not DECIMATE or SS, "DECIMATE needs SS_TRAIN=1"


def _down(x):
    return x[:, DOWN // 2::DOWN, DOWN // 2::DOWN].contiguous() if DECIMATE else F.avg_pool2d(x[None], DOWN)[0]
_safe_state = g.safe_state
_cam_list = scene_mod.cameraList_from_camInfos
_render = t_renderer.render


def _seeded(silent):
    _safe_state(silent)
    s = int(os.environ.get("SEED", "0"))
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _cams(cam_infos, resolution_scale, args):
    if DOWN == 1 or not cam_infos or "train" not in str(cam_infos[0].image_path):
        return _cam_list(cam_infos, resolution_scale, args)
    out = []
    cam_infos = cam_infos[::int(os.environ.get("VIEW_STEP", "1"))]
    for i, c in enumerate(cam_infos):
        full = PILtoTorch(c.image, c.image.size)[:3]
        assert full.shape[1] % DOWN == 0 and full.shape[2] % DOWN == 0, full.shape
        cam = Camera(colmap_id=c.uid, R=c.R, T=c.T, FoVx=c.FovX, FoVy=c.FovY, image=_down(full),
                     gt_alpha_mask=None, image_name=c.image_name, uid=i, data_device=args.data_device)
        cam.zoomin_train = True
        out.append(cam)
    print(f"ZOOMIN: {len(out)} training cameras at {out[0].image_width} x {out[0].image_height} ({'decimated' if DECIMATE else 'box-downsampled'} by {DOWN}), "
          f"exact area model {'on' if SS else 'off'}", flush=True)
    return out


def _render_ss(cam, pc, pipe, bg, *a, **k):
    if not (SS and getattr(cam, "zoomin_train", False)):
        return _render(cam, pc, pipe, bg, *a, **k)
    hi = SimpleNamespace(**vars(cam))
    hi.image_width, hi.image_height = cam.image_width * DOWN, cam.image_height * DOWN
    pkg = _render(hi, pc, pipe, bg, *a, **k)
    pkg["render"] = _down(pkg["render"])
    if EDGE_W > 0 and torch.is_grad_enabled():
        _STEP[0] += 1
        if _STEP[0] >= EDGE_FROM:
            al = 1.0 - _render(hi, pc, pipe, torch.ones(3, device="cuda"), override_color=torch.zeros_like(pc.get_xyz))["render"][0]
            al = al.clamp(0, 1)
            reg = (4.0 * al * (1.0 - al)).mean()
            _STASH.append(EDGE_W / 0.8 * reg)  # train.py multiplies the L1 term by 1 - lambda_dssim = 0.8
            if _STEP[0] == EDGE_FROM or _STEP[0] % 5000 == 0:
                print(f"ZOOMIN: step {_STEP[0]} edge term {reg.item():.5f}", flush=True)
    return pkg


EDGE_W = float(os.environ.get("EDGE_W", "0"))
EDGE_FROM = int(os.environ.get("EDGE_FROM", "7000"))
_STEP, _STASH = [0], []
_l1 = lu.l1_loss


def _l1_plus(x, y):
    out = _l1(x, y)
    return out + _STASH.pop() if _STASH and torch.is_grad_enabled() else out


INIT = int(os.environ.get("INIT_PTS", "0"))
if INIT:
    from scene.nt_model import NTModel  # noqa: E402
    _create = NTModel.create_from_pcd

    def _create_sub(self, pcd, *a, **k):
        pcd = pcd._replace(points=pcd.points[:INIT], colors=pcd.colors[:INIT], normals=pcd.normals[:INIT])
        print(f"ZOOMIN: initial points cut to {pcd.points.shape[0]}", flush=True)
        return _create(self, pcd, *a, **k)

    NTModel.create_from_pcd = _create_sub

g.safe_state = _seeded
scene_mod.cameraList_from_camInfos = _cams
t_renderer.render = _render_ss
if EDGE_W > 0:
    assert SS, "EDGE_W needs SS_TRAIN=1"
    lu.l1_loss = _l1_plus
runpy.run_path("train.py", run_name="__main__")
