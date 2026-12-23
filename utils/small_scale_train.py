"""Small-scale training iterations for Mip-SSS (off by default).

With probability `small_scale_prob` a training iteration renders the chosen training view at 1/2, 1/4 or
1/8 of its size with the in-pixel windows and compares it with the training image, area-downsampled to
that size. No data beyond the training images is used. The model then sees, during training, the kind
of image it is asked for in the zoom-out test.
"""

import copy
import random

import torch.nn.functional as F

from scene.cameras import Camera

SMALL_SCALES = [2, 4, 8]


def small_scale_pipe(pipe, window):
    """Copy of the render settings with `window` in-pixel windows."""
    scaled_pipe = copy.copy(pipe)
    scaled_pipe.mip_window = window
    return scaled_pipe


def downsampled_view(camera, scale):
    """The same camera (pose and field of view) at 1/scale of its size, with the downsampled image."""
    image = camera.original_image.cuda()
    height = round(image.shape[1] / scale)
    width = round(image.shape[2] / scale)
    target = F.interpolate(image[None], size=(height, width), mode="area")[0]
    return Camera(colmap_id=camera.colmap_id, R=camera.R, T=camera.T, FoVx=camera.FoVx, FoVy=camera.FoVy,
                  image=target, gt_alpha_mask=None, image_name=camera.image_name, uid=camera.uid,
                  data_device="cuda")


def maybe_small_scale(camera, pipe, opt, max_scale):
    """Return (camera, pipe) of this iteration: the given ones, or a small-scale version of them.

    Called only when opt.small_scale_prob > 0, so a run with the option off draws no random numbers here.
    """
    if random.random() >= opt.small_scale_prob:
        return camera, pipe
    scales = [scale for scale in SMALL_SCALES if scale <= max_scale]
    scale = random.choice(scales)
    return downsampled_view(camera, scale), small_scale_pipe(pipe, opt.small_scale_window)
