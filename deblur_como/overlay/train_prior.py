"""CoMoGaussian's own train.py plus an external sharp-image prior for the blurry training views.

    PRIOR_DIR=<folder of deblurred training images> PRIOR_WEIGHT=0.5 PRIOR_UNTIL=8000 STOP_AFTER=16000 \
        python train_prior.py <the arguments of train.py>

Their training has no information about sharp images except multi-view consistency. Here every training view also has
a deblurred copy made by a 2D network (tools/nafnet_deblur.py), and the sharp render at the given pose is pulled towards
it by an extra L1 term:

    loss = their loss + (1 - lambda_dssim) * weight(iteration) * L1(sharp render at the given pose, shifted prior image)

    PRIOR_WEIGHT  weight of the term at the start (0 switches the prior off).
    PRIOR_UNTIL   iteration at which the weight has fallen linearly to zero; 0 keeps it constant. A 2D network can
                  invent detail, so the prior is meant to guide the early optimisation and then let go.

Where the deblurred image sits inside the exposure is unknown (we measured that the given pose is not the centre of the
blur), so every training view has a learned 2D shift of its prior image, initialised at zero.

Only training views are used; the sharp test images are never read here. Their train.py is not edited: the extra term
is added by wrapping their l1_loss. As in train_orig_keep_kernel.py the trajectory network is saved with every point
cloud and STOP_AFTER=N ends the run after that save; the learned shifts are saved next to it (prior_shifts.pth).
"""
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import train as como_train
import train_orig_keep_kernel as keep_kernel
from scene import GaussianModel

PRIOR_DIR = os.environ["PRIOR_DIR"]
PRIOR_WEIGHT = float(os.environ.get("PRIOR_WEIGHT", "0.5"))
PRIOR_UNTIL = int(os.environ.get("PRIOR_UNTIL", "0"))
SHIFT_LEARNING_RATE = 0.01  # pixels per Adam step
MAX_TRAIN_VIEWS = 512

original_render = como_train.render
original_l1_loss = como_train.l1_loss
original_update_learning_rate = GaussianModel.update_learning_rate
original_scene_save = keep_kernel.original_scene_save


class PriorState:
    """Everything the extra term needs between the calls of one training iteration."""

    def __init__(self):
        self.iteration = 0
        self.sharp_render = None   # render at the given pose of the current iteration
        self.camera = None         # its training camera
        self.prior_images = {}     # image name -> (1, 3, H, W) tensor
        self.shifts = torch.nn.Parameter(torch.zeros(MAX_TRAIN_VIEWS, 2, device="cuda"))
        self.shift_optimizer = torch.optim.Adam([self.shifts], lr=SHIFT_LEARNING_RATE)


state = PriorState()


def prior_weight(iteration):
    """Weight of the prior term: constant, or falling linearly to zero at PRIOR_UNTIL."""
    if PRIOR_UNTIL == 0:
        return PRIOR_WEIGHT
    return PRIOR_WEIGHT * max(0.0, 1.0 - iteration / PRIOR_UNTIL)


def prior_image_of(camera):
    """The deblurred copy of a training view, loaded once."""
    if camera.image_name not in state.prior_images:
        bgr = cv2.imread(os.path.join(PRIOR_DIR, camera.image_name + ".png"), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        state.prior_images[camera.image_name] = torch.from_numpy(rgb).permute(2, 0, 1)[None].cuda()
    return state.prior_images[camera.image_name]


def shifted(image, shift_in_pixels):
    """The image translated by a sub-pixel shift (x to the right, y down), differentiable in the shift."""
    height, width = image.shape[-2:]
    translation = torch.stack([-2.0 * shift_in_pixels[0] / width, -2.0 * shift_in_pixels[1] / height])
    affine = torch.cat([torch.eye(2, device=image.device), translation[:, None]], dim=1)[None]
    grid = F.affine_grid(affine, list(image.shape), align_corners=False)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)


def start_iteration(self, iteration):
    """update_learning_rate is the first call of every training iteration: apply and reset the shift gradients."""
    state.shift_optimizer.step()
    state.shift_optimizer.zero_grad()
    state.iteration = iteration
    state.sharp_render = None
    return original_update_learning_rate(self, iteration)


def render_and_remember_sharp(camera, *args, **kwargs):
    """Their render; the first render of an iteration with gradients is the sharp render at the given pose."""
    package = original_render(camera, *args, **kwargs)
    if torch.is_grad_enabled() and state.sharp_render is None:
        state.sharp_render = package["render"]
        state.camera = camera
    return package


def l1_loss_with_prior(image, target):
    """Their L1 term plus the prior term of the current training iteration."""
    loss = original_l1_loss(image, target)
    weight = prior_weight(state.iteration)
    if not torch.is_grad_enabled() or state.sharp_render is None or weight == 0.0:
        return loss
    prior = shifted(prior_image_of(state.camera), state.shifts[state.camera.uid])[0]
    return loss + weight * original_l1_loss(state.sharp_render, prior)


def save_scene_and_shifts(self, iteration):
    """Their save, plus the learned shifts of the prior images."""
    original_scene_save(self, iteration)
    shift_path = os.path.join(self.model_path, "point_cloud", f"iteration_{iteration}", "prior_shifts.pth")
    torch.save(state.shifts.detach().cpu(), shift_path)


if __name__ == "__main__":
    como_train.render = render_and_remember_sharp
    como_train.l1_loss = l1_loss_with_prior
    GaussianModel.update_learning_rate = start_iteration
    keep_kernel.original_scene_save = save_scene_and_shifts
    print(f"PRIOR: images from {PRIOR_DIR}, weight {PRIOR_WEIGHT}, falling to zero at {PRIOR_UNTIL} (0 = constant)")
    keep_kernel.main()
