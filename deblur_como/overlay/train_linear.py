"""CoMoGaussian's own train.py with the exposure averaged in linear light.

    STOP_AFTER=16000 python train_linear.py <the arguments of train.py>

A camera adds up light, and the benchmark's synthetic blur was averaged in linear light before the
display curve was applied. Their training averages the display-encoded renders instead:

    theirs : composite = sum_k w_k * I_k
    here   : composite = encode( sum_k w_k * decode(I_k) ),   decode(x) = x ** 2.2,  encode(y) = y ** (1 / 2.2)

The scene still stores display-encoded colours, so a plain render at a test pose is scored exactly as
in their code. This is a DIAGNOSTIC of how much of their missing detail comes from the image-formation
mismatch, not a proposed method.

Their train.py is not edited. Every render made with gradients is decoded by a wrapper around the
render function, their mixing code then runs unchanged on linear images, and wrappers around l1_loss
and ssim encode the composite before it is compared with the blurry image. Before the trajectory
warm-up ends the two steps cancel. As in train_orig_keep_kernel.py the trajectory network is saved
with every point cloud and STOP_AFTER=N ends the run.
"""
import torch

import train as como_train
import train_orig_keep_kernel as keep_kernel

GAMMA = 2.2
FLOOR = 1e-4

original_render = como_train.render
original_l1_loss = como_train.l1_loss
original_ssim = como_train.ssim


def decode(image):
    """Display-encoded colour to linear light."""
    return image.clamp_min(FLOOR) ** GAMMA


def encode(image):
    """Linear light to display-encoded colour."""
    return image.clamp_min(FLOOR ** GAMMA) ** (1.0 / GAMMA)


def render_linear(camera, *args, **kwargs):
    """Their render; during training (gradients on) the image is handed on in linear light."""
    package = original_render(camera, *args, **kwargs)
    if not torch.is_grad_enabled():
        return package
    package = dict(package)
    package["render"] = decode(package["render"])
    return package


def l1_loss_encoded(image, target):
    if torch.is_grad_enabled():
        image = encode(image)
    return original_l1_loss(image, target)


def ssim_encoded(image, target, *args, **kwargs):
    if torch.is_grad_enabled():
        image = encode(image)
    return original_ssim(image, target, *args, **kwargs)


if __name__ == "__main__":
    como_train.render = render_linear
    como_train.l1_loss = l1_loss_encoded
    como_train.ssim = ssim_encoded
    print(f"LINEAR: exposure averaged in linear light (gamma {GAMMA})")
    keep_kernel.main()
