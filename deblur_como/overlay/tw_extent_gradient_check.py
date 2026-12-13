"""Does the window's velocity gradient find the right blur LENGTH?

    python tw_extent_gradient_check.py -m <model dir> [--iteration N]

Window-trained scenes come out blurrier than the original ones. One way to get that: the
optimiser settles on blur that is too short, and the scene keeps the rest of the blur.
The blur length is learned through the gradient on the per-Gaussian screen velocities,
which treats the window state as a constant (stop-gradient), so it is not exact.

Test: the target is the true blur of a known camera translation (mean of many plain
renders). The model is rendered with ONE window whose velocities are the true ones times
a scale s. For several s the script prints
    loss(s)      : squared error against the target (its minimum should be at s = 1)
    dloss/ds     : what autograd reports through the velocities
    numeric      : the same derivative from finite differences of loss(s)
and the s where the autograd derivative crosses zero. If that is below 1, training
shortens the blur.
"""
from argparse import ArgumentParser

import numpy as np
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from gaussian_renderer.twindow import render_tw, screen_velocity
from scene import Scene, GaussianModel
from scene.cameras import Camera

SCALES = (0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4)
BLUR_SIZES_PX = (8.0, 20.0)
REFERENCE_RENDERS = 129
FINITE_DIFFERENCE_STEP = 0.01
MIN_VALID_DEPTH = 1e-3


def translated_camera(camera, offset):
    """Copy of the camera, moved by `offset` in camera space (scene units)."""
    return Camera(
        colmap_id=camera.colmap_id,
        R=torch.as_tensor(camera.R, dtype=torch.float32, device="cuda"),
        T=torch.as_tensor(camera.T, dtype=torch.float32, device="cuda") + offset,
        FoVx=camera.FoVx,
        FoVy=camera.FoVy,
        image=camera.image,
        gt_alpha_mask=camera.gt_alpha_mask,
        image_name=camera.image_name,
        uid=camera.uid,
        data_device=camera.data_device,
    )


def zero_crossing(scales, values):
    """Scale where the values change sign, by linear interpolation between neighbours."""
    for left in range(len(scales) - 1):
        a, b = values[left], values[left + 1]
        if a == 0.0 or a * b < 0.0:
            return scales[left] + (scales[left + 1] - scales[left]) * a / (a - b)
    return float("nan")


def main():
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    background = torch.zeros(3, device="cuda")
    camera = scene.getTestCameras()[2]

    def plain(cam):
        return render(cam, gaussians, pipeline, background, kernel_size=dataset.kernel_size)

    with torch.no_grad():
        depth = plain(camera)["depth"].squeeze()
        median_depth = depth[depth > MIN_VALID_DEPTH].median().item()

    for blur_px in BLUR_SIZES_PX:
        step = float(blur_px * median_depth / camera.focal_x)
        motion = torch.tensor([step, 0.3 * step, 0.0], dtype=torch.float32, device="cuda")
        with torch.no_grad():
            target = 0.0
            for sample in range(REFERENCE_RENDERS):
                time = sample / (REFERENCE_RENDERS - 1)
                target = target + plain(translated_camera(camera, (time - 0.5) * motion))["render"]
            target = target / REFERENCE_RENDERS
            start = translated_camera(camera, -0.5 * motion)
            end = translated_camera(camera, 0.5 * motion)
            true_velocity = screen_velocity(start, end, gaussians.get_xyz)

        def loss_at(scale_value, with_gradient):
            scale = torch.tensor(scale_value, device="cuda", requires_grad=with_gradient)
            image = render_tw(camera, start, end, gaussians, pipeline, background, velocities=scale * true_velocity)["render"]
            loss = ((image - target) ** 2).sum()
            if not with_gradient:
                return loss.item(), None
            return loss.item(), torch.autograd.grad(loss, scale)[0].item()

        print(f"BLUR {blur_px:.0f} px")
        autograd_values = []
        for scale_value in SCALES:
            loss, autograd_value = loss_at(scale_value, with_gradient=True)
            with torch.no_grad():
                above, _ = loss_at(scale_value + FINITE_DIFFERENCE_STEP, with_gradient=False)
                below, _ = loss_at(scale_value - FINITE_DIFFERENCE_STEP, with_gradient=False)
            numeric = (above - below) / (2 * FINITE_DIFFERENCE_STEP)
            autograd_values.append(autograd_value)
            print(f"  s {scale_value:.1f}: loss {loss:10.2f} | dloss/ds autograd {autograd_value:+10.1f} | numeric {numeric:+10.1f}")
        print(f"  autograd derivative crosses zero at s = {zero_crossing(SCALES, autograd_values):.3f}")


if __name__ == "__main__":
    main()
