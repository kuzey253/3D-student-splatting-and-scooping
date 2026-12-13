"""Does the window rasterizer's position gradient pull the scene to the right place?

    python tw_gradient_bias_check.py -m <model dir> [--iteration N]

Test renders of the window-trained model are displaced by about half a pixel, while the
forward renders of both rasterizers coincide. This checks the backward pass.

A model is rendered and compared (squared error) with a target that is the model's own
plain render, moved by a known amount along x or y. The summed gradient on the screen
positions of all Gaussians says where the optimiser would push the scene. It must be zero
when the target is not moved, and change sign there. The script prints that summed
gradient for a range of target shifts and the shift where it crosses zero, for
    plain        : original rasterizer
    window v=0   : window rasterizer, zero motion
    window blur  : window rasterizer with a camera translation; target = mean of many
                   plain renders along the same translation, moved by the known amount
A zero crossing away from 0 means training with that renderer displaces the scene by
that many pixels.
"""
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from gaussian_renderer.twindow import render_tw
from scene import Scene, GaussianModel
from scene.cameras import Camera

TARGET_SHIFTS_PX = (-1.0, -0.5, 0.0, 0.5, 1.0)
BLUR_PX = 8.0
REFERENCE_RENDERS = 65
MIN_VALID_DEPTH = 1e-3


def translate(image, dx, dy):
    """Image content moved by (dx, dy) pixels, bilinear."""
    _, height, width = image.shape
    theta = torch.tensor([[1.0, 0.0, -2.0 * dx / width], [0.0, 1.0, -2.0 * dy / height]], device=image.device)
    grid = F.affine_grid(theta[None], (1, 3, height, width), align_corners=False)
    return F.grid_sample(image[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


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


def summed_position_gradient(render_function, target):
    """Sum over Gaussians of d(squared error)/d(screen position), as (x, y)."""
    package = render_function()
    loss = ((package["render"] - target) ** 2).sum()
    gradient = torch.autograd.grad(loss, package["viewspace_points"])[0]
    return gradient[:, 0].sum().item(), gradient[:, 1].sum().item()


def zero_crossing(shifts, values):
    """Shift where a linear fit of the values crosses zero."""
    slope, intercept = np.polyfit(shifts, values, 1)
    return -intercept / slope


def report(name, render_function, target):
    for axis, axis_name in ((0, "x"), (1, "y")):
        values = []
        for shift in TARGET_SHIFTS_PX:
            dx, dy = (shift, 0.0) if axis == 0 else (0.0, shift)
            gradient = summed_position_gradient(render_function, translate(target, dx, dy))
            values.append(gradient[axis])
        crossing = zero_crossing(TARGET_SHIFTS_PX, values)
        listed = "  ".join(f"{shift:+.1f}: {value:+.3e}" for shift, value in zip(TARGET_SHIFTS_PX, values))
        print(f"  {name:12s} {axis_name}: gradient at target shift [{listed}]  zero at {crossing:+.3f} px")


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

    def plain(camera):
        return render(camera, gaussians, pipeline, background, kernel_size=dataset.kernel_size)

    for index, camera in enumerate(scene.getTestCameras()[:2]):
        with torch.no_grad():
            sharp = plain(camera)
            depth = sharp["depth"].squeeze()
            median_depth = depth[depth > MIN_VALID_DEPTH].median().item()
            step = float(BLUR_PX * median_depth / camera.focal_x)
            motion = torch.tensor([step, 0.3 * step, 0.0], dtype=torch.float32, device="cuda")
            start = translated_camera(camera, -0.5 * motion)
            end = translated_camera(camera, 0.5 * motion)
            blurred = 0.0
            for sample in range(REFERENCE_RENDERS):
                time = sample / (REFERENCE_RENDERS - 1)
                blurred = blurred + plain(translated_camera(camera, (time - 0.5) * motion))["render"]
            blurred = blurred / REFERENCE_RENDERS
            sharp_target = sharp["render"]

        print(f"view {index}")
        report("plain", lambda: plain(camera), sharp_target)
        report("window v=0", lambda: render_tw(camera, camera, camera, gaussians, pipeline, background), sharp_target)
        report("window blur", lambda: render_tw(camera, start, end, gaussians, pipeline, background), blurred)


if __name__ == "__main__":
    main()
