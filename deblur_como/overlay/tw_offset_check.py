"""Does the window rasterizer draw at the same pixel positions as the original one?

    python tw_offset_check.py -m <model dir> [--iteration N]

For every test camera the model is rendered twice at the same pose: with the original
rasterizer (the one used for all test scores) and with the window rasterizer at zero
motion (the one the window training sees). The script reports the sub-pixel translation
of the window render that best matches the plain render, and the PSNR between the two
before and after that translation. Both should be (0, 0) and equal.
"""
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from gaussian_renderer.twindow import render_tw
from scene import Scene, GaussianModel

MAX_SHIFT_PX = 1.5
STEP_PX = 0.25


def translate(image, dx, dy):
    """Image content moved by (dx, dy) pixels, bilinear."""
    _, height, width = image.shape
    theta = torch.tensor([[1.0, 0.0, -2.0 * dx / width], [0.0, 1.0, -2.0 * dy / height]], device=image.device)
    grid = F.affine_grid(theta[None], (1, 3, height, width), align_corners=False)
    return F.grid_sample(image[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean())).item()


def best_translation(moving, fixed):
    steps = np.arange(-MAX_SHIFT_PX, MAX_SHIFT_PX + STEP_PX / 2, STEP_PX)
    best = (0.0, 0.0, psnr(moving, fixed))
    for dy in steps:
        for dx in steps:
            value = psnr(translate(moving, float(dx), float(dy)), fixed)
            if value > best[2]:
                best = (float(dx), float(dy), value)
    return best


@torch.no_grad()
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

    for index, camera in enumerate(scene.getTestCameras()):
        plain = render(camera, gaussians, pipeline, background, kernel_size=dataset.kernel_size)["render"]
        window = render_tw(camera, camera, camera, gaussians, pipeline, background)["render"]
        dx, dy, shifted_psnr = best_translation(window, plain)
        print(
            f"view {index}: window vs plain PSNR {psnr(window, plain):.2f}; "
            f"best translation of the window render ({dx:+.2f}, {dy:+.2f}) px -> {shifted_psnr:.2f}"
        )


if __name__ == "__main__":
    main()
