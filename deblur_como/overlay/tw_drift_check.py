"""Where do the learned exposure trajectories sit relative to the given camera poses?

    TW_WINDOWS=4 python tw_drift_check.py -m <model dir> --iteration N

Needs point_cloud/iteration_N/como_kernel.pth (saved by train_tw.py). For every training
view it rebuilds the 9 trajectory poses and measures, in pixels, how far the scene's
visible points are displaced on screen in each trajectory pose compared with the given
(COLMAP) pose of that view.

Printed per view:
    centre offset : mean displacement over the 9 poses  (0 = trajectory centred on the given pose)
    extent        : largest displacement between two poses (the blur length)
and for the training image itself:
    fit window    : PSNR of the window composite (as trained) against the blurry image
    fit 9 renders : PSNR of the plain 9-render mean along the SAME trajectory against it
    sharp at given pose vs blurry image, for reference
The last lines give the average centre offset over all views. A common non-zero offset
means the scene and all trajectories have moved together away from the given poses.
"""
import os
from argparse import ArgumentParser

import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from gaussian_renderer.twindow import project_pix, render_tw
from scene import Scene, GaussianModel
from scene.como_kernel import CoMoKernel

NUM_WARP = 9
VIEW_DIM = 64
TOTAL_ITERATIONS = 40000
WINDOWS = int(os.environ.get("TW_WINDOWS", "4"))


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean())).item()


def load_kernel(model_path, iteration, num_views, view_dim):
    kernel = CoMoKernel(num_views=num_views, view_dim=view_dim, num_warp=NUM_WARP, method="rk4",
                        adjoint=False, iteration=TOTAL_ITERATIONS).cuda()
    kernel.model.mlp_mask = torch.nn.Conv2d(32 * WINDOWS, 1, 1, bias=False).cuda()
    state_path = os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "como_kernel.pth")
    kernel.model.load_state_dict(torch.load(state_path))
    kernel.model.eval()
    return kernel


def window_composite(warped_cams, gaussians, pipeline, background, kernel, view_uid, sharp):
    """The blurry image exactly as train_tw.py forms it after start_pixel_weight (TW_GAMMA off)."""
    stride = (len(warped_cams) - 1) // WINDOWS
    passes = []
    for index in range(WINDOWS):
        start = warped_cams[index * stride]
        middle = warped_cams[index * stride + stride // 2]
        end = warped_cams[(index + 1) * stride]
        passes.append(render_tw(middle, start, end, gaussians, pipeline, background)["render"])
    passes = torch.stack(passes, dim=0)
    weights, mask = kernel.get_weight_and_mask(passes, view_uid)
    blended = torch.sum(weights * passes, dim=0)
    return blended * mask + sharp * (1 - mask), mask.mean().item()


@torch.no_grad()
def main():
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--view_dim", type=int, default=VIEW_DIM)
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    background = torch.zeros(3, device="cuda")
    train_cameras = scene.getTrainCameras()
    kernel = load_kernel(dataset.model_path, args.iteration, len(train_cameras), args.view_dim)

    centre_offsets = []
    for camera in train_cameras:
        sharp_package = render(camera, gaussians, pipeline, background, kernel_size=dataset.kernel_size)
        sharp = sharp_package["render"]
        visible = sharp_package["visibility_filter"]
        points = gaussians.get_xyz[visible]
        warped_cams, _ = kernel.get_warped_cams(camera)

        given_pixels = project_pix(camera, points)
        displacements = torch.stack([(project_pix(cam, points) - given_pixels).median(0).values for cam in warped_cams])
        centre = displacements.mean(0)
        extent = (displacements[:, None] - displacements[None]).norm(dim=-1).max().item()
        centre_offsets.append(centre)

        blurry = camera.original_image.cuda()
        composite, mean_mask = window_composite(warped_cams, gaussians, pipeline, background, kernel, camera.uid, sharp)
        nine = torch.stack([render(cam, gaussians, pipeline, background, kernel_size=dataset.kernel_size)["render"]
                            for cam in warped_cams]).mean(0)
        print(
            f"view {camera.uid:2d}: centre offset ({centre[0].item():+.2f}, {centre[1].item():+.2f}) px, "
            f"extent {extent:5.1f} px | fit window {psnr(composite, blurry):.2f}, "
            f"fit 9 renders {psnr(nine, blurry):.2f}, sharp {psnr(sharp, blurry):.2f}, mask {mean_mask:.2f}"
        )

    offsets = torch.stack(centre_offsets)
    mean, std = offsets.mean(0), offsets.std(0)
    print(f"ALL VIEWS centre offset mean ({mean[0].item():+.2f}, {mean[1].item():+.2f}) px, "
          f"std ({std[0].item():.2f}, {std[1].item():.2f}) px")


if __name__ == "__main__":
    main()
