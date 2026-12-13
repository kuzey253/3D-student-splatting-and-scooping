"""Does the window render pass the right gradient to the pose it is rendered at?

    TW_WINDOWS=4 python tw_pose_gradient_check.py -m <model dir> --iteration N

The training moves a trajectory on screen through the gradient of the loss with respect
to the camera pose of each pass. For one training view this script compares, entry by
entry of the 3 x 4 pose matrix [R | T],

    autograd : the gradient the rasterizer returns
    numeric  : central differences of the same loss

for the plain render (CoMoGaussian's rasterizer) and for one window pass (ours). The
window pass is rendered at the given pose with fixed start / end poses, so its screen
velocities do not depend on the pose that is being checked.
The loss is the mean squared error against the blurry training image.
"""
from argparse import ArgumentParser

import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from gaussian_renderer.twindow import render_tw
from scene import Scene, GaussianModel
from scene.cameras import Camera

VIEW_INDEX = 3
# half of the start-to-end camera translation of the window, as a share of the camera-to-origin distance
WINDOW_HALF_TRANSLATION = 0.004
NUMERIC_STEP = 2.0e-4


def camera_at(template, pose):
    return Camera(colmap_id=template.colmap_id, R=pose[:3, :3], T=pose[:3, 3], FoVx=template.FoVx, FoVy=template.FoVy,
                  image=template.image, gt_alpha_mask=template.gt_alpha_mask, image_name=template.image_name,
                  uid=template.uid, data_device=template.data_device)


def given_pose(camera):
    pose = torch.eye(4, dtype=torch.float32, device="cuda")
    pose[:3, :3] = torch.tensor(camera.R, dtype=torch.float32)
    pose[:3, 3] = torch.tensor(camera.T, dtype=torch.float32)
    return pose


def compare(name, loss_of_pose, pose):
    """Print autograd and numeric gradients of loss_of_pose for all 12 pose entries."""
    with torch.enable_grad():
        leaf = pose.clone().requires_grad_(True)
        loss_of_pose(leaf).backward()
    autograd = leaf.grad[:3, :].clone()

    numeric = torch.zeros(3, 4, device="cuda")
    for row in range(3):
        for column in range(4):
            step = torch.zeros_like(pose)
            step[row, column] = NUMERIC_STEP
            numeric[row, column] = (loss_of_pose(pose + step) - loss_of_pose(pose - step)) / (2 * NUMERIC_STEP)

    print(f"== {name}")
    labels = ["R[:,0]", "R[:,1]", "R[:,2]", "T"]
    for column in range(4):
        auto = " ".join(f"{value:+.5f}" for value in autograd[:, column].tolist())
        num = " ".join(f"{value:+.5f}" for value in numeric[:, column].tolist())
        print(f"{labels[column]:7s} autograd {auto} | numeric {num}")
    cosine = torch.nn.functional.cosine_similarity(autograd.flatten(), numeric.flatten(), dim=0).item()
    ratio = (autograd.norm() / numeric.norm()).item()
    translation_ratio = (autograd[:, 3].norm() / numeric[:, 3].norm()).item()
    print(f"cosine {cosine:+.3f}, size ratio autograd / numeric: all {ratio:.3f}, translation {translation_ratio:.3f}")


@torch.no_grad()
def main():
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, required=True)
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    background = torch.zeros(3, device="cuda")
    camera = scene.getTrainCameras()[VIEW_INDEX]
    target = camera.original_image.cuda()
    pose = given_pose(camera)

    half_step = WINDOW_HALF_TRANSLATION * pose[:3, 3].norm()
    start_pose = pose.clone()
    end_pose = pose.clone()
    start_pose[0, 3] -= half_step
    end_pose[0, 3] += half_step
    start_camera = camera_at(camera, start_pose)
    end_camera = camera_at(camera, end_pose)

    def plain_loss(candidate):
        image = render(camera_at(camera, candidate), gaussians, pipeline, background, kernel_size=dataset.kernel_size)["render"]
        return ((image - target) ** 2).mean()

    def window_loss(candidate):
        image = render_tw(camera_at(camera, candidate), start_camera, end_camera, gaussians, pipeline, background)["render"]
        return ((image - target) ** 2).mean()

    compare("plain render (CoMoGaussian's rasterizer)", plain_loss, pose)
    compare("one window pass (our rasterizer)", window_loss, pose)


if __name__ == "__main__":
    main()
