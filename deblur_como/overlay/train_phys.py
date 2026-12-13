"""CoMoGaussian's own train.py with a physically constrained exposure model, switched on by environment variables.

    PHYS_UNIFORM=1 PHYS_NO_MASK=1 PHYS_ANCHOR=1 STOP_AFTER=16000 python train_phys.py <the arguments of train.py>

A real exposure gives every instant the same weight, for all pixels alike, and the camera moves for the whole image.
Their model is freer than that in three places; each switch removes one of them:

    PHYS_UNIFORM=1  the blurry image is the plain mean of the renders along the trajectory
                    (theirs: a CNN predicts separate weights of the renders for every pixel).
    PHYS_NO_MASK=1  every pixel is the blurred composite
                    (theirs: a per-pixel mask mixes in the sharp render at the given pose).
    PHYS_ANCHOR=1   the trajectory passes through the given pose: all poses are re-based so that the middle one IS the
                    given pose (theirs: the middle pose is free to sit anywhere near it).

Their train.py is not edited; the switches replace methods of their classes at run time. As in
train_orig_keep_kernel.py the trajectory network is saved next to every saved point cloud and STOP_AFTER=N ends the run
after the save at iteration N.

Densification: their loop feeds densification from the plain render at the given pose only. With PHYS_NO_MASK that
render is no longer part of the loss after the warm-up, so the screen-space gradients of the renders along the
trajectory are added to it.
"""
import os
import sys
from types import SimpleNamespace

import torch

import train as como_train
import train_orig_keep_kernel as keep_kernel
from scene import GaussianModel, Scene
from scene.como_kernel import CoMoKernel, CoMoModule

UNIFORM_WEIGHTS = os.environ.get("PHYS_UNIFORM", "") == "1"
NO_MASK = os.environ.get("PHYS_NO_MASK", "") == "1"
ANCHOR_AT_GIVEN_POSE = os.environ.get("PHYS_ANCHOR", "") == "1"

original_weight_and_mask = CoMoModule.get_weight_and_mask
original_trajectory = CoMoModule.forward
original_render = como_train.render
original_update_learning_rate = GaussianModel.update_learning_rate
original_add_densification_stats = GaussianModel.add_densification_stats

# render packages of the current training iteration that carry a gradient
packages_of_iteration = []


def weight_and_mask(self, renders, view_index):
    """Their per-pixel weights and mask, with the switched-off freedoms replaced by the physical value."""
    weights, mask = original_weight_and_mask(self, renders, view_index)
    if UNIFORM_WEIGHTS:
        weights = torch.full_like(weights, 1.0 / renders.shape[0])
    if NO_MASK:
        mask = torch.ones_like(mask)
    return weights, mask


def trajectory_through_given_pose(self, given_pose, view_index):
    """Their trajectory, re-based so that its middle pose equals the given pose.

    Their poses are given_pose @ T_k. Dividing every T_k by the middle one keeps the shape of the trajectory and puts
    the middle pose exactly on the given pose.
    """
    poses, orthogonality_loss = original_trajectory(self, given_pose, view_index)
    middle_pose = poses[self.num_warp // 2]
    rebased_poses = given_pose @ torch.linalg.inv(middle_pose) @ poses
    return rebased_poses, orthogonality_loss


def render_and_remember(*args, **kwargs):
    """Their render; the packages rendered with gradients are kept for the densification statistics."""
    package = original_render(*args, **kwargs)
    if torch.is_grad_enabled():
        packages_of_iteration.append(package)
    return package


def start_iteration(self, iteration):
    """update_learning_rate is the first call of every training iteration: forget the previous iteration's renders."""
    packages_of_iteration.clear()
    return original_update_learning_rate(self, iteration)


def add_densification_stats_of_all_renders(self, plain_screen_points, visible_in_plain_render):
    """Densification statistics from the summed screen-space gradient of all renders of this iteration."""
    gradients = [package["viewspace_points"].grad for package in packages_of_iteration]
    gradients = [gradient for gradient in gradients if gradient is not None]
    summed_gradient = sum(gradients)
    visible = torch.stack([package["visibility_filter"] for package in packages_of_iteration]).any(dim=0)
    original_add_densification_stats(self, SimpleNamespace(grad=summed_gradient), visible)


def install_switches():
    """Replace the methods the active switches need."""
    if UNIFORM_WEIGHTS or NO_MASK:
        CoMoModule.get_weight_and_mask = weight_and_mask
    if ANCHOR_AT_GIVEN_POSE:
        CoMoModule.forward = trajectory_through_given_pose
    if NO_MASK:
        como_train.render = render_and_remember
        GaussianModel.update_learning_rate = start_iteration
        GaussianModel.add_densification_stats = add_densification_stats_of_all_renders
    print(f"PHYS: uniform weights {UNIFORM_WEIGHTS}, no mask {NO_MASK}, anchored at given pose {ANCHOR_AT_GIVEN_POSE}")


if __name__ == "__main__":
    install_switches()
    keep_kernel.main()
