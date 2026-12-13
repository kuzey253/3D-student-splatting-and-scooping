"""CoMoGaussian's own train.py with a stochastic exposure: only a few of the trajectory renders are fresh.

    STOCH_FRESH=1 STOP_AFTER=16000 python train_stoch.py <the arguments of train.py>

Their training renders every blurry view at all N trajectory poses in every iteration (N = 9) plus once at
the given pose. Here an iteration renders the given pose and only STOCH_FRESH randomly chosen trajectory
poses; the other poses of that view are taken from a cache holding the image each pose produced the last
time it was rendered (no gradient). The composite, the pixel weights, the mask and the loss are computed by
their code from the N images exactly as before, so the loss is still measured on the full blurred image:

    composite = sum over fresh poses  w_k * render_k   (gradient flows)
              + sum over other poses  w_j * cached_j   (constant, as old as that pose's last render)

This is the estimator of stochastic compositional optimisation: the loss is a non-linear function of an
average over the exposure, so a loss on single samples would be biased; the cache supplies the rest of the
average. The first time a view is used after the warm-up all its poses are rendered to fill the cache.

Their train.py is not edited: the choice is made by wrapping the render function it calls. As in
train_orig_keep_kernel.py the trajectory network is saved with every point cloud and STOP_AFTER=N ends the run.
"""
import os
import random
import sys

import torch

import train as como_train
import train_orig_keep_kernel as keep_kernel
from scene import GaussianModel

FRESH_POSES = int(os.environ.get("STOCH_FRESH", "1"))
DEFAULT_NUM_POSES = 9

original_render = como_train.render
original_update_learning_rate = GaussianModel.update_learning_rate


def number_of_poses():
    """Their --num_warp argument, read from the command line."""
    if "--num_warp" in sys.argv:
        return int(sys.argv[sys.argv.index("--num_warp") + 1])
    return DEFAULT_NUM_POSES


class ExposureState:
    """What the wrapped render needs to know about the current training iteration."""

    def __init__(self):
        self.num_poses = number_of_poses()
        self.generator = random.Random(0)
        self.calls = 0            # renders with gradients so far in this iteration
        self.view = None          # uid of the training view of this iteration
        self.fresh = set()        # trajectory poses rendered anew in this iteration
        self.cache = {}           # (view uid, pose index) -> last image rendered there, detached
        self.fresh_renders = 0
        self.reused_renders = 0


state = ExposureState()


def start_iteration(self, iteration):
    """update_learning_rate is the first call of every training iteration: choose this iteration's fresh poses."""
    state.calls = 0
    state.fresh = set(state.generator.sample(range(state.num_poses), min(FRESH_POSES, state.num_poses)))
    return original_update_learning_rate(self, iteration)


def render_or_reuse(camera, *args, **kwargs):
    """Their render for the given pose and the fresh trajectory poses; the cached image for the other poses."""
    if not torch.is_grad_enabled():
        return original_render(camera, *args, **kwargs)
    call_index = state.calls
    state.calls += 1
    if call_index == 0:
        state.view = camera.uid
        return original_render(camera, *args, **kwargs)
    pose_index = call_index - 1
    key = (state.view, pose_index)
    if pose_index in state.fresh or key not in state.cache:
        package = original_render(camera, *args, **kwargs)
        state.cache[key] = package["render"].detach()
        state.fresh_renders += 1
        return package
    state.reused_renders += 1
    return {"render": state.cache[key]}


def report_render_counts():
    total = state.fresh_renders + state.reused_renders
    if total:
        print(f"STOCH: {state.fresh_renders} trajectory renders done, {state.reused_renders} taken from the cache "
              f"({100.0 * state.fresh_renders / total:.1f} % rendered)")


if __name__ == "__main__":
    como_train.render = render_or_reuse
    GaussianModel.update_learning_rate = start_iteration
    print(f"STOCH: {FRESH_POSES} of {state.num_poses} trajectory poses rendered per iteration, the rest cached")
    try:
        keep_kernel.main()
    finally:
        report_render_counts()
