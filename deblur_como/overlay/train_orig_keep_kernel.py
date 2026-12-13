"""CoMoGaussian's own train.py, unchanged, that also keeps its trajectory network.

    STOP_AFTER=4000 python train_orig_keep_kernel.py <the arguments of train.py>

Their training saves the trajectory network only when the full run ends. For diagnostics we
need it at an early iteration, so this wrapper saves it next to every saved point cloud
(point_cloud/iteration_N/como_kernel.pth) and, with STOP_AFTER=N, ends the run right after
the save at iteration N. Nothing in their training loop is altered: same schedule, same
learning rates as a full-length run up to the point where it stops.
"""
import os
import sys

import torch

import train as como_train
from scene import Scene
from scene.como_kernel import CoMoKernel

STOP_AFTER = int(os.environ.get("STOP_AFTER", "0"))
created_kernels = []

original_kernel_init = CoMoKernel.__init__
original_scene_save = Scene.save


def remember_kernel(self, *args, **kwargs):
    original_kernel_init(self, *args, **kwargs)
    created_kernels.append(self)


def save_scene_and_kernel(self, iteration):
    original_scene_save(self, iteration)
    kernel_path = os.path.join(self.model_path, "point_cloud", f"iteration_{iteration}", "como_kernel.pth")
    torch.save(created_kernels[-1].model.state_dict(), kernel_path)
    if STOP_AFTER and iteration >= STOP_AFTER:
        print(f"\nstopping after the save at iteration {iteration} (STOP_AFTER)")
        sys.exit(0)


def main():
    CoMoKernel.__init__ = remember_kernel
    Scene.save = save_scene_and_kernel

    parser = como_train.ArgumentParser(description="Training script parameters")
    model_params = como_train.ModelParams(parser)
    optimization_params = como_train.OptimizationParams(parser)
    pipeline_params = como_train.PipelineParams(parser)
    como_params = como_train.CoMoParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[4_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[4_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])

    como_train.safe_state(args.quiet)
    # train.py creates this as a module-level name inside its __main__ block
    como_train.lpips_fn = como_train.lpips.LPIPS(net="alex").cuda()
    como_train.network_gui.init(args.ip, args.port)
    como_train.training(
        model_params.extract(args),
        optimization_params.extract(args),
        pipeline_params.extract(args),
        como_params.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
    )


if __name__ == "__main__":
    main()
