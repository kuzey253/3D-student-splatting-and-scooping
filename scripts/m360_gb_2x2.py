"""Gaussian Blending "2x2" variant on the Mip-NeRF 360 zoom-out protocol, with the official GB renderer.

A model trained by the official train.py is rendered at every test scale in two ways:
  gb       their render at the test size (reproduces render.py),
  gb_2x2   their render at twice the test size (same pose and field of view), box-averaged by 2.
PSNR uses the whole-image definition of scripts/window_eval_360.py (not GB's per-channel mean), on the
ground truth of GB's own loader (identical to ours, see m360_crosscheck.py). Render time is the summed
GPU time of the four test scales per view.

    PYTHONPATH=<ext_gb> python scripts/m360_gb_2x2.py --gb_root <repo> --model <gb output> --source <scene> \
        --factor <4|2> --out <dir>
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SCALES = [1.0, 2.0, 4.0, 8.0]
MODES = ["gb", "gb_2x2"]
SUPERSAMPLING = 2


def psnr_of(image, truth):
    mse = ((image - truth) ** 2).mean().item()
    return -10.0 * math.log10(max(mse, 1e-12))


def mean(values):
    return sum(values) / len(values)


def load_gb(gb_root, model_dir, source_dir, factor):
    """Import the official code and load the trained model with the cameras of all test scales."""
    sys.path.insert(0, str(gb_root))
    # get_combined_args lets command-line defaults override cfg_args, so every option is given explicitly.
    sys.argv = [sys.argv[0], "-m", str(model_dir), "-s", str(source_dir), "--white_background", "--eval",
                "-r", str(factor), "--train_res", "1.0"]
    from argparse import ArgumentParser

    from arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import render
    from scene import GaussianModel, Scene
    from scene.cameras import Camera

    parser = ArgumentParser()
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)

    gaussians = GaussianModel(sh_degree=dataset.sh_degree)
    scene = Scene(args=dataset, load_iteration=-1, gaussians=gaussians, shuffle=False, resolution_scales=SCALES)
    color = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(color, dtype=torch.float32, device="cuda")
    return SimpleRenderer(render, Camera, gaussians, pipeline, background), scene


class SimpleRenderer:
    """Official GB render call with the 3D filter on, plus GPU timing."""

    def __init__(self, render, camera_class, gaussians, pipeline, background):
        self.render = render
        self.camera_class = camera_class
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background

    def timed_render(self, camera):
        """Return (image clamped to [0, 1], seconds)."""
        torch.cuda.synchronize()
        start = time.time()
        image = self.render(camera, self.gaussians, self.pipeline, self.background, filter3d=True)["render"]
        torch.cuda.synchronize()
        return image.clamp(0, 1), time.time() - start

    def enlarged(self, camera):
        """The same camera with SUPERSAMPLING times the image size."""
        height = camera.image_height * SUPERSAMPLING
        width = camera.image_width * SUPERSAMPLING
        blank = torch.zeros(3, height, width, device="cuda")
        return self.camera_class(colmap_id=camera.colmap_id, R=camera.R, T=camera.T, FoVx=camera.FoVx,
                                 FoVy=camera.FoVy, image=blank, image_name=camera.image_name, uid=camera.uid)


def evaluate(renderer, scene):
    psnr = {mode: {scale: [] for scale in SCALES} for mode in MODES}
    seconds = {mode: 0.0 for mode in MODES}
    views = len(scene.getTestCameras(SCALES[0]))

    with torch.no_grad():
        for scale in SCALES:
            for camera in scene.getTestCameras(scale):
                truth = camera.original_image[:3].cuda()

                image, elapsed = renderer.timed_render(camera)
                psnr["gb"][scale].append(psnr_of(image, truth))
                seconds["gb"] += elapsed

                large, elapsed = renderer.timed_render(renderer.enlarged(camera))
                image = F.avg_pool2d(large[None], SUPERSAMPLING)[0]
                psnr["gb_2x2"][scale].append(psnr_of(image, truth))
                seconds["gb_2x2"] += elapsed

    result = {mode: {"psnr": [mean(psnr[mode][scale]) for scale in SCALES]} for mode in MODES}
    result["_views"] = views
    result["_render_seconds"] = seconds
    result["_components"] = int(renderer.gaussians.get_xyz.shape[0])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gb_root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--factor", type=int, required=True, help="training resolution factor: 4 outdoor, 2 indoor")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    renderer, scene = load_gb(args.gb_root, args.model, args.source, args.factor)
    result = evaluate(renderer, scene)
    (args.out / "gb_2x2.json").write_text(json.dumps(result, indent=1))
    for mode in MODES:
        cells = " ".join(f"{value:.4f}" for value in result[mode]["psnr"])
        print(f"{mode}: {cells}  seconds {result['_render_seconds'][mode]:.2f}")
    print("M360_GB_2X2=OK")


if __name__ == "__main__":
    main()
