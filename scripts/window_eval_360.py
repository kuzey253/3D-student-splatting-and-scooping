"""Mip-NeRF 360 zoom-out evaluation of one trained SSS model under several render modes.

Protocol of Gaussian Blending (arXiv 2511.15102): the model is trained at the benchmark's standard
resolution (outdoor 1/4, indoor 1/2 of the full-size images) and tested at 1, 1/2, 1/4 and 1/8 of it.
The ground truth of every test scale is the full-size image, box-downsampled (PIL BOX) to
round(width / (r * s)) x round(height / (r * s)), exactly as in their loader.

Modes: point (plain SSS), mip (2D filter, s = 0.1), w1 / w2 / w4 (in-pixel windows), ss (plain render at
4 x 4 times the test size, box-averaged: the supersampling reference of the same model; the image sizes of
the test scales are rounded, so averaging the training-scale render would be misaligned).

    python scripts/window_eval_360.py --model <run>/model --out <dir> [--modes point mip w1 w4 ss] [--step 1]
"""
import argparse
import json
import math
import sys
import time
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.cameras import Camera  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from utils.loss_utils import ssim  # noqa: E402

SCALES = [1, 2, 4, 8]
SUPERSAMPLING = 4
OUTDOOR = {"bicycle", "flowers", "garden", "stump", "treehill"}
INDOOR = {"bonsai", "counter", "kitchen", "room"}


def pipe(kernel_size=0.0, window=0):
    """Render settings of one mode (everything else off)."""
    return SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False,
                           mip_kernel_size=kernel_size, mip_filter_3d=False, mip_filter_3d_variance=0.2,
                           mip_option_b=False, mip_exact_nu_grad=False, mip_window=window)


PIPES = {"point": pipe(), "mip": pipe(0.1), "w1": pipe(window=1), "w2": pipe(window=2), "w4": pipe(window=4)}


def base_factor(scene_name):
    """Downsampling factor of the training resolution."""
    if scene_name in OUTDOOR:
        return 4
    if scene_name in INDOOR:
        return 2
    raise ValueError(f"unknown scene {scene_name}")


def latest_iteration(model_dir):
    """Largest saved iteration of the model."""
    folders = (model_dir / "point_cloud").glob("iteration_*")
    return max(int(folder.name.split("_")[1]) for folder in folders)


def full_size_image_path(source_dir, image_name):
    """Full-size image of a camera; the camera keeps the file name without its extension."""
    matches = sorted((source_dir / "images").glob(image_name + ".*"))
    if len(matches) != 1:
        raise FileNotFoundError(f"{image_name}: {len(matches)} matches in {source_dir / 'images'}")
    return matches[0]


def ground_truth(image_path, factor):
    """Full-size image box-downsampled by `factor`, as a float tensor (3, H, W) on the GPU."""
    with Image.open(image_path) as image:
        size = round(image.size[0] / factor), round(image.size[1] / factor)
        resized = image.convert("RGB").resize(size, resample=Image.Resampling.BOX)
    return torch.from_numpy(np.array(resized)).permute(2, 0, 1).float().div(255.0).cuda()


def camera_at(camera, truth):
    """The same camera (pose and field of view) with the image size of `truth`."""
    return Camera(colmap_id=camera.colmap_id, R=camera.R, T=camera.T, FoVx=camera.FoVx, FoVy=camera.FoVy,
                  image=truth, gt_alpha_mask=None, image_name=camera.image_name, uid=camera.uid,
                  data_device="cuda")


def supersampled(camera, truth, model, background):
    """Plain render at SUPERSAMPLING times the size of `truth`, box-averaged down to it."""
    height, width = truth.shape[1:]
    large = torch.zeros(3, height * SUPERSAMPLING, width * SUPERSAMPLING, device="cuda")
    image = render(camera_at(camera, large), model, PIPES["point"], background)["render"].clamp(0, 1)
    return F.avg_pool2d(image[None], SUPERSAMPLING)[0]


def psnr_of(image, truth):
    mse = ((image - truth) ** 2).mean().item()
    return -10.0 * math.log10(max(mse, 1e-12))


def mean(values):
    return sum(values) / len(values)


def evaluate(args):
    cfg = eval((args.model / "cfg_args").read_text())
    source_dir = Path(cfg.source_path)
    factor = base_factor(source_dir.name)
    iteration = args.iteration or latest_iteration(args.model)

    scores = {mode: {scale: {"psnr": [], "ssim": []} for scale in SCALES} for mode in args.modes}
    seconds = {mode: 0.0 for mode in args.modes}

    with torch.no_grad():
        model = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, model, load_iteration=iteration, shuffle=False)
        background = torch.ones(3, device="cuda") if cfg.white_background else torch.zeros(3, device="cuda")
        cameras = scene.getTestCameras()[:: args.step]

        for camera in cameras:
            image_path = full_size_image_path(source_dir, camera.image_name)
            for scale in SCALES:
                truth = ground_truth(image_path, factor * scale)
                scaled_camera = camera_at(camera, truth)
                for mode in args.modes:
                    if mode == "ss":
                        image = supersampled(camera, truth, model, background)
                    else:
                        torch.cuda.synchronize()
                        start = time.time()
                        image = render(scaled_camera, model, PIPES[mode], background)["render"].clamp(0, 1)
                        torch.cuda.synchronize()
                        seconds[mode] += time.time() - start
                    scores[mode][scale]["psnr"].append(psnr_of(image, truth))
                    scores[mode][scale]["ssim"].append(ssim(image[None], truth[None]).item())

    result = {
        mode: {metric: [mean(scores[mode][scale][metric]) for scale in SCALES] for metric in ("psnr", "ssim")}
        for mode in args.modes
    }
    result["_views"] = len(cameras)
    result["_iteration"] = iteration
    result["_render_seconds"] = seconds
    return result


def report_lines(result, modes, model_dir):
    lines = [f"# Mip-NeRF 360 zoom-out, `{model_dir}`, {result['_views']} test views, iteration {result['_iteration']}",
             "", "PSNR (dB) / SSIM, mean over views.", "",
             "| mode | 1 | 1/2 | 1/4 | 1/8 | mean PSNR |", "| --- | --- | --- | --- | --- | --- |"]
    for mode in modes:
        cells = [f"{psnr:.2f} / {ssim_value:.4f}" for psnr, ssim_value in zip(result[mode]["psnr"], result[mode]["ssim"])]
        lines.append(f"| {mode} | " + " | ".join(cells) + f" | {mean(result[mode]['psnr']):.2f} |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=0, help="0 = latest saved iteration")
    parser.add_argument("--modes", nargs="+", default=["point", "mip", "w1", "w2", "w4", "ss"])
    parser.add_argument("--step", type=int, default=1, help="use every step-th test view")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    result = evaluate(args)
    (args.out / "window_eval_360.json").write_text(json.dumps(result, indent=1))
    lines = report_lines(result, args.modes, args.model)
    (args.out / "window_eval_360.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("WINDOW_EVAL_360=OK")


if __name__ == "__main__":
    main()
