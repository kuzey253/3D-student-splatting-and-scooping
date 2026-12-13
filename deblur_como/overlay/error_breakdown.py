"""Where is the test error of a trained CoMoGaussian model?

    python error_breakdown.py -m <model dir> --iteration N --out <folder>

Needs point_cloud/iteration_N/como_kernel.pth (train_orig_keep_kernel.py). For the test views (sharp
ground truth) the error  render - truth  is split in three ways. Every split is exact in the sense of
Parseval: the parts of a split add up to the whole squared error of the (windowed) images.

1. BANDS: by spatial frequency (cycles per pixel). Per band
       error share : part of the squared error that lives in the band
       kept        : render power / truth power in the band (below 1 = detail missing, above 1 = noise added)
       if perfect  : test PSNR if the error of this band alone were removed
2. DIRECTIONS: the two finest bands, split by the direction of the detail's variation (0 deg = varies
   along x, i.e. vertical edges). A training image blurred along a direction loses exactly the detail
   that varies along it. For every direction the table also gives how well the TRAINING views preserve
   such detail, computed from the learned blur kernels (Fourier magnitude of each view's kernel):
       best view / mean view : transfer of the blur near 0.25 cycles per pixel, best and average training view
   If the scene misses detail where even the best training view has little, the loss is information
   that the blurry images do not hold; if "kept" does not follow the transfer, it is something else.
   Caveat: directions are image directions, compared between test and training views as if the cameras
   were not rolled against each other.
3. REGIONS: pixels ordered by the truth's local gradient; share of the squared error in the strongest
   10 % (edges and texture) and in the weakest 50 % (flat areas).

Images written to <out>: per test view truth | render | 8 x absolute error.
"""
import os
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from prior_kernel_check import kernel_shape, learned_kernels
from scene import Scene, GaussianModel
from tw_shift_source_check import load_kernel, plain_passes_of

BAND_EDGES = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 0.75)   # cycles per pixel; the last edge covers the corners
FINE_BAND_START = 1 / 8
DIRECTION_BINS = 12
REFERENCE_FREQUENCY = 0.25
TRANSFER_GRID = 256
ERROR_GAIN = 8.0


def hann_window(height, width):
    rows = torch.hann_window(height, periodic=False, device="cuda")
    columns = torch.hann_window(width, periodic=False, device="cuda")
    return rows[:, None] * columns[None, :]


def frequency_grid(height, width):
    """Radius (cycles per pixel) and direction (degrees, 0-180) of every FFT cell."""
    fy = torch.fft.fftfreq(height, device="cuda")[:, None].expand(height, width)
    fx = torch.fft.fftfreq(width, device="cuda")[None, :].expand(height, width)
    radius = torch.sqrt(fx ** 2 + fy ** 2)
    direction = torch.rad2deg(torch.atan2(fy, fx)) % 180.0
    return radius, direction


def power(image, window):
    """Power spectrum of the windowed image, summed over colour channels."""
    return (torch.fft.fft2(image * window).abs() ** 2).sum(0)


def psnr_from_power(error_power, window):
    """PSNR of an error whose (windowed) power spectrum is given; the window's own energy is divided out."""
    pixels = window.numel()
    mean_square = error_power.sum() / pixels / (3 * (window ** 2).sum())
    return (-10.0 * torch.log10(mean_square)).item()


def kernel_transfer(kernel):
    """Per direction bin: how much of a detail near REFERENCE_FREQUENCY survives the kernel (its Fourier magnitude)."""
    padded = torch.zeros(TRANSFER_GRID, TRANSFER_GRID, device="cuda")
    size = kernel.shape[0]
    padded[:size, :size] = kernel
    magnitude = torch.fft.fft2(padded).abs()
    radius, direction = frequency_grid(TRANSFER_GRID, TRANSFER_GRID)
    ring = (radius >= REFERENCE_FREQUENCY * 0.8) & (radius < REFERENCE_FREQUENCY * 1.2)
    bin_width = 180.0 / DIRECTION_BINS
    transfers = []
    for index in range(DIRECTION_BINS):
        cells = ring & (direction >= index * bin_width) & (direction < (index + 1) * bin_width)
        transfers.append(magnitude[cells].mean().item())
    return transfers


def training_transfer(kernels):
    """Best and mean transfer over the training views, per direction bin."""
    centres = (np.arange(DIRECTION_BINS) + 0.5) * 180.0 / DIRECTION_BINS
    transfers = np.array([kernel_transfer(kernel) for kernel in kernels])
    return centres, transfers.max(axis=0), transfers.mean(axis=0)


def region_shares(error, truth):
    """Share of the squared error in the 10 % strongest-gradient and the 50 % weakest-gradient pixels."""
    grey = truth.mean(0)
    gradient = torch.zeros_like(grey)
    gradient[1:-1, 1:-1] = (grey[1:-1, 2:] - grey[1:-1, :-2]).abs() + (grey[2:, 1:-1] - grey[:-2, 1:-1]).abs()
    squared = (error ** 2).sum(0).flatten()
    order = gradient.flatten().argsort(descending=True)
    count = order.numel()
    strongest = squared[order[: count // 10]].sum() / squared.sum()
    weakest = squared[order[count // 2:]].sum() / squared.sum()
    return strongest.item(), weakest.item()


def save_triptych(truth, rendered, path):
    error = ((rendered - truth).abs() * ERROR_GAIN).clamp(0, 1)
    strip = torch.cat([truth, rendered, error], dim=2).clamp(0, 1)
    array = (strip.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(array).save(path)


def print_bands(error_power, render_power, truth_power, radius, window):
    print("== BANDS (all test views together)")
    whole = psnr_from_power(error_power, window)
    print(f"test PSNR of the windowed images: {whole:.2f} dB")
    for low, high in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        band = (radius >= low) & (radius < high)
        share = (error_power[band].sum() / error_power.sum()).item()
        kept = (render_power[band].sum() / truth_power[band].sum()).item()
        without = psnr_from_power(error_power * (~band), window)
        print(f"{low:.3f}-{high:.3f} c/px: error share {share:.2f} | kept {kept:.2f} | "
              f"if perfect {without:.2f} dB (+{without - whole:.2f})")


def print_directions(error_power, render_power, truth_power, radius, direction, window, kernels):
    print(f"== DIRECTIONS (detail finer than {FINE_BAND_START:.3f} c/px)")
    centres, best, mean = training_transfer(kernels)
    fine = radius >= FINE_BAND_START
    whole = psnr_from_power(error_power, window)
    kept_values = []
    bin_width = 180.0 / DIRECTION_BINS
    for index, centre in enumerate(centres):
        cells = fine & (direction >= index * bin_width) & (direction < (index + 1) * bin_width)
        share = (error_power[cells].sum() / error_power[fine].sum()).item()
        kept = (render_power[cells].sum() / truth_power[cells].sum()).item()
        without = psnr_from_power(error_power * (~cells), window)
        kept_values.append(kept)
        print(f"{centre:5.1f} deg: fine-error share {share:.2f} | kept {kept:.2f} | if perfect +{without - whole:.2f} dB | "
              f"training transfer best view {best[index]:.2f} mean view {mean[index]:.2f}")
    kept_values = np.array(kept_values)
    print(f"correlation over directions, kept vs best-view transfer: {np.corrcoef(kept_values, best)[0, 1]:+.2f}")
    print(f"correlation over directions, kept vs mean-view transfer: {np.corrcoef(kept_values, mean)[0, 1]:+.2f}")


@torch.no_grad()
def main():
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    background = torch.zeros(3, device="cuda")
    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()
    trajectory = load_kernel(dataset.model_path, args.iteration, len(train_cameras), plain_passes=True)
    os.makedirs(args.out, exist_ok=True)

    def sharp_render(camera):
        return render(camera, gaussians, pipeline, background, kernel_size=dataset.kernel_size)["render"].clamp(0, 1)

    def pass_renderer(poses, camera):
        return plain_passes_of(poses, camera, trajectory, gaussians, pipeline, background, dataset.kernel_size)

    kernels, _ = learned_kernels(train_cameras, trajectory, sharp_render, pass_renderer)
    kernel_shapes = [kernel_shape(kernel) for kernel in kernels]
    lengths = np.array([shape[0] for shape in kernel_shapes])
    directions = np.array([shape[2] for shape in kernel_shapes])
    print(f"training blur: length mean {lengths.mean():.2f} px (min {lengths.min():.2f}, max {lengths.max():.2f}); "
          f"directions (deg) {' '.join(f'{value:.0f}' for value in np.sort(directions))}")

    height, width = test_cameras[0].original_image.shape[-2:]
    window = hann_window(height, width)
    radius, direction = frequency_grid(height, width)
    error_power = torch.zeros(height, width, device="cuda")
    render_power = torch.zeros(height, width, device="cuda")
    truth_power = torch.zeros(height, width, device="cuda")

    print("== REGIONS")
    for index, camera in enumerate(test_cameras):
        truth = camera.original_image.cuda()
        rendered = sharp_render(camera)
        error = rendered - truth
        error_power += power(error, window)
        render_power += power(rendered, window)
        truth_power += power(truth, window)
        strongest, weakest = region_shares(error, truth)
        plain_psnr = (-10.0 * torch.log10((error ** 2).mean())).item()
        print(f"test {index}: PSNR {plain_psnr:.2f} | error share in the 10 % strongest-gradient pixels {strongest:.2f}, "
              f"in the 50 % weakest {weakest:.2f}")
        save_triptych(truth, rendered, os.path.join(args.out, f"test{index}_truth_render_error.png"))

    views = len(test_cameras)
    print_bands(error_power / views, render_power / views, truth_power / views, radius, window)
    print_directions(error_power / views, render_power / views, truth_power / views, radius, direction, window, kernels)


if __name__ == "__main__":
    main()
