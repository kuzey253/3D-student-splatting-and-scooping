"""Does a 2D deblurring network know the blur kernels better than CoMoGaussian's learned trajectory?

Three stages, run from this folder with a model trained by train_orig_keep_kernel.py:

    python prior_kernel_check.py -m <model dir> --iteration N --work <folder> --stage export
    python <tools>/nafnet_deblur.py --input_dir <folder>/synthetic_blurry --output_dir <folder>/synthetic_deblurred --model gopro
    python prior_kernel_check.py -m <model dir> --iteration N --work <folder> --stage compare --prior_dir <deblurred training views>

Kernels (tw_blur_kernel_check.fit_kernel: non-negative, unit sum, fitted in linear light):

    learned  : sharp render at the given pose  ->  CoMoGaussian's training composite   (what their model applies)
    prior    : deblurred training image        ->  blurry training image              (what the 2D network implies)

A kernel's position depends on where the sharp image sits inside the exposure, which is arbitrary, so
only position-free quantities are compared: length and width (standard deviations along the kernel's
principal axes), direction, and the overlap of the two kernels after their centres are put together.

Nobody knows the true kernels of the training views, so the 2D network is first tested where the truth
is known: stage "export" blurs the sharp TEST images with learned kernels and stage "compare" reports how
well the kernels fitted to the network's outputs match the ones that were applied (KNOWN lines). That is
the accuracy of the tool; a learned/prior disagreement smaller than it means nothing. One kernel per
image ignores that blur depends on depth, so the known-kernel test is easier than the real images.

Stage "compare" also prints, for the test views, how much fine detail the scene's sharp renders have
relative to the sharp ground truth (ratio of mean gradient magnitude; below 1 = the scene is blurrier).
"""
import os
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene, GaussianModel
from tw_blur_kernel_check import GAMMA, KERNEL_RADIUS, apply_kernel, displacement_grid, fit_kernel, kernel_centre
from tw_shift_source_check import load_kernel, plain_passes_of

KNOWN_KERNELS_PER_TEST_VIEW = 3
BORDER = 32


def save_image(image, path):
    array = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(array).save(path)


def load_image(path):
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).cuda()


def blur_with(sharp, kernel):
    """The image blurred by the kernel in linear light, as the dataset's exposure averaging does."""
    return apply_kernel(sharp.clamp(1e-6, 1.0) ** GAMMA, kernel).clamp_min(1e-6) ** (1.0 / GAMMA)


def kernel_shape(kernel):
    """Length and width (standard deviations along the principal axes, px) and direction (degrees, 0-180)."""
    dx, dy = displacement_grid()
    centre = kernel_centre(kernel)
    x = dx - centre[0]
    y = dy - centre[1]
    covariance = torch.stack([
        torch.stack([(kernel * x * x).sum(), (kernel * x * y).sum()]),
        torch.stack([(kernel * x * y).sum(), (kernel * y * y).sum()]),
    ])
    variances, axes = torch.linalg.eigh(covariance)
    major_axis = axes[:, 1]
    direction = torch.rad2deg(torch.atan2(major_axis[1], major_axis[0])).item() % 180.0
    return variances[1].sqrt().item(), variances[0].clamp_min(0).sqrt().item(), direction


def direction_difference(first, second):
    """Smallest angle between two undirected directions, degrees."""
    difference = abs(first - second) % 180.0
    return min(difference, 180.0 - difference)


def centred_overlap(first, second):
    """Shared mass of two kernels after the second is moved (whole pixels) onto the first one's centre."""
    offset = (kernel_centre(first) - kernel_centre(second)).round().long()
    moved = torch.roll(second, shifts=(int(offset[1]), int(offset[0])), dims=(0, 1))
    return torch.minimum(first, moved).sum().item()


def compare_line(label, reference, other, reference_name, other_name, fit):
    """One printed line and the numbers behind it: length ratio other / reference, direction gap, overlap."""
    reference_length, reference_width, reference_direction = kernel_shape(reference)
    other_length, other_width, other_direction = kernel_shape(other)
    ratio = other_length / reference_length
    gap = direction_difference(reference_direction, other_direction)
    overlap = centred_overlap(reference, other)
    print(f"{label}: {reference_name} length {reference_length:5.2f} width {reference_width:4.2f} | "
          f"{other_name} length {other_length:5.2f} width {other_width:4.2f} | "
          f"length ratio {ratio:4.2f} | direction gap {gap:4.1f} deg | overlap {overlap:.2f} | fit {fit:.1f} dB")
    return ratio, gap, overlap, reference_length


def print_summary(label, rows):
    ratios, gaps, overlaps, lengths = (np.array(column) for column in zip(*rows))
    long_blur = lengths >= np.median(lengths)
    print(f"{label} MEAN over {len(rows)}: length ratio {ratios.mean():.2f} (std {ratios.std():.2f}, "
          f"mean |ratio - 1| {np.abs(ratios - 1).mean():.2f}) | direction gap {gaps.mean():.1f} deg | "
          f"overlap {overlaps.mean():.2f}")
    print(f"{label} LONGER HALF: length ratio {ratios[long_blur].mean():.2f} | "
          f"direction gap {gaps[long_blur].mean():.1f} deg | overlap {overlaps[long_blur].mean():.2f}")


def gradient_magnitude(image):
    grey = image.mean(0)
    horizontal = (grey[:, 1:] - grey[:, :-1])[BORDER:-BORDER, BORDER:-BORDER].abs().mean()
    vertical = (grey[1:, :] - grey[:-1, :])[BORDER:-BORDER, BORDER:-BORDER].abs().mean()
    return (horizontal + vertical).item()


def learned_kernels(train_cameras, trajectory, sharp_render, pass_renderer):
    """For every training view the kernel between the sharp render and the training composite."""
    kernels, fits = [], []
    for camera in train_cameras:
        sharp = sharp_render(camera)
        poses, _ = trajectory.model(trajectory.get_Rt(camera), camera.uid)
        passes, _ = pass_renderer(poses, camera)
        weights, mask = trajectory.get_weight_and_mask(passes, camera.uid)
        composite = (torch.sum(weights * passes, dim=0) * mask + sharp * (1 - mask)).clamp(0, 1)
        kernel, fit, _ = fit_kernel(sharp, composite)
        kernels.append(kernel)
        fits.append(fit)
    return kernels, fits


def known_cases(test_cameras, train_cameras):
    """(file stem, test index, training index) of every synthetic blurry image."""
    cases = []
    stride = len(train_cameras) // (len(test_cameras) * KNOWN_KERNELS_PER_TEST_VIEW)
    for test_index in range(len(test_cameras)):
        for repeat in range(KNOWN_KERNELS_PER_TEST_VIEW):
            train_index = ((test_index * KNOWN_KERNELS_PER_TEST_VIEW + repeat) * max(stride, 1)) % len(train_cameras)
            cases.append((f"test{test_index}_kernel{train_index:02d}", test_index, train_index))
    return cases


def export_stage(work, train_cameras, test_cameras, trajectory, sharp_render, pass_renderer):
    kernels, fits = learned_kernels(train_cameras, trajectory, sharp_render, pass_renderer)
    torch.save({"kernels": torch.stack(kernels).cpu(), "fits": fits}, os.path.join(work, "learned_kernels.pth"))
    blurry_dir = os.path.join(work, "synthetic_blurry")
    os.makedirs(blurry_dir, exist_ok=True)
    for stem, test_index, train_index in known_cases(test_cameras, train_cameras):
        sharp = test_cameras[test_index].original_image.cuda()
        save_image(blur_with(sharp, kernels[train_index]), os.path.join(blurry_dir, stem + ".png"))
    print(f"learned kernels of {len(kernels)} training views saved (single-kernel fit {np.mean(fits):.1f} dB on average)")
    print(f"synthetic blurry test images written to {blurry_dir}")


def compare_stage(work, prior_dir, train_cameras, test_cameras, sharp_render):
    saved = torch.load(os.path.join(work, "learned_kernels.pth"))
    kernels = saved["kernels"].cuda()

    print("== KNOWN: kernel applied to a sharp test image vs kernel fitted to the network's output")
    known_rows = []
    for stem, _, train_index in known_cases(test_cameras, train_cameras):
        blurry = load_image(os.path.join(work, "synthetic_blurry", stem + ".png"))
        deblurred = load_image(os.path.join(work, "synthetic_deblurred", stem + ".png"))
        fitted, fit, _ = fit_kernel(deblurred, blurry)
        known_rows.append(compare_line(stem, kernels[train_index], fitted, "applied", "fitted", fit))
    print_summary("KNOWN", known_rows)

    print("== TRAIN: CoMoGaussian's learned kernel vs kernel implied by the 2D network")
    train_rows = []
    for index, camera in enumerate(train_cameras):
        blurry = camera.original_image.cuda()
        deblurred = load_image(os.path.join(prior_dir, camera.image_name + ".png"))
        prior, fit, _ = fit_kernel(deblurred, blurry)
        train_rows.append(compare_line(f"view {camera.uid:2d}", kernels[index], prior, "learned", "prior", fit))
    print_summary("TRAIN", train_rows)

    print("== TEST: fine detail of the scene's sharp renders relative to the sharp ground truth")
    ratios = []
    for index, camera in enumerate(test_cameras):
        ratio = gradient_magnitude(sharp_render(camera)) / gradient_magnitude(camera.original_image.cuda())
        ratios.append(ratio)
        print(f"test {index}: gradient magnitude render / truth {ratio:.3f}")
    print(f"TEST MEAN gradient magnitude render / truth {np.mean(ratios):.3f}")


@torch.no_grad()
def main():
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--stage", choices=("export", "compare"), required=True)
    parser.add_argument("--prior_dir")
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    background = torch.zeros(3, device="cuda")
    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()
    os.makedirs(args.work, exist_ok=True)

    def sharp_render(camera):
        return render(camera, gaussians, pipeline, background, kernel_size=dataset.kernel_size)["render"].clamp(0, 1)

    if args.stage == "export":
        trajectory = load_kernel(dataset.model_path, args.iteration, len(train_cameras), plain_passes=True)

        def pass_renderer(poses, camera):
            return plain_passes_of(poses, camera, trajectory, gaussians, pipeline, background, dataset.kernel_size)

        export_stage(args.work, train_cameras, test_cameras, trajectory, sharp_render, pass_renderer)
    else:
        compare_stage(args.work, args.prior_dir, train_cameras, test_cameras, sharp_render)


if __name__ == "__main__":
    main()
