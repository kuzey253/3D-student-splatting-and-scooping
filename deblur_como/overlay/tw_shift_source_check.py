"""Where does the uniform image shift of the window-trained scene come from?

    TW_WINDOWS=4 python tw_shift_source_check.py -m <window model dir> --iteration N \
        --reference_ply <point_cloud.ply of the original CoMoGaussian run, same iteration>

Needs point_cloud/iteration_N/como_kernel.pth in the window model (saved by train_tw.py).
With --plain_passes the model is one trained by the ORIGINAL train.py (kernel saved by
train_orig_keep_kernel.py): its composite is num_warp plain renders, one per trajectory pose,
and the "renderer" column has no meaning (printed as zero).
All shifts are in pixels and say how far the content of the first image is displaced
relative to the content of the second one.

TEST views (sharp ground truth exists):
    window scene vs truth, reference scene vs truth

TRAIN views, one line each:
    scene      : window scene vs reference scene, both rendered sharp at the given pose
    renderer   : window passes (uniform weights) vs 129 plain renders along the same
                 learned trajectory. Not zero = the window render itself displaces.
    predicted  : displacement of the training composite relative to the sharp render at
                 the given pose, computed from the learned trajectory, pixel weights and mask
    measured   : the same displacement measured on the images
    blurry     : the blurry training image vs the reference scene's sharp render
    residual   : the training composite vs the blurry training image

The last three compare a blurred image with a sharp one (or two blurred ones), so both
images are low-passed first (Gaussian, LOWPASS_SIGMA px); a symmetric low-pass keeps the
displacement of the content and removes the mismatch in sharpness.

If the composite is displaced by c, the scene has to sit at -c for the composite to land
on the blurry image, so "scene" close to minus "predicted" means the shift comes from the
learned trajectory / weights / mask and not from the renderer.
"""
import os
from argparse import ArgumentParser

import torch
import torch.nn.functional as F

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from gaussian_renderer.twindow import project_pix, render_tw
from scene import Scene, GaussianModel
from scene.como_kernel import CoMoKernel

NUM_WARP = 9
VIEW_DIM = 64
TOTAL_ITERATIONS = 40000
WINDOWS = int(os.environ.get("TW_WINDOWS", "4"))
SUBSTEPS_PER_SEGMENT = 16
BORDER = 24
LOWPASS_SIGMA = 8.0


def translate(image, shift):
    """Image sampled at x + shift, so its content moves by -shift."""
    height, width = image.shape[-2:]
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=image.device),
        torch.arange(width, dtype=torch.float32, device=image.device),
        indexing="ij",
    )
    grid_x = 2.0 * (xs + shift[0]) / (width - 1) - 1.0
    grid_y = 2.0 * (ys + shift[1]) / (height - 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)[None]
    return F.grid_sample(image[None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0]


def lowpass(image, sigma):
    radius = int(3 * sigma)
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float32, device=image.device)
    taps = torch.exp(-0.5 * (offsets / sigma) ** 2)
    taps = taps / taps.sum()
    channels = image.shape[0]
    padded = F.pad(image[None], (radius, radius, radius, radius), mode="replicate")
    rows = F.conv2d(padded, taps.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    return F.conv2d(rows, taps.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)[0]


def content_shift(image, reference, iterations=12, lowpass_sigma=None):
    """Displacement (dx, dy) of image's content relative to reference's content.

    Least-squares global translation (Lucas-Kanade): finds d with image(x + d) = reference(x).
    """
    image = image.mean(0, keepdim=True)
    reference = reference.mean(0, keepdim=True)
    if lowpass_sigma is not None:
        image = lowpass(image, lowpass_sigma)
        reference = lowpass(reference, lowpass_sigma)
    shift = torch.zeros(2, device=image.device)
    for _ in range(iterations):
        moved = translate(image, shift)
        gradient_x = (moved[:, :, 2:] - moved[:, :, :-2])[:, 1:-1] * 0.5
        gradient_y = (moved[:, 2:, :] - moved[:, :-2, :])[:, :, 1:-1] * 0.5
        residual = (reference - moved)[:, 1:-1, 1:-1]
        inner = slice(BORDER, -BORDER)
        gx = gradient_x[:, inner, inner].reshape(-1)
        gy = gradient_y[:, inner, inner].reshape(-1)
        r = residual[:, inner, inner].reshape(-1)
        normal = torch.stack([torch.stack([gx @ gx, gx @ gy]), torch.stack([gx @ gy, gy @ gy])])
        shift = shift + torch.linalg.solve(normal, torch.stack([gx @ r, gy @ r]))
    return shift


def check_shift_estimator(image):
    """The estimator must recover a known shift before any of its numbers are used."""
    known = torch.tensor([0.30, -0.60], device=image.device)
    # translate(image, known)(x) = image(x + known): image is displaced by +known relative to it
    for sigma in (None, LOWPASS_SIGMA):
        recovered = content_shift(image, translate(image, known), lowpass_sigma=sigma)
        assert (recovered - known).abs().max() < 0.03, f"shift estimator failed (low-pass {sigma}): {recovered.tolist()}"


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean())).item()


def load_kernel(model_path, iteration, num_views, plain_passes):
    kernel = CoMoKernel(num_views=num_views, view_dim=VIEW_DIM, num_warp=NUM_WARP, method="rk4",
                        adjoint=False, iteration=TOTAL_ITERATIONS).cuda()
    if not plain_passes:
        kernel.model.mlp_mask = torch.nn.Conv2d(32 * WINDOWS, 1, 1, bias=False).cuda()
    state_path = os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "como_kernel.pth")
    kernel.model.load_state_dict(torch.load(state_path))
    kernel.model.eval()
    return kernel


def window_passes(poses, camera, kernel, gaussians, pipeline, background):
    """The WINDOWS passes of train_tw.py and the trajectory index each one is rendered at."""
    stride = (len(poses) - 1) // WINDOWS
    passes = []
    middle_indices = []
    for index in range(WINDOWS):
        start = kernel.get_cam(camera, poses[index * stride])
        middle = kernel.get_cam(camera, poses[index * stride + stride // 2])
        end = kernel.get_cam(camera, poses[(index + 1) * stride])
        passes.append(render_tw(middle, start, end, gaussians, pipeline, background)["render"])
        middle_indices.append(index * stride + stride // 2)
    return torch.stack(passes, dim=0), middle_indices


def plain_passes_of(poses, camera, kernel, gaussians, pipeline, background, kernel_size):
    """The passes of the original train.py: one plain render per trajectory pose."""
    passes = [render(kernel.get_cam(camera, pose), gaussians, pipeline, background, kernel_size=kernel_size)["render"]
              for pose in poses]
    return torch.stack(passes, dim=0), list(range(len(poses)))


def dense_exposure(poses, camera, kernel, gaussians, pipeline, background, kernel_size):
    """Mean of plain renders along the trajectory, poses interpolated between the learned ones."""
    total = torch.zeros_like(camera.original_image.cuda())
    weight_sum = 0.0
    last_segment = len(poses) - 2
    for segment in range(len(poses) - 1):
        for step in range(SUBSTEPS_PER_SEGMENT + 1):
            is_shared_end = step == SUBSTEPS_PER_SEGMENT and segment != last_segment
            if is_shared_end:
                continue
            fraction = step / SUBSTEPS_PER_SEGMENT
            pose = (1.0 - fraction) * poses[segment] + fraction * poses[segment + 1]
            is_trajectory_end = (segment == 0 and step == 0) or (segment == last_segment and step == SUBSTEPS_PER_SEGMENT)
            weight = 0.5 if is_trajectory_end else 1.0
            cam = kernel.get_cam(camera, pose)
            total += weight * render(cam, gaussians, pipeline, background, kernel_size=kernel_size)["render"]
            weight_sum += weight
    return total / weight_sum


def pose_displacements(poses, camera, kernel, points):
    """Median on-screen displacement of the scene's points in every trajectory pose, relative to the given pose."""
    given = project_pix(camera, points)
    return torch.stack([(project_pix(kernel.get_cam(camera, pose), points) - given).median(0).values for pose in poses])


def fmt(shift):
    return f"({shift[0].item():+.2f}, {shift[1].item():+.2f})"


@torch.no_grad()
def main():
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--reference_ply", required=True)
    parser.add_argument("--plain_passes", action="store_true")
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    reference = GaussianModel(dataset.sh_degree)
    reference.load_ply(args.reference_ply)
    background = torch.zeros(3, device="cuda")
    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()
    kernel = load_kernel(dataset.model_path, args.iteration, len(train_cameras), args.plain_passes)

    def sharp(camera, model):
        return render(camera, model, pipeline, background, kernel_size=dataset.kernel_size)

    check_shift_estimator(test_cameras[0].original_image.cuda())

    print("== TEST views: content shift relative to the sharp ground truth")
    test_window, test_reference = [], []
    for index, camera in enumerate(test_cameras):
        truth = camera.original_image.cuda()
        window_image = sharp(camera, gaussians)["render"]
        reference_image = sharp(camera, reference)["render"]
        test_window.append(content_shift(window_image, truth))
        test_reference.append(content_shift(reference_image, truth))
        print(f"test {index}: window scene {fmt(test_window[-1])} PSNR {psnr(window_image, truth):.2f} | "
              f"reference scene {fmt(test_reference[-1])} PSNR {psnr(reference_image, truth):.2f}")
    print(f"TEST MEAN: window scene {fmt(torch.stack(test_window).mean(0))} | "
          f"reference scene {fmt(torch.stack(test_reference).mean(0))}")

    print("== TRAIN views")
    rows = {name: [] for name in ("scene", "renderer", "predicted", "measured", "blurry", "residual", "uniform_centre",
                                  "all_poses_centre", "middle_pose")}
    for camera in train_cameras:
        window_package = sharp(camera, gaussians)
        window_sharp = window_package["render"]
        reference_sharp = sharp(camera, reference)["render"]
        blurry = camera.original_image.cuda()
        poses, _ = kernel.model(kernel.get_Rt(camera), camera.uid)

        if args.plain_passes:
            passes, middle_indices = plain_passes_of(poses, camera, kernel, gaussians, pipeline, background, dataset.kernel_size)
            dense = passes.mean(0)
        else:
            passes, middle_indices = window_passes(poses, camera, kernel, gaussians, pipeline, background)
            dense = dense_exposure(poses, camera, kernel, gaussians, pipeline, background, dataset.kernel_size)
        weights, mask = kernel.get_weight_and_mask(passes, camera.uid)
        composite = torch.sum(weights * passes, dim=0) * mask + window_sharp * (1 - mask)

        points = gaussians.get_xyz[window_package["visibility_filter"]]
        displacements = pose_displacements(poses, camera, kernel, points)
        middle_displacements = displacements[middle_indices]
        # per pixel: mask * sum_k weight_k * displacement of pass k; the sharp part (1 - mask) is not displaced
        weighted = (mask[None] * weights * middle_displacements[:, :, None, None]).sum(0)
        predicted = weighted.mean(dim=(1, 2))

        rows["scene"].append(content_shift(window_sharp, reference_sharp))
        rows["renderer"].append(content_shift(passes.mean(0), dense))
        rows["predicted"].append(predicted)
        rows["measured"].append(content_shift(composite, window_sharp, lowpass_sigma=LOWPASS_SIGMA))
        rows["blurry"].append(content_shift(blurry, reference_sharp, lowpass_sigma=LOWPASS_SIGMA))
        rows["residual"].append(content_shift(composite, blurry, lowpass_sigma=LOWPASS_SIGMA))
        rows["uniform_centre"].append(middle_displacements.mean(0))
        window_weights = weights.mean(dim=(1, 2, 3)).tolist()
        all_poses_centre = displacements.mean(0)
        given_pose_index = len(poses) // 2
        rows["all_poses_centre"].append(all_poses_centre)
        rows["middle_pose"].append(displacements[given_pose_index])
        print(
            f"view {camera.uid:2d}: scene {fmt(rows['scene'][-1])} | renderer {fmt(rows['renderer'][-1])} "
            f"(windows vs dense {psnr(passes.mean(0), dense):.1f} dB) | predicted {fmt(predicted)} | "
            f"measured {fmt(rows['measured'][-1])} | blurry {fmt(rows['blurry'][-1])} | "
            f"residual {fmt(rows['residual'][-1])} | "
            f"pass centres mean {fmt(rows['uniform_centre'][-1])} | mask {mask.mean().item():.2f} | "
            f"pass weights {' '.join(f'{w:.2f}' for w in window_weights)} | fit {psnr(composite, blurry):.1f} dB"
        )

    print("== TRAIN MEAN (std)")
    for name, values in rows.items():
        stacked = torch.stack(values)
        print(f"{name:15s} {fmt(stacked.mean(0))}  std {fmt(stacked.std(0))}")
    scene_shifts = torch.stack(rows["scene"])
    for name in ("predicted", "measured"):
        other = -torch.stack(rows[name])
        for axis, label in enumerate("xy"):
            pair = torch.stack([scene_shifts[:, axis], other[:, axis]])
            print(f"correlation over views, scene vs minus {name}, {label}: {torch.corrcoef(pair)[0, 1].item():+.2f}")


if __name__ == "__main__":
    main()
