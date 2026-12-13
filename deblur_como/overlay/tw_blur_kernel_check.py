"""What does the real blur of every training image look like, relative to its given pose?

    python tw_blur_kernel_check.py -m <model dir of a good sharp scene> --iteration N --out <png>

For every training view one blur kernel K is fitted so that

    blurry image = K applied to the scene's sharp render at the given (COLMAP) pose,

in linear light (the dataset averaged its exposure in linear light). K is non-negative and
sums to one; K(u) is the share of the exposure during which the content sat u pixels away
from where the given pose puts it. One kernel per image ignores that blur depends on depth,
so it shows the average picture only.

Printed per view:
    centre   : centre of mass of K (0 = the blur is centred on the given pose)
    peak     : where K is largest, and the share of the exposure within 1.5 px of that point
    at pose  : share of the exposure within 1.5 px of the given pose
    length   : distance between the two farthest points holding 90 % of the exposure
    fit      : PSNR of the kernel-blurred sharp render against the blurry image (sharp alone in brackets)
The png shows all kernels (cross = given pose).
"""
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene, GaussianModel

KERNEL_RADIUS = 24
FIT_STEPS = 1500
BORDER = 32
GAMMA = 2.2
NEAR_RADIUS = 1.5
PANEL_SCALE = 5


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean())).item()


def apply_kernel(sharp_linear, kernel):
    """Blur with K in displacement coordinates: output(x) = sum_u K(u) input(x - u)."""
    channels = sharp_linear.shape[0]
    # conv2d correlates, output(x) = sum_j w(j) input(x + j), so the kernel is flipped
    weight = kernel.flip(0, 1)[None, None].repeat(channels, 1, 1, 1)
    return F.conv2d(sharp_linear[None], weight, padding=KERNEL_RADIUS, groups=channels)[0]


def fit_kernel(sharp, blurry):
    """Non-negative, unit-sum kernel minimising the squared error in the image interior."""
    size = 2 * KERNEL_RADIUS + 1
    logits = torch.zeros(size * size, device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.05)
    sharp_linear = sharp.clamp(1e-6, 1.0) ** GAMMA
    inner = (slice(None), slice(BORDER, -BORDER), slice(BORDER, -BORDER))
    with torch.enable_grad():
        for _ in range(FIT_STEPS):
            kernel = torch.softmax(logits, dim=0).view(size, size)
            blurred = apply_kernel(sharp_linear, kernel).clamp_min(1e-6) ** (1.0 / GAMMA)
            loss = ((blurred - blurry)[inner] ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    kernel = torch.softmax(logits.detach(), dim=0).view(size, size)
    blurred = apply_kernel(sharp_linear, kernel).clamp_min(1e-6) ** (1.0 / GAMMA)
    return kernel, psnr(blurred[inner], blurry[inner]), psnr(sharp[inner], blurry[inner])


def check_kernel_fit(sharp):
    """A known off-centre kernel must be recovered before any fitted kernel is trusted."""
    size = 2 * KERNEL_RADIUS + 1
    known = torch.zeros(size, size, device="cuda")
    # a trail from the pose (displacement 0) to 8 px right / 4 px down, with a dwell at the pose
    for step in range(9):
        known[KERNEL_RADIUS + step // 2, KERNEL_RADIUS + step] = 1.0
    known[KERNEL_RADIUS, KERNEL_RADIUS] = 4.0
    known = known / known.sum()
    blurry = apply_kernel(sharp.clamp(1e-6, 1.0) ** GAMMA, known).clamp_min(1e-6) ** (1.0 / GAMMA)
    fitted, _, _ = fit_kernel(sharp, blurry)
    error = (kernel_centre(fitted) - kernel_centre(known)).abs().max().item()
    assert error < 0.1, f"kernel fit failed: centre error {error:.2f} px"


def displacement_grid():
    offsets = torch.arange(-KERNEL_RADIUS, KERNEL_RADIUS + 1, dtype=torch.float32, device="cuda")
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    return dx, dy


def kernel_centre(kernel):
    dx, dy = displacement_grid()
    return torch.stack([(kernel * dx).sum(), (kernel * dy).sum()])


def share_near(kernel, point):
    dx, dy = displacement_grid()
    near = (dx - point[0]) ** 2 + (dy - point[1]) ** 2 <= NEAR_RADIUS ** 2
    return kernel[near].sum().item()


def kernel_peak(kernel):
    index = int(kernel.argmax())
    size = kernel.shape[0]
    return torch.tensor([index % size - KERNEL_RADIUS, index // size - KERNEL_RADIUS], dtype=torch.float32, device="cuda")


def kernel_length(kernel):
    """Largest distance between two cells of the smallest cell set holding 90 % of the exposure."""
    dx, dy = displacement_grid()
    order = kernel.flatten().argsort(descending=True)
    cumulative = kernel.flatten()[order].cumsum(0)
    count = int((cumulative < 0.9).sum()) + 1
    cells = torch.stack([dx.flatten()[order[:count]], dy.flatten()[order[:count]]], dim=1)
    return torch.cdist(cells, cells).max().item()


def save_panels(kernels, path, columns=8):
    size = (2 * KERNEL_RADIUS + 1) * PANEL_SCALE
    rows = (len(kernels) + columns - 1) // columns
    sheet = np.zeros((rows * (size + 4), columns * (size + 4), 3), dtype=np.uint8)
    for index, kernel in enumerate(kernels):
        panel = (kernel / kernel.max()).sqrt().cpu().numpy()
        panel = np.kron(panel, np.ones((PANEL_SCALE, PANEL_SCALE)))
        panel = np.repeat((panel * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        centre = size // 2
        panel[centre, centre - 6:centre + 7] = (255, 60, 60)
        panel[centre - 6:centre + 7, centre] = (255, 60, 60)
        top = (index // columns) * (size + 4)
        left = (index % columns) * (size + 4)
        sheet[top:top + size, left:left + size] = panel
    Image.fromarray(sheet).save(path)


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

    def sharp_render(camera):
        return render(camera, gaussians, pipeline, background, kernel_size=dataset.kernel_size)["render"].clamp(0, 1)

    check_kernel_fit(sharp_render(train_cameras[0]))

    kernels, centres, at_pose_shares, peak_shares, peak_offsets = [], [], [], [], []
    origin = torch.zeros(2, device="cuda")
    for camera in train_cameras:
        kernel, fit, sharp_fit = fit_kernel(sharp_render(camera), camera.original_image.cuda())
        centre = kernel_centre(kernel)
        peak = kernel_peak(kernel)
        kernels.append(kernel)
        centres.append(centre)
        at_pose_shares.append(share_near(kernel, origin))
        peak_shares.append(share_near(kernel, peak))
        peak_offsets.append(peak.norm().item())
        print(
            f"view {camera.uid:2d}: centre ({centre[0].item():+.2f}, {centre[1].item():+.2f}) | "
            f"peak ({peak[0].item():+.0f}, {peak[1].item():+.0f}) share {peak_shares[-1]:.2f} | "
            f"at pose {at_pose_shares[-1]:.2f} | length {kernel_length(kernel):4.1f} px | "
            f"fit {fit:.2f} dB (sharp {sharp_fit:.2f})"
        )

    centres = torch.stack(centres)
    print(f"ALL VIEWS centre mean ({centres[:, 0].mean().item():+.2f}, {centres[:, 1].mean().item():+.2f}) px, "
          f"std ({centres[:, 0].std().item():.2f}, {centres[:, 1].std().item():.2f}) px")
    print(f"ALL VIEWS share of exposure within {NEAR_RADIUS} px: of the given pose {np.mean(at_pose_shares):.2f}, "
          f"of the kernel's peak {np.mean(peak_shares):.2f}; peak to pose distance mean {np.mean(peak_offsets):.1f} px")
    save_panels(kernels, args.out)
    print(f"kernels saved to {args.out}")


if __name__ == "__main__":
    main()
