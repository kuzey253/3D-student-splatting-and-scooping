"""Is a run's test render shifted against the ground truth, and is the shift the same everywhere?

    python local_shift_map.py <run> <iteration>

For every test view saved by the training script (model/TEST), the image is cut into
blocks and each block gets the translation of the render that best matches the GT,
searched at half-pixel steps. A uniform map means a rigid image shift (a camera offset);
a map that changes across the image means the geometry itself is displaced.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BLOCK_PX = 100
MAX_SHIFT_PX = 3.0
STEP_PX = 0.5


def load(path):
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1)


def translate(image, dx, dy):
    """Image content moved by (dx, dy) pixels, bilinear."""
    _, height, width = image.shape
    theta = torch.tensor([[1.0, 0.0, -2.0 * dx / width], [0.0, 1.0, -2.0 * dy / height]])
    grid = F.affine_grid(theta[None], (1, 3, height, width), align_corners=False)
    return F.grid_sample(image[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


def block_errors(render, target):
    """Mean squared error per block, as a (rows, cols) tensor."""
    squared = ((render - target) ** 2).mean(0, keepdim=True)
    return F.avg_pool2d(squared[None], BLOCK_PX)[0, 0]


def shift_map(render, target):
    steps = np.arange(-MAX_SHIFT_PX, MAX_SHIFT_PX + STEP_PX / 2, STEP_PX)
    best_error = block_errors(render, target)
    unshifted_error = best_error.clone()
    best_dx = torch.zeros_like(best_error)
    best_dy = torch.zeros_like(best_error)
    for dy in steps:
        for dx in steps:
            error = block_errors(translate(render, float(dx), float(dy)), target)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best_dx = torch.where(better, torch.full_like(best_dx, float(dx)), best_dx)
            best_dy = torch.where(better, torch.full_like(best_dy, float(dy)), best_dy)
    return best_dx, best_dy, unshifted_error, best_error


def psnr(mse):
    return -10.0 * torch.log10(mse.mean()).item()


def main():
    run, iteration = Path(sys.argv[1]), sys.argv[2]
    test_dir = run / "model/TEST"
    for gt_path in sorted(test_dir.glob("GT_*.png")):
        view = gt_path.stem.split("_")[1]
        target = load(gt_path)
        render = load(test_dir / f"img_{iteration}_{view}.png")
        dx, dy, before, after = shift_map(render, target)
        print(f"{run.name} view {view}: PSNR {psnr(before):.2f} -> {psnr(after):.2f} with per-block shifts")
        print("  dx per block:")
        for row in dx.tolist():
            print("   ", " ".join(f"{value:+.1f}" for value in row))
        print("  dy per block:")
        for row in dy.tolist():
            print("   ", " ".join(f"{value:+.1f}" for value in row))


if __name__ == "__main__":
    main()
