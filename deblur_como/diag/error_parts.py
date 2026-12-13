"""How much of a run's test error is displacement, how much is colour, how much is left?

    python error_parts.py <run> <iteration>

Uses the test renders the training script saved (model/TEST, test poses as given).
For every view it reports PSNR against the ground truth
    raw            : as rendered
    + shift        : after the single sub-pixel translation that fits best
    + shift+colour : after that translation and a per-channel gain and offset fitted to the GT
The first step removes a rigid displacement of the scene, the second a brightness or
colour bias. What remains is missing or wrong detail.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MAX_SHIFT_PX = 2.0
STEP_PX = 0.25
BORDER_PX = 4


def load(path):
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1)


def translate(image, dx, dy):
    """Image content moved by (dx, dy) pixels, bilinear."""
    _, height, width = image.shape
    theta = torch.tensor([[1.0, 0.0, -2.0 * dx / width], [0.0, 1.0, -2.0 * dy / height]])
    grid = F.affine_grid(theta[None], (1, 3, height, width), align_corners=False)
    return F.grid_sample(image[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


def interior(image):
    return image[:, BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX]


def psnr(a, b):
    return (-10.0 * torch.log10(((interior(a) - interior(b)) ** 2).mean())).item()


def best_translation(render, target):
    steps = np.arange(-MAX_SHIFT_PX, MAX_SHIFT_PX + STEP_PX / 2, STEP_PX)
    best = (0.0, 0.0, psnr(render, target))
    for dy in steps:
        for dx in steps:
            value = psnr(translate(render, float(dx), float(dy)), target)
            if value > best[2]:
                best = (float(dx), float(dy), value)
    return best


def fit_colour(render, target):
    """Per-channel least-squares gain and offset mapping the render onto the target."""
    fitted = torch.empty_like(render)
    gains = []
    for channel in range(3):
        x = interior(render)[channel].flatten()
        y = interior(target)[channel].flatten()
        design = torch.stack([x, torch.ones_like(x)], dim=1)
        gain, offset = torch.linalg.lstsq(design, y[:, None]).solution[:, 0]
        fitted[channel] = render[channel] * gain + offset
        gains.append(gain.item())
    return fitted, gains


def main():
    run, iteration = Path(sys.argv[1]), sys.argv[2]
    test_dir = run / "model/TEST"
    totals = np.zeros(3)
    views = sorted(test_dir.glob("GT_*.png"))
    for gt_path in views:
        view = gt_path.stem.split("_")[1]
        target = load(gt_path)
        render = load(test_dir / f"img_{iteration}_{view}.png")
        raw = psnr(render, target)
        dx, dy, shifted_psnr = best_translation(render, target)
        recoloured, gains = fit_colour(translate(render, dx, dy), target)
        coloured_psnr = psnr(recoloured, target)
        totals += (raw, shifted_psnr, coloured_psnr)
        gain_text = ", ".join(f"{gain:.3f}" for gain in gains)
        print(f"{run.name} view {view}: raw {raw:.2f} | + shift ({dx:+.2f}, {dy:+.2f}) {shifted_psnr:.2f} "
              f"| + colour {coloured_psnr:.2f} (gains R,G,B {gain_text})")
    raw, shifted, coloured = totals / len(views)
    print(f"{run.name} MEAN: raw {raw:.2f} | + shift {shifted:.2f} | + shift+colour {coloured:.2f}")


if __name__ == "__main__":
    main()
