"""Side-by-side picture and per-view numbers for two runs' saved test renders.

    python compare_test_views.py <run A> <run B> <iteration> <output png>

Each run directory has model/TEST/GT_<view>.png and model/TEST/img_<iteration>_<view>.png,
written by the training script at its evaluation steps (test poses as given, no alignment).

Per view it prints PSNR and two things that separate "blurry" from "shifted":
    shift : the integer (dx, dy) translation of the render that maximises PSNR against the GT
    PSNR after that shift
The picture has one row per view: GT | run A | run B | abs error A x4 | abs error B x4.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MAX_SHIFT_PX = 6
ERROR_GAIN = 4.0
BORDER_PX = MAX_SHIFT_PX


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(a, b):
    return -10.0 * np.log10(np.mean((a - b) ** 2))


def crop(image):
    return image[BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX]


def best_shift(render, target):
    """Integer shift of the render with the highest PSNR, scored on the interior only."""
    best = (0, 0, psnr(crop(render), crop(target)))
    for dy in range(-MAX_SHIFT_PX, MAX_SHIFT_PX + 1):
        for dx in range(-MAX_SHIFT_PX, MAX_SHIFT_PX + 1):
            shifted = np.roll(render, (dy, dx), axis=(0, 1))
            value = psnr(crop(shifted), crop(target))
            if value > best[2]:
                best = (dx, dy, value)
    return best


def to_uint8(image):
    return (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


def main():
    run_a, run_b = Path(sys.argv[1]), Path(sys.argv[2])
    iteration, output_path = sys.argv[3], sys.argv[4]
    rows = []
    for gt_path in sorted((run_a / "model/TEST").glob("GT_*.png")):
        view = gt_path.stem.split("_")[1]
        target = load(gt_path)
        renders = [load(run / "model/TEST" / f"img_{iteration}_{view}.png") for run in (run_a, run_b)]
        cells = [target]
        errors = []
        line = f"view {view}"
        for name, render in zip((run_a.name, run_b.name), renders):
            dx, dy, shifted_psnr = best_shift(render, target)
            line += f" | {name}: PSNR {psnr(render, target):.2f}, best shift ({dx:+d},{dy:+d}) -> {shifted_psnr:.2f}"
            cells.append(render)
            errors.append(np.abs(render - target) * ERROR_GAIN)
        print(line)
        rows.append(np.concatenate(cells + errors, axis=1))
    Image.fromarray(to_uint8(np.concatenate(rows, axis=0))).save(output_path)


if __name__ == "__main__":
    main()
