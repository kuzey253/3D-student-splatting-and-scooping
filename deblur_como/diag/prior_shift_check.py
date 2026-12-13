"""Does the 2D deblurring network move the image content?

    python prior_shift_check.py <folder of input images> <folder of deblurred images>

For every image present in both folders it reports the sub-pixel translation of the deblurred
copy that fits the input best, and the PSNR before and after that translation. A network that
only sharpens gives a translation near zero; a constant non-zero translation is a pipeline bug.
"""
import sys
from pathlib import Path

import torch

from error_parts import load, best_translation, psnr


def main(input_dir, deblurred_dir):
    for deblurred_path in sorted(Path(deblurred_dir).glob("*.png")):
        input_path = Path(input_dir) / deblurred_path.name
        if not input_path.exists():
            continue
        reference = load(input_path)
        deblurred = load(deblurred_path)
        before = psnr(deblurred, reference)
        dx, dy, after = best_translation(deblurred, reference)
        print(f"{deblurred_path.name}: best shift ({dx:+.2f}, {dy:+.2f}) | PSNR {before:.2f} -> {after:.2f}")


if __name__ == "__main__":
    with torch.no_grad():
        main(sys.argv[1], sys.argv[2])
