"""Cross-check of the two Mip-NeRF 360 zoom-out evaluators (ours and official Gaussian Blending).

For every scene and test scale it checks that
  1. the test views are the same (every 8th image of the sorted list; names and count),
  2. the ground truth of scripts/window_eval_360.py equals the ground truth the official GB code
     saved with `render.py --vis` (same size, maximum difference in 8-bit levels),
  3. the GB renders, scored by our PSNR against our ground truth, reproduce the PSNR GB printed.
     GB's render.py passes an unbatched (3, H, W) image to its psnr(), which therefore averages the
     PSNR of the three colour channels; both definitions are reported.

    python scripts/m360_crosscheck.py --run <runs/m360_...> --out <file.md>
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[2]
DATA_ROOTS = [WORKSPACE / "data" / "mipnerf360", WORKSPACE / "data" / "mipnerf360_extra"]
SCENES = ["bicycle", "flowers", "garden", "stump", "treehill", "room", "counter", "kitchen", "bonsai"]
OUTDOOR = {"bicycle", "flowers", "garden", "stump", "treehill"}
SCALES = [1, 2, 4, 8]
LLFF_HOLD = 8
PSNR_PATTERN = re.compile(r"psnr_avg: ([0-9.]+)")


def scene_dir(scene):
    """Data folder of a scene (the two extra scenes live in a separate root)."""
    for root in DATA_ROOTS:
        if (root / scene / "images").is_dir():
            return root / scene
    raise FileNotFoundError(scene)


def test_image_paths(scene):
    """Full-size images of the test views: every 8th of the list sorted by name without extension."""
    paths = sorted((scene_dir(scene) / "images").iterdir(), key=lambda path: path.stem)
    return paths[::LLFF_HOLD]


def our_ground_truth(image_path, factor):
    """Ground truth of window_eval_360.py as an 8-bit array (H, W, 3)."""
    with Image.open(image_path) as image:
        size = round(image.size[0] / factor), round(image.size[1] / factor)
        resized = image.convert("RGB").resize(size, resample=Image.Resampling.BOX)
    return np.array(resized)


def read_png(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def psnr_of(image, truth):
    """PSNR of two 8-bit images, same formula as window_eval_360.py."""
    difference = image.astype(np.float64) / 255.0 - truth.astype(np.float64) / 255.0
    return -10.0 * math.log10(max((difference ** 2).mean(), 1e-12))


def psnr_per_channel(image, truth):
    """Mean of the three per-channel PSNR values: what GB's render.py computes."""
    return sum(psnr_of(image[..., channel], truth[..., channel]) for channel in range(3)) / 3.0


def gb_printed_psnr(run_dir, scene):
    log = (run_dir / "gb_official" / f"{scene}.render.log").read_text()
    return [float(match) for match in PSNR_PATTERN.findall(log)]


def check_scene(run_dir, scene):
    """Return one result row per test scale of a scene."""
    factor = 4 if scene in OUTDOOR else 2
    image_paths = test_image_paths(scene)
    our_views = json.loads((run_dir / f"{scene}_nu1e4" / "window_eval_360" / "window_eval_360.json").read_text())["_views"]
    printed = gb_printed_psnr(run_dir, scene)

    rows = []
    for scale, printed_psnr in zip(SCALES, printed):
        gb_dir = run_dir / "gb_official" / scene / f"test_{scale}.0" / "ours_-1"
        gb_truth_paths = sorted((gb_dir / "gt").glob("*.png"))
        gb_render_paths = sorted((gb_dir / "renders").glob("*.png"))

        same_size = True
        max_difference = 0
        psnr_values = []
        channel_psnr_values = []
        for image_path, gb_truth_path, gb_render_path in zip(image_paths, gb_truth_paths, gb_render_paths):
            truth = our_ground_truth(image_path, factor * scale)
            gb_truth = read_png(gb_truth_path)
            if truth.shape != gb_truth.shape:
                same_size = False
                continue
            max_difference = max(max_difference, int(np.abs(truth.astype(int) - gb_truth.astype(int)).max()))
            render = read_png(gb_render_path)
            psnr_values.append(psnr_of(render, truth))
            channel_psnr_values.append(psnr_per_channel(render, truth))

        rows.append({
            "scene": scene,
            "scale": scale,
            "views": f"{len(image_paths)} / {our_views} / {len(gb_truth_paths)}",
            "views_equal": len(image_paths) == our_views == len(gb_truth_paths),
            "same_size": same_size,
            "max_difference": max_difference,
            "rescored": sum(psnr_values) / len(psnr_values) if psnr_values else float("nan"),
            "rescored_per_channel": sum(channel_psnr_values) / len(channel_psnr_values) if channel_psnr_values else float("nan"),
            "printed": printed_psnr,
        })
    return rows


def format_report(rows):
    lines = [
        "# Cross-check: our Mip-NeRF 360 evaluator vs official Gaussian Blending render.py", "",
        "views = expected / our evaluator / GB; GT diff = largest difference of the two ground truths in 8-bit levels;",
        "re-scored = GB renders (saved PNG) scored with our PSNR on our ground truth.", "",
        "per-channel = the same renders scored with GB's definition (mean of the three channel PSNRs).", "",
        "| scene | scale | views | GT size equal | GT diff | GB printed | per-channel | re-scored | gap |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        gap = row["rescored"] - row["printed"]
        lines.append(
            f"| {row['scene']} | 1/{row['scale']} | {row['views']} | {row['same_size']} | {row['max_difference']} "
            f"| {row['printed']:.4f} | {row['rescored_per_channel']:.4f} | {row['rescored']:.4f} | {gap:+.4f} |"
        )
    worst_gap = max(abs(row["rescored"] - row["printed"]) for row in rows)
    worst_difference = max(row["max_difference"] for row in rows)
    worst_channel_gap = max(abs(row["rescored_per_channel"] - row["printed"]) for row in rows)
    all_views = all(row["views_equal"] for row in rows)
    all_sizes = all(row["same_size"] for row in rows)
    lines += ["", f"Summary: views equal {all_views}; GT sizes equal {all_sizes}; "
                  f"largest GT difference {worst_difference} levels; largest PSNR gap {worst_gap:.4f} dB "
                  f"(with GB's per-channel definition {worst_channel_gap:.4f} dB)."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for scene in SCENES:
        rows += check_scene(args.run, scene)
    report = format_report(rows)
    args.out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
