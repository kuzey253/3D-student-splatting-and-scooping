"""Collect the Mip-NeRF 360 zoom-out results into one markdown table.

Reads, for every scene of a run directory,
  <run>/<scene>_nu1e4/window_eval_360/window_eval_360.json   (our SSS render modes)
  <run>/gb_official/<scene>.render.log                       (official Gaussian Blending code)
and writes per-scene PSNR tables plus the 9-scene and 7-scene means.
"""

import argparse
import json
import re
from pathlib import Path

SCENES = ["bicycle", "flowers", "garden", "stump", "treehill", "room", "counter", "kitchen", "bonsai"]
EXTRA_SCENES = {"flowers", "treehill"}
SCALES = ["1", "1/2", "1/4", "1/8"]
MODES = [
    ("point", "SSS, point sample"),
    ("mip", "SSS + 2D filter"),
    ("w1", "SSS + 1 window"),
    ("w2", "SSS + 2 windows"),
    ("w4", "SSS + 4 windows"),
    ("ss", "SSS, 4x4 supersampling"),
]
GB_LABEL = "GB, official code (our run)"
PSNR_PATTERN = re.compile(r"psnr_avg: ([0-9.]+)")


def read_sss_scene(run_dir, scene):
    """Return {mode label: [psnr per scale]} for one SSS scene."""
    path = run_dir / f"{scene}_nu1e4" / "window_eval_360" / "window_eval_360.json"
    data = json.loads(path.read_text())
    return {label: data[mode]["psnr"] for mode, label in MODES}


def read_gb_scene(run_dir, scene):
    """Return the four PSNR values the official GB render script printed."""
    log = (run_dir / "gb_official" / f"{scene}.render.log").read_text()
    values = [float(match) for match in PSNR_PATTERN.findall(log)]
    if len(values) != len(SCALES):
        raise ValueError(f"{scene}: expected {len(SCALES)} PSNR lines, found {len(values)}")
    return values


def mean_rows(per_scene, scenes):
    """Average every method's per-scale PSNR over the given scenes."""
    labels = list(per_scene[scenes[0]].keys())
    result = {}
    for label in labels:
        columns = zip(*(per_scene[scene][label] for scene in scenes))
        result[label] = [sum(column) / len(scenes) for column in columns]
    return result


def format_table(title, rows):
    """Format one {label: [psnr per scale]} block as a markdown table."""
    lines = [f"### {title}", "", "| method | " + " | ".join(SCALES) + " | mean |", "| --- | --- | --- | --- | --- | --- |"]
    for label, values in rows.items():
        cells = " | ".join(f"{value:.2f}" for value in values)
        lines.append(f"| {label} | {cells} | {sum(values) / len(values):.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    per_scene = {}
    for scene in SCENES:
        rows = read_sss_scene(args.run, scene)
        rows[GB_LABEL] = read_gb_scene(args.run, scene)
        per_scene[scene] = rows

    standard_scenes = [scene for scene in SCENES if scene not in EXTRA_SCENES]
    blocks = [
        "# Mip-NeRF 360 zoom-out, PSNR (dB)\n",
        format_table("Mean over 9 scenes", mean_rows(per_scene, SCENES)),
        format_table("Mean over 7 scenes (without flowers, treehill)", mean_rows(per_scene, standard_scenes)),
    ]
    blocks += [format_table(scene, per_scene[scene]) for scene in SCENES]
    args.out.write_text("\n".join(blocks))
    print(args.out.read_text())


if __name__ == "__main__":
    main()
