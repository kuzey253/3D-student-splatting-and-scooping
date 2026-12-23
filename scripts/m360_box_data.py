"""Mip-NeRF 360 images for the zoom-out protocol of Gaussian Blending (arXiv 2511.15102).

Their loader reads the full-size `images/` folder and box-downsamples (PIL BOX) to
round(width / (r * s)) x round(height / (r * s)), with r = 4 for outdoor and 2 for indoor scenes and
s = 1 for training. This script writes those training-scale images once, losslessly, to
`<scene>/images_box/` (PNG data, original file names), so that SSS can be trained on exactly the same pixels with
`--images images_box --resolution 1` and without any change to its loader.

    python scripts/m360_box_data.py --scenes bicycle garden ... [--workers 4]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[2]
DATA_ROOTS = [
    WORKSPACE / "data" / "mipnerf360",
    WORKSPACE / "data" / "mipnerf360_extra",
]
OUTDOOR = {"bicycle", "flowers", "garden", "stump", "treehill"}
INDOOR = {"bonsai", "counter", "kitchen", "room"}
OUT_FOLDER = "images_box"


def scene_dir(scene):
    """Folder of a scene, wherever it was downloaded to."""
    for root in DATA_ROOTS:
        if (root / scene / "images").is_dir():
            return root / scene
    raise FileNotFoundError(scene)


def base_factor(scene):
    """Downsampling factor of the training resolution (the benchmark's standard)."""
    if scene in OUTDOOR:
        return 4
    if scene in INDOOR:
        return 2
    raise ValueError(f"unknown scene {scene}")


def box_size(width, height, factor):
    """Target size exactly as in Gaussian Blending's loadCam."""
    return round(width / factor), round(height / factor)


def convert_one(job):
    """Box-downsample one image; skips files that already exist."""
    source, target, factor = job
    if target.exists():
        return
    with Image.open(source) as image:
        resized = image.convert("RGB").resize(box_size(*image.size, factor), resample=Image.Resampling.BOX)
    # Lossless PNG data under the original file name: PIL picks the decoder from the content, and a
    # second JPEG encoding would change the pixels the protocol defines.
    resized.save(target, format="PNG")


def convert_scene(scene, workers):
    folder = scene_dir(scene)
    out = folder / OUT_FOLDER
    out.mkdir(exist_ok=True)
    factor = base_factor(scene)
    sources = sorted(path for path in (folder / "images").iterdir() if path.is_file())
    # The COLMAP reader looks images up by their original file name, so the name (and extension) is kept.
    jobs = [(source, out / source.name, factor) for source in sources]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(convert_one, jobs, chunksize=4))
    print(f"{scene}: {len(jobs)} images, factor {factor} -> {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.nice(19)
    for scene in args.scenes:
        convert_scene(scene, args.workers)
    print("M360_BOX_DATA_DONE")


if __name__ == "__main__":
    main()
