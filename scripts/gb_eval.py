"""Official Gaussian Blending code (third_party/gaussian_blending, arXiv 2511.15102) on multi-scale Blender.

Renders a model trained with their train.py at the four test scales with THEIR renderer and reports PSNR against the
official low-scale GT and against the corrected GT (full-resolution GT composited on white, then box-downsampled).
Modes: gb (their render at the test scale), gb_ss2x2 (their render at the next finer scale, box-downsampled by 2;
scales 1/2 .. 1/8), ss (their full-resolution render, box-downsampled).

    PYTHONPATH=<ext_gb> python scripts/gb_eval.py --gb_root <repo> --model <their output dir> --source <scene> --out <dir>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SCALES = (1.0, 2.0, 4.0, 8.0)


def mse(a, b):
    return ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb_root", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True, help="multi-scale Blender scene folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.gb_root))
    # their get_combined_args lets command-line defaults override cfg_args, so everything is given explicitly
    sys.argv = [sys.argv[0], "-m", str(a.model), "-s", str(a.source), "--white_background", "--eval"]
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import render
    from scene import GaussianModel, Scene

    parser = ArgumentParser()
    model, pipeline = ModelParams(parser), PipelineParams(parser)
    args = get_combined_args(parser)
    dataset, pipe = model.extract(args), pipeline.extract(args)
    modes = ("gb", "gb_ss2x2", "ss")
    acc = {m: {lv: {"official": [], "corrected": []} for lv in range(4)} for m in modes}
    with torch.no_grad():
        gaussians = GaussianModel(sh_degree=dataset.sh_degree)
        scene = Scene(args=dataset, load_iteration=-1, gaussians=gaussians, shuffle=False, resolution_scales=list(SCALES))
        bg = torch.tensor([1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0], device="cuda")
        cams = [scene.getTestCameras(s) for s in SCALES]
        n = len(cams[0])
        assert all(len(c) == n for c in cams), [len(c) for c in cams]
        for v in range(0, n, a.step):
            assert all(torch.allclose(cams[lv][v].camera_center, cams[0][v].camera_center) for lv in range(4)), v
            gt0 = cams[0][v].original_image[:3].clamp(0, 1)
            rend = [render(cams[lv][v], gaussians, pipe, bg)["render"].clamp(0, 1) for lv in range(4)]
            for lv in range(4):
                gt = cams[lv][v].original_image[:3].clamp(0, 1)
                assert gt.shape[-1] * 2 ** lv == gt0.shape[-1], (gt.shape, gt0.shape)
                gt2 = F.avg_pool2d(gt0[None], 2 ** lv)[0]
                imgs = {"gb": rend[lv], "ss": F.avg_pool2d(rend[0][None], 2 ** lv)[0]}
                if lv >= 1:
                    imgs["gb_ss2x2"] = F.avg_pool2d(rend[lv - 1][None], 2)[0]
                for m, img in imgs.items():
                    acc[m][lv]["official"].append(mse(img, gt))
                    acc[m][lv]["corrected"].append(mse(img, gt2))
    psnr = lambda xs: sum(-10.0 * math.log10(max(x, 1e-12)) for x in xs) / len(xs) if xs else None
    res = {m: {ref: [psnr(acc[m][lv][ref]) for lv in range(4)] for ref in ("official", "corrected")} for m in modes}
    res["_views"] = len(acc["gb"][0]["official"])
    res["_components"] = int(gaussians.get_xyz.shape[0])
    (a.out / "gb_eval.json").write_text(json.dumps(res, indent=1))
    fmt = lambda x: "" if x is None else f"{x:.2f}"
    lines = [f"# Official Gaussian Blending code, `{a.model}`, {res['_views']} test views per scale, {res['_components']} Gaussians", "",
             "PSNR (dB), mean over views: official GT / corrected GT.", "", "| mode | 1/1 | 1/2 | 1/4 | 1/8 |", "| --- | --- | --- | --- | --- |"]
    for m in modes:
        lines.append(f"| {m} | " + " | ".join(f"{fmt(res[m]['official'][lv])} / {fmt(res[m]['corrected'][lv])}" for lv in range(4)) + " |")
    (a.out / "gb_eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("GB_EVAL=OK")


if __name__ == "__main__":
    main()
