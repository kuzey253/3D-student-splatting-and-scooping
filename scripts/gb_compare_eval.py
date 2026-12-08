"""PSNR / SSIM / LPIPS (VGG) of a model trained with the official Gaussian Blending code, rendered with THEIR renderer.

Same conventions as compare_eval.py (8-bit renders, official and corrected GT). Modes: gb (their render at the test
scale), gb_ss2x2 (their render at the next finer scale, box-downsampled by 2; scales 1/2 .. 1/8).

    PYTHONPATH=<ext_gb> python scripts/gb_compare_eval.py --gb_root <repo> --model <dir> --source <scene> --out <file.json>
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SCALES = (1.0, 2.0, 4.0, 8.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb_root", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=1)
    a = ap.parse_args()
    sys.path.insert(0, str(a.gb_root))
    sys.path.append(str(Path(__file__).resolve().parents[1]))  # only for lpipsPyTorch (their repo has no module of that name)
    sys.argv = [sys.argv[0], "-m", str(a.model), "-s", str(a.source), "--white_background", "--eval"]
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import render
    from scene import GaussianModel, Scene
    from utils.loss_utils import ssim
    from lpipsPyTorch.modules.lpips import LPIPS
    import utils.loss_utils as _lu
    assert str(a.gb_root.resolve()) in str(Path(_lu.__file__).resolve()), "utils must come from the GB repo"

    parser = ArgumentParser()
    model, pipeline = ModelParams(parser), PipelineParams(parser)
    args = get_combined_args(parser)
    dataset, pipe = model.extract(args), pipeline.extract(args)
    net = LPIPS("vgg", "0.1").cuda().eval()
    modes = ("gb", "gb_ss2x2")
    acc = {m: {ref: [[] for _ in range(4)] for ref in ("official", "corrected")} for m in modes}

    def met(x, g):
        return (-10 * torch.log10(((x - g) ** 2).mean()).item(), ssim(x[None], g[None]).item(), net(x[None], g[None]).item())

    q = lambda x: (x.clamp(0, 1) * 255).round() / 255
    with torch.no_grad():
        gaussians = GaussianModel(sh_degree=dataset.sh_degree)
        scene = Scene(args=dataset, load_iteration=-1, gaussians=gaussians, shuffle=False, resolution_scales=list(SCALES))
        bg = torch.tensor([1.0, 1.0, 1.0], device="cuda")
        cams = [scene.getTestCameras(s) for s in SCALES]
        for v in range(0, len(cams[0]), a.step):
            gt0 = cams[0][v].original_image[:3].cuda().clamp(0, 1)
            rend = [render(cams[lv][v], gaussians, pipe, bg)["render"].clamp(0, 1) for lv in range(4)]
            for lv in range(4):
                gt = cams[lv][v].original_image[:3].cuda().clamp(0, 1)
                gt2 = F.avg_pool2d(gt0[None], 2 ** lv)[0]
                imgs = {"gb": q(rend[lv])}
                if lv >= 1:
                    imgs["gb_ss2x2"] = q(F.avg_pool2d(rend[lv - 1][None], 2)[0])
                for m, img in imgs.items():
                    o = met(img, gt)
                    acc[m]["official"][lv].append(o)
                    acc[m]["corrected"][lv].append(o if lv == 0 else met(img, gt2))
    res = {m: {ref: [[sum(r[k] for r in rows) / len(rows) for k in range(3)] if rows else None for rows in acc[m][ref]] for ref in acc[m]} for m in modes}
    res["_views"] = len(acc["gb"]["official"][0])
    res["_components"] = int(gaussians.get_xyz.shape[0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for m in modes:
        print(m, " | ".join("-" if x is None else "%.2f %.4f %.4f" % tuple(x) for x in res[m]["corrected"]), flush=True)
    print("GB_COMPARE_EVAL=OK")


if __name__ == "__main__":
    main()
