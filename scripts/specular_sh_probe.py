"""Render-time angular band-limit probe: does damping the high spherical-harmonic bands help a zoomed-in render?

The view-dependent colour of every component is low-pass filtered on the sphere at render time: band l of the spherical
harmonics is multiplied by exp(-l (l + 1) s / 2) (the attenuation of a von Mises-Fisher blur, as in Ref-NeRF's
integrated directional encoding). s = 0 is the unchanged model, s = inf keeps the view-independent colour only.
PSNR is measured on the full-resolution test views of multi-scale Blender (the zoom-in target of a model trained at 1/8).

    python scripts/specular_sh_probe.py --model <run>/model --out <file.json> [--step 2]
"""
import argparse
import json
import math
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from scripts.window_eval import PIPES  # noqa: E402
from t_renderer import render  # noqa: E402

STRENGTHS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, math.inf]
BAND_OF_COEFFICIENT = [1] * 3 + [2] * 5 + [3] * 7


def band_gains(strength, device):
    """Gain of each of the 15 non-constant spherical-harmonic coefficients for one filter strength."""
    if math.isinf(strength):
        return torch.zeros(len(BAND_OF_COEFFICIENT), device=device)
    bands = torch.tensor(BAND_OF_COEFFICIENT, dtype=torch.float32, device=device)
    return torch.exp(-bands * (bands + 1) * strength / 2)


def psnr(render_image, target):
    mse = ((render_image.clamp(0, 1) - target) ** 2).mean().item()
    return -10.0 * math.log10(max(mse, 1e-12))


def full_resolution_test_views(scene, step):
    """Multi-scale Blender stores four scales per test view; keep the full-resolution one of every step-th view."""
    cameras = scene.getTestCameras()
    return cameras[0::4][::step]


def evaluate(model_dir, iteration, step):
    cfg = eval((model_dir / "cfg_args").read_text())
    cfg.data_device = "cpu"
    model = NTModel(cfg.sh_degree, cfg.nu_degree)
    scene = Scene_nt(cfg, model, load_iteration=iteration, shuffle=False)
    views = full_resolution_test_views(scene, step)
    background = torch.ones(3, device="cuda")
    original_rest = model._features_rest.data.clone()
    assert original_rest.shape[1] == len(BAND_OF_COEFFICIENT), original_rest.shape
    result = {}
    for strength in STRENGTHS:
        gains = band_gains(strength, original_rest.device)
        model._features_rest.data = original_rest * gains[None, :, None]
        scores = []
        for view in views:
            target = view.original_image[:3].cuda().clamp(0, 1)
            image = render(view, model, PIPES["point"], background)["render"]
            scores.append(psnr(image, target))
        result[str(strength)] = sum(scores) / len(scores)
    model._features_rest.data = original_rest
    return {"views": len(views), "psnr_full_resolution": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--step", type=int, default=2, help="use every step-th test view")
    args = parser.parse_args()
    with torch.no_grad():
        result = evaluate(args.model, args.iteration, args.step)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    for strength, value in result["psnr_full_resolution"].items():
        print(f"s={strength}: {value:.2f} dB")
    print("SPECULAR_SH_PROBE=OK")


if __name__ == "__main__":
    main()
