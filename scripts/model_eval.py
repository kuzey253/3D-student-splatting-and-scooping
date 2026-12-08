"""PSNR / SSIM / LPIPS of SSS models (PLY files) on a scene's test views, plus averages of their renders.

Renders are quantized to 8 bit as render.py's PNGs are. Also the mean pairwise error correlation (cosine of the
error images) and, over all single models, the share of the mean single-model MSE that is between-model variance
(unbiased estimate).

    python scripts/model_eval.py --ref_model <model dir with cfg_args> --models name=path.ply ... \
        [--combo name=m1+m2 ...] [--scale 0] --out <file.md>
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpipsPyTorch.modules.lpips import LPIPS  # noqa: E402
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from utils.image_utils import psnr  # noqa: E402
from utils.loss_utils import ssim  # noqa: E402

PIPE = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_kernel_size=0.0,
                       mip_filter_3d=False, mip_filter_3d_variance=0.2, mip_option_b=False, mip_exact_nu_grad=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_model", type=Path, required=True, help="model dir whose cfg_args gives the scene")
    ap.add_argument("--models", nargs="+", required=True, help="name=path.ply")
    ap.add_argument("--combo", nargs="*", default=[], help="name=m1+m2+...")
    ap.add_argument("--scale", type=int, default=0, help="multi-scale Blender: test scale index (0 = full resolution)")
    ap.add_argument("--variance_models", nargs="*", default=None, help="models for the error correlation / variance share (default: all)")
    ap.add_argument("--step", type=int, default=1, help="use every step-th test view")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = eval((a.ref_model / "cfg_args").read_text())
    models = dict(m.split("=", 1) for m in a.models)
    combos = {k: [k] for k in models}
    combos.update({c.split("=", 1)[0]: c.split("=", 1)[1].split("+") for c in a.combo})
    net = LPIPS("vgg", "0.1").cuda().eval()
    with torch.no_grad():
        ref = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, ref, load_iteration=-1, shuffle=False)
        cams = scene.getTestCameras()
        multi = (Path(cfg.source_path) / "metadata.json").exists()
        if multi:
            cams = cams[a.scale::4]
        cams = cams[::a.step]
        pcs = {}
        for k, p in models.items():
            pc = NTModel(cfg.sh_degree, cfg.nu_degree)
            pc.load_ply(p)
            pcs[k] = pc
        bg = torch.tensor([1.0, 1.0, 1.0] if cfg.white_background else [0.0, 0.0, 0.0], device="cuda")
        acc = {k: [] for k in combos}
        corr, var_share = [], []
        for cam in cams:
            gt = cam.original_image[:3].clamp(0, 1)[None]
            R = {k: (render(cam, pc, PIPE, bg)["render"].clamp(0, 1) * 255).round()[None] / 255 for k, pc in pcs.items()}
            for k, m in combos.items():
                x = sum(R[i] for i in m) / len(m)
                acc[k].append((psnr(x, gt).mean().item(), ssim(x, gt).item(), net(x, gt).item()))
            ks = a.variance_models if a.variance_models is not None else list(R)
            if len(ks) > 1:
                E = torch.stack([(R[k] - gt).flatten() for k in ks])
                cs = [torch.nn.functional.cosine_similarity(E[i], E[j], dim=0).item() for i in range(len(ks)) for j in range(i + 1, len(ks))]
                corr.append(sum(cs) / len(cs))
                mse_single = (E ** 2).mean().item()
                var_share.append((torch.stack([R[k] for k in ks]).var(0, unbiased=True).mean().item()) / max(mse_single, 1e-12))
    res = {k: torch.tensor(v).mean(0).tolist() for k, v in acc.items()}
    res["_views"] = len(cams)
    if corr:
        res["_error_corr_singles"] = sum(corr) / len(corr)
        res["_variance_share_singles"] = sum(var_share) / len(var_share)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = [f"{cfg.source_path}, {len(cams)} test views" + (f", scale index {a.scale}" if multi else ""), "",
         "| render | PSNR | SSIM | LPIPS |", "| --- | --- | --- | --- |"]
    for k in combos:
        t = res[k]
        L.append(f"| {k} | {t[0]:.2f} | {t[1]:.4f} | {t[2]:.4f} |")
    if corr:
        L += ["", f"Over {', '.join(a.variance_models if a.variance_models is not None else models)}: mean pairwise error correlation {res['_error_corr_singles']:.3f}; "
                  f"between-model variance / mean single MSE: {100 * res['_variance_share_singles']:.1f}%"]
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("MODEL_EVAL=OK")


if __name__ == "__main__":
    main()
