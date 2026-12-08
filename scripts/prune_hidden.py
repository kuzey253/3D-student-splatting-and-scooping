"""Causal test of the re-covering hypothesis: remove primitives that are invisible at full resolution.

Per primitive, the blending weight it receives in a view is sum over pixels of T * alpha (CUDA rasterizer; obtained as
the gradient of the summed render with respect to a per-primitive colour). W = max over the full-resolution TRAINING
views of |weight|, in pixel units. Primitives with W <= eps are removed (eps = 0: exactly no contribution in any
training view). Test views are not used for the decision.

For every eps: a pruned model directory (cfg_args + ply, loadable by the other scripts) and the fidelity at full
resolution on the 200 test views (CUDA point render): PSNR(pruned, original) and PSNR against the GT for both.

Rules fixed before running:
  eps* = the largest eps in {0, 0.01, 0.1, 1} whose 8-scene mean PSNR(pruned, original) at 1/1 is >= 50 dB.
  The hypothesis passes causally if, with eps*, the mean over-coverage on silhouette pixels (recover_probe.py, 8 scenes
  pooled) drops by at least 20% for both the scalar Mip filter and 1 window, at 1/8 and at 1/4.

    python scripts/prune_hidden.py --model <run>/model --out <dir> --eps 0 0.01 0.1 1
"""
import argparse
import json
import math
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import torch
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402


def pipe():
    return SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_kernel_size=0.0,
                           mip_filter_3d=False, mip_filter_3d_variance=0.2, mip_option_b=False, mip_exact_nu_grad=False)


def psnr(a, b):
    return -10.0 * math.log10(max(((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean().item(), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.01, 0.1, 1.0])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    text = (a.model / "cfg_args").read_text()
    cfg = eval(text)
    cfg.data_device = "cpu"
    pc = NTModel(cfg.sh_degree, cfg.nu_degree)
    scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
    n = pc.get_xyz.shape[0]
    black, white = torch.zeros(3, device="cuda"), torch.ones(3, device="cuda")
    train = scene.getTrainCameras()
    wmax_res = max(c.image_width for c in train)
    train = [c for c in train if c.image_width == wmax_res]
    W = torch.zeros(n, device="cuda")
    for cam in train:
        col = torch.ones(n, 3, device="cuda", requires_grad=True)
        render(cam, pc, pipe(), black, override_color=col)["render"].sum().backward()
        W = torch.maximum(W, col.grad[:, 0].abs())
    torch.save(W.cpu(), a.out / "weight_max.pt")
    tests = scene.getTestCameras()[::4]
    ply_path = a.model / "point_cloud" / f"iteration_{a.iteration}" / "point_cloud.ply"
    ply = PlyData.read(str(ply_path))
    assert ply.elements[0].data.shape[0] == n
    res = {"components": n, "train_views": len(train), "test_views": len(tests), "eps": {}}
    with torch.no_grad():
        base = [render(c, pc, pipe(), white)["render"].clamp(0, 1) for c in tests]
        gts = [c.original_image[:3].cuda() for c in tests]
        res["psnr_gt_original"] = sum(psnr(x, g) for x, g in zip(base, gts)) / len(tests)
        for eps in a.eps:
            keep = (W > eps).cpu().numpy()
            d = a.out / f"eps_{eps:g}"
            p = d / "point_cloud" / f"iteration_{a.iteration}"
            p.mkdir(parents=True, exist_ok=True)
            PlyData([PlyElement.describe(ply.elements[0].data[keep], "vertex")]).write(str(p / "point_cloud.ply"))
            (d / "cfg_args").write_text(text.replace(str(cfg.model_path), str(d.resolve())))
            pc2 = NTModel(cfg.sh_degree, cfg.nu_degree)
            pc2.load_ply(str(p / "point_cloud.ply"))
            out = [render(c, pc2, pipe(), white)["render"].clamp(0, 1) for c in tests]
            res["eps"][f"{eps:g}"] = {"kept": int(keep.sum()), "removed_share": 1.0 - keep.mean().item(),
                                      "psnr_vs_original": sum(psnr(x, y) for x, y in zip(out, base)) / len(tests),
                                      "psnr_gt": sum(psnr(x, g) for x, g in zip(out, gts)) / len(tests)}
            print(eps, res["eps"][f"{eps:g}"], flush=True)
            del pc2, out
    (a.out / "prune.json").write_text(json.dumps(res, indent=1))
    print("PRUNE_HIDDEN=OK")


if __name__ == "__main__":
    main()
