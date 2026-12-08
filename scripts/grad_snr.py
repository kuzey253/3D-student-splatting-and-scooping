"""Gradient noise of single-view training steps on a saved SSS model (candidate 2: variance-reduced training).

For every training view v the loss gradient g_v (SSS's photometric loss, no regularizers) is computed at the saved
model x. Per parameter group: signal = |mean_v g_v|^2, noise = mean_v |g_v - mean g|^2, SNR = signal / noise, and
B* = noise / signal (the batch size at which minibatch noise equals the signal). Coverage = share of views that give
a component a non-zero gradient. With --anchors (models with the SAME components, i.e. saved after densification
stopped), the SVRG ratio Var_v[g_v(x) - g_v(anchor)] / Var_v[g_v(x)]: below 1, a control variate at that anchor
removes that share of the noise.

    python scripts/grad_snr.py --model <run>/model --iteration 25000 --anchors 25100 26000 30000 --out <file.md>
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402

PIPE = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_kernel_size=0.0,
                       mip_filter_3d=False, mip_filter_3d_variance=0.2, mip_option_b=False, mip_exact_nu_grad=False)
GROUPS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")


def grads(pc, cam, bg, lambda_dssim=0.2):
    for g in GROUPS:
        getattr(pc, g).grad = None
    img = render(cam, pc, PIPE, bg)["render"]
    gt = cam.original_image.cuda()
    loss = (1.0 - lambda_dssim) * l1_loss(img, gt) + lambda_dssim * (1.0 - ssim(img, gt))
    loss.backward()
    out = {}
    for g in GROUPS:
        p = getattr(pc, g)
        out[g] = (p.grad if p.grad is not None else torch.zeros_like(p)).detach().double().reshape(p.shape[0], -1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--iteration", type=int, required=True)
    ap.add_argument("--anchors", type=int, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = eval((a.model / "cfg_args").read_text())
    pc = NTModel(cfg.sh_degree, cfg.nu_degree)
    scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
    pc.active_sh_degree = pc.max_sh_degree
    anchors = {}
    for it in a.anchors:
        q = NTModel(cfg.sh_degree, cfg.nu_degree)
        q.load_ply(str(a.model / "point_cloud" / f"iteration_{it}" / "point_cloud.ply"))
        assert q.get_xyz.shape == pc.get_xyz.shape, (it, q.get_xyz.shape, pc.get_xyz.shape)
        anchors[it] = q
    bg = torch.tensor([1.0, 1.0, 1.0] if cfg.white_background else [0.0, 0.0, 0.0], device="cuda")
    cams = scene.getTrainCameras()
    S1, S2, D1, D2 = {}, {}, {it: {} for it in anchors}, {it: {} for it in anchors}
    touched = torch.zeros(pc.get_xyz.shape[0], device="cuda", dtype=torch.float64)
    for cam in cams:
        g = grads(pc, cam, bg)
        touched += (g["_xyz"].abs().sum(1) > 0).double()
        for k, v in g.items():
            S1[k] = S1.get(k, 0) + v
            S2[k] = S2.get(k, 0) + v * v
        for it, q in anchors.items():
            h = grads(q, cam, bg)
            for k in GROUPS:
                d = g[k] - h[k]
                D1[it][k] = D1[it].get(k, 0) + d
                D2[it][k] = D2[it].get(k, 0) + d * d
    n = len(cams)
    res = {"iteration": a.iteration, "views": n, "components": int(pc.get_xyz.shape[0]),
           "coverage_mean": (touched / n).mean().item(), "coverage_median": (touched / n).median().item(), "groups": {}}
    for k in GROUPS:
        mu = S1[k] / n
        var = (S2[k] / n - mu * mu).clamp_min(0)
        signal, noise = (mu * mu).sum().item(), var.sum().item()
        nz = var > 0
        el = (mu[nz] ** 2 / var[nz])
        row = {"snr": signal / max(noise, 1e-300), "b_star": noise / max(signal, 1e-300),
               "elem_snr_median": el.median().item() if el.numel() else 0.0, "elem_snr_gt1": (el > 1).double().mean().item() if el.numel() else 0.0}
        for it in anchors:
            dm = D1[it][k] / n
            row[f"svrg_ratio_{it}"] = (D2[it][k] / n - dm * dm).clamp_min(0).sum().item() / max(noise, 1e-300)
        res["groups"][k.strip("_")] = row
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    cols = ["SNR", "B*", "median element SNR", "elements with SNR > 1"] + [f"SVRG ratio, anchor {it}" for it in anchors]
    L = [f"`{a.model}` iteration {a.iteration}: {n} training views, {res['components']} components, "
         f"coverage mean {res['coverage_mean']:.3f} / median {res['coverage_median']:.3f}", "",
         "| group | " + " | ".join(cols) + " |", "| --- |" + " --- |" * len(cols)]
    for k, r in res["groups"].items():
        cells = [f"{r['snr']:.3g}", f"{r['b_star']:.3g}", f"{r['elem_snr_median']:.3g}", f"{100 * r['elem_snr_gt1']:.1f}%"]
        cells += [f"{r[f'svrg_ratio_{it}']:.3f}" for it in anchors]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("GRAD_SNR=OK")


if __name__ == "__main__":
    main()
