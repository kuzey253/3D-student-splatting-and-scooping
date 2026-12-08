"""Short fine-tune of a trained model THROUGH an in-pixel transmittance model (PyTorch reference, random crops).

A pilot before any CUDA work: does training with the window model remove the loss it causes at the training scale
when it is only switched on at test time? The window state is under stop-gradient, as in Gaussian Blending B.1.
Adam on all primitive parameters with SSS's final-stage learning rates; no SGHMC noise, no relocation.

    python scripts/blend_finetune.py --model <run>/model --out <new model dir> --mode gm --iters 1000
"""
import argparse
import random
import shutil
import sys
import time
from argparse import Namespace  # noqa: F401
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_probe import project, run_models  # noqa: E402
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", default="gm", choices=["gm", "gb", "point", "mip"])
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--crop", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg = eval((a.model / "cfg_args").read_text())
    pc = NTModel(cfg.sh_degree, cfg.nu_degree)
    scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
    cams = scene.getTrainCameras()
    ext = scene.cameras_extent
    groups = [{"params": [pc._xyz], "lr": 1.6e-6 * ext}, {"params": [pc._features_dc], "lr": 0.0025},
              {"params": [pc._features_rest], "lr": 0.0025 / 20.0}, {"params": [pc._opacity], "lr": 0.005},
              {"params": [pc._scaling], "lr": 0.005}, {"params": [pc._rotation], "lr": 0.001}]
    for g in groups:
        g["params"][0].requires_grad_(True)
    opt = torch.optim.Adam(groups, eps=1e-15)
    gm_s0 = {"gm": 1.0 / 12.0}
    t0, ema = time.time(), None
    for it in range(1, a.iters + 1):
        cam = cams[random.randrange(len(cams))]
        gt = cam.original_image[:3]
        H, W = gt.shape[1:]
        fg = (gt.min(0).values < 0.98).nonzero()
        cy, cx = fg[random.randrange(fg.shape[0])].tolist() if fg.shape[0] and random.random() < 0.9 else (random.randrange(H), random.randrange(W))
        x0 = min(max(cx - a.crop // 2, 0), W - a.crop)
        y0 = min(max(cy - a.crop // 2, 0), H - a.crop)
        S = project(pc, cam)
        S.mu = S.mu - torch.tensor([x0, y0], device=S.mu.device, dtype=S.mu.dtype)
        S.W, S.H = a.crop, a.crop
        out, steps, pairs = run_models(S, [a.mode], gm_s0)
        img = out[a.mode]
        tgt = gt[:, y0:y0 + a.crop, x0:x0 + a.crop]
        loss = 0.8 * l1_loss(img, tgt) + 0.2 * (1.0 - ssim(img, tgt))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        bad = any(g["params"][0].grad is not None and not torch.isfinite(g["params"][0].grad).all() for g in groups)
        if bad:
            print(f"it {it}: non-finite gradient, step skipped", flush=True)
            continue
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if it % 20 == 0 or it == 1:
            print(f"it {it} loss {loss.item():.5f} ema {ema:.5f} steps {steps} pairs {pairs / 1e6:.2f}M {(time.time() - t0) / it:.2f} s/it", flush=True)
    dst = a.out / "point_cloud" / f"iteration_{a.iteration}"
    dst.mkdir(parents=True, exist_ok=True)
    pc.save_ply(str(dst / "point_cloud.ply"))
    cfg.model_path = str(a.out.resolve())
    (a.out / "cfg_args").write_text(str(cfg))
    print("FINETUNE=OK", a.out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
