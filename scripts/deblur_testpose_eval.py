"""Novel-view PSNR with and without test-pose alignment (the protocol of BAD-Gaussians / CoMoGaussian: before scoring,
each test camera gets a small 6-DoF correction optimised against its own image with the scene frozen).

    HOLD=8 python scripts/deblur_testpose_eval.py <run>/model [...]      env: TP_STEPS (300), TP_LR (1e-3), TP_WINDOW=1
"""
import os, sys, json
from argparse import Namespace  # noqa: F401
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0, os.getcwd())
G = {"__name__": "dt"}
os.environ.setdefault("ARM", "ms1")
exec(compile(Path("scripts/deblur_train.py").read_text().split("g.safe_state = _seeded")[0], "head", "exec"), G)
G["readers"].sceneLoadTypeCallbacks["Colmap"] = G["_colmap_hold"]
from scene import Scene_nt
from scene.nt_model import NTModel
from utils.loss_utils import ssim
STEPS, LR, WIN = int(os.environ.get("TP_STEPS", "300")), float(os.environ.get("TP_LR", "1e-3")), os.environ.get("TP_WINDOW", "") == "1"
P = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_window=0, mip_kernel_size=0.0, mip_option_b=False, mip_exact_nu_grad=False, mip_filter_3d=False, mip_twindow=WIN)
GAM = os.environ.get("GAMMA", "") == "1"
_r0 = G["_render"]
G["_render"] = (lambda *a, **k: {"render": _r0(*a, **k)["render"].clamp_min(1e-6) ** (1 / 2.2)}) if GAM else _r0
psnr = lambda a, b: -10 * torch.log10(((a.clamp(0, 1) - b) ** 2).mean()).item()
for m in sys.argv[1:]:
    m = Path(m); cfg = eval((m / "cfg_args").read_text()); cfg.data_device = "cpu"; cfg.model_path = str(m.resolve())
    pc = NTModel(cfg.sh_degree, cfg.nu_degree)
    with torch.no_grad():
        sc = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
    for v in vars(pc).values():
        if isinstance(v, torch.Tensor): v.requires_grad_(False)
    cams = sc.getTestCameras(); bg = torch.zeros(3, device="cuda")
    C = torch.stack([c.camera_center for c in sc.getTrainCameras()]); G["S"]["radius"] = (C - C.mean(0)).norm(dim=1).max().item()
    z = torch.zeros(pc.get_xyz.shape[0], 2, device="cuda")
    kw = {"velocities2D": z} if WIN else {}
    rows = []
    for cam in cams:
        gt = cam.original_image[:3].cuda().clamp(0, 1)
        xi = torch.zeros(6, device="cuda", requires_grad=True); opt = torch.optim.Adam([xi], lr=LR)
        with torch.no_grad(): p0 = psnr(G["_render"](cam, pc, P, bg, **kw)["render"], gt)
        best = (1e9, None)
        for i in range(STEPS):
            im = G["_render"](cam, G["moved"](cam, pc, xi), P, bg, **kw)["render"]
            loss = 0.8 * (im - gt).abs().mean() + 0.2 * (1 - ssim(im[None], gt[None]))
            if loss.item() < best[0]: best = (loss.item(), xi.detach().clone())
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            im = G["_render"](cam, G["moved"](cam, pc, best[1]), P, bg, **kw)["render"].clamp(0, 1)
            if os.environ.get("TP_SAVE"):
                import torchvision
                os.makedirs(os.environ["TP_SAVE"], exist_ok=True)
                torchvision.utils.save_image(torch.cat([gt, im, (im - gt).abs().mul(4).clamp(0, 1)], 2), os.path.join(os.environ["TP_SAVE"], f"{m.parent.name}_w{int(WIN)}_{len(rows)}.png"))
            rows.append((p0, psnr(im, gt), ssim(im[None], gt[None]).item(), best[1][:3].norm().item(), best[1][3:].norm().item() * G["S"]["radius"]))
    n = len(rows); a = [sum(r[k] for r in rows) / n for k in range(5)]
    print(f"RESULT {m.parent.name} window={int(WIN)} raw {a[0]:.2f} aligned {a[1]:.2f} ssim {a[2]:.4f} | mean rot {a[3]:.4f} rad, trans {a[4]:.4f}", flush=True)
    (m.parent / f"testpose_w{int(WIN)}.json").write_text(json.dumps({"raw": a[0], "aligned": a[1], "ssim": a[2], "rows": rows}))
