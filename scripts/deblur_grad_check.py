"""Are the gradients of each image model the gradients of the true blur? Truth = L1 loss on the mean of 65 renders
along a known motion (target = the real blurry training image). Cosine of each model's parameter gradient with the truth.

    HOLD=8 ARM=tw python scripts/deblur_grad_check.py <run>/model
"""
import os, sys
from argparse import Namespace  # noqa: F401
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0, os.getcwd())
G = {"__name__": "dt"}
exec(compile(Path("scripts/deblur_train.py").read_text().split("g.safe_state = _seeded")[0], "head", "exec"), G)
G["readers"].sceneLoadTypeCallbacks["Colmap"] = G["_colmap_hold"]
from scene import Scene_nt
from scene.nt_model import NTModel
base = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_window=0, mip_kernel_size=0.0, mip_option_b=False, mip_exact_nu_grad=False, mip_filter_3d=False, mip_twindow=False)
m = Path(sys.argv[1]); cfg = eval((m / "cfg_args").read_text()); cfg.data_device = "cpu"
pc = NTModel(cfg.sh_degree, cfg.nu_degree)
with torch.no_grad():
    sc = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
P = {k: v for k, v in vars(pc).items() if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dim() >= 1 and v.shape[0] == pc.get_xyz.shape[0] and k.startswith("_")}
for v in P.values(): v.requires_grad_(True)
print("params", list(P), flush=True)
bg = torch.zeros(3, device="cuda"); cams = sc.getTrainCameras()[::6]

def grads():
    g = {k: (v.grad.clone() if v.grad is not None else torch.zeros_like(v)) for k, v in P.items()}
    for v in P.values(): v.grad = None
    return g

for L in (5, 20):
    acc = {}
    for cam in cams:
        gt = cam.original_image[:3].cuda()
        d = torch.zeros(6, device="cuda"); d[3] = 1e-3; d[4] = 0.5e-3; d[1] = 1e-4
        with torch.no_grad():
            med = (G["pix"](cam, G["moved"](cam, pc, d).get_xyz) - G["pix"](cam, G["moved"](cam, pc, -d).get_xyz)).norm(dim=1).median()
            d = d * (L / med)
            ref = sum(G["_render"](cam, G["moved"](cam, pc, (2 * i / 64 - 1) * d), base, bg)["render"] for i in range(65)) / 65
            w = torch.sign(ref - gt) / ref.numel()  # dL/d(image) of the L1 loss at the true blurred image
        for i in range(65):
            (G["_render"](cam, G["moved"](cam, pc, (2 * i / 64 - 1) * d), base, bg)["render"] * w).sum().div(65).backward()
        true = grads()
        for arm, s in (("ms5", 0.8), ("ms5", 1.0), ("ms10", 1.0), ("tw", 1.0), ("tw", 1.1), ("tw2", 1.0)):
            G["ARM"] = arm
            (G["form"](cam, pc, base, bg, torch.stack([-s * d, s * d]))["render"] - gt).abs().mean().backward()
            g = grads()
            for k in P:
                c = torch.nn.functional.cosine_similarity(g[k].flatten(), true[k].flatten(), dim=0).item()
                r = (g[k].norm() / (true[k].norm() + 1e-30)).item()
                a = acc.setdefault((arm, s), {}).setdefault(k, [0.0, 0.0]); a[0] += c / len(cams); a[1] += r / len(cams)
    for (arm, s), v in acc.items():
        print(f"RESULT L={L}px {arm} s={s}: " + " ".join(f"{k[1:8]} cos {c:.3f} norm {r:.2f} |" for k, (c, r) in v.items()), flush=True)
