"""Is the blur length recovered by each image model biased? Reference = mean of 65 renders along a known motion d.
For each model, L1 error against the reference when the model assumes motion s*d; the s with the least error should be 1.

    HOLD=8 ARM=tw python scripts/deblur_length_bias.py <run>/model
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
SS = [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0]
with torch.no_grad():
    pc = NTModel(cfg.sh_degree, cfg.nu_degree); sc = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
    bg = torch.zeros(3, device="cuda"); cams = sc.getTrainCameras()[::6]
    for L in (10,):
        acc = {a: [0.0] * len(SS) for a in ("ms5", "tw", "tw2")}
        for cam in cams:
            d = torch.zeros(6, device="cuda"); d[3] = 1e-3; d[4] = 0.5e-3; d[1] = 1e-4
            med = (G["pix"](cam, G["moved"](cam, pc, d).get_xyz) - G["pix"](cam, G["moved"](cam, pc, -d).get_xyz)).norm(dim=1).median()
            d = d * (L / med)
            ref = sum(G["_render"](cam, G["moved"](cam, pc, (2 * i / 64 - 1) * d), base, bg)["render"] for i in range(65)) / 65
            for a in acc:
                G["ARM"] = a
                for j, s in enumerate(SS):
                    acc[a][j] += (G["form"](cam, pc, base, bg, torch.stack([-s * d, s * d]))["render"] - ref).abs().mean().item() / len(cams)
        for a, v in acc.items():
            print(f"RESULT L={L}px {a}: " + " ".join(f"s={s}:{1e3*x:.2f}" for s, x in zip(SS, v)) + f"  -> best s={SS[min(range(len(SS)), key=lambda j: v[j])]}", flush=True)
