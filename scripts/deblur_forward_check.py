"""How well does each image-formation model reproduce a KNOWN straight-line camera motion, as a function of blur length?
Reference = mean of 65 sharp renders. Model: a saved sharp model; views: training cameras. Also saves test-view renders.

    HOLD=8 ARM=tw python scripts/deblur_forward_check.py <run>/model <outdir>
"""
import os
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path
from types import SimpleNamespace

import torch
import torchvision

sys.path.insert(0, os.getcwd())
src = Path("scripts/deblur_train.py").read_text().split("g.safe_state = _seeded")[0]
G = {"__name__": "dt"}
exec(compile(src, "deblur_train_head", "exec"), G)
readers = G["readers"]
readers.sceneLoadTypeCallbacks["Colmap"] = G["_colmap_hold"]
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402

base = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_window=0, mip_kernel_size=0.0, mip_option_b=False,
                       mip_exact_nu_grad=False, mip_filter_3d=False, mip_twindow=False)
m, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cfg = eval((m / "cfg_args").read_text())
cfg.data_device = "cpu"
psnr = lambda a, b: -10 * torch.log10(((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean()).item()
with torch.no_grad():
    pc = NTModel(cfg.sh_degree, cfg.nu_degree)
    sc = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
    bg = torch.zeros(3, device="cuda")
    cams = sc.getTrainCameras()[::6]
    rows = {}
    for kind in ("translate", "rotate"):
        for L in (2, 5, 10, 20, 30):
            acc = {}
            for cam in cams:
                d = torch.zeros(6, device="cuda")
                d[3 if kind == "translate" else 1] = 1e-3
                med = (G["pix"](cam, G["moved"](cam, pc, d).get_xyz) - G["pix"](cam, G["moved"](cam, pc, -d).get_xyz)).norm(dim=1).median()
                d = d * (L / med)
                ref = 0
                for i in range(65):
                    s = i / 64
                    ref = ref + G["_render"](cam, G["moved"](cam, pc, (2 * s - 1) * d), base, bg)["render"] / 65
                for arm in ("ms1", "ms2", "ms5", "ms10", "tw"):
                    G["ARM"] = arm
                    im = G["_render"](cam, pc, base, bg)["render"] if arm == "ms1" else G["form"](cam, pc, base, bg, torch.stack([-d, d]))["render"]
                    acc.setdefault(arm, []).append(psnr(im, ref))
                    if L == 20 and cam is cams[0]:
                        torchvision.utils.save_image(im.clamp(0, 1), out / f"{kind}_{arm}.png")
                if L == 20 and cam is cams[0]:
                    torchvision.utils.save_image(ref.clamp(0, 1), out / f"{kind}_ref.png")
            print(f"RESULT {kind} L={L}px " + " ".join(f"{k} {sum(v)/len(v):.2f}" for k, v in acc.items()), flush=True)
