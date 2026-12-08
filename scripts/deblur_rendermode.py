"""Test-view PSNR of saved deblur models under two renderers: point sampling (how train.py scored them) and the
pixel window (temporal window with zero velocity, the renderer the tw arm trained with). No training.

    HOLD=8 python scripts/deblur_rendermode.py <run>/model [...]
"""
import os
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, os.getcwd())
import scene.dataset_readers as readers  # noqa: E402

_colmap = readers.sceneLoadTypeCallbacks["Colmap"]
readers.sceneLoadTypeCallbacks["Colmap"] = lambda path, images, eval, **k: _colmap(path, images, eval, llffhold=int(os.environ.get("HOLD", "8")), **k)
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402

base = dict(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_window=0, mip_kernel_size=0.0, mip_option_b=False, mip_exact_nu_grad=False, mip_filter_3d=False)
P0, P1 = SimpleNamespace(**base, mip_twindow=False), SimpleNamespace(**base, mip_twindow=True)
for m in sys.argv[1:]:
    m = Path(m)
    cfg = eval((m / "cfg_args").read_text())
    cfg.data_device = "cpu"
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        sc = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
        bg = torch.tensor([1.0, 1.0, 1.0] if cfg.white_background else [0.0, 0.0, 0.0], device="cuda")
        z = torch.zeros(pc.get_xyz.shape[0], 2, device="cuda")
        r = {"point": [], "window": []}
        for cam in sc.getTestCameras():
            gt = cam.original_image[:3].cuda().clamp(0, 1)
            for k, im in (("point", render(cam, pc, P0, bg)["render"]), ("window", render(cam, pc, P1, bg, velocities2D=z)["render"])):
                r[k].append(-10 * torch.log10(((im.clamp(0, 1) - gt) ** 2).mean()).item())
        s = pc.get_scaling.min(dim=1).values if hasattr(pc, "get_scaling") else None
        print(f"RESULT {m.parent.name} n={z.shape[0]} views={len(r['point'])} point {sum(r['point'])/len(r['point']):.2f} window {sum(r['window'])/len(r['window']):.2f}", flush=True)
