"""Per-test-view PSNR and side-by-side images (GT | model A | model B ...) for saved deblur models. HOLD=8."""
import os, sys
from argparse import Namespace  # noqa: F401
from pathlib import Path
from types import SimpleNamespace
import torch, torchvision
sys.path.insert(0, os.getcwd())
import scene.dataset_readers as readers
_c = readers.sceneLoadTypeCallbacks["Colmap"]
readers.sceneLoadTypeCallbacks["Colmap"] = lambda path, images, eval, **k: _c(path, images, eval, llffhold=int(os.environ.get("HOLD", "8")), **k)
from scene import Scene_nt
from scene.nt_model import NTModel
from t_renderer import render
P = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_window=0, mip_kernel_size=0.0, mip_option_b=False, mip_exact_nu_grad=False, mip_filter_3d=False, mip_twindow=False)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
cols, names = None, []
with torch.no_grad():
    for m in sys.argv[2:]:
        m = Path(m); cfg = eval((m / "cfg_args").read_text()); cfg.data_device = "cpu"
        pc = NTModel(cfg.sh_degree, cfg.nu_degree); sc = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
        cams = sc.getTestCameras(); bg = torch.zeros(3, device="cuda")
        if cols is None: cols = [[c.original_image[:3].cuda().clamp(0, 1)] for c in cams]
        ps = []
        for i, c in enumerate(cams):
            im = render(c, pc, P, bg)["render"].clamp(0, 1); cols[i].append(im)
            ps.append(-10 * torch.log10(((im - cols[i][0]) ** 2).mean()).item())
        op = pc.get_opacity.flatten(); sca = pc.get_scaling
        print(f"RESULT {m.parent.name} per-view " + " ".join(f"{p:.2f}" for p in ps) + f" | opacity>0.5: {(op.abs() > 0.5).float().mean():.3f} neg: {(op < 0).float().mean():.3f} median max-scale {sca.max(1).values.median():.4f} median min-scale {sca.min(1).values.median():.5f}", flush=True)
for i, r in enumerate(cols):
    torchvision.utils.save_image(torch.cat(r, 2), out / f"test{i}.png")
