"""Sharp-scene quality of a student trained from blurred images (blur_train.py): point render at 1/1 on the 200 test
views against the teacher's sharp render (the scene the blurry images were made from) and against the dataset GT.

    python scripts/blur_eval.py --teacher <model dir> --student <model dir> --out <file.json>
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpipsPyTorch.modules.lpips import LPIPS  # noqa: E402
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from utils.loss_utils import ssim  # noqa: E402
from prune_hidden import pipe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = eval((a.teacher / "cfg_args").read_text())
    cfg.data_device = "cpu"
    net = LPIPS("vgg", "0.1").cuda().eval()
    white = torch.ones(3, device="cuda")
    acc = {"teacher": [], "gt": []}
    with torch.no_grad():
        te = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, te, load_iteration=30000, shuffle=False)
        st = NTModel(cfg.sh_degree, cfg.nu_degree)
        st.load_ply(str(a.student / "point_cloud" / "iteration_30000" / "point_cloud.ply"))
        st.active_sh_degree = cfg.sh_degree
        for c in scene.getTestCameras()[::4]:
            assert c.image_width == 800
            x = (render(c, st, pipe(), white)["render"].clamp(0, 1) * 255).round() / 255
            for key, g in (("teacher", render(c, te, pipe(), white)["render"].clamp(0, 1)), ("gt", c.original_image[:3].cuda())):
                acc[key].append((-10 * torch.log10(((x - g) ** 2).mean()).item(), ssim(x[None], g[None]).item(), net(x[None], g[None]).item()))
    res = {k: [sum(r[i] for r in v) / len(v) for i in range(3)] for k, v in acc.items()}
    res["_views"] = len(acc["gt"])
    res["_components"] = int(st.get_xyz.shape[0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("vs teacher %.2f %.4f %.4f | vs GT %.2f %.4f %.4f" % (*res["teacher"], *res["gt"]))
    print("BLUR_EVAL=OK")


if __name__ == "__main__":
    main()
