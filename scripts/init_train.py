"""Run sss/train.py unchanged, with three optional environment switches (run from the SSS root):

  SEED=<int>          seed after safe_state (train.py hard-codes 0)
  INIT_PLY=<path>     start from this PLY instead of the SfM points (spatial_lr_scale still comes from the scene)
  XYZ_LR_CONST=1      hold the position learning rate at its final value (fine-tuning a trained model)

Densification and burn-in are set through the config (densify_until_iter, burnin_iterations).

    SEED=1 python scripts/init_train.py -s <scene> -m <out> --config <cfg.json> [--save_iterations ...]
"""
import os
import random
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import utils.general_utils as g  # noqa: E402
import scene.nt_model as ntm  # noqa: E402

_safe_state = g.safe_state


def _seeded(silent):
    _safe_state(silent)
    s = int(os.environ.get("SEED", "0"))
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    print("SEED", s, flush=True)


g.safe_state = _seeded

if os.environ.get("INIT_PLY"):
    _create = ntm.NTModel.create_from_pcd

    def _create_then_load(self, pcd, spatial_lr_scale, cap_max=2000000):
        _create(self, pcd, spatial_lr_scale, cap_max)
        self.load_ply(os.environ["INIT_PLY"])
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        print("INIT_PLY", os.environ["INIT_PLY"], self.get_xyz.shape[0], "components", flush=True)

    ntm.NTModel.create_from_pcd = _create_then_load

if os.environ.get("XYZ_LR_CONST"):
    def _const(lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000):
        return lambda step: lr_final

    ntm.get_expon_lr_func = _const

runpy.run_path("train.py", run_name="__main__")
