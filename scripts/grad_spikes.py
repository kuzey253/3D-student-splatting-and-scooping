"""Are single-view gradients spiky? (sivri gradyan diagnostic) on a saved SSS model.

For every training view v the photometric loss gradient g_v is computed. Per parameter element i:
  K_i   = number of views with g_vi != 0
  tau_i = max_v g_vi^2 / sum_v g_vi^2        (share of the largest view; 1/K_i if all touching views were equal)
Per group: median tau and median 1/K over elements with K >= 2, share of elements with K >= 10 and tau > 0.5,
share of the group's total sum_v sum_i g^2 held by the largest 0.01% / 0.1% of elements and by the single largest
(element, view) pair, and the components behind the 100 largest scaling spikes against the population.

    python scripts/grad_spikes.py --model <run>/model --iteration 7000 --out <file.md>
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grad_snr import GROUPS, grads  # noqa: E402
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--iteration", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = eval((a.model / "cfg_args").read_text())
    pc = NTModel(cfg.sh_degree, cfg.nu_degree)
    scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
    pc.active_sh_degree = pc.max_sh_degree
    bg = torch.tensor([1.0, 1.0, 1.0] if cfg.white_background else [0.0, 0.0, 0.0], device="cuda")
    cams = scene.getTrainCameras()
    S2, MX, K, MXV = {}, {}, {}, {}
    for vi, cam in enumerate(cams):
        g = grads(pc, cam, bg)
        for k, v in g.items():
            v2 = v * v
            if k not in S2:
                S2[k], MX[k], K[k] = torch.zeros_like(v2), torch.zeros_like(v2), torch.zeros_like(v2)
                MXV[k] = torch.full_like(v2, -1)
            S2[k] += v2
            K[k] += (v2 > 0).double()
            upd = v2 > MX[k]
            MX[k] = torch.where(upd, v2, MX[k])
            MXV[k] = torch.where(upd, torch.full_like(v2, vi), MXV[k])
    n = len(cams)
    res = {"iteration": a.iteration, "views": n, "components": int(pc.get_xyz.shape[0]), "groups": {}}
    for k in GROUPS:
        s2, mx, kk = S2[k].flatten(), MX[k].flatten(), K[k].flatten()
        ok = kk >= 2
        tau = mx[ok] / s2[ok]
        tot = s2.sum()
        srt = torch.sort(s2, descending=True).values
        top = lambda f: (srt[: max(1, int(f * srt.numel()))].sum() / tot).item()
        res["groups"][k.strip("_")] = {
            "tau_median": tau.median().item(), "equal_median": (1.0 / kk[ok]).median().item(),
            "spiky_share": ((kk >= 10) & (mx > 0.5 * s2)).double().sum().item() / max((kk >= 10).sum().item(), 1),
            "top_0.01%": top(1e-4), "top_0.1%": top(1e-3), "largest_pair": (mx.max() / tot).item()}
    # components behind the largest scaling spikes
    sc = MX["_scaling"].max(1).values
    idx = torch.topk(sc, 100).indices
    s = pc.get_scaling.detach()
    feats = {"max scale": s.max(1).values, "min scale": s.min(1).values, "anisotropy max/min": s.max(1).values / s.min(1).values,
             "|opacity|": pc.get_opacity.detach().abs().squeeze(-1), "views touching": K["_scaling"].max(1).values}
    res["spike_components"] = {f: {"top100_median": v[idx].median().item(), "all_median": v.median().item()} for f, v in feats.items()}
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = [f"`{a.model}` iteration {a.iteration}: {n} training views, {res['components']} components", "",
         "| group | median tau (largest view's share) | median 1/K (equal views) | elements with K>=10 and tau>0.5 | top 0.01% elements | top 0.1% | largest single (element, view) |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, r in res["groups"].items():
        L.append(f"| {k} | {r['tau_median']:.3f} | {r['equal_median']:.3f} | {100 * r['spiky_share']:.2f}% | {100 * r['top_0.01%']:.1f}% | {100 * r['top_0.1%']:.1f}% | {100 * r['largest_pair']:.1f}% |")
    L += ["", "Components behind the 100 largest scaling-gradient spikes vs all components (medians):", "", "| property | top 100 | all |", "| --- | --- | --- |"]
    for f, r in res["spike_components"].items():
        L.append(f"| {f} | {r['top100_median']:.4g} | {r['all_median']:.4g} |")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("GRAD_SPIKES=OK")


if __name__ == "__main__":
    main()
