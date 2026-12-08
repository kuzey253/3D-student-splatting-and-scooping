"""Full-resolution model, render only: does the train-to-test gap sit where the surface is a thick stack of layers?

Hypothesis (thick surface): where the model represents a surface as layers spread in depth, the layers line up in the
training views but shift against each other from a new angle, so the error that appears only in test views should
grow with the depth spread of the pixel. Per pixel, depth spread = standard deviation of the depth of the components
under their blending weights (rendered with override colours z, z^2, 1 on black). Interior pixels only (as in
fullres_gap.py) with coverage > 0.5, binned into quartiles of the spread (thresholds per scene, from the test views).

Rule fixed before running: the hypothesis passes if the gap (test error - training error) of the top quartile is at
least 2x the gap of the bottom quartile on the 8-scene mean, rises monotonically Q1 -> Q4 on the mean, and Q4 > Q1 in
at least 6 of 8 scenes.

    python scripts/fullres_thick.py --ms8 <runs>/run_20261130_ms8 --out <file.md>
"""
import argparse
import json
import sys
from argparse import Namespace  # noqa: F401
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from t_renderer import render  # noqa: E402
from prune_hidden import pipe  # noqa: E402

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms8", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    white, black = torch.ones(3, device="cuda"), torch.zeros(3, device="cuda")
    res = {}
    with torch.no_grad():
        for s in SCENES:
            fm = a.ms8 / f"{s}_nu1e4" / "model"
            if not (fm / "cfg_args").exists():
                fm = a.ms8.parent / "run_20261128_fixed_nu" / f"{s}_nu1e4" / "model"
            cfg = eval((fm / "cfg_args").read_text())
            cfg.data_device = "cpu"
            pc = NTModel(cfg.sh_degree, cfg.nu_degree)
            scene = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
            tr = sorted([c for c in scene.getTrainCameras() if c.image_width == 800], key=lambda c: c.image_name)
            xyz1 = torch.cat([pc.get_xyz, torch.ones_like(pc.get_xyz[:, :1])], 1)
            data = {}
            for split, cams in (("test", scene.getTestCameras()[::4][::8]), ("train", tr[::4])):
                T, E = [], []
                for c in cams:
                    e = ((render(c, pc, pipe(), white)["render"].clamp(0, 1) - c.original_image[:3].cuda()) ** 2).mean(0)
                    z = (xyz1 @ c.world_view_transform.cuda())[:, 2] / 8.0
                    m = render(c, pc, pipe(), black, override_color=torch.stack([z, z * z, torch.ones_like(z)], 1))["render"]
                    w = m[2]
                    hi, lo = F.max_pool2d(w[None, None], 9, 1, 4)[0, 0], -F.max_pool2d(-w[None, None], 9, 1, 4)[0, 0]
                    interior = ~((hi > 0.5) & (lo < 0.5)) & ~(hi < 0.02) & (w > 0.5)
                    mu = m[0] / w.clamp_min(1e-6)
                    sd = 8.0 * (m[1] / w.clamp_min(1e-6) - mu * mu).clamp_min(0).sqrt()
                    T.append(sd[interior])
                    E.append(e[interior])
                data[split] = (torch.cat(T), torch.cat(E))
            t = data["test"][0]
            q = torch.quantile(t[torch.randint(0, t.numel(), (1000000,), device=t.device)], torch.tensor([0.25, 0.5, 0.75], device=t.device))
            res[s] = {"thresholds": q.tolist()}
            for split, (t, e) in data.items():
                b = torch.bucketize(t, q)
                res[s][split] = [e[b == k].mean().item() for k in range(4)]
                res[s][split + "_share"] = [(b == k).float().mean().item() for k in range(4)]
            print(s, [round(x, 4) for x in res[s]["thresholds"]], [round(1e4 * x, 2) for x in res[s]["test"]], [round(1e4 * x, 2) for x in res[s]["train"]], flush=True)
            del pc, scene, data
            torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = ["# Full-resolution model: train-to-test gap vs depth spread of the pixel", "",
         "Interior pixels, 25 test + 25 training views per scene, quartiles of the depth spread. MSE x 1e4 per pixel.", "",
         "| scene | median spread (scene units) | gap Q1 | gap Q2 | gap Q3 | gap Q4 | Q4 / Q1 | test Q1 | test Q4 | train Q1 | train Q4 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    G = torch.zeros(4, dtype=torch.float64)
    n = 0
    for s in SCENES:
        g = [1e4 * (x - y) for x, y in zip(res[s]["test"], res[s]["train"])]
        G += torch.tensor(g, dtype=torch.float64)
        n += g[3] > g[0]
        L.append(f"| {s} | {res[s]['thresholds'][1]:.4f} | " + " | ".join(f"{x:.2f}" for x in g) + f" | {g[3] / g[0]:.2f} | {1e4 * res[s]['test'][0]:.2f} | {1e4 * res[s]['test'][3]:.2f} | {1e4 * res[s]['train'][0]:.2f} | {1e4 * res[s]['train'][3]:.2f} |")
    G /= 8
    mono = all(G[k + 1] > G[k] for k in range(3))
    ok = (G[3] / G[0] >= 2) and mono and n >= 6
    L += [f"| mean | | " + " | ".join(f"{x:.2f}" for x in G.tolist()) + f" | {G[3] / G[0]:.2f} | | | | |", "",
          f"Q4 > Q1 in {n} of 8 scenes; monotone on the mean: {mono}; Q4 / Q1 on the mean: {G[3] / G[0]:.2f}",
          f"Thick-surface hypothesis (rule: Q4 / Q1 >= 2 on the mean, monotone, Q4 > Q1 in >= 6 of 8 scenes): {'PASSES' if ok else 'FAILS'}"]
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
