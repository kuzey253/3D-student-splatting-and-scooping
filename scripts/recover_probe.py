"""Re-covering hypothesis on trained models: does the over-coverage at silhouettes grow with the amount of re-covering?

Per silhouette pixel (hole_probe.pixel_classes): dose rho = (sum over ALL primitives in the pixel's list of their
window-integrated alpha, footprint 1/12) / max(true coverage, 0.02), i.e. how many times the covered part of the pixel is
painted over, hidden surfaces behind included. Coverage error as in conflation_probe.py (method minus supersampling
through the method's own footprint). The scalar method is the Mip filter WITHOUT the 1/255 skip (mip_ns): in the
synthetic test the skip alone made the filtered scalar under-cover thin surfaces.

Rules fixed before running (1 window and scalar Mip filter; 8 scenes pooled; at 1/8 and at 1/4; pixels split into
quartiles of rho):
  (1) the mean signed error increases monotonically from the first to the fourth quartile;
  (2) (fourth quartile - first quartile) >= 0.5 x the mean error over all silhouette pixels.
Both must hold at both scales for both methods.

    python scripts/recover_probe.py --model <run>/model --out <dir> --views 0 40 80 120 160 --levels 3 2
    python scripts/recover_probe.py --report <root> --out <root>/report.md
"""
import argparse
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend_probe as bp  # noqa: E402
from blend_probe import DT, NTModel, Scene_nt, build_lists, project  # noqa: E402
from conflation_probe import dark, point_coverage  # noqa: E402
from hole_probe import WINDOWS, gauss_ref, pixel_classes  # noqa: E402

FOOT = {"mip_ns": [(0.0, 0.0, 0.1, 0.1)], "gm": WINDOWS["1"], "gm4": WINDOWS["4"]}
NAMES = {"mip_ns": "Mip filter, scalar (no 1/255 skip)", "gm": "1 window", "gm4": "4 windows"}
SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")


def alpha_mass(S, s0=1.0 / 12.0):
    W, H = S.W, S.H
    pix, spl, _ = build_lists(S)
    xs, ys = (pix % W).to(DT), (pix // W).to(DT)
    a, b, c = S.cov[spl, 0] + s0, S.cov[spl, 1], S.cov[spl, 2] + s0
    det = a * c - b * b
    dx, dy = S.mu[spl, 0] - xs, S.mu[spl, 1] - ys
    w = S.oc[spl] * torch.sqrt(S.det[spl] / det) * torch.exp(-0.5 * (c * dx * dx - 2 * b * dx * dy + a * dy * dy) / det)
    return torch.zeros(W * H, device=w.device, dtype=DT).index_add_(0, pix, w).clamp_min(0).reshape(H, W)


def report(root, out):
    L = ["# Re-covering hypothesis on trained models", "",
         "Silhouette pixels of 8 scenes x 5 views pooled, split into quartiles of the dose rho. Mean signed coverage error.", ""]
    ok = True
    for lv in (3, 2):
        d = [torch.load(f) for s in SCENES for f in sorted((root / s).glob(f"*_l{lv}.pt"))]
        rho = torch.cat([x["rho"] for x in d])
        q = torch.quantile(rho, torch.tensor([0.25, 0.5, 0.75], dtype=rho.dtype))
        b = torch.bucketize(rho, q)
        L += [f"## Scale 1/{2 ** lv} ({rho.numel()} silhouette pixels from {len(d)} views; rho quartile edges "
              f"{q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f}; median rho per quartile "
              + ", ".join(f"{rho[b == k].median():.2f}" for k in range(4)) + ")", "",
              "| method | Q1 | Q2 | Q3 | Q4 | all pixels | (1) monotone | (2) (Q4 - Q1) / all |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for m in FOOT:
            e = torch.cat([x[m] for x in d])
            v = [e[b == k].mean().item() for k in range(4)]
            mono = all(x < y for x, y in zip(v, v[1:]))
            r = (v[3] - v[0]) / e.mean().item()
            L.append(f"| {NAMES[m]} | " + " | ".join(f"{x:+.4f}" for x in v) + f" | {e.mean().item():+.4f} | {'yes' if mono else 'NO'} | {r:.2f} |")
            if m != "gm4":
                ok &= mono and r >= 0.5
        L += ["", "Per scene, 1 window, Q1 / Q4 (scene's own quartiles):", "", "| scene | Q1 | Q4 |", "| --- | --- | --- |"]
        for s in SCENES:
            ds = [torch.load(f) for f in sorted((root / s).glob(f"*_l{lv}.pt"))]
            r_, e_ = torch.cat([x["rho"] for x in ds]), torch.cat([x["gm"] for x in ds])
            qs = torch.quantile(r_, torch.tensor([0.25, 0.75], dtype=r_.dtype))
            L.append(f"| {s} | {e_[r_ <= qs[0]].mean().item():+.4f} | {e_[r_ >= qs[1]].mean().item():+.4f} |")
        L.append("")
    L.append(f"Verdict (rules 1 and 2, scalar Mip filter and 1 window, both scales): {'PASS' if ok else 'FAIL'}")
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, nargs="+", default=[0, 40, 80, 120, 160])
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 2])
    ap.add_argument("--tile", type=int, default=200)
    a = ap.parse_args()
    if a.report:
        return report(a.report, a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = eval((a.model / "cfg_args").read_text())
    cfg.data_device = "cpu"
    with torch.no_grad():
        pc = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, pc, load_iteration=a.iteration, shuffle=False)
        cams = scene.getTestCameras()
        for v in a.views:
            cam0 = cams[4 * v]
            pcov = point_coverage(pc, cam0, a.tile)[None].repeat(3, 1, 1)
            for lv in a.levels:
                f = 2 ** lv
                S = project(pc, cams[4 * v + lv])
                out, _, _ = bp.run_models(dark(S), ["mip_ns", "gms4", "gm"], {"gm": 1.0 / 12.0})
                cov = {"mip_ns": 1.0 - out["mip_ns"][0], "gm": 1.0 - out["gm"][0], "gm4": 1.0 - out["gms4"][0]}
                sil = pixel_classes(cam0, pc, f) == 2
                ref = {m: gauss_ref(pcov, f, FOOT[m])[0] for m in FOOT}
                rec = {"rho": (alpha_mass(S).float() / ref["gm"].clamp_min(0.02))[sil].cpu(), "c": ref["gm"][sil].cpu()}
                for m in FOOT:
                    rec[m] = (cov[m] - ref[m])[sil].cpu()
                torch.save(rec, a.out / f"v{v:03d}_l{lv}.pt")
                print(f"view {v} level {lv}: {int(sil.sum())} px, median rho {rec['rho'].median():.2f}, "
                      f"gm err {rec['gm'].mean():+.4f}", flush=True)
    print("RECOVER_PROBE=OK")


if __name__ == "__main__":
    main()
