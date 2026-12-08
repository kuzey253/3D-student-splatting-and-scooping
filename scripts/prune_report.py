"""Report for the causal re-covering test (prune_hidden.py + recover_probe.py + window_eval.py); rules in prune_hidden.py.

    python scripts/prune_report.py --prune runs/prune_20261202 --base runs/recover_20261202 --ms8 runs/run_20261130_ms8 --out <md>
    python scripts/prune_report.py --prune runs/prune_20261202 --choose      (prints eps*)
"""
import argparse
import json
from pathlib import Path

import torch

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
EPS = ("0", "0.01", "0.1", "1")
NAMES = {"mip_ns": "Mip filter, scalar", "gm": "1 window", "gm4": "4 windows"}


def choose(prune):
    d = {s: json.loads((prune / s / "prune.json").read_text()) for s in SCENES}
    mean = {e: sum(d[s]["eps"][e]["psnr_vs_original"] for s in SCENES) / len(SCENES) for e in EPS}
    ok = [e for e in EPS if mean[e] >= 50.0]
    return (max(ok, key=float) if ok else None), d, mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune", type=Path, required=True)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--ms8", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--choose", action="store_true")
    a = ap.parse_args()
    star, d, mean = choose(a.prune)
    if a.choose:
        print(star)
        return
    L = ["# Causal test: removing primitives invisible at full resolution", "",
         "| eps | removed (8-scene mean) | PSNR(pruned, original) at 1/1 | PSNR vs GT at 1/1 (original "
         f"{sum(d[s]['psnr_gt_original'] for s in SCENES) / 8:.2f}) |", "| --- | --- | --- | --- |"]
    for e in EPS:
        L.append(f"| {e} | {100 * sum(d[s]['eps'][e]['removed_share'] for s in SCENES) / 8:.1f}% | {mean[e]:.1f} dB | "
                 f"{sum(d[s]['eps'][e]['psnr_gt'] for s in SCENES) / 8:.2f} |")
    L += ["", f"eps* = {star} (largest eps with mean PSNR(pruned, original) >= 50 dB). Removed per scene at eps*: "
          + ", ".join(f"{s} {100 * d[s]['eps'][star]['removed_share']:.0f}%" for s in SCENES), ""]
    ok = True
    for lv in (3, 2):
        B = [torch.load(f) for s in SCENES for f in sorted((a.base / s).glob(f"*_l{lv}.pt"))]
        P = [torch.load(f) for s in SCENES for f in sorted((a.prune / "probe" / s).glob(f"*_l{lv}.pt"))]
        L += [f"## Scale 1/{2 ** lv}: mean over-coverage on silhouette pixels ({sum(x['rho'].numel() for x in B)} original, "
              f"{sum(x['rho'].numel() for x in P)} pruned; median dose rho {torch.cat([x['rho'] for x in B]).median():.2f} -> "
              f"{torch.cat([x['rho'] for x in P]).median():.2f})", "", "| method | original | pruned | change |", "| --- | --- | --- | --- |"]
        for m in NAMES:
            b, p = torch.cat([x[m] for x in B]).mean().item(), torch.cat([x[m] for x in P]).mean().item()
            L.append(f"| {NAMES[m]} | {b:+.4f} | {p:+.4f} | {100 * (p - b) / b:+.0f}% |")
            if m != "gm4":
                ok &= (p - b) / b <= -0.20
        L.append("")
    L.append(f"Verdict (drop >= 20% for scalar Mip filter and 1 window at both scales): {'PASS' if ok else 'FAIL'}")
    if a.ms8:
        rows = {}
        for s in SCENES:
            fb, fp = a.ms8 / f"{s}_nu1e4" / "window_eval" / "window_eval.json", a.prune / "window_eval" / s / "window_eval.json"
            if fb.exists() and fp.exists():
                rows[s] = (json.loads(fb.read_text()), json.loads(fp.read_text()))
        if rows:
            L += ["", f"## CUDA renders, 200 test views, PSNR against the corrected GT ({len(rows)} scenes; original -> pruned)", "",
                  "| mode | 1/1 | 1/2 | 1/4 | 1/8 |", "| --- | --- | --- | --- | --- |"]
            for mode in ("point", "mip", "w1", "w4", "ss"):
                if all(mode in b and mode in p for b, p in rows.values()):
                    c = []
                    for i in range(4):
                        vb = [b[mode]["corrected"][i] for b, _ in rows.values()]
                        vp = [p[mode]["corrected"][i] for _, p in rows.values()]
                        c.append(f"{sum(vb) / len(vb):.2f} -> {sum(vp) / len(vp):.2f}" if None not in vb + vp else "")
                    L.append(f"| {mode} | " + " | ".join(c) + " |")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
