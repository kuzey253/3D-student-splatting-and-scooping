"""Zoom-in report: models trained at 1/8 resolution (zoomin_train.py), rendered at 1/1 ... 1/8 (window_eval.py).

Configs: A point-sampled training; B 2D Mip filter (s = 0.1); D four in-pixel windows; C exact pixel-area model
(8 x 8 supersampled training renders). Full = the existing models trained at full resolution.

Hypothesis H1 (fixed before running): the zoom-in gap is mainly a forward-model error, i.e. on the 8-scene mean PSNR at
1/1, (C - A) >= 0.5 x (Full - A), A, C and Full rendered as plain point renders.

    python scripts/zoomin_report.py --root runs/zoomin_20261202 --ms8 runs/run_20261130_ms8 --out <md>
"""
import argparse
import json
from pathlib import Path

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
CFG = {"A": ("point-sampled training", "point"), "B": ("2D Mip filter", "mip"), "D": ("4 windows", "w4"), "C": ("exact pixel-area model", "point")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ms8", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    load = lambda p: json.loads(p.read_text()) if p.exists() else None
    full = {s: load(a.ms8 / f"{s}_nu1e4" / "window_eval" / "window_eval.json") for s in SCENES}
    res = {c: {s: load(a.root / f"{s}_{c}" / "window_eval" / "window_eval.json") for s in SCENES} for c in CFG}
    L = ["# Zoom-in: trained at 1/8, rendered at higher resolution", "",
         "PSNR against the corrected GT (at 1/1 it is the official GT), 200 test views, mean over the scenes available.", "",
         "| training | render mode | scenes | 1/1 | 1/2 | 1/4 | 1/8 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    mean1 = {}
    for c, (name, mode) in CFG.items():
        for md in dict.fromkeys((mode, "point")):
            ok = [s for s in SCENES if res[c][s] and md in res[c][s]]
            if not ok:
                continue
            v = [sum(res[c][s][md]["corrected"][i] for s in ok) / len(ok) for i in range(4)]
            L.append(f"| {c}: {name} | {md} | {len(ok)} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
            if md == "point":
                mean1[c] = (v[0], set(ok))
    okf = [s for s in SCENES if full[s]]
    vf = [sum(full[s]["point"]["corrected"][i] for s in okf) / len(okf) for i in range(4)]
    L.append(f"| Full: trained at 1/1 | point | {len(okf)} | " + " | ".join(f"{x:.2f}" for x in vf) + " |")
    L += ["", "Per scene, PSNR at 1/1 (point render; B in mip mode, D in w4 mode):", "",
          "| scene | A | B | D | C | Full |", "| --- | --- | --- | --- | --- | --- |"]
    for s in SCENES:
        cell = lambda c: f"{res[c][s][CFG[c][1]]['corrected'][0]:.2f}" if res[c][s] else ""
        L.append(f"| {s} | {cell('A')} | {cell('B')} | {cell('D')} | {cell('C')} | {full[s]['point']['corrected'][0]:.2f} |" if full[s] else f"| {s} | | | | | |")
    if "A" in mean1 and "C" in mean1 and mean1["A"][1] == mean1["C"][1] == set(SCENES):
        A, C, Fu = mean1["A"][0], mean1["C"][0], vf[0]
        L += ["", f"H1: C - A = {C - A:+.2f} dB, Full - A = {Fu - A:+.2f} dB, share {100 * (C - A) / (Fu - A):.0f}% -> "
              f"{'HOLDS' if (C - A) >= 0.5 * (Fu - A) else 'FAILS'} (rule: >= 50%)"]
    else:
        L += ["", "H1: not all 8 scenes of A and C are finished."]
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
