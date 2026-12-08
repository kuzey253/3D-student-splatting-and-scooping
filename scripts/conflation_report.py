"""Report for the conflation tests A, B (conflation_probe.py, 8 scenes) and C (conflation_synth.py); rules are in those files.

    python scripts/conflation_report.py --root runs/conflation_20261202 --out runs/conflation_20261202/report.md
"""
import argparse
import json
from pathlib import Path

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
METHODS = ("mip", "gm", "gm4")
NAMES = {"mip": "Mip filter (scalar)", "gm": "1 window", "gm4": "4 windows"}
BINS = ("0-0", "1-1", "2-2", "3-3", "4-5", "6-1000000000")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = {s: json.loads((a.root / s / "rows.json").read_text()) for s in SCENES if (a.root / s / "rows.json").exists()}
    L = ["# Conflation tests", "", f"Real scenes: {len(rows)} of 8, views 0, 40, 80, 120, 160. Coverage error = method minus "
         "supersampling through the method's own footprint, silhouette pixels only.", ""]
    verdict = {}
    for lv in (3, 2):
        R = [r for rs in rows.values() for r in rs if r["level"] == lv]
        L += [f"## Scale 1/{2 ** lv} ({sum(r['silhouette_pixels'] for r in R)} silhouette pixels)", "",
              "| method | A: over-coverage share of pixels with abs(error) > 0.01 | mean signed error | mean abs error | "
              + " | ".join(f"mean error, {b.replace('-1000000000', '+')} layers" for b in BINS) + " |",
              "| --- | --- | --- | --- | " + " | ".join("---" for _ in BINS) + " |"]
        for m in METHODS:
            nb = sum(r["methods"][m]["n_big"] for r in R)
            no = sum(r["methods"][m]["n_big_over"] for r in R)
            n = sum(r["silhouette_pixels"] for r in R)
            se = sum(r["methods"][m]["sum_err"] for r in R)
            sa = sum(r["methods"][m]["sum_abs"] for r in R)
            bm = {}
            for b in BINS:
                bn = sum(r["methods"][m]["bins"][b]["n"] for r in R)
                bs = sum(r["methods"][m]["bins"][b]["sum_err"] for r in R)
                bm[b] = (bs / bn if bn else float("nan"), bn)
            L.append(f"| {NAMES[m]} | {100 * no / max(nb, 1):.0f}% ({nb} px) | {se / n:+.4f} | {sa / n:.4f} | "
                     + " | ".join(f"{bm[b][0]:+.4f} ({bm[b][1]})" for b in BINS) + " |")
            if m == "gm":
                b4n = bm["4-5"][1] + bm["6-1000000000"][1]
                b4 = (bm["4-5"][0] * bm["4-5"][1] + bm["6-1000000000"][0] * bm["6-1000000000"][1]) / max(b4n, 1)
                b1 = bm["1-1"][0]
                verdict[lv] = {"A": no / max(nb, 1) >= 0.7, "B": b4 > 0 and b4 >= 3 * max(b1, 0.0), "a": no / max(nb, 1), "b4": b4, "b1": b1}
        L += ["", "Per scene, 1 window: over-coverage share (A) / mean signed error:", "", "| scene | share | mean signed |", "| --- | --- | --- |"]
        for s, rs in rows.items():
            r_ = [r for r in rs if r["level"] == lv]
            nb = sum(r["methods"]["gm"]["n_big"] for r in r_)
            no = sum(r["methods"]["gm"]["n_big_over"] for r in r_)
            n = sum(r["silhouette_pixels"] for r in r_)
            L.append(f"| {s} | {100 * no / max(nb, 1):.0f}% | {sum(r['methods']['gm']['sum_err'] for r in r_) / max(n, 1):+.4f} |")
        L.append("")
    syn = a.root / "synth" / "rows.json"
    cres = {}
    if syn.exists():
        S = json.loads(syn.read_text())
        L += ["## C: synthetic disc, K identical stacked layers (mean abs coverage error on edge pixels; signed in brackets)", "",
              "| f | method | K = 1 | K = 2 | K = 4 | K = 8 |", "| --- | --- | --- | --- | --- | --- |"]
        for f in (8, 4):
            for m in METHODS:
                v = {r["K"]: r["methods"][m] for r in S if r["f"] == f}
                L.append(f"| 1/{f} | {NAMES[m]} | " + " | ".join(f"{v[k]['mean_abs']:.4f} ({v[k]['mean_signed']:+.4f})" for k in (1, 2, 4, 8)) + " |")
            g = [{r["K"]: r["methods"]["gm"] for r in S if r["f"] == f}[k]["mean_abs"] for k in (1, 2, 4, 8)]
            cres[f] = all(x < y for x, y in zip(g, g[1:])) and g[-1] >= 3 * g[0]
        L.append("")
    L += ["## Verdict (1 window)", ""]
    for lv, v in verdict.items():
        L.append(f"- 1/{2 ** lv}: A {v['a'] * 100:.0f}% over-coverage -> {'PASS' if v['A'] else 'FAIL'}; "
                 f"B mean error >= 4 layers {v['b4']:+.4f} vs 1 layer {v['b1']:+.4f} -> {'PASS' if v['B'] else 'FAIL'}")
    for f, ok in cres.items():
        L.append(f"- C at 1/{f}: {'PASS' if ok else 'FAIL'} (monotone in K and K=8 >= 3x K=1)")
    allok = all(v["A"] and v["B"] for v in verdict.values()) and all(cres.values())
    L.append(f"- Hypothesis (A, B, C all pass): {'HOLDS' if allok else 'FAILS'}")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
