"""Report for hole_probe.py over the 8 multi-scale Blender scenes (tests T1, T2; rules are in hole_probe.py).

    python scripts/hole_report.py --root runs/hole_probe_20261201 --out runs/hole_probe_20261201/hole_report.md
"""
import argparse
import json
import math
from pathlib import Path

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
CLASSES = ("background", "interior", "silhouette", "occlusion", "other")
TERMS = {"1 window": ("gm|ss", "gss|ss", "gm|gss"), "4 windows": ("gm4|ss", "gss4|ss", "gm4|gss4")}
mse = lambda p: 10.0 ** (-p / 10.0)
db = lambda m: -10.0 * math.log10(max(m, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = {s: json.loads((a.root / s / "rows.json").read_text()) for s in SCENES if (a.root / s / "rows.json").exists()}
    missing = [s for s in SCENES if s not in rows]
    levels = sorted({r["level"] for rs in rows.values() for r in rs}, reverse=True)
    L = [f"# Hole vs footprint: one in-pixel window against supersampling", "",
         f"Scenes: {len(rows)} of 8" + (f" (missing: {', '.join(missing)})" if missing else "") +
         ". Views 0, 40, 80, 120, 160. Reference = full-resolution point render with the window's own conventions.",
         "MSE averaged over views, then over scenes; dB = -10 log10(mean MSE).", ""]
    verdict = {}
    for lv in levels:
        per = {s: [r for r in rs if r["level"] == lv] for s, rs in rows.items()}
        smean = lambda key, s: sum(mse(r["psnr"][key]) for r in per[s]) / len(per[s])
        quad = sum(sum(r["check_quadrature"] for r in per[s]) / len(per[s]) for s in per) / len(per)
        L += [f"## Scale 1/{2 ** lv}", "", f"Quadrature check (gss from the half-resolution point render vs gss): {quad:.1f} dB "
              f"(rule >= 50: {'PASS' if quad >= 50 else 'FAIL'}). Point render vs CUDA render at full resolution: "
              f"{sum(sum(r['info_pt_vs_cuda_full'] for r in per[s]) / len(per[s]) for s in per) / len(per):.1f} dB (information only).", "",
              "| footprint | total error (window vs box SS) | footprint error (Gaussian SS vs box SS) | update error (window vs Gaussian SS) | update share of total MSE |",
              "| --- | --- | --- | --- | --- |"]
        for name, (tot, foot, upd) in TERMS.items():
            m = {k: sum(smean(k, s) for s in per) / len(per) for k in (tot, foot, upd)}
            L.append(f"| {name} | {db(m[tot]):.2f} dB | {db(m[foot]):.2f} dB | {db(m[upd]):.2f} dB | {100 * m[upd] / m[tot]:.0f}% |")
            if name == "1 window":
                verdict[lv] = (m[upd] > m[foot], quad >= 50)
        L += ["", "Per scene (dB; 1 window: total / footprint / update; 4 windows: total / footprint / update):", "",
              "| scene | 1 window | 4 windows |", "| --- | --- | --- |"]
        for s in per:
            c = [" / ".join(f"{db(smean(k, s)):.1f}" for k in TERMS[n]) for n in TERMS]
            L.append(f"| {s} | {c[0]} | {c[1]} |")
        L += ["", "Where the error is (1 window; summed squared error over all scenes and views, per class):", "",
              "| class | pixels | update error per pixel (x1e-4) | footprint error per pixel (x1e-4) | share of update error | share of footprint error |",
              "| --- | --- | --- | --- | --- | --- |"]
        agg = {c: {"pixels": 0, "gm_gss": 0.0, "gss_ss": 0.0} for c in CLASSES}
        for s in per:
            for r in per[s]:
                for c in CLASSES:
                    for k in agg[c]:
                        agg[c][k] += r["classes"][c][k]
        tu, tf = sum(agg[c]["gm_gss"] for c in CLASSES), sum(agg[c]["gss_ss"] for c in CLASSES)
        for c in CLASSES:
            n = max(agg[c]["pixels"], 1)
            L.append(f"| {c} | {agg[c]['pixels']} | {1e4 * agg[c]['gm_gss'] / n:.3f} | {1e4 * agg[c]['gss_ss'] / n:.3f} | "
                     f"{100 * agg[c]['gm_gss'] / tu:.0f}% | {100 * agg[c]['gss_ss'] / tf:.0f}% |")
        sil = agg["silhouette"]["gm_gss"] / max(agg["silhouette"]["pixels"], 1)
        occ = agg["occlusion"]["gm_gss"] / max(agg["occlusion"]["pixels"], 1)
        L += ["", f"T1 rule (update error per pixel at silhouettes < 0.2 x at occlusion edges): ratio {sil / occ:.2f} -> "
              f"{'HOLDS' if sil < 0.2 * occ else 'FAILS'}", ""]
    L += ["## T2 verdict", ""]
    for lv, (hole, ok) in verdict.items():
        L.append(f"- 1/{2 ** lv}: " + ("check failed, no verdict" if not ok else
                                       ("update (hole) error > footprint error" if hole else "footprint error >= update (hole) error")))
    allok = all(ok for _, ok in verdict.values())
    L.append("- Rule (hole is the main cause iff update > footprint at 1/8 and 1/4): " +
             ("no verdict (check failed)" if not allok else ("HOLDS" if all(h for h, _ in verdict.values()) else "FAILS")))
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
