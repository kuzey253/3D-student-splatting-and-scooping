"""Report for hole_check_fine.py: convergence check of the reference and the T2 decomposition against the 2x reference.

    python scripts/hole_fine_report.py --root runs/hole_probe_20261201/fine --out runs/hole_probe_20261201/fine/report.md
"""
import argparse
import json
import math
from pathlib import Path

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
TERMS = {"1 window": ("gm|ss2", "gss2|ss2", "gm|gss2"), "4 windows": ("gm4|ss2", "gss42|ss2", "gm4|gss42")}
mse = lambda p: 10.0 ** (-p / 10.0)
db = lambda m: -10.0 * math.log10(max(m, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = {s: json.loads((a.root / s / "rows.json").read_text()) for s in SCENES if (a.root / s / "rows.json").exists()}
    L = ["# Fine-reference check (2x full-resolution point render)", "", f"Scenes: {len(rows)} of 8.", ""]
    verdict = {}
    for lv in (3, 2):
        per = {s: [r for r in rs if r["level"] == lv] for s, rs in rows.items()}
        per = {s: r for s, r in per.items() if r}
        sm = lambda k, s: sum(mse(r["psnr"][k]) for r in per[s]) / len(per[s])
        chk = sum(sum(r["psnr"]["gss0|gss2"] for r in per[s]) / len(per[s]) for s in per) / len(per)
        chk_min = min(r["psnr"]["gss0|gss2"] for s in per for r in per[s])
        L += [f"## Scale 1/{2 ** lv}", "",
              f"Check PSNR(gss from 1x, gss from 2x): mean {chk:.1f} dB, worst view {chk_min:.1f} dB -> "
              f"{'PASS' if chk >= 50 else 'FAIL'} (rule: mean >= 50)", "",
              "| footprint | total | footprint error | update (hole) error | update share | footprint share |", "| --- | --- | --- | --- | --- | --- |"]
        for name, (tot, foot, upd) in TERMS.items():
            m = {k: sum(sm(k, s) for s in per) / len(per) for k in (tot, foot, upd)}
            L.append(f"| {name} | {db(m[tot]):.2f} dB | {db(m[foot]):.2f} dB | {db(m[upd]):.2f} dB | "
                     f"{100 * m[upd] / m[tot]:.0f}% | {100 * m[foot] / m[tot]:.0f}% |")
            if name == "1 window":
                verdict[lv] = (chk >= 50, m[upd] > m[foot])
        L += ["", "| scene | 1 window: total / footprint / update (dB) | 4 windows | larger (1 window) |", "| --- | --- | --- | --- |"]
        for s in per:
            c = [" / ".join(f"{db(sm(k, s)):.1f}" for k in TERMS[n]) for n in TERMS]
            big = "update" if sm(TERMS["1 window"][2], s) > sm(TERMS["1 window"][1], s) else "footprint"
            L.append(f"| {s} | {c[0]} | {c[1]} | {big} |")
        L.append("")
    L += ["## T2 verdict (hole is the main cause iff update > footprint at 1/8 and 1/4, checks passing)", ""]
    for lv, (ok, hole) in verdict.items():
        L.append(f"- 1/{2 ** lv}: " + ("check failed, no verdict" if not ok else ("update > footprint" if hole else "footprint >= update")))
    if all(ok for ok, _ in verdict.values()):
        L.append("- Rule: " + ("HOLDS" if all(h for _, h in verdict.values()) else "FAILS"))
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
