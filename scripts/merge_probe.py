"""Build merged models from independently trained SSS models (candidate 1: merge seeds into one model).

  union       all components of every input model, unchanged
  union_half  the same with each |opacity| α replaced by 1 - sqrt(1 - α), so two coincident copies give α back

    python scripts/merge_probe.py --inputs a.ply b.ply --out <dir>     → <dir>/{union,union_half}.ply
"""
import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    verts = [PlyData.read(str(p)).elements[0].data for p in a.inputs]
    assert all(v.dtype == verts[0].dtype for v in verts), [v.dtype for v in verts]
    union = np.concatenate(verts)
    PlyData([PlyElement.describe(union, "vertex")]).write(str(a.out / "union.ply"))
    half = union.copy()
    alpha = np.clip(np.abs(np.tanh(half["opacity"].astype(np.float64))), 0.0, 0.999)
    half["opacity"] = (np.sign(half["opacity"]) * np.arctanh(1.0 - np.sqrt(1.0 - alpha))).astype(half["opacity"].dtype)
    PlyData([PlyElement.describe(half, "vertex")]).write(str(a.out / "union_half.ply"))
    print(f"inputs {[len(v) for v in verts]} -> union {len(union)}; written to {a.out}")


if __name__ == "__main__":
    main()
