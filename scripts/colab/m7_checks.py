"""M7 checks (in-pixel transmittance windows, mip_window.h), run from the SSS root on a GPU.

    python scripts/colab/m7_checks.py --dump old.pt     # with the pre-M7 build importable
    python scripts/colab/m7_checks.py --old old.pt      # with the M7 build importable

1. CUDA parity: for random scenes and K ∈ {1, 2, 4} windows, the CUDA image and gradients (means,
   cov3D, colors, opacity, ν) against mip_sss.raster_ref.rasterize_window in float64. Tolerance
   1e-4 (README), max |Δ| / max |ref| for the image and ‖Δ‖ / ‖ref‖ for each gradient.
2. Windows off is unchanged: with window_k = 0 the M7 build must match the pre-M7 build for
   s ∈ {0, 0.1}: image and radii bitwise, gradients within the run-to-run noise of float atomics.

Writes $M0_ROOT/m7_checks.json and prints M7_CHECKS=OK or M7_CHECKS=FAIL.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2_scene import H, W, camera, cov6, render_cuda, scene  # noqa: E402

OUT = Path(os.environ.get("M0_ROOT", "/content/m0"))
TOL = 1e-4
SEEDS = 6
WINDOWS = (1, 2, 4)
OFF_KERNELS = (0.0, 0.1)
GRADS = ("grad_means", "grad_cov6", "grad_colors", "grad_opacity", "grad_nu")


def render_window(sc, cam, K):
    from diff_t_rasterization import TRasterizationSettings, TRasterizer
    rast = TRasterizer(raster_settings=TRasterizationSettings(
        image_height=H, image_width=W, tanfovx=cam["tanfovx"], tanfovy=cam["tanfovy"],
        bg=torch.tensor([0.2, 0.3, 0.4], device="cuda"), scale_modifier=1.0, viewmatrix=cam["world_view"],
        projmatrix=cam["full_proj"], sh_degree=0, campos=cam["campos"], prefiltered=False, debug=False, window_k=K))
    leaves = {"means": sc["means"].clone(), "cov6": cov6(sc["cov3"]).contiguous(), "colors": sc["colors"].clone(),
              "opacity": sc["opacity"][:, None].clone(), "nu": sc["nu"][:, None].clone()}
    for t in leaves.values():
        t.requires_grad_(True)
    n = sc["means"].shape[0]
    img, radii = rast(means3D=leaves["means"], means2D=torch.zeros_like(leaves["means"], requires_grad=True),
                      opacities=leaves["opacity"], nu_degree=leaves["nu"], cover=torch.zeros(n, 1, device="cuda"),
                      negative_value=torch.ones(n, 1, device="cuda"), colors_precomp=leaves["colors"],
                      cov3D_precomp=leaves["cov6"])
    (img * sc["weights"]).sum().backward()
    out = {"image": img.detach(), "radii": radii.detach()}
    out.update({f"grad_{k}": v.grad.detach() for k, v in leaves.items()})
    return out


def reference(sc, cam, K):
    from mip_sss.raster_ref import rasterize_window
    d = torch.float64
    leaves = {"means": sc["means"].to(d), "cov6": cov6(sc["cov3"].to(d)), "colors": sc["colors"].to(d),
              "opacity": sc["opacity"].to(d), "nu": sc["nu"].to(d)}
    for t in leaves.values():
        t.requires_grad_(True)
    v = leaves["cov6"]
    cov3 = torch.stack([torch.stack([v[:, 0], v[:, 1], v[:, 2]], -1), torch.stack([v[:, 1], v[:, 3], v[:, 4]], -1),
                        torch.stack([v[:, 2], v[:, 4], v[:, 5]], -1)], 1)
    img = rasterize_window(leaves["means"], cov3, leaves["colors"], leaves["opacity"], leaves["nu"],
                           cam["world_view"].to(d), cam["full_proj"].to(d), cam["tanfovx"], cam["tanfovy"], H, W,
                           torch.tensor([0.2, 0.3, 0.4], dtype=d, device="cuda"), K=K)
    (img * sc["weights"].to(d)).sum().backward()
    out = {"image": img.detach()}
    out.update({f"grad_{k}": t.grad.detach() for k, t in leaves.items()})
    return out


def rel_norm(a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def parity():
    cam = camera()
    rows, ok = [], True
    for K in WINDOWS:
        for s in range(SEEDS):
            sc = scene(s)
            cu, ref = render_window(sc, cam, K), reference(sc, cam, K)
            diff = (cu["image"].double() - ref["image"]).abs()
            row = {"windows": K, "seed": s, "image": float(diff.max() / ref["image"].abs().max()),
                   "pixels_off_by_1e-3": int((diff > 1e-3).sum())}
            row.update({g: rel_norm(cu[g].reshape(ref[g].shape), ref[g]) for g in GRADS})
            row["nan"] = any(bool(torch.isnan(v).any()) for v in cu.values())
            row["ok"] = not row["nan"] and row["image"] <= TOL and all(row[g] <= TOL for g in GRADS)
            ok &= row["ok"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    return ok, rows


def windows_off_unchanged(old_file):
    old = torch.load(old_file)
    cam = camera()
    worst = {"image_bitwise_equal": True, "radii_equal": True, "grad_max_rel": 0.0, "grad_noise_rel": 0.0}
    for (s, ks), o in old.items():
        sc = scene(s)
        new_a, new_b = render_cuda(sc, cam, ks), render_cuda(sc, cam, ks)
        worst["image_bitwise_equal"] &= bool(torch.equal(new_a["image"], o["image"]))
        worst["radii_equal"] &= bool(torch.equal(new_a["radii"], o["radii"]))
        for g in GRADS:
            worst["grad_max_rel"] = max(worst["grad_max_rel"], rel_norm(new_a[g], o[g]))
            worst["grad_noise_rel"] = max(worst["grad_noise_rel"], rel_norm(new_a[g], new_b[g]))
    ok = (worst["image_bitwise_equal"] and worst["radii_equal"]
          and worst["grad_max_rel"] <= max(1e-6, 10 * worst["grad_noise_rel"]))
    return ok, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, help="save window-off renders of the importable build and exit")
    ap.add_argument("--old", type=Path, help="window-off renders of the pre-M7 build (from --dump)")
    a = ap.parse_args()
    if a.dump:
        cam = camera()
        torch.save({(s, ks): render_cuda(scene(s), cam, ks) for s in range(SEEDS) for ks in OFF_KERNELS}, a.dump)
        print(f"saved {SEEDS * len(OFF_KERNELS)} renders to {a.dump}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ok_p, rows = parity()
    ok_o, off = windows_off_unchanged(a.old) if a.old else (False, {"error": "no --old file"})
    print(json.dumps({"windows_off": off}))
    (OUT / "m7_checks.json").write_text(json.dumps({"parity": rows, "windows_off": off, "parity_ok": ok_p,
                                                    "windows_off_ok": ok_o}, indent=1))
    print(f"M7_CHECKS={'OK' if ok_p and ok_o else 'FAIL'} parity_ok={ok_p} windows_off_ok={ok_o}")


if __name__ == "__main__":
    main()
