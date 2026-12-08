"""Temporal-window checks (motion blur; cuda_rasterizer/mip_window.h, twin_*), run from the SSS root on a GPU.

    PYTHONPATH=<ws>/ext_twindow python scripts/twindow_checks.py

1. CUDA parity: random scenes with random velocities (up to 8 px per axis), CUDA image and gradients
   (means, cov3D, colours, opacity, nu, velocities) against mip_sss.raster_ref.rasterize_twindow in
   float64. Tolerance 1e-4, max |d| / max |ref| for the image and ||d|| / ||ref|| for each gradient
   (as m7_checks.py).
2. v = 0: CUDA temporal window against CUDA window_k = 1 on the same scenes (<= 1e-5).
3. Flags off: this build against the M7 build (--old_build), image and radii bitwise equal for windows
   off and window_k in {1, 2, 4}; each build renders in its own subprocess.
4. Physical sanity on a trained model: sensor shift of --shift px in x over the exposure (every
   v = (shift, 0)); ground truth = mean of 32 sharp renders shifted uniformly over the exposure. PSNR
   of the temporal window (one pass), of the mean of 2, 3, 4, 8 shifted sharp renders and of the
   unblurred render. Passes if the temporal window is closer to the ground truth than the unblurred render.
Also times the temporal window, the point render and window_k = 1 on the model.

Prints TWINDOW_CHECKS=OK or TWINDOW_CHECKS=FAIL.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from argparse import Namespace  # noqa: F401  (cfg_args)
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "colab"))
from m2_scene import H, W, camera, cov6, scene  # noqa: E402

TOL = 1e-4
TOL_V0 = 1e-5
SEEDS = 6
VMAX = 8.0
BG = (0.2, 0.3, 0.4)
GRADS = ("grad_means", "grad_cov6", "grad_colors", "grad_opacity", "grad_nu")
MODEL = ROOT.parent / "runs" / "run_20261130_ms8" / "chair_nu1e4" / "model"
OLD_BUILD = ROOT.parent / "ext_window"


def velocities(seed, n):
    g = torch.Generator().manual_seed(1000 + seed)
    return ((torch.rand(n, 2, generator=g) - 0.5) * 2 * VMAX).cuda()


def render_cuda(sc, cam, window_k=0, vel=None):
    """Image, radii and gradients from the CUDA rasterizer; vel (N, 2) selects the temporal window."""
    from diff_t_rasterization import TRasterizationSettings, TRasterizer
    kw = {"window_k": window_k} if window_k else {}
    if vel is not None:
        kw["mip_twindow"] = True
    rast = TRasterizer(raster_settings=TRasterizationSettings(
        image_height=H, image_width=W, tanfovx=cam["tanfovx"], tanfovy=cam["tanfovy"],
        bg=torch.tensor(BG, device="cuda"), scale_modifier=1.0, viewmatrix=cam["world_view"],
        projmatrix=cam["full_proj"], sh_degree=0, campos=cam["campos"], prefiltered=False, debug=False, **kw))
    leaves = {"means": sc["means"].clone(), "cov6": cov6(sc["cov3"]).contiguous(), "colors": sc["colors"].clone(),
              "opacity": sc["opacity"][:, None].clone(), "nu": sc["nu"][:, None].clone()}
    extra = {}
    if vel is not None:
        leaves["vel"] = vel.clone()
        extra["velocities2D"] = leaves["vel"]
    for t in leaves.values():
        t.requires_grad_(True)
    n = sc["means"].shape[0]
    img, radii = rast(means3D=leaves["means"], means2D=torch.zeros_like(leaves["means"], requires_grad=True),
                      opacities=leaves["opacity"], nu_degree=leaves["nu"], cover=torch.zeros(n, 1, device="cuda"),
                      negative_value=torch.ones(n, 1, device="cuda"), colors_precomp=leaves["colors"],
                      cov3D_precomp=leaves["cov6"], **extra)
    (img * sc["weights"]).sum().backward()
    out = {"image": img.detach(), "radii": radii.detach()}
    out.update({f"grad_{k}": v.grad.detach() for k, v in leaves.items()})
    return out


def reference(sc, cam, vel):
    from mip_sss.raster_ref import rasterize_twindow
    d = torch.float64
    leaves = {"means": sc["means"].to(d), "cov6": cov6(sc["cov3"].to(d)), "colors": sc["colors"].to(d),
              "opacity": sc["opacity"].to(d), "nu": sc["nu"].to(d), "vel": vel.to(d)}
    for t in leaves.values():
        t.requires_grad_(True)
    v = leaves["cov6"]
    cov3 = torch.stack([torch.stack([v[:, 0], v[:, 1], v[:, 2]], -1), torch.stack([v[:, 1], v[:, 3], v[:, 4]], -1),
                        torch.stack([v[:, 2], v[:, 4], v[:, 5]], -1)], 1)
    img = rasterize_twindow(leaves["means"], cov3, leaves["colors"], leaves["opacity"], leaves["nu"], leaves["vel"],
                            cam["world_view"].to(d), cam["full_proj"].to(d), cam["tanfovx"], cam["tanfovy"], H, W,
                            torch.tensor(BG, dtype=d, device="cuda"))
    (img * sc["weights"].to(d)).sum().backward()
    out = {"image": img.detach()}
    out.update({f"grad_{k}": t.grad.detach() for k, t in leaves.items()})
    return out


def rel_norm(a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def check_parity():
    cam = camera()
    ok = True
    grads = GRADS + ("grad_vel",)
    for s in range(SEEDS):
        sc = scene(s)
        vel = velocities(s, sc["means"].shape[0])
        cu, ref = render_cuda(sc, cam, vel=vel), reference(sc, cam, vel)
        diff = (cu["image"].double() - ref["image"]).abs()
        row = {"check": "parity", "seed": s, "vel_max": float(vel.abs().max()),
               "image": float(diff.max() / ref["image"].abs().max()), "pixels_off_by_1e-3": int((diff > 1e-3).sum())}
        row.update({g: rel_norm(cu[g].reshape(ref[g].shape), ref[g]) for g in grads})
        row["nan"] = any(bool(torch.isnan(v).any()) for v in cu.values())
        row["ok"] = not row["nan"] and row["image"] <= TOL and all(row[g] <= TOL for g in grads)
        ok &= row["ok"]
        print(json.dumps(row), flush=True)
    return ok


def check_v0():
    cam = camera()
    ok = True
    for s in range(SEEDS):
        sc = scene(s)
        tw = render_cuda(sc, cam, vel=torch.zeros(sc["means"].shape[0], 2, device="cuda"))
        w1 = render_cuda(sc, cam, window_k=1)
        row = {"check": "v0_vs_window1", "seed": s,
               "image": float((tw["image"] - w1["image"]).abs().max() / w1["image"].abs().max()),
               "image_bitwise_equal": bool(torch.equal(tw["image"], w1["image"])),
               "radii_equal": bool(torch.equal(tw["radii"], w1["radii"]))}
        row.update({g: rel_norm(tw[g], w1[g]) for g in GRADS})
        row["ok"] = row["radii_equal"] and row["image"] <= TOL_V0 and all(row[g] <= TOL_V0 for g in GRADS)
        ok &= row["ok"]
        print(json.dumps(row), flush=True)
    return ok


def pipe(window=0, twindow=False):
    p = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, mip_kernel_size=0.0,
                        mip_filter_3d=False, mip_filter_3d_variance=0.2, mip_option_b=False, mip_exact_nu_grad=False)
    if window:
        p.mip_window = window
    if twindow:
        p.mip_twindow = True
    return p


def load_model(model):
    from scene import Scene_nt
    from scene.nt_model import NTModel
    cfg = eval((model / "cfg_args").read_text())
    pc = NTModel(cfg.sh_degree, cfg.nu_degree)
    sc = Scene_nt(cfg, pc, load_iteration=30000, shuffle=False)
    full = max(int(c.image_width) for c in sc.getTestCameras())
    cams = [c for c in sc.getTestCameras() if int(c.image_width) == full]  # the full-resolution test views
    return pc, cams


def dump_flags_off(path, model):
    """Renders of the importable build with the temporal window off: random scenes and one model view."""
    from t_renderer import render
    cam = camera()
    out = {}
    for s in range(SEEDS):
        for K in (0, 1, 2, 4):
            r = render_cuda(scene(s), cam, window_k=K)
            out[("scene", s, K)] = {k: v.cpu() for k, v in r.items()}
    with torch.no_grad():
        pc, cams = load_model(model)
        for K in (0, 1, 2, 4):
            pkg = render(cams[0], pc, pipe(K), torch.ones(3, device="cuda"))
            out[("model", 0, K)] = {"image": pkg["render"].cpu(), "radii": pkg["radii"].cpu()}
    torch.save(out, path)


def check_flags_off(old_build, model):
    with tempfile.TemporaryDirectory() as tmp:
        files = {}
        for name, build in (("old", old_build), ("new", Path(sys.modules["diff_t_rasterization"].__file__).parents[1])):
            files[name] = Path(tmp) / f"{name}.pt"
            env = dict(os.environ, PYTHONPATH=str(build))
            subprocess.run([sys.executable, __file__, "--dump", str(files[name]), "--model", str(model)], check=True, env=env,
                           cwd=ROOT, stdout=subprocess.DEVNULL)
        old, new = torch.load(files["old"]), torch.load(files["new"])
    ok = True
    for K in (0, 1, 2, 4):
        keys = [k for k in old if k[2] == K]
        row = {"check": "flags_off_vs_old_build", "window_k": K, "renders": len(keys),
               "image_bitwise_equal": all(torch.equal(old[k]["image"], new[k]["image"]) for k in keys),
               "radii_equal": all(torch.equal(old[k]["radii"], new[k]["radii"]) for k in keys),
               "grad_max_rel": max(rel_norm(new[k][g], old[k][g]) for k in keys if k[0] == "scene" for g in GRADS)}
        row["ok"] = row["image_bitwise_equal"] and row["radii_equal"]
        ok &= row["ok"]
        print(json.dumps(row), flush=True)
    return ok


def psnr(a, b):
    import math
    return -10.0 * math.log10(max(((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean().item(), 1e-12))


def shifted(cam, dx):
    """Camera whose pixel (i, j) looks at (j + dx, i) of cam's pixel grid (blur_train.py shifted())."""
    P = cam.full_proj_transform.clone()
    P[:, 0] = P[:, 0] - (2.0 * dx / cam.image_width) * P[:, 3]
    return SimpleNamespace(FoVx=cam.FoVx, FoVy=cam.FoVy, image_height=cam.image_height, image_width=cam.image_width,
                           world_view_transform=cam.world_view_transform, full_proj_transform=P, camera_center=cam.camera_center)


def check_model(model, views, shift, n_gt=32):
    from t_renderer import render
    ok = True
    with torch.no_grad():
        pc, cams = load_model(model)
        bg = torch.ones(3, device="cuda")
        vel = torch.zeros(pc.get_xyz.shape[0], 2, device="cuda")
        vel[:, 0] = shift
        mean_of = lambda cam, n: torch.stack([render(shifted(cam, ((k + 0.5) / n - 0.5) * shift), pc, pipe(), bg)["render"]
                                              for k in range(n)]).mean(0)
        for v in views:
            cam = cams[v]
            gt = mean_of(cam, n_gt)
            res = {"twindow": psnr(render(cam, pc, pipe(twindow=True), bg, velocities2D=vel)["render"], gt)}
            res.update({f"mean_of_{n}": psnr(mean_of(cam, n), gt) for n in (2, 3, 4, 8)})
            res["unblurred"] = psnr(render(cam, pc, pipe(), bg)["render"], gt)
            row = {"check": "model_psnr_vs_gt32", "view": v, "size": [int(cam.image_width), int(cam.image_height)], "shift_px": shift,
                   **{k: round(x, 2) for k, x in res.items()}, "ok": res["twindow"] > res["unblurred"]}
            ok &= row["ok"]
            print(json.dumps(row), flush=True)

        # render time per frame on the same views (after warm-up; not part of the verdict)
        def ms(f, reps=20):
            for _ in range(3):
                f()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                f()
            torch.cuda.synchronize()
            return 1000 * (time.perf_counter() - t0) / reps
        t = {"point": [], "window_1": [], "twindow_v0": [], "twindow": []}
        zero = torch.zeros_like(vel)
        for v in views:
            cam = cams[v]
            t["point"].append(ms(lambda: render(cam, pc, pipe(), bg)))
            t["window_1"].append(ms(lambda: render(cam, pc, pipe(1), bg)))
            t["twindow_v0"].append(ms(lambda: render(cam, pc, pipe(twindow=True), bg, velocities2D=zero)))
            t["twindow"].append(ms(lambda: render(cam, pc, pipe(twindow=True), bg, velocities2D=vel)))
        print(json.dumps({"timing_ms_per_frame": {k: round(sum(x) / len(x), 3) for k, x in t.items()},
                          "components": int(vel.shape[0]), "views": list(views), "shift_px": shift}), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, help="save the flags-off renders of the importable build and exit")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--old_build", type=Path, default=OLD_BUILD)
    ap.add_argument("--views", type=int, nargs="+", default=[0, 40, 80])
    ap.add_argument("--shift", type=float, default=8.0)
    a = ap.parse_args()
    if a.dump:
        dump_flags_off(a.dump, a.model)
        return
    ok = {"parity": check_parity(), "v0": check_v0(), "flags_off": check_flags_off(a.old_build, a.model),
          "model": check_model(a.model, a.views, a.shift)}
    print(f"TWINDOW_CHECKS={'OK' if all(ok.values()) else 'FAIL'} " + " ".join(f"{k}_ok={v}" for k, v in ok.items()))


if __name__ == "__main__":
    main()
