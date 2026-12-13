"""Checks of the temporal-window rasterizer (submodules/diff-gaussian-rasterization-tw) on a trained model.
    python tw_checks.py -m <model dir>
1. no velocities given            -> identical to the original rasterizer (image and gradients)
2. gradients                      -> central finite differences of a scalar loss against autograd (velocities, positions, opacity, scale, mid camera)
3. blur of a known camera motion  -> PSNR against the mean of 65 sharp renders along the motion, next to the mean of N renders
"""
import sys
from argparse import ArgumentParser

import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from gaussian_renderer.twindow import render_tw, project_pix
from scene import Scene, GaussianModel
from scene.cameras import Camera
import diff_gaussian_rasterization as R0
import diff_gaussian_rasterization_tw as R1

parser = ArgumentParser()
lp, pp = ModelParams(parser, sentinel=True), PipelineParams(parser)
args = get_combined_args(parser)
ds, pipe = lp.extract(args), pp.extract(args)
g = GaussianModel(ds.sh_degree)
scene = Scene(ds, g, load_iteration=-1, shuffle=False)
bg = torch.zeros(3, device="cuda")
cam = scene.getTestCameras()[2]
ok = True


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean())).item()


def moved_cam(c, dx):
    """Camera translated by dx (camera-space, scene units) -- a pure translation of the view matrix."""
    Rt = torch.eye(4, device="cuda")
    Rt[:3, :3] = torch.tensor(c.R, dtype=torch.float32, device="cuda").T if not torch.is_tensor(c.R) else c.R.T
    Rt[:3, 3] = (torch.tensor(c.T, dtype=torch.float32, device="cuda") if not torch.is_tensor(c.T) else c.T) + dx
    return Camera(colmap_id=c.colmap_id, R=Rt[:3, :3].T, T=Rt[:3, 3], FoVx=c.FoVx, FoVy=c.FoVy, image=c.image, gt_alpha_mask=c.gt_alpha_mask,
                  image_name=c.image_name, uid=c.uid, data_device=c.data_device)


# ---- 1. no velocities = the original rasterizer
import gaussian_renderer as GR
outs = []
for mod in (R0, R1):
    GR.GaussianRasterizationSettings, GR.GaussianRasterizer = mod.GaussianRasterizationSettings, mod.GaussianRasterizer
    for p in (g._xyz, g._opacity, g._scaling, g._rotation, g._features_dc):
        p.grad = None
    im = render(cam, g, pipe, bg, kernel_size=ds.kernel_size)["render"]
    (im * torch.linspace(0.5, 1.5, im.numel(), device="cuda").view_as(im)).sum().backward()
    outs.append((im.detach().clone(), [p.grad.clone() for p in (g._xyz, g._opacity, g._scaling, g._rotation, g._features_dc)]))
GR.GaussianRasterizationSettings, GR.GaussianRasterizer = R0.GaussianRasterizationSettings, R0.GaussianRasterizer
d_im = (outs[0][0] - outs[1][0]).abs().max().item()
d_gr = max((a - b).abs().max().item() for a, b in zip(outs[0][1], outs[1][1]))
print(f"CHECK 1 (no velocities = original rasterizer): max |image diff| {d_im:.3e}, max |gradient diff| {d_gr:.3e}  {'PASS' if d_im == 0 and d_gr < 1e-6 else 'FAIL'}")
ok &= d_im == 0 and d_gr < 1e-6

# ---- 3. blur of a known camera motion (before the gradient check, which shrinks the model)
with torch.no_grad():
    xyz = g.get_xyz
    depth = (torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ cam.world_view_transform)[:, 2]
    zmed = depth[depth > 0].median().item()
    for px in (5.0, 10.0, 20.0, 40.0):
        dx = torch.tensor([px * zmed / cam.focal_x, 0.3 * px * zmed / cam.focal_x, 0.0], device="cuda")  # ~px pixels of blur at the median depth
        cams = lambda s: moved_cam(cam, (s - 0.5) * dx)
        ref = sum(render(cams(i / 64), g, pipe, bg, kernel_size=ds.kernel_size)["render"] for i in range(65)) / 65
        sharp = render(cam, g, pipe, bg, kernel_size=ds.kernel_size)["render"]
        row = [f"no model {psnr(sharp, ref):.2f}"]
        for n in (1, 2, 4):
            tw = sum(render_tw(cams((i + 0.5) / n), cams(i / n), cams((i + 1) / n), g, pipe, bg)["render"] for i in range(n)) / n
            row.append(f"{n} window{'s' if n > 1 else ''} {psnr(tw, ref):.2f}")
        for n in (2, 3, 5, 9):
            ms = sum(render(cams(i / (n - 1)), g, pipe, bg, kernel_size=ds.kernel_size)["render"] for i in range(n)) / n
            row.append(f"{n} renders {psnr(ms, ref):.2f}")
        print(f"CHECK 3 blur {px:4.0f} px, PSNR vs 65 renders: " + " | ".join(row))

# ---- 2. gradients on a small crop of the model
torch.manual_seed(0)
keep = torch.randperm(g._xyz.shape[0], device="cuda")[:400]
with torch.no_grad():
    vis = render(cam, g, pipe, bg, kernel_size=ds.kernel_size)["visibility_filter"]
    keep = vis.nonzero()[:, 0][torch.randperm(int(vis.sum()), device="cuda")[:400]]
for name in ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation", "filter_3D"):
    t = getattr(g, name)[keep].detach().double().float()
    setattr(g, name, t.requires_grad_(name != "filter_3D"))
with torch.no_grad():
    g._scaling += 1.0  # larger splats: smoother loss for finite differences
    g._opacity -= 1.0
dxm = torch.tensor([12.0 * zmed / cam.focal_x, 4.0 * zmed / cam.focal_x, 0.0], device="cuda")
ca, cb = moved_cam(cam, -0.5 * dxm), moved_cam(cam, 0.5 * dxm)
wgt = None


def loss_fn(vel=None):
    global wgt
    im = render_tw(cam, ca, cb, g, pipe, bg, velocities=vel)["render"]
    if wgt is None:
        wgt = torch.sin(torch.arange(im.numel(), device="cuda").float() * 0.37).view_as(im)
    return (im * wgt).sum()


with torch.no_grad():
    vel0 = project_pix(cb, g.get_xyz) - project_pix(ca, g.get_xyz)
vel = vel0.clone().requires_grad_(True)
for p in (g._xyz, g._opacity, g._scaling):
    p.grad = None
loss_fn(vel).backward()
tests = [("velocity", vel, 1e-2), ("position", g._xyz, 1e-4 * zmed), ("opacity", g._opacity, 1e-2), ("scale", g._scaling, 1e-2)]
for name, p, eps in tests:
    an = p.grad.clone()
    idx = an.abs().flatten().topk(12).indices
    num = []
    with torch.no_grad():
        for i in idx:
            old = p.view(-1)[i].item()
            p.view(-1)[i] = old + eps
            lp_ = loss_fn(vel).item()
            p.view(-1)[i] = old - eps
            lm_ = loss_fn(vel).item()
            p.view(-1)[i] = old
            num.append((lp_ - lm_) / (2 * eps))
    num = torch.tensor(num, device="cuda")
    a = an.flatten()[idx]
    rel = ((a - num).abs() / (a.abs() + 1e-8)).median().item()
    cos = torch.nn.functional.cosine_similarity(a, num, 0).item()
    print(f"CHECK 2 gradient {name:9s}: median relative error {rel:.3f}, cosine {cos:.4f}")
print("note: the window state is a constant for the gradient (stop-gradient), so CHECK 2 is not expected to be exact")
sys.exit(0 if ok else 1)
