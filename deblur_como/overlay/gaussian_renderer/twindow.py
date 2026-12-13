"""Temporal-window render (our addition to CoMoGaussian): ONE rasterizer pass renders the motion blur of an exposure
interval. The interval is given by the cameras at its start (cam_a) and end (cam_b); every Gaussian gets the screen
velocity v = projection in cam_b - projection in cam_a (pixels over the interval) and the pass is rendered at the
camera of the interval's middle (cam_mid) with the rasterizer of submodules/diff-gaussian-rasterization-tw
(cuda_rasterizer/mip_window.h). Gradients reach the three cameras: cam_mid through the rasterizer's pose gradient,
cam_a and cam_b through v (ordinary autograd on the projections below).

The window carries the pixel box itself (variance 1/12 px^2), which takes the place of Mip-Splatting's 2D filter
(kernel_size, 0.1 px^2), so the rasterizer is called with kernel_size = 0. The 3D filter is unchanged.
"""
import math

import torch
from diff_gaussian_rasterization_tw import GaussianRasterizationSettings, GaussianRasterizer


def project_pix(cam, xyz):
    """Pixel coordinates (N, 2) of world points in a camera, the rasterizer's convention (pixel centres at integers)."""
    h = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ cam.full_proj_transform
    w = 1.0 / (h[:, 3:4] + 1e-7)
    return torch.cat([((h[:, 0:1] * w + 1.0) * cam.image_width - 1.0) * 0.5, ((h[:, 1:2] * w + 1.0) * cam.image_height - 1.0) * 0.5], 1)


def screen_velocity(cam_a, cam_b, xyz):
    """Projection in cam_b minus projection in cam_a, zero for points that are not safely in front of both cameras (the
    rasterizer culls them anyway; dividing by their near-zero depth gave infinite values and NaN gradients for the cameras)."""
    # pool: CoMoGaussian's own plain training leaves a few Gaussians with NaN positions (never visible); 0 * NaN in the
    # matrix product below would hand NaN gradients to the cameras, so those rows are replaced before the projection
    finite = torch.isfinite(xyz).all(1, keepdim=True)
    xyz = torch.where(finite, xyz, torch.zeros_like(xyz))
    out = []
    for cam in (cam_a, cam_b):
        h = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ cam.full_proj_transform
        ok = h[:, 3:4] > 0.1
        w = 1.0 / torch.where(ok, h[:, 3:4], torch.ones_like(h[:, 3:4]))
        out.append((torch.cat([((h[:, 0:1] * w + 1.0) * cam.image_width - 1.0) * 0.5, ((h[:, 1:2] * w + 1.0) * cam.image_height - 1.0) * 0.5], 1), ok))
    (pa, oka), (pb, okb) = out
    return torch.where(oka & okb & finite, pb - pa, torch.zeros_like(pa))


def render_tw(cam_mid, cam_a, cam_b, pc, pipe, bg_color, scaling_modifier=1.0, subpixel_offset=None, compute_grad_cov2d=True, velocities=None):
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass
    H, W = int(cam_mid.image_height), int(cam_mid.image_width)
    if subpixel_offset is None:
        subpixel_offset = torch.zeros((H, W, 2), dtype=torch.float32, device="cuda")
    settings = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=math.tan(cam_mid.FoVx * 0.5), tanfovy=math.tan(cam_mid.FoVy * 0.5),
        kernel_size=0.0, subpixel_offset=subpixel_offset, bg=bg_color, scale_modifier=scaling_modifier,
        viewmatrix=cam_mid.world_view_transform, projmatrix=cam_mid.full_proj_transform,
        sh_degree=pc.active_sh_degree, campos=cam_mid.camera_center, prefiltered=False, debug=pipe.debug,
        compute_grad_cov2d=compute_grad_cov2d, proj_k=cam_mid.projection_matrix)
    xyz = pc.get_xyz
    if velocities is None:
        velocities = screen_velocity(cam_a, cam_b, xyz)
    image, radii, depth, _ = GaussianRasterizer(raster_settings=settings)(
        means3D=xyz, means2D=screenspace_points, shs=pc.get_features, colors_precomp=None,
        opacities=pc.get_opacity_with_3D_filter, scales=pc.get_scaling_with_3D_filter, rotations=pc.get_rotation,
        cov3D_precomp=None, camera_center=cam_mid.camera_center, camera_pose=cam_mid.world_view_transform,
        velocities2D=velocities)
    return {"render": image, "depth": depth, "viewspace_points": screenspace_points, "visibility_filter": radii > 0, "radii": radii,
            "velocities": velocities}
