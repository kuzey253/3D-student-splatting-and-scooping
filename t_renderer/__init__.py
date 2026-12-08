#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_t_rasterization import TRasterizationSettings, TRasterizer
from scene.nt_model import NTModel
from utils.sh_utils import eval_sh

def render(viewpoint_camera, pc : NTModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, velocities2D = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # Mip-SSS in-pixel windows (M7). The field is passed only when on, so a build without it still works.
    window_k = int(getattr(pipe, "mip_window", 0))
    if window_k and (pipe.mip_kernel_size > 0 or pipe.mip_option_b):
        raise ValueError("mip_window replaces the 2D filter: use it with mip_kernel_size 0 and without mip_option_b")
    window = {"window_k": window_k} if window_k else {}
    # Temporal window (motion blur; mip_window.h): one window over (x, y, tau), with velocities2D (N, 2)
    # in pixels over the exposure. Passed only when on, like the window field.
    twindow = bool(getattr(pipe, "mip_twindow", False))
    if twindow:
        if velocities2D is None:
            raise ValueError("mip_twindow needs velocities2D")
        if window_k > 1 or pipe.mip_kernel_size > 0 or pipe.mip_option_b:
            raise ValueError("mip_twindow is one window: use it with mip_window 0 or 1, mip_kernel_size 0 and without mip_option_b")
        window["mip_twindow"] = True
    extra = {"velocities2D": velocities2D} if twindow else {}

    raster_settings = TRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        kernel_size=pipe.mip_kernel_size,
        option_b=pipe.mip_option_b,
        exact_nu_grad=pipe.mip_exact_nu_grad,
        **window
    )

    rasterizer = TRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    # In Option B mode (M4) the rasterizer applies the 3D filter itself, per quadrature node
    filter_3d_python = pipe.mip_filter_3d and not pipe.mip_option_b
    filter_3d = pc.filter_3D[:, 0].contiguous() if (pipe.mip_option_b and pipe.mip_filter_3d) else None
    opacity = pc.get_opacity_with_3D_filter if filter_3d_python else pc.get_opacity

    nu_degree = pc.get_nu_degree

    # NOTE: this is not used
    covers = torch.full_like(nu_degree, 1.0)

    negative_value = pc.get_negative

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier, filter_3D=filter_3d_python)
    else:
        scales = pc.get_scaling_with_3D_filter if filter_3d_python else pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, radii = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp,
        nu_degree = nu_degree,
        cover = covers,
        negative_value = negative_value,
        filter_3d = filter_3d,
        **extra)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii}
