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
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation, inverse_tanh, inverse_translated_sigmoid, get_step_lr_func
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

from utils.reloc_utils import compute_relocation_cuda, compute_relocation_student_t_cuda
from mip_sss.relocation import relocate
from utils.sghmc import AdamSGHMC


class NTModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.tanh
        self.inverse_opacity_activation = inverse_tanh

        self.rotation_activation = torch.nn.functional.normalize

        # NOTE: make sure freedom of degree is always >= 1.0f
        self.nu_degree_activation = nn.Hardtanh(1, 10000)

        self.sigmoid_function = torch.sigmoid
        self.inverse_translated_sigmoid = inverse_translated_sigmoid

    def __init__(self, sh_degree : int, nu_degree : float):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

        # NOTE: degree of freedom
        self._degree = torch.empty(0)
        self.nu_degree = nu_degree

        # NOTE: This is always 1
        self._negative = torch.empty(0)

        # Mip-SSS 3D smoothing filter: per-component std σ3, shape (N, 1); None when it is off
        self.filter_3D = None
        self.relocate_effective = False  # M5: relocation on the 3D-filtered opacity (set by train.py)
        self.reloc_stats = {"relocated": 0, "clamped": 0}

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self._degree,
            self._negative
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale,
        self._degree,
        self._negative) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    def _checked_filter_3D(self):
        if self.filter_3D is None or self.filter_3D.shape[0] != self._xyz.shape[0]:
            raise RuntimeError("3D filter is stale or missing: call compute_3D_filter after "
                               "components are added or relocated")
        return self.filter_3D

    @property
    def get_scaling_with_3D_filter(self):
        # Σ + σ3²I = R (S² + σ3²) Rᵀ: the isotropic 3D filter only changes the scales
        return torch.sqrt(torch.square(self.get_scaling) + torch.square(self._checked_filter_3D()))

    @property
    def get_opacity_with_3D_filter(self):
        # Option A in 3D: opacity × sqrt(|Σ| / |Σ + σ3²I|), which keeps each component's mass
        s2 = torch.square(self.get_scaling)
        coef = torch.sqrt(s2.prod(dim=1) / (s2 + torch.square(self._checked_filter_3D())).prod(dim=1))
        return self.get_opacity * coef[:, None]

    @property
    def get_relocation_opacity(self):
        # M5: recycling and relocation use the opacity the filtered render uses
        return self.get_opacity_with_3D_filter if self.relocate_effective else self.get_opacity

    @torch.no_grad()
    def compute_3D_filter(self, cameras, filter_variance=0.2):
        """σ3 per component from the training cameras, as Mip-Splatting's compute_3D_filter."""
        from mip_sss.filter3d import PinholeCamera, filter_3d_std, fov2focal
        cams = [PinholeCamera(R=c.R, T=c.T, focal_x=fov2focal(c.FoVx, c.image_width),
                              focal_y=fov2focal(c.FoVy, c.image_height),
                              image_width=c.image_width, image_height=c.image_height)
                for c in cameras]
        self.filter_3D = filter_3d_std(self.get_xyz.detach(), cams, filter_variance)[:, None]

    @property
    def get_nu_degree(self):
        return self.nu_degree_activation(self._degree)

    @property
    def get_negative(self):
        return self._negative
    
    def get_covariance(self, scaling_modifier = 1, filter_3D = False):
        scaling = self.get_scaling_with_3D_filter if filter_3D else self.get_scaling
        return self.covariance_activation(scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, cap_max: int=2000000):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        if torch.any(dist2.isinf()):
            dist2 = torch.where(dist2.isinf(), 10., dist2)

        scales = torch.log(torch.sqrt(dist2)*0.1)[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.5 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        degrees = torch.full_like(opacities, self.nu_degree)
        negatives = torch.full_like(opacities, 1.0)

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        
        self._degree = nn.Parameter(degrees.requires_grad_(True))
        self._negative = nn.Parameter(negatives)
        self._negative.requires_grad_(False)

        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup(self, training_args, C_burnin=5e3, C=1.3e2, burnin_iterations=7000):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': [self._degree], 'lr': training_args.degree_lr, "name": "degree"},
            {'params': [self._negative], 'lr': training_args.negetive_lr, "name": "negative"},
        ]

        self.optimizer = AdamSGHMC(params=l, eps=1e-15, mdecay=C, scale_grad=1.0, mdecay_burnin=C_burnin, burnin_iterations=burnin_iterations,
                                   clip=getattr(training_args, "adam_clip", 0.0))
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        self.degree_scheduler_args = get_step_lr_func(lr_init=training_args.degree_lr, step_size=5000, gamma=0.5)

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "degree":
                lr = self.degree_scheduler_args(iteration)
                param_group['lr'] = lr
                break
    
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))

        l.append('degree')
        l.append('negative')
        if self.filter_3D is not None:
            l.append('filter_3D')
        
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        degree = self._degree.detach().cpu().numpy()

        negative = self._negative.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, degree, negative), axis=1)
        if self.filter_3D is not None:
            attributes = np.concatenate((attributes, self._checked_filter_3D().detach().cpu().numpy()), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

        degrees = np.asarray(plydata.elements[0]["degree"])[..., np.newaxis]
        self._degree = nn.Parameter(torch.tensor(degrees, dtype=torch.float, device="cuda").requires_grad_(True))
        negatives = np.asarray(plydata.elements[0]["negative"])[..., np.newaxis]
        self._negative = nn.Parameter(torch.tensor(negatives, dtype=torch.float, device="cuda").requires_grad_(False))
        if "filter_3D" in [p.name for p in plydata.elements[0].properties]:
            filter_3D = np.asarray(plydata.elements[0]["filter_3D"])[..., np.newaxis]
            self.filter_3D = torch.tensor(filter_3D, dtype=torch.float, device="cuda")
    
    def cat_tensors_to_optimizer(self, tensors_dict, inds):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["momentum"] = torch.cat((stored_state["momentum"], torch.zeros_like(extension_tensor)), dim=0)
                for key in ("nz_sq", "nz_n"):  # spike-clipping statistics (--adam_clip), new components start empty
                    if key in stored_state:
                        stored_state[key] = torch.cat((stored_state[key], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors
    
    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_degree, new_negative, indices, reset_params=True):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation,
        "degree" : new_degree,
        "negative": new_negative}

        optimizable_tensors = self.cat_tensors_to_optimizer(d, indices)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self._degree = optimizable_tensors["degree"]
        self._negative = optimizable_tensors["negative"]
        self._negative.requires_grad_(False)

        if reset_params:
            self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
            self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
            self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def replace_tensors_to_optimizer(self, inds=None):
        tensors_dict = {
            "xyz": self._xyz,
            "f_dc": self._features_dc,
            "f_rest": self._features_rest,
            "opacity": self._opacity,
            "scaling" : self._scaling,
            "rotation" : self._rotation,
            "degree" : self._degree,
            "negative": self._negative
            }

        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)

            if stored_state is not None:
                if inds is not None:
                    stored_state["exp_avg"][inds] = 0
                    stored_state["exp_avg_sq"][inds] = 0
                else:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
                for key in ("nz_sq", "nz_n"):  # spike-clipping statistics (--adam_clip) are reset with Adam's moments
                    if key in stored_state:
                        if inds is not None:
                            stored_state[key][inds] = 0
                        else:
                            stored_state[key] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self._degree = optimizable_tensors["degree"]
        self._negative = optimizable_tensors["negative"]
        self._negative.requires_grad_(False)

        return optimizable_tensors

    def replace_tensors_to_optimizer_momentum(self, inds=None):
        tensors_dict = {
            "xyz": self._xyz,
            "f_dc": self._features_dc,
            "f_rest": self._features_rest,
            "opacity": self._opacity,
            "scaling" : self._scaling,
            "rotation" : self._rotation,
            "degree" : self._degree,
            "negative": self._negative
            }

        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)

            if stored_state is not None:
                if inds is not None:
                    # NOTE: do not reset Adam momentum to avoid overlap (like adding noise)
                    # stored_state["exp_avg"][inds] = 0
                    # stored_state["exp_avg_sq"][inds] = 0
                    stored_state["momentum"][inds] = 0

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self._degree = optimizable_tensors["degree"]
        self._negative = optimizable_tensors["negative"]
        self._negative.requires_grad_(False)

        return optimizable_tensors
    
    def _update_params(self, idxs, ratio):
        # M5 (README M5.1): with relocate_effective, relocation sees the 3D-filtered opacity and
        # writes back the raw opacity that renders the relocated one; the scale rule is SSS's
        sigma = self._checked_filter_3D()[idxs, 0] if self.relocate_effective else None
        new_opacity, new_scaling, clamped = relocate(
            self.get_opacity[idxs, 0] * self.get_negative[idxs, 0], self.get_scaling[idxs],
            self.get_nu_degree[idxs, 0], ratio[idxs, 0] + 1, sigma=sigma,
            reloc=compute_relocation_student_t_cuda)
        if self.relocate_effective:
            self.reloc_stats["relocated"] += int(idxs.shape[0])
            self.reloc_stats["clamped"] += int(clamped.sum())
        new_opacity = new_opacity / self.get_negative[idxs]

        new_opacity = self.inverse_opacity_activation(new_opacity)
        new_scaling = self.scaling_inverse_activation(new_scaling)

        return self._xyz[idxs], self._features_dc[idxs], self._features_rest[idxs], new_opacity, new_scaling, self._rotation[idxs], self._degree[idxs], self._negative[idxs]

    def _sample_alives(self, probs, num, alive_indices=None):
        probs = probs.abs() / (probs.abs().sum() + torch.finfo(torch.float32).eps)
        sampled_idxs = torch.multinomial(probs, num, replacement=True)
        if alive_indices is not None:
            sampled_idxs = alive_indices[sampled_idxs]
        ratio = torch.bincount(sampled_idxs).unsqueeze(-1)
        return sampled_idxs, ratio
    
    def recycle_components(self, dead_mask=None):
        if dead_mask.sum() == 0:
            return

        alive_mask = ~dead_mask
        dead_indices = dead_mask.nonzero(as_tuple=True)[0]
        alive_indices = alive_mask.nonzero(as_tuple=True)[0]

        # only recycle 5% of all components at max
        if dead_mask.sum() > int(0.05 * self.get_opacity.shape[0]):
            sorted, indices = torch.sort(torch.abs(self.get_relocation_opacity.squeeze(-1)))
            dead_indices = indices[0: int(0.05 * self.get_opacity.shape[0])]

        if alive_indices.shape[0] <= 0:
            return

        # sample from alive ones based on opacity
        probs = (self.get_relocation_opacity[alive_indices, 0]) 
        reinit_idx, ratio = self._sample_alives(alive_indices=alive_indices, probs=probs, num=dead_indices.shape[0])

        (
            self._xyz[dead_indices], 
            self._features_dc[dead_indices],
            self._features_rest[dead_indices],
            self._opacity[dead_indices],
            self._scaling[dead_indices],
            self._rotation[dead_indices],
            self._degree[dead_indices],
            _
        ) = self._update_params(reinit_idx, ratio=ratio)
        
        self._opacity[reinit_idx] = self._opacity[dead_indices]
        self._scaling[reinit_idx] = self._scaling[dead_indices]

        self.replace_tensors_to_optimizer(inds=reinit_idx)
        self.replace_tensors_to_optimizer_momentum(inds=dead_indices)
        
    def add_components(self, cap_max):
        current_num_points = self._opacity.shape[0]
        target_num = min(cap_max, int(1.05 * current_num_points))
        num_gs = max(0, target_num - current_num_points)

        if num_gs <= 0:
            return 0
        
        probs = self.get_relocation_opacity.squeeze(-1)
        add_idx, ratio = self._sample_alives(probs=probs, num=num_gs)

        (
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacity,
            new_scaling,
            new_rotation,
            new_degree,
            new_negative,
        ) = self._update_params(add_idx, ratio=ratio)

        self._opacity[add_idx] = new_opacity
        self._scaling[add_idx] = new_scaling
       
        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_degree, new_negative, add_idx, reset_params=False)
        self.replace_tensors_to_optimizer(inds=add_idx)

        return num_gs