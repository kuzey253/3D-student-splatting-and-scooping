/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(int P, int D, int M,
		const float* orig_points,
		const glm::vec3* scales,
		const float scale_modifier,
		const glm::vec4* rotations,
		const float* opacities,
		const float* shs,
		bool* clamped,
		const float* cov3D_precomp,
		const float* colors_precomp,
		const float* viewmatrix,
		const float* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		int* radii,
		float2* points_xy_image,
		float* depths,
		float* cov3Ds,
		float* colors,
		float4* conic_opacity,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered,
		const float* nu_degree,
		const float* cover,
		const float kernel_size,
		const float* filter3d,
		const bool option_b,
		int* b_flag,
		float* b_keep,
		const int window_k = 0,
		const float* velocities = nullptr);

	// Mip-SSS Option B: quadrature nodes and radius for flagged components (M4)
	void preprocessOptionB(int P,
		const float* means3D,
		const float* cov3D_precomp,
		const float* cov3Ds,
		const float* opacities,
		const float* nu_degree,
		const float* filter3d,
		const float* viewmatrix,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		const float kernel_size,
		const int* b_flag,
		int* b_slot,
		const float* b_keep,
		float* optb,
		int* radii,
		const float2* means2D,
		uint32_t* tiles_touched,
		const dim3 grid);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const float* features,
		const float4* conic_opacity,
		float* final_T,
		uint32_t* n_contrib,
		const float* bg_color,
		float* out_color,
		const float* nu_degree,
		const float* negative_value,
		const int* b_slot,
		const float* optb,
		const int window_k = 0,
		const float* velocities = nullptr);
}


#endif