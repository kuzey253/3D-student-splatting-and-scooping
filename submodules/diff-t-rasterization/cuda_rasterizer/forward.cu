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

#include "forward.h"
#include "auxiliary.h"
#include "mip_optionb.h"
#include "mip_window.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include <assert.h>

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, bool* clamped)
{
	// The implementation is loosely based on code for 
	// "Differentiable Point-Based Radiance Fields for 
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
	glm::vec3 result = SH_C0 * sh[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[4] +
				SH_C2[1] * yz * sh[5] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
				SH_C2[3] * xz * sh[7] +
				SH_C2[4] * (xx - yy) * sh[8];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
					SH_C3[1] * xy * z * sh[10] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
					SH_C3[5] * z * (xx - yy) * sh[14] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
			}
		}
	}
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// Forward version of 2D covariance matrix computation
__device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix)
{
	// The following models the steps outlined by equations 29
	// and 31 in "EWA Splatting" (Zwicker et al., 2002). 
	// Additionally considers aspect / scaling of viewport.
	// Transposes used to account for row-/column-major conventions.
	float3 t = transformPoint4x3(mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	glm::mat3 J = glm::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 T = W * J;

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

	// Apply low-pass filter: every Gaussian should be at least
	// one pixel wide/high. Discard 3rd row and column.
	/* comment to remove low-pass filter */
	// cov[0][0] += 0.3f;
	// cov[1][1] += 0.3f;

	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
	// Create scaling matrix
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 M = S * R;

	// Compute 3D world covariance matrix Sigma
	glm::mat3 Sigma = glm::transpose(M) * M;

	// Covariance is symmetric, only store upper right
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

// Perform initial steps for each Gaussian prior to rasterization.
template<int C>
__global__ void preprocessCUDA(int P, int D, int M,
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
	const float tan_fovx, float tan_fovy,
	const float focal_x, float focal_y,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float* cov3Ds,
	float* rgb,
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
	const int window_k,
	const float* velocities)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = 0;
	tiles_touched[idx] = 0;
	if (option_b)
		b_flag[idx] = 0;

	// Perform near culling, quit if outside.
	float3 p_view;
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		return;

	// Transform point by projecting
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters. 
	const float* cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}

	// Compute 2D screen-space covariance matrix
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);

	// Mip-SSS in-pixel windows (M7): the render pass adds each pixel's window covariance itself, so
	// it is handed Σ and the raw opacity; culling radius and tiles use Σ + the pixel box variance.
	const float3 cov_raw = cov;
	if (window_k > 0)
	{
		if (!(cov.x * cov.z - cov.y * cov.y > 0.0f))
			return;
		cov.x += WIN_VAR0;
		cov.z += WIN_VAR0;
		// temporal window: the exposure (tau variance 1/12) smears the component along its velocity
		if (velocities != nullptr)
		{
			const float vx = velocities[2 * idx], vy = velocities[2 * idx + 1];
			cov.x += WIN_VAR0 * vx * vx;
			cov.y += WIN_VAR0 * vx * vy;
			cov.z += WIN_VAR0 * vy * vy;
		}
	}

	// Mip-SSS 2D filter, Option A: Σ' = Σ + sI and opacity × sqrt(|Σ|/|Σ'|), which keeps each
	// component's mass. Off (plain SSS, bit for bit) when kernel_size == 0.
	float opacity_coef = 1.0f;
	if (kernel_size > 0.0f)
	{
		const float det_0 = cov.x * cov.z - cov.y * cov.y;
		cov.x += kernel_size;
		cov.z += kernel_size;
		const float det_1 = cov.x * cov.z - cov.y * cov.y;
		opacity_coef = det_0 > 0.0f ? sqrtf(det_0 / det_1) : 0.0f;
	}

	// Mip-SSS Option B mode (M4): every component gets the 3D + 2D Option A term, a t kernel on
	// covp = Σ2 + P + sI with peak hp (mip_optionb.h). Fast-path components stop there; the others
	// are flagged and get their quadrature nodes in preprocessOptionBCUDA.
	float opacity_eff = kernel_size > 0.0f ? opacities[idx] * opacity_coef : opacities[idx];
	bool optb_flag = false;
	float optb_detcovp = 0.0f;
	if (option_b)
	{
		float Tm[6], xmul, ymul;
		float3 tcam;
		optb_projection(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, viewmatrix, Tm, tcam, xmul, ymul);
		const float sigma = filter3d != nullptr ? filter3d[idx] : 0.0f;
		const OptbComp oc = optb_component(Tm, cov3D, sigma, nu_degree[idx], kernel_size);
		// D only enters with the 3D filter on; at sigma = 0 a flat component is kept, as in SSS
		if ((sigma > 0.0f && !(oc.D > 0.0f)) || !isfinite(oc.loghp))
			return;
		b_keep[2 * idx] = oc.detS2;
		b_keep[2 * idx + 1] = oc.D;
		cov = { oc.covp[0], oc.covp[1], oc.covp[2] };
		optb_detcovp = oc.detcovp;
		optb_flag = !oc.fast;
		opacity_eff = oc.fast ? opacities[idx] * expf(oc.loghp) : opacities[idx];
	}

	// Invert covariance (EWA algorithm)
	float det = (cov.x * cov.z - cov.y * cov.y);
	if (option_b)
		det = optb_detcovp;  // cancellation-free (mip_optionb.h, NOTES.md 44)
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	// Compute extent in screen space (by finding eigenvalues of
	// 2D covariance matrix). Use extent to compute a bounding rectangle
	// of screen-space tiles that this Gaussian overlaps with. Quit if
	// rectangle covers 0 tiles. 
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));

	/* 68–95–99.7 rule (empirical rule) for Gaussian*/
	// float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));

	/* For Student's t, this part could be further improved */
	float empirical = 3.0f;
	int vv = floor(nu_degree[idx]);
	switch (vv) {
		case 1:
			empirical = (63.657 - 9.925) * (nu_degree[idx] - vv) + 9.925;
			break;
		case 2:
			empirical = (9.925 - 5.841) * (nu_degree[idx] - vv) + 5.841;
			break;
		case 3:
			empirical = (5.841 - 4.604) * (nu_degree[idx] - vv) + 4.604;
			break;
		case 4:
			empirical = (4.604 - 4.032) * (nu_degree[idx] - vv) + 4.032;
			break;
		case 5:
			empirical = (4.032 - 3.707) * (nu_degree[idx] - vv) + 3.707;
			break;
		case 6:
			empirical = (3.707 - 3.499) * (nu_degree[idx] - vv) + 3.499;
			break;
		case 7:
			empirical = (3.499 - 3.355) * (nu_degree[idx] - vv) + 3.355;
			break;
		case 8:
			empirical = (3.355 - 3.250) * (nu_degree[idx] - vv) + 3.250;
			break;
		case 9:
			empirical = (3.250 - 3.169) * (nu_degree[idx] - vv) + 3.169;
			break;
		case 10:
			empirical = (3.169 - 3.106) * (nu_degree[idx] - vv) + 3.106;
			break;
		case 11:
			empirical = (3.106 - 3.055) * (nu_degree[idx] - vv) + 3.055;
			break;
		case 12:
			empirical = (3.055 - 3.012) * (nu_degree[idx] - vv) + 3.012;
			break;
		default:
			empirical = 3.0f;
			break;
	}
	float my_radius = ceil(empirical * sqrt(max(lambda1, lambda2)));


	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
	uint2 rect_min, rect_max;
	getRect(point_image, my_radius, rect_min, rect_max, grid);
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
		glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	// Store some useful helper data for the next steps.
	depths[idx] = p_view.z;
	radii[idx] = my_radius;
	points_xy_image[idx] = point_image;
	// Inverse 2D covariance and opacity neatly pack into one float4
	conic_opacity[idx] = { conic.x, conic.y, conic.z, opacity_eff };
	if (window_k > 0)
		conic_opacity[idx] = { cov_raw.x, cov_raw.y, cov_raw.z, opacities[idx] };
	if (option_b)
		b_flag[idx] = optb_flag ? 1 : 0;
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	const float* __restrict__ nu_degree,
	const float* __restrict__ negative_value,
	const int* __restrict__ b_slot,
	const float* __restrict__ optb)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float collected_nu_degree[BLOCK_SIZE];
	__shared__ float collected_negative_value[BLOCK_SIZE];
	__shared__ int collected_slot[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			collected_nu_degree[block.thread_rank()] = nu_degree[coll_id];
			collected_negative_value[block.thread_rank()] = negative_value[coll_id];
			collected_slot[block.thread_rank()] = b_slot != nullptr ? b_slot[coll_id] : -1;
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float nu_degree_j = collected_nu_degree[j];
			if (nu_degree_j < 1.f)
				continue;
			float negative_value_j = collected_negative_value[j];

			/* This is the base of 2D Student T */
			float base = (con_o.x * d.x * d.x + con_o.z * d.y * d.y) + 2 * con_o.y * d.x * d.y;
			if (base <= 0)
				continue;
			float power = -(nu_degree_j + 2.0f) / 2.0f;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 

			/* This is the probability density of Student T multiply with opacity */
			float probability_density;
			const int slot_j = collected_slot[j];
			if (slot_j >= 0)  // Mip-SSS Option B component
				probability_density = optb_value(optb + (size_t)slot_j * OPTB_STRIDE, con_o, nu_degree_j, d);
			else
				probability_density = pow(1.0f + (1.0f / nu_degree_j) * base, power);

			float alpha = con_o.w * probability_density * negative_value_j;
			if (alpha >= 0)
				alpha = min(0.99f, alpha);
			else
				alpha = max(-0.99f, alpha);

			if (alpha > -1.0f / 255.0f && alpha < 1.0f / 255.0f)
				continue;

			float test_T = T * (1 - alpha);
			
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;

			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
	}
}

// Mip-SSS in-pixel windows (M7, mip_window.h): the transmittance left in the pixel is K Gaussian
// windows; each component is integrated against every window and the window is re-fitted to what
// is left. conic_opacity holds (Sigma, raw opacity) in this mode, not the conic.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderWindowCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ cov_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	const float* __restrict__ nu_degree,
	const float* __restrict__ negative_value,
	const int K)
{
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	bool inside = pix.x < W&& pix.y < H;
	bool done = !inside;

	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_cov_opacity[BLOCK_SIZE];
	__shared__ float collected_nu_degree[BLOCK_SIZE];
	__shared__ float collected_negative_value[BLOCK_SIZE];

	WinState win[WIN_MAX];
	win_init(win, K, pixf.x, pixf.y);
	const float thr = 0.0001f / K;
	int alive = K;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_cov_opacity[block.thread_rank()] = cov_opacity[coll_id];
			collected_nu_degree[block.thread_rank()] = nu_degree[coll_id];
			collected_negative_value[block.thread_rank()] = negative_value[coll_id];
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			contributor++;

			const float2 xy = collected_xy[j];
			const float4 cov_o = collected_cov_opacity[j];
			const float nu_degree_j = collected_nu_degree[j];
			if (nu_degree_j < 1.f)
				continue;
			const float negative_value_j = collected_negative_value[j];
			const float det = cov_o.x * cov_o.z - cov_o.y * cov_o.y;

			bool used = false;
			for (int k = 0; k < K; k++)
			{
				if (win[k].done)
					continue;
				WinStep o;
				if (!win_eval(win[k], xy, cov_o, det, nu_degree_j, negative_value_j, o))
					continue;
				if (o.alpha > -1.0f / 255.0f && o.alpha < 1.0f / 255.0f)
					continue;
				const float mn = win[k].T * (1 - o.alpha);
				if (mn < thr)
				{
					win[k].done = true;
					alive--;
					continue;
				}
				const float w = win[k].T * o.alpha;
				for (int ch = 0; ch < CHANNELS; ch++)
					C[ch] += features[collected_id[j] * CHANNELS + ch] * w;
				win_update(win[k], cov_o, o, w, mn);
				used = true;
			}
			if (used)
				last_contributor = contributor;
			if (alive == 0)
				done = true;
		}
	}

	if (inside)
	{
		float T = 0.0f;
		for (int k = 0; k < K; k++)
			T += win[k].T;
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
	}
}

// Temporal window (mip_window.h): renderWindowCUDA with K = 1 and a window over (x, y, tau); each
// component moves by its screen velocity over the exposure.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderTWindowCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ cov_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	const float* __restrict__ nu_degree,
	const float* __restrict__ negative_value,
	const float2* __restrict__ velocities)
{
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	bool inside = pix.x < W&& pix.y < H;
	bool done = !inside;

	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float2 collected_vel[BLOCK_SIZE];
	__shared__ float4 collected_cov_opacity[BLOCK_SIZE];
	__shared__ float collected_nu_degree[BLOCK_SIZE];
	__shared__ float collected_negative_value[BLOCK_SIZE];

	TWinState win;
	twin_init(win, pixf.x, pixf.y);
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_vel[block.thread_rank()] = velocities[coll_id];
			collected_cov_opacity[block.thread_rank()] = cov_opacity[coll_id];
			collected_nu_degree[block.thread_rank()] = nu_degree[coll_id];
			collected_negative_value[block.thread_rank()] = negative_value[coll_id];
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			contributor++;

			const float4 cov_o = collected_cov_opacity[j];
			const float nu_degree_j = collected_nu_degree[j];
			if (nu_degree_j < 1.f)
				continue;
			const float det = cov_o.x * cov_o.z - cov_o.y * cov_o.y;

			TWinStep t;
			if (!twin_eval(win, collected_xy[j], collected_vel[j], cov_o, det, nu_degree_j, collected_negative_value[j], t))
				continue;
			if (t.o.alpha > -1.0f / 255.0f && t.o.alpha < 1.0f / 255.0f)
				continue;
			const float mn = win.T * (1 - t.o.alpha);
			if (mn < 0.0001f)
			{
				done = true;
				continue;
			}
			const float w = win.T * t.o.alpha;
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * w;
			twin_update(win, collected_vel[j], cov_o, t, w, mn);
			last_contributor = contributor;
		}
	}

	if (inside)
	{
		final_T[pix_id] = win.T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + win.T * bg_color[ch];
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float2* means2D,
	const float* colors,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	float* out_color,
	const float* nu_degree,
	const float* negative_value,
	const int* b_slot,
	const float* optb,
	const int window_k,
	const float* velocities)
{
	if (velocities != nullptr)
	{
		renderTWindowCUDA<NUM_CHANNELS> << <grid, block >> > (
			ranges, point_list, W, H, means2D, colors, conic_opacity, final_T, n_contrib,
			bg_color, out_color, nu_degree, negative_value, (const float2*)velocities);
		return;
	}
	if (window_k > 0)
	{
		renderWindowCUDA<NUM_CHANNELS> << <grid, block >> > (
			ranges, point_list, W, H, means2D, colors, conic_opacity, final_T, n_contrib,
			bg_color, out_color, nu_degree, negative_value, window_k);
		return;
	}
	renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		means2D,
		colors,
		conic_opacity,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		nu_degree,
		negative_value,
		b_slot,
		optb);
}

void FORWARD::preprocess(int P, int D, int M,
	const float* means3D,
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
	float2* means2D,
	float* depths,
	float* cov3Ds,
	float* rgb,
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
	const int window_k,
	const float* velocities)
{
	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		opacities,
		shs,
		clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, 
		projmatrix,
		cam_pos,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		means2D,
		depths,
		cov3Ds,
		rgb,
		conic_opacity,
		grid,
		tiles_touched,
		prefiltered,
		nu_degree,
		cover,
		kernel_size,
		filter3d,
		option_b,
		b_flag,
		b_keep,
		window_k,
		velocities
		);
}

// Mip-SSS Option B (M4): for components preprocessCUDA flagged, fill their slot of the node buffer
// (b_slot holds the exclusive scan of b_flag) and widen the radius to the alpha-safe bound.
__global__ void preprocessOptionBCUDA(int P,
	const float* orig_points,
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
	const float2* points_xy_image,
	uint32_t* tiles_touched,
	const dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;
	if (b_flag[idx] == 0)
	{
		b_slot[idx] = -1;
		return;
	}
	const float3 p = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	const float* cov3D = cov3D_precomp != nullptr ? cov3D_precomp + 6 * idx : cov3Ds + 6 * idx;
	float Tm[6], xmul, ymul;
	float3 tcam;
	optb_projection(p, focal_x, focal_y, tan_fovx, tan_fovy, viewmatrix, Tm, tcam, xmul, ymul);
	const float sigma = filter3d != nullptr ? filter3d[idx] : 0.0f;
	const float nu = nu_degree[idx];
	const OptbComp oc = optb_component(Tm, cov3D, sigma, nu, kernel_size, b_keep + 2 * idx);
	const float bound = optb_fill(oc, sigma, nu, kernel_size, opacities[idx], optb + (size_t)b_slot[idx] * OPTB_STRIDE);
	const int r = max(radii[idx], (int)ceilf(bound));
	uint2 rect_min, rect_max;
	getRect(points_xy_image[idx], r, rect_min, rect_max, grid);
	radii[idx] = r;
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

void FORWARD::preprocessOptionB(int P,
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
	const dim3 grid)
{
	preprocessOptionBCUDA << <(P + 255) / 256, 256 >> > (P, means3D, cov3D_precomp, cov3Ds, opacities,
		nu_degree, filter3d, viewmatrix, focal_x, focal_y, tan_fovx, tan_fovy, kernel_size, b_flag,
		b_slot, b_keep, optb, radii, means2D, tiles_touched, grid);
}
