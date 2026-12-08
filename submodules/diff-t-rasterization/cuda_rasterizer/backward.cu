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

#include "backward.h"
#include "auxiliary.h"
#include "mip_optionb.h"
#include "mip_window.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Backward pass for conversion of spherical harmonics to RGB for
// each Gaussian.
__device__ void computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans, glm::vec3* dL_dshs)
{
	// Compute intermediate values, as it is done during forward
	glm::vec3 pos = means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;

	// Use PyTorch rule for clamping: if clamping was applied,
	// gradient becomes 0.
	glm::vec3 dL_dRGB = dL_dcolor[idx];
	dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
	dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
	dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	float x = dir.x;
	float y = dir.y;
	float z = dir.z;

	// Target location for this Gaussian to write SH gradients to
	glm::vec3* dL_dsh = dL_dshs + idx * max_coeffs;

	// No tricks here, just high school-level calculus.
	float dRGBdsh0 = SH_C0;
	dL_dsh[0] = dRGBdsh0 * dL_dRGB;
	if (deg > 0)
	{
		float dRGBdsh1 = -SH_C1 * y;
		float dRGBdsh2 = SH_C1 * z;
		float dRGBdsh3 = -SH_C1 * x;
		dL_dsh[1] = dRGBdsh1 * dL_dRGB;
		dL_dsh[2] = dRGBdsh2 * dL_dRGB;
		dL_dsh[3] = dRGBdsh3 * dL_dRGB;

		dRGBdx = -SH_C1 * sh[3];
		dRGBdy = -SH_C1 * sh[1];
		dRGBdz = SH_C1 * sh[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float dRGBdsh4 = SH_C2[0] * xy;
			float dRGBdsh5 = SH_C2[1] * yz;
			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
			float dRGBdsh7 = SH_C2[3] * xz;
			float dRGBdsh8 = SH_C2[4] * (xx - yy);
			dL_dsh[4] = dRGBdsh4 * dL_dRGB;
			dL_dsh[5] = dRGBdsh5 * dL_dRGB;
			dL_dsh[6] = dRGBdsh6 * dL_dRGB;
			dL_dsh[7] = dRGBdsh7 * dL_dRGB;
			dL_dsh[8] = dRGBdsh8 * dL_dRGB;

			dRGBdx += SH_C2[0] * y * sh[4] + SH_C2[2] * 2.f * -x * sh[6] + SH_C2[3] * z * sh[7] + SH_C2[4] * 2.f * x * sh[8];
			dRGBdy += SH_C2[0] * x * sh[4] + SH_C2[1] * z * sh[5] + SH_C2[2] * 2.f * -y * sh[6] + SH_C2[4] * 2.f * -y * sh[8];
			dRGBdz += SH_C2[1] * y * sh[5] + SH_C2[2] * 2.f * 2.f * z * sh[6] + SH_C2[3] * x * sh[7];

			if (deg > 2)
			{
				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
				float dRGBdsh10 = SH_C3[1] * xy * z;
				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
				dL_dsh[9] = dRGBdsh9 * dL_dRGB;
				dL_dsh[10] = dRGBdsh10 * dL_dRGB;
				dL_dsh[11] = dRGBdsh11 * dL_dRGB;
				dL_dsh[12] = dRGBdsh12 * dL_dRGB;
				dL_dsh[13] = dRGBdsh13 * dL_dRGB;
				dL_dsh[14] = dRGBdsh14 * dL_dRGB;
				dL_dsh[15] = dRGBdsh15 * dL_dRGB;

				dRGBdx += (
					SH_C3[0] * sh[9] * 3.f * 2.f * xy +
					SH_C3[1] * sh[10] * yz +
					SH_C3[2] * sh[11] * -2.f * xy +
					SH_C3[3] * sh[12] * -3.f * 2.f * xz +
					SH_C3[4] * sh[13] * (-3.f * xx + 4.f * zz - yy) +
					SH_C3[5] * sh[14] * 2.f * xz +
					SH_C3[6] * sh[15] * 3.f * (xx - yy));

				dRGBdy += (
					SH_C3[0] * sh[9] * 3.f * (xx - yy) +
					SH_C3[1] * sh[10] * xz +
					SH_C3[2] * sh[11] * (-3.f * yy + 4.f * zz - xx) +
					SH_C3[3] * sh[12] * -3.f * 2.f * yz +
					SH_C3[4] * sh[13] * -2.f * xy +
					SH_C3[5] * sh[14] * -2.f * yz +
					SH_C3[6] * sh[15] * -3.f * 2.f * xy);

				dRGBdz += (
					SH_C3[1] * sh[10] * xy +
					SH_C3[2] * sh[11] * 4.f * 2.f * yz +
					SH_C3[3] * sh[12] * 3.f * (2.f * zz - xx - yy) +
					SH_C3[4] * sh[13] * 4.f * 2.f * xz +
					SH_C3[5] * sh[14] * (xx - yy));
			}
		}
	}

	// The view direction is an input to the computation. View direction
	// is influenced by the Gaussian's mean, so SHs gradients
	// must propagate back into 3D position.
	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));

	// Account for normalization of direction
	float3 dL_dmean = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the view-dependent color.
	// Additional mean gradient is accumulated in below methods.
	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}

// Backward version of INVERSE 2D covariance matrix computation
// (due to length launched as separate kernel before other 
// backward steps contained in preprocess)
__global__ void computeCov2DCUDA(int P,
	const float3* means,
	const int* radii,
	const float* cov3Ds,
	const float h_x, float h_y,
	const float tan_fovx, float tan_fovy,
	const float* view_matrix,
	const float* dL_dconics,
	float3* dL_dmeans,
	float* dL_dcov,
	const float* opacities,
	float* dL_dopacity,
	const float kernel_size,
	const bool direct_cov)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	// Reading location of 3D covariance for this Gaussian
	const float* cov3D = cov3Ds + 6 * idx;

	// Fetch gradients, recompute 2D covariance and relevant 
	// intermediate forward results needed in the backward.
	float3 mean = means[idx];
	float3 dL_dconic = { dL_dconics[4 * idx], dL_dconics[4 * idx + 1], dL_dconics[4 * idx + 3] };
	float3 t = transformPoint4x3(mean, view_matrix);
	
	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;
	
	const float x_grad_mul = txtz < -limx || txtz > limx ? 0 : 1;
	const float y_grad_mul = tytz < -limy || tytz > limy ? 0 : 1;

	glm::mat3 J = glm::mat3(h_x / t.z, 0.0f, -(h_x * t.x) / (t.z * t.z),
		0.0f, h_y / t.z, -(h_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		view_matrix[0], view_matrix[4], view_matrix[8],
		view_matrix[1], view_matrix[5], view_matrix[9],
		view_matrix[2], view_matrix[6], view_matrix[10]);

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 T = W * J;

	glm::mat3 cov2D = glm::transpose(T) * glm::transpose(Vrk) * T;

	// Use helper variables for 2D covariance entries. More compact.
	// float a = cov2D[0][0] += 0.3f;
	// float b = cov2D[0][1];
	// float c = cov2D[1][1] += 0.3f;

	/* remove low-pass filter */
	float a = cov2D[0][0];
	float b = cov2D[0][1];
	float c = cov2D[1][1];

	// Mip-SSS 2D filter, Option A (see forward.cu): the conic uses Σ' = Σ + sI (∂Σ'/∂Σ = I), and
	// the effective opacity o·coef with coef = sqrt(|Σ|/|Σ'|) feeds gradients into Σ and o.
	float dL_dcoef = 0.0f, coef = 1.0f, det_0 = 1.0f, det_1 = 1.0f;
	const float a_0 = a, c_0 = c;
	if (kernel_size > 0.0f)
	{
		det_0 = a * c - b * b;
		a += kernel_size;
		c += kernel_size;
		det_1 = a * c - b * b;
		coef = det_0 > 0.0f ? sqrtf(det_0 / det_1) : 0.0f;
		const float dL_deff = dL_dopacity[idx];  // w.r.t. the effective opacity o·coef
		dL_dcoef = dL_deff * opacities[idx];
		dL_dopacity[idx] = dL_deff * coef;
	}


	float denom = a * c - b * b;
	float dL_da = 0, dL_db = 0, dL_dc = 0;
	float denom2inv = 1.0f / ((denom * denom) + 0.0000001f);

	if (direct_cov || denom2inv != 0)
	{
		if (direct_cov)
		{
			// Mip-SSS in-pixel windows (M7): renderWindowCUDA already accumulated dL/d(Σxx, Σxy, Σyy)
			dL_da = dL_dconic.x;
			dL_db = dL_dconic.y;
			dL_dc = dL_dconic.z;
		}
		else
		{
		// Gradients of loss w.r.t. entries of 2D covariance matrix,
		// given gradients of loss w.r.t. conic matrix (inverse covariance matrix).
		// e.g., dL / da = dL / d_conic_a * d_conic_a / d_a
		dL_da = denom2inv * (-c * c * dL_dconic.x + 2 * b * c * dL_dconic.y + (denom - a * c) * dL_dconic.z);
		dL_dc = denom2inv * (-a * a * dL_dconic.z + 2 * a * b * dL_dconic.y + (denom - a * c) * dL_dconic.x);
		dL_db = denom2inv * 2 * (b * c * dL_dconic.x - (denom + 2 * b * b) * dL_dconic.y + a * b * dL_dconic.z);

		if (kernel_size > 0.0f && det_0 > 0.0f)
		{
			// ∂coef/∂(a, b, c) for coef = sqrt(det_0/det_1), at the unfiltered entries
			dL_da += dL_dcoef * 0.5f * coef * (c_0 / det_0 - c / det_1);
			dL_dc += dL_dcoef * 0.5f * coef * (a_0 / det_0 - a / det_1);
			dL_db += dL_dcoef * coef * b * (1.0f / det_1 - 1.0f / det_0);
		}
		}

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry, 
		// given gradients w.r.t. 2D covariance matrix (diagonal).
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 0] = (T[0][0] * T[0][0] * dL_da + T[0][0] * T[1][0] * dL_db + T[1][0] * T[1][0] * dL_dc);
		dL_dcov[6 * idx + 3] = (T[0][1] * T[0][1] * dL_da + T[0][1] * T[1][1] * dL_db + T[1][1] * T[1][1] * dL_dc);
		dL_dcov[6 * idx + 5] = (T[0][2] * T[0][2] * dL_da + T[0][2] * T[1][2] * dL_db + T[1][2] * T[1][2] * dL_dc);

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry, 
		// given gradients w.r.t. 2D covariance matrix (off-diagonal).
		// Off-diagonal elements appear twice --> double the gradient.
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 1] = 2 * T[0][0] * T[0][1] * dL_da + (T[0][0] * T[1][1] + T[0][1] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][1] * dL_dc;
		dL_dcov[6 * idx + 2] = 2 * T[0][0] * T[0][2] * dL_da + (T[0][0] * T[1][2] + T[0][2] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][2] * dL_dc;
		dL_dcov[6 * idx + 4] = 2 * T[0][2] * T[0][1] * dL_da + (T[0][1] * T[1][2] + T[0][2] * T[1][1]) * dL_db + 2 * T[1][1] * T[1][2] * dL_dc;
	}
	else
	{
		for (int i = 0; i < 6; i++)
			dL_dcov[6 * idx + i] = 0;
	}

	// Gradients of loss w.r.t. upper 2x3 portion of intermediate matrix T
	// cov2D = transpose(T) * transpose(Vrk) * T;
	float dL_dT00 = 2 * (T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_da +
		(T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_db;
	float dL_dT01 = 2 * (T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_da +
		(T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_db;
	float dL_dT02 = 2 * (T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_da +
		(T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_db;
	float dL_dT10 = 2 * (T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_dc +
		(T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_db;
	float dL_dT11 = 2 * (T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_dc +
		(T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_db;
	float dL_dT12 = 2 * (T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_dc +
		(T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_db;

	// Gradients of loss w.r.t. upper 3x2 non-zero entries of Jacobian matrix
	// T = W * J
	float dL_dJ00 = W[0][0] * dL_dT00 + W[0][1] * dL_dT01 + W[0][2] * dL_dT02;
	float dL_dJ02 = W[2][0] * dL_dT00 + W[2][1] * dL_dT01 + W[2][2] * dL_dT02;
	float dL_dJ11 = W[1][0] * dL_dT10 + W[1][1] * dL_dT11 + W[1][2] * dL_dT12;
	float dL_dJ12 = W[2][0] * dL_dT10 + W[2][1] * dL_dT11 + W[2][2] * dL_dT12;

	float tz = 1.f / t.z;
	float tz2 = tz * tz;
	float tz3 = tz2 * tz;

	// Gradients of loss w.r.t. transformed Gaussian mean t
	float dL_dtx = x_grad_mul * -h_x * tz2 * dL_dJ02;
	float dL_dty = y_grad_mul * -h_y * tz2 * dL_dJ12;
	float dL_dtz = -h_x * tz2 * dL_dJ00 - h_y * tz2 * dL_dJ11 + (2 * h_x * t.x) * tz3 * dL_dJ02 + (2 * h_y * t.y) * tz3 * dL_dJ12;

	// Account for transformation of mean to t
	// t = transformPoint4x3(mean, view_matrix);
	float3 dL_dmean = transformVec4x3Transpose({ dL_dtx, dL_dty, dL_dtz }, view_matrix);

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the covariance matrix.
	// Additional mean gradient is accumulated in BACKWARD::preprocess.
	dL_dmeans[idx] = dL_dmean;
}

// Backward pass for the conversion of scale and rotation to a 
// 3D covariance matrix for each Gaussian. 
__device__ void computeCov3D(int idx, const glm::vec3 scale, float mod, const glm::vec4 rot, const float* dL_dcov3Ds, glm::vec3* dL_dscales, glm::vec4* dL_drots)
{
	// Recompute (intermediate) results for the 3D covariance computation.
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 S = glm::mat3(1.0f);

	glm::vec3 s = mod * scale;
	S[0][0] = s.x;
	S[1][1] = s.y;
	S[2][2] = s.z;

	glm::mat3 M = S * R;

	const float* dL_dcov3D = dL_dcov3Ds + 6 * idx;

	glm::vec3 dunc(dL_dcov3D[0], dL_dcov3D[3], dL_dcov3D[5]);
	glm::vec3 ounc = 0.5f * glm::vec3(dL_dcov3D[1], dL_dcov3D[2], dL_dcov3D[4]);

	// Convert per-element covariance loss gradients to matrix form
	glm::mat3 dL_dSigma = glm::mat3(
		dL_dcov3D[0], 0.5f * dL_dcov3D[1], 0.5f * dL_dcov3D[2],
		0.5f * dL_dcov3D[1], dL_dcov3D[3], 0.5f * dL_dcov3D[4],
		0.5f * dL_dcov3D[2], 0.5f * dL_dcov3D[4], dL_dcov3D[5]
	);

	// Compute loss gradient w.r.t. matrix M
	// dSigma_dM = 2 * M
	glm::mat3 dL_dM = 2.0f * M * dL_dSigma;

	glm::mat3 Rt = glm::transpose(R);
	glm::mat3 dL_dMt = glm::transpose(dL_dM);

	// Gradients of loss w.r.t. scale
	glm::vec3* dL_dscale = dL_dscales + idx;
	dL_dscale->x = glm::dot(Rt[0], dL_dMt[0]);
	dL_dscale->y = glm::dot(Rt[1], dL_dMt[1]);
	dL_dscale->z = glm::dot(Rt[2], dL_dMt[2]);

	dL_dMt[0] *= s.x;
	dL_dMt[1] *= s.y;
	dL_dMt[2] *= s.z;

	// Gradients of loss w.r.t. normalized quaternion
	glm::vec4 dL_dq;
	dL_dq.x = 2 * z * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * y * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * x * (dL_dMt[1][2] - dL_dMt[2][1]);
	dL_dq.y = 2 * y * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * z * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * r * (dL_dMt[1][2] - dL_dMt[2][1]) - 4 * x * (dL_dMt[2][2] + dL_dMt[1][1]);
	dL_dq.z = 2 * x * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * r * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * z * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * y * (dL_dMt[2][2] + dL_dMt[0][0]);
	dL_dq.w = 2 * r * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * x * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * y * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * z * (dL_dMt[1][1] + dL_dMt[0][0]);

	// Gradients of loss w.r.t. unnormalized quaternion
	float4* dL_drot = (float4*)(dL_drots + idx);
	*dL_drot = float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w };//dnormvdv(float4{ rot.x, rot.y, rot.z, rot.w }, float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w });
}

// Backward pass of the preprocessing steps, except
// for the covariance computation and inversion
// (those are handled by a previous kernel call)
template<int C>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const float3* means,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec3* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* proj,
	const glm::vec3* campos,
	const float3* dL_dmean2D,
	glm::vec3* dL_dmeans,
	float* dL_dcolor,
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	float3 m = means[idx];

	// Taking care of gradients from the screenspace points
	float4 m_hom = transformPoint4x4(m, proj);
	float m_w = 1.0f / (m_hom.w + 0.0000001f);

	// Compute loss gradient w.r.t. 3D means due to gradients of 2D means
	// from rendering procedure
	glm::vec3 dL_dmean;
	float mul1 = (proj[0] * m.x + proj[4] * m.y + proj[8] * m.z + proj[12]) * m_w * m_w;
	float mul2 = (proj[1] * m.x + proj[5] * m.y + proj[9] * m.z + proj[13]) * m_w * m_w;
	dL_dmean.x = (proj[0] * m_w - proj[3] * mul1) * dL_dmean2D[idx].x + (proj[1] * m_w - proj[3] * mul2) * dL_dmean2D[idx].y;
	dL_dmean.y = (proj[4] * m_w - proj[7] * mul1) * dL_dmean2D[idx].x + (proj[5] * m_w - proj[7] * mul2) * dL_dmean2D[idx].y;
	dL_dmean.z = (proj[8] * m_w - proj[11] * mul1) * dL_dmean2D[idx].x + (proj[9] * m_w - proj[11] * mul2) * dL_dmean2D[idx].y;

	// That's the second part of the mean gradient. Previous computation
	// of cov2D and following SH conversion also affects it.
	dL_dmeans[idx] += dL_dmean;

	// Compute gradient updates due to computing colors from SHs
	if (shs)
		computeColorFromSH(idx, D, M, (glm::vec3*)means, *campos, shs, clamped, (glm::vec3*)dL_dcolor, (glm::vec3*)dL_dmeans, (glm::vec3*)dL_dsh);

	// Compute gradient updates due to computing covariance from scale/rotation
	if (scales)
		computeCov3D(idx, scales[idx], scale_modifier, rotations[idx], dL_dcov3D, dL_dscale, dL_drot);
}

// Backward version of the rendering procedure.
template <uint32_t C>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ colors,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	float3* __restrict__ dL_dmean2D,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors,
	const float* __restrict__ nu_degree,
	float* __restrict__ dL_dnudegree,
	const float* __restrict__ negative_value,
	const int* __restrict__ b_slot,
	const float* __restrict__ optb,
	float* __restrict__ dL_dB,
	const bool exact_nu_grad)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float collected_colors[C * BLOCK_SIZE];
	__shared__ float collected_nu_degree[BLOCK_SIZE];
	__shared__ float collected_negative_value[BLOCK_SIZE];
	__shared__ int collected_slot[BLOCK_SIZE];

	// In the forward, we stored the final value for T, the
	// product of all (1 - alpha) factors. 
	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;

	// We start from the back. The ID of the last contributing
	// Gaussian is known from each pixel from the forward.
	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

	float accum_rec[C] = { 0 };
	float dL_dpixel[C];
	if (inside)
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];

	float last_alpha = 0;
	float last_color[C] = { 0 };

	// Gradient of pixel coordinate w.r.t. normalized 
	// screen-space viewport corrdinates (-1 to 1)
	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;

	// Traverse all Gaussians
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// Load auxiliary data into shared memory, start in the BACK
		// and load them in revers order.
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = point_list[range.y - progress - 1];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			for (int i = 0; i < C; i++)
				collected_colors[i * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + i];
			collected_nu_degree[block.thread_rank()] = nu_degree[coll_id];
			collected_negative_value[block.thread_rank()] = negative_value[coll_id];
			collected_slot[block.thread_rank()] = b_slot != nullptr ? b_slot[coll_id] : -1;
		}
		block.sync();

		// Iterate over Gaussians
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current Gaussian ID. Skip, if this one
			// is behind the last contributor for this pixel.
			contributor--;
			if (contributor >= last_contributor)
				continue;

			// Compute blending values, as before.
			const float2 xy = collected_xy[j];
			const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			const float4 con_o = collected_conic_opacity[j];
			float nu_degree_j = collected_nu_degree[j];
			if (nu_degree_j < 1.f)
				continue;
			float negative_value_j = collected_negative_value[j];

			/* This is the base of 2D Student T */
			float base = (con_o.x * d.x * d.x + con_o.z * d.y * d.y) + 2 * con_o.y * d.x * d.y;
			if (base <= 0)
				continue;
			float power = -(nu_degree_j + 2.0f) / 2.0f;

			/* This is the probability density of Student T multiply with opacity */
			const int slot_j = collected_slot[j];
			float G = slot_j >= 0  // Mip-SSS Option B component
				? optb_value(optb + (size_t)slot_j * OPTB_STRIDE, con_o, nu_degree_j, d)
				: pow(1.0f + (1.0f / nu_degree_j) * base, power);

			float power2 = -(nu_degree_j + 4.0f) / 2.0f;
			float dG = power * (1.0f / nu_degree_j) * pow(1.0f + (1.0f / nu_degree_j) * base, power2);

			float alpha_temp = con_o.w * G * negative_value_j;
			if (alpha_temp >= 0)
				alpha_temp = min(0.99f, alpha_temp);
			else
				alpha_temp = max(-0.99f, alpha_temp);
			
			const float alpha = alpha_temp;

			if (alpha > -1.0f / 255.0f && alpha < 1.0f / 255.0f)
				continue;

			T = T / (1.f - alpha);

			const float dchannel_dcolor = alpha * T;

			// Propagate gradients to per-Gaussian colors and keep
			// gradients w.r.t. alpha (blending factor for a Gaussian/pixel
			// pair).
			float dL_dalpha = 0.0f;
			const int global_id = collected_id[j];
			for (int ch = 0; ch < C; ch++)
			{
				const float c = collected_colors[ch * BLOCK_SIZE + j];
				// Update last color (to be used in the next iteration)
				accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
				last_color[ch] = c;

				const float dL_dchannel = dL_dpixel[ch];
				dL_dalpha += (c - accum_rec[ch]) * dL_dchannel;
				// Update the gradients w.r.t. color of the Gaussian. 
				// Atomic, since this pixel is just one of potentially
				// many that were affected by this Gaussian.
				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * dL_dchannel);
			}
			dL_dalpha *= T;
			// Update last alpha (to be used in the next iteration)
			last_alpha = alpha;

			// Account for fact that alpha also influences how much of
			// the background color is added if nothing left to blend
			float bg_dot_dpixel = 0;
			for (int k = 0; k < C; k++)
				bg_dot_dpixel += bg_color[k] * dL_dpixel[k];
			dL_dalpha += (-T_final / (1.f - alpha)) * bg_dot_dpixel;

			if (slot_j >= 0)
			{
				// Mip-SSS Option B component: accumulators for computeCovOptionB (optb_pixel_backward)
				const float dL_dT = con_o.w * dL_dalpha * negative_value_j;
				float acc[OPTB_ACC], dnu;
				float2 dd;
				optb_pixel_backward(optb + (size_t)slot_j * OPTB_STRIDE, con_o, nu_degree_j, d, dL_dT, acc, dnu, dd);
				for (int a = 0; a < OPTB_ACC; a++)
					atomicAdd(&dL_dB[OPTB_ACC * global_id + a], acc[a]);
				atomicAdd(&dL_dmean2D[global_id].x, dd.x * ddelx_dx);
				atomicAdd(&dL_dmean2D[global_id].y, dd.y * ddely_dy);
				atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha * negative_value_j);
				atomicAdd(&(dL_dnudegree[global_id]), dnu);
				continue;
			}

			// Helpful reusable temporary variables
			const float dL_dG = con_o.w * dL_dalpha * negative_value_j;

			/* This is for Student T */
			const float gdx = dG * d.x;
			const float gdy = dG * d.y;

			const float dG_ddelx = 2.f * (gdx * con_o.x + gdy * con_o.y);
			const float dG_ddely = 2.f * (gdy * con_o.z + gdx * con_o.y);

			// Update gradients w.r.t. 2D mean position of the Gaussian
			atomicAdd(&dL_dmean2D[global_id].x, dL_dG * dG_ddelx * ddelx_dx);
			atomicAdd(&dL_dmean2D[global_id].y, dL_dG * dG_ddely * ddely_dy);

			// Update gradients w.r.t. 2D covariance (2x2 matrix, symmetric)
			atomicAdd(&dL_dconic2D[global_id].x, gdx * d.x * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].y, gdx * d.y * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].w, gdy * d.y * dL_dG);

			// Update gradients w.r.t. opacity of the Gaussian
			atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha * negative_value_j);

			// Update gradients for nu_degree variable
			float gdv = (nu_degree_j + 2.0f) / 2.0f * (base / pow(nu_degree_j, 2.0f)) * pow(1.0f + (1.0f / nu_degree_j) * base, power2);;
			// Mip-SSS diagnostic (--mip_exact_nu_grad): the −½·ln(1 + b/ν)·G term SSS omits (NOTES.md 13)
			if (exact_nu_grad)
				gdv -= 0.5f * log1pf(base / nu_degree_j) * G;
			atomicAdd(&(dL_dnudegree[global_id]), gdv * dL_dG);
		}
	}
}

// Backward of renderWindowCUDA (M7, mip_window.h). The window recursion cannot be run back to
// front, so the pixel is replayed front to back twice: pass 0 gets each window's total colour,
// pass 1 the gradients, with "everything behind this component" = total - prefix. Window centres
// and covariances are constants for the gradient. dL_dcov2D receives dL/d(Σxx, Σxy, Σyy) directly
// (x, y, w), with Σxy counted once for both off-diagonal entries.
template <uint32_t C>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderWindowCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ cov_opacity,
	const float* __restrict__ colors,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	float3* __restrict__ dL_dmean2D,
	float4* __restrict__ dL_dcov2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors,
	const float* __restrict__ nu_degree,
	float* __restrict__ dL_dnudegree,
	const float* __restrict__ negative_value,
	const bool exact_nu_grad,
	const int K)
{
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_cov_opacity[BLOCK_SIZE];
	__shared__ float collected_colors[C * BLOCK_SIZE];
	__shared__ float collected_nu_degree[BLOCK_SIZE];
	__shared__ float collected_negative_value[BLOCK_SIZE];

	const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;
	float dL_dpixel[C];
	if (inside)
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];

	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;
	const float thr = 0.0001f / K;

	WinState win[WIN_MAX];
	float tot[WIN_MAX][C];
	float pre[WIN_MAX][C];

	for (int pass = 0; pass < 2; pass++)
	{
		win_init(win, K, pixf.x, pixf.y);
		for (int k = 0; k < K; k++)
			for (int ch = 0; ch < C; ch++)
				pre[k][ch] = 0.0f;
		uint32_t contributor = 0;
		bool act = inside && last_contributor > 0;
		int toDo = range.y - range.x;

		for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
		{
			block.sync();
			const int progress = i * BLOCK_SIZE + block.thread_rank();
			if (range.x + progress < range.y)
			{
				const int coll_id = point_list[range.x + progress];
				collected_id[block.thread_rank()] = coll_id;
				collected_xy[block.thread_rank()] = points_xy_image[coll_id];
				collected_cov_opacity[block.thread_rank()] = cov_opacity[coll_id];
				for (int ch = 0; ch < C; ch++)
					collected_colors[ch * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + ch];
				collected_nu_degree[block.thread_rank()] = nu_degree[coll_id];
				collected_negative_value[block.thread_rank()] = negative_value[coll_id];
			}
			block.sync();

			for (int j = 0; act && j < min(BLOCK_SIZE, toDo); j++)
			{
				contributor++;
				if (contributor > last_contributor)
				{
					act = false;
					break;
				}

				const float2 xy = collected_xy[j];
				const float4 cov_o = collected_cov_opacity[j];
				const float nu = collected_nu_degree[j];
				if (nu < 1.f)
					continue;
				const float neg = collected_negative_value[j];
				const float det = cov_o.x * cov_o.z - cov_o.y * cov_o.y;
				const int global_id = collected_id[j];

				float g_w = 0.0f, g_op = 0.0f, g_mx = 0.0f, g_my = 0.0f, g_a = 0.0f, g_b = 0.0f, g_c = 0.0f, g_nu = 0.0f;
				bool used = false;
				for (int k = 0; k < K; k++)
				{
					if (win[k].done)
						continue;
					WinStep o;
					if (!win_eval(win[k], xy, cov_o, det, nu, neg, o))
						continue;
					if (o.alpha > -1.0f / 255.0f && o.alpha < 1.0f / 255.0f)
						continue;
					const float Tk = win[k].T;
					const float mn = Tk * (1 - o.alpha);
					if (mn < thr)
					{
						win[k].done = true;
						continue;
					}
					const float w = Tk * o.alpha;
					for (int ch = 0; ch < C; ch++)
						pre[k][ch] += collected_colors[ch * BLOCK_SIZE + j] * w;

					if (pass == 1)
					{
						// colour of window k = prefix + T·alpha·c + (1 - alpha)·R, R = (total - prefix) / (1 - alpha)
						float dL_dalpha = 0.0f;
						for (int ch = 0; ch < C; ch++)
							dL_dalpha += dL_dpixel[ch] * (Tk * collected_colors[ch * BLOCK_SIZE + j] - (tot[k][ch] - pre[k][ch]) / (1.f - o.alpha));
						g_w += w;

						// alpha = o·neg·coef·G (SSS passes the gradient through its alpha clamp; so does this)
						const float dL_dcg = dL_dalpha * cov_o.w * neg;
						const float power = -(nu + 2.0f) / 2.0f;
						const float pw2 = powf(1.0f + o.base / nu, power - 1.0f);
						const float dL_dbase = dL_dcg * o.coef * power / nu * pw2;
						const float dL_dcoef = dL_dcg * o.G;
						g_op += dL_dalpha * neg * o.coef * o.G;
						g_mx += dL_dbase * 2.0f * o.ex;
						g_my += dL_dbase * 2.0f * o.ey;
						g_a += -dL_dbase * o.ex * o.ex + dL_dcoef * 0.5f * o.coef * (cov_o.z / det - o.A2 / o.detA);
						g_c += -dL_dbase * o.ey * o.ey + dL_dcoef * 0.5f * o.coef * (cov_o.x / det - o.A0 / o.detA);
						g_b += -dL_dbase * 2.0f * o.ex * o.ey + dL_dcoef * o.coef * (o.A1 / o.detA - cov_o.y / det);
						float gdv = (nu + 2.0f) / 2.0f * (o.base / (nu * nu)) * pw2;
						if (exact_nu_grad)
							gdv -= 0.5f * log1pf(o.base / nu) * o.G;
						g_nu += gdv * dL_dcg * o.coef;
					}
					win_update(win[k], cov_o, o, w, mn);
					used = true;
				}

				if (pass == 1 && used)
				{
					for (int ch = 0; ch < C; ch++)
						atomicAdd(&(dL_dcolors[global_id * C + ch]), g_w * dL_dpixel[ch]);
					atomicAdd(&dL_dmean2D[global_id].x, g_mx * ddelx_dx);
					atomicAdd(&dL_dmean2D[global_id].y, g_my * ddely_dy);
					atomicAdd(&dL_dcov2D[global_id].x, g_a);
					atomicAdd(&dL_dcov2D[global_id].y, g_b);
					atomicAdd(&dL_dcov2D[global_id].w, g_c);
					atomicAdd(&(dL_dopacity[global_id]), g_op);
					atomicAdd(&(dL_dnudegree[global_id]), g_nu);
				}
			}
		}

		if (pass == 0)
			for (int k = 0; k < K; k++)
				for (int ch = 0; ch < C; ch++)
					tot[k][ch] = pre[k][ch] + win[k].T * bg_color[ch];
	}
}

// Backward of renderTWindowCUDA (temporal window, mip_window.h): renderWindowCUDA's backward with
// K = 1, plus dL/dv. The window state is a constant for the gradient.
template <uint32_t C>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderTWindowCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ cov_opacity,
	const float* __restrict__ colors,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	float3* __restrict__ dL_dmean2D,
	float4* __restrict__ dL_dcov2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors,
	const float* __restrict__ nu_degree,
	float* __restrict__ dL_dnudegree,
	const float* __restrict__ negative_value,
	const bool exact_nu_grad,
	const float2* __restrict__ velocities,
	float2* __restrict__ dL_dvel)
{
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float2 collected_vel[BLOCK_SIZE];
	__shared__ float4 collected_cov_opacity[BLOCK_SIZE];
	__shared__ float collected_colors[C * BLOCK_SIZE];
	__shared__ float collected_nu_degree[BLOCK_SIZE];
	__shared__ float collected_negative_value[BLOCK_SIZE];

	const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;
	float dL_dpixel[C];
	if (inside)
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];

	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;

	TWinState win;
	float tot[C];
	float pre[C];

	for (int pass = 0; pass < 2; pass++)
	{
		twin_init(win, pixf.x, pixf.y);
		for (int ch = 0; ch < C; ch++)
			pre[ch] = 0.0f;
		uint32_t contributor = 0;
		bool act = inside && last_contributor > 0;
		int toDo = range.y - range.x;

		for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
		{
			block.sync();
			const int progress = i * BLOCK_SIZE + block.thread_rank();
			if (range.x + progress < range.y)
			{
				const int coll_id = point_list[range.x + progress];
				collected_id[block.thread_rank()] = coll_id;
				collected_xy[block.thread_rank()] = points_xy_image[coll_id];
				collected_vel[block.thread_rank()] = velocities[coll_id];
				collected_cov_opacity[block.thread_rank()] = cov_opacity[coll_id];
				for (int ch = 0; ch < C; ch++)
					collected_colors[ch * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + ch];
				collected_nu_degree[block.thread_rank()] = nu_degree[coll_id];
				collected_negative_value[block.thread_rank()] = negative_value[coll_id];
			}
			block.sync();

			for (int j = 0; act && j < min(BLOCK_SIZE, toDo); j++)
			{
				contributor++;
				if (contributor > last_contributor)
				{
					act = false;
					break;
				}

				const float2 vel = collected_vel[j];
				const float4 cov_o = collected_cov_opacity[j];
				const float nu = collected_nu_degree[j];
				if (nu < 1.f)
					continue;
				const float neg = collected_negative_value[j];
				const float det = cov_o.x * cov_o.z - cov_o.y * cov_o.y;
				const int global_id = collected_id[j];

				TWinStep t;
				if (!twin_eval(win, collected_xy[j], vel, cov_o, det, nu, neg, t))
					continue;
				const WinStep& o = t.o;
				if (o.alpha > -1.0f / 255.0f && o.alpha < 1.0f / 255.0f)
					continue;
				const float Tk = win.T;
				const float mn = Tk * (1 - o.alpha);
				if (mn < 0.0001f)
				{
					act = false;
					break;
				}
				const float w = Tk * o.alpha;
				for (int ch = 0; ch < C; ch++)
					pre[ch] += collected_colors[ch * BLOCK_SIZE + j] * w;

				if (pass == 1)
				{
					// pixel colour = prefix + T·alpha·c + (1 - alpha)·R, R = (total - prefix) / (1 - alpha)
					float dL_dalpha = 0.0f;
					for (int ch = 0; ch < C; ch++)
						dL_dalpha += dL_dpixel[ch] * (Tk * collected_colors[ch * BLOCK_SIZE + j] - (tot[ch] - pre[ch]) / (1.f - o.alpha));

					// alpha = o·neg·coef·G, as in renderWindowCUDA; M = Sigma + A S A^T
					const float dL_dcg = dL_dalpha * cov_o.w * neg;
					const float power = -(nu + 2.0f) / 2.0f;
					const float pw2 = powf(1.0f + o.base / nu, power - 1.0f);
					const float dL_dbase = dL_dcg * o.coef * power / nu * pw2;
					const float dL_dcoef = dL_dcg * o.G;
					const float g_mx = dL_dbase * 2.0f * o.ex;
					const float g_my = dL_dbase * 2.0f * o.ey;
					// dL/dM (per entry of the symmetric matrix) and the |Sigma| part of coef
					const float hc = dL_dcoef * 0.5f * o.coef;
					const float m00 = -dL_dbase * o.ex * o.ex - hc * o.A2 / o.detA;
					const float m11 = -dL_dbase * o.ey * o.ey - hc * o.A0 / o.detA;
					const float m01 = -dL_dbase * o.ex * o.ey + hc * o.A1 / o.detA;
					float gdv = (nu + 2.0f) / 2.0f * (o.base / (nu * nu)) * pw2;
					if (exact_nu_grad)
						gdv -= 0.5f * log1pf(o.base / nu) * o.G;

					for (int ch = 0; ch < C; ch++)
						atomicAdd(&(dL_dcolors[global_id * C + ch]), w * dL_dpixel[ch]);
					atomicAdd(&dL_dmean2D[global_id].x, g_mx * ddelx_dx);
					atomicAdd(&dL_dmean2D[global_id].y, g_my * ddely_dy);
					atomicAdd(&dL_dcov2D[global_id].x, m00 + hc * cov_o.z / det);
					atomicAdd(&dL_dcov2D[global_id].y, 2.0f * m01 - 2.0f * hc * cov_o.y / det);
					atomicAdd(&dL_dcov2D[global_id].w, m11 + hc * cov_o.x / det);
					atomicAdd(&(dL_dopacity[global_id]), dL_dalpha * neg * o.coef * o.G);
					atomicAdd(&(dL_dnudegree[global_id]), gdv * dL_dcg * o.coef);
					// d = mu - A c gives ct dL/dmu; M gives -2 (dL/dM) Bt
					atomicAdd(&dL_dvel[global_id].x, win.ct * g_mx - 2.0f * (m00 * t.bt0 + m01 * t.bt1));
					atomicAdd(&dL_dvel[global_id].y, win.ct * g_my - 2.0f * (m01 * t.bt0 + m11 * t.bt1));
				}
				twin_update(win, vel, cov_o, t, w, mn);
			}
		}

		if (pass == 0)
			for (int ch = 0; ch < C; ch++)
				tot[ch] = pre[ch] + win.T * bg_color[ch];
	}
}

// Mip-SSS Option B mode (M4): replaces computeCov2DCUDA. Fast-path components chain the conic and
// effective-opacity (o·hp) gradients through covp; Option B components bring their render-pass
// accumulators. Both then go through optb_chain to dL/dcov3D and dL/dmean3D.
__global__ void computeCovOptionB(int P,
	const float3* means,
	const int* radii,
	const float* cov3Ds,
	const float h_x, float h_y,
	const float tan_fovx, float tan_fovy,
	const float* view_matrix,
	const float* dL_dconics,
	float3* dL_dmeans,
	float* dL_dcov,
	const float* opacities,
	float* dL_dopacity,
	const float kernel_size,
	const float* filter3d,
	const float* nu_degree,
	const int* b_slot,
	const float* b_keep,
	const float* dL_dB)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;
	const float* cov3D = cov3Ds + 6 * idx;
	float Tm[6], xmul, ymul;
	float3 t;
	optb_projection(means[idx], h_x, h_y, tan_fovx, tan_fovy, view_matrix, Tm, t, xmul, ymul);
	const float sigma = filter3d != nullptr ? filter3d[idx] : 0.0f;
	const OptbComp oc = optb_component(Tm, cov3D, sigma, nu_degree[idx], kernel_size, b_keep + 2 * idx);
	float dL_dop = dL_dopacity[idx];
	float3 dL_dt;
	optb_cov_backward(oc, cov3D, sigma, Tm, t, xmul, ymul, h_x, h_y, view_matrix, dL_dconics + 4 * idx,
		b_slot[idx] >= 0, dL_dB + OPTB_ACC * idx, opacities[idx], dL_dop, dL_dcov + 6 * idx, dL_dt);
	dL_dopacity[idx] = dL_dop;
	dL_dmeans[idx] = transformVec4x3Transpose(dL_dt, view_matrix);
}

void BACKWARD::preprocess(
	int P, int D, int M,
	const float3* means3D,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec3* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* cov3Ds,
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	const glm::vec3* campos,
	const float3* dL_dmean2D,
	const float* dL_dconic,
	glm::vec3* dL_dmean3D,
	float* dL_dcolor,
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot,
	const float* opacities,
	float* dL_dopacity,
	const float kernel_size,
	const bool option_b,
	const float* filter3d,
	const float* nu_degree,
	const int* b_slot,
	const float* b_keep,
	const float* dL_dB,
	const int window_k)
{
	// Propagate gradients for the path of 2D conic matrix computation. 
	// Somewhat long, thus it is its own kernel rather than being part of 
	// "preprocess". When done, loss gradient w.r.t. 3D means has been
	// modified and gradient w.r.t. 3D covariance matrix has been computed.	
	if (option_b)
		computeCovOptionB << <(P + 255) / 256, 256 >> > (P, means3D, radii, cov3Ds, focal_x,
			focal_y, tan_fovx, tan_fovy, viewmatrix, dL_dconic, (float3*)dL_dmean3D, dL_dcov3D, opacities,
			dL_dopacity, kernel_size, filter3d, nu_degree, b_slot, b_keep, dL_dB);
	else
	computeCov2DCUDA << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		radii,
		cov3Ds,
		focal_x,
		focal_y,
		tan_fovx,
		tan_fovy,
		viewmatrix,
		dL_dconic,
		(float3*)dL_dmean3D,
		dL_dcov3D,
		opacities,
		dL_dopacity,
		kernel_size,
		window_k > 0);

	// Propagate gradients for remaining steps: finish 3D mean gradients,
	// propagate color gradients to SH (if desireD), propagate 3D covariance
	// matrix gradients to scale and rotation.
	preprocessCUDA<NUM_CHANNELS> << < (P + 255) / 256, 256 >> > (
		P, D, M,
		(float3*)means3D,
		radii,
		shs,
		clamped,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		projmatrix,
		campos,
		(float3*)dL_dmean2D,
		(glm::vec3*)dL_dmean3D,
		dL_dcolor,
		dL_dcov3D,
		dL_dsh,
		dL_dscale,
		dL_drot);
}

void BACKWARD::render(
	const dim3 grid, const dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float* bg_color,
	const float2* means2D,
	const float4* conic_opacity,
	const float* colors,
	const float* final_Ts,
	const uint32_t* n_contrib,
	const float* dL_dpixels,
	float3* dL_dmean2D,
	float4* dL_dconic2D,
	float* dL_dopacity,
	float* dL_dcolors,
	const float* nu_degree,
	float* dL_dnudegree,
	const float* negative_value,
	const int* b_slot,
	const float* optb,
	float* dL_dB,
	const bool exact_nu_grad,
	const int window_k,
	const float* velocities,
	float* dL_dvel)
{
	if (velocities != nullptr)
	{
		renderTWindowCUDA<NUM_CHANNELS> << <grid, block >> >(
			ranges, point_list, W, H, bg_color, means2D, conic_opacity, colors, n_contrib, dL_dpixels,
			dL_dmean2D, dL_dconic2D, dL_dopacity, dL_dcolors, nu_degree, dL_dnudegree, negative_value,
			exact_nu_grad, (const float2*)velocities, (float2*)dL_dvel);
		return;
	}
	if (window_k > 0)
	{
		renderWindowCUDA<NUM_CHANNELS> << <grid, block >> >(
			ranges, point_list, W, H, bg_color, means2D, conic_opacity, colors, n_contrib, dL_dpixels,
			dL_dmean2D, dL_dconic2D, dL_dopacity, dL_dcolors, nu_degree, dL_dnudegree, negative_value,
			exact_nu_grad, window_k);
		return;
	}
	renderCUDA<NUM_CHANNELS> << <grid, block >> >(
		ranges,
		point_list,
		W, H,
		bg_color,
		means2D,
		conic_opacity,
		colors,
		final_Ts,
		n_contrib,
		dL_dpixels,
		dL_dmean2D,
		dL_dconic2D,
		dL_dopacity,
		dL_dcolors,
		nu_degree,
		dL_dnudegree,
		negative_value,
		b_slot,
		optb,
		dL_dB
		,
		exact_nu_grad);
}