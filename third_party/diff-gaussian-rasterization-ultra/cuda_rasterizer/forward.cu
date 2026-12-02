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
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#define DEBUG_POWER_VIS 1

namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3 *means, glm::vec3 campos, const float *shs, bool *clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3 *sh = ((glm::vec3 *)shs) + idx * max_coeffs;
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

	float gray_unclamped = (result.x + result.y + result.z) / 3.0f;
	float gray = max(0.f, gray_unclamped);
	result = glm::vec3(gray, gray, gray);
	clamped[3 * idx + 0] = (gray_unclamped < 0);
	clamped[3 * idx + 1] = (gray_unclamped < 0);
	clamped[3 * idx + 2] = (gray_unclamped < 0);
	return glm::max(result, 0.0f);
}

// Forward version of 2D covariance matrix computation
__device__ float3 computeCov2D(const float3 &mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float *cov3D, const float *viewmatrix)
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

	return {float(cov[0][0]), float(cov[0][1]), float(cov[1][1])};
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float *cov3D)
{
	// Create scaling matrix
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	glm::vec4 q = rot; // / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y));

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
template <int C>
__global__ void preprocessCUDA(int P, int D, int M,
							   const float *orig_points,
							   const glm::vec3 *scales,
							   const float scale_modifier,
							   const glm::vec4 *rotations,
							   const float *opacities,
							   const float *shs,
							   const float *beta_in,
							   bool *clamped,
							   const float *cov3D_precomp,
							   const float *colors_precomp,
							   const float *viewmatrix,
							   const float *projmatrix,
							   const glm::vec3 *cam_pos,
							   const int W, int H,
							   const float kernel_fov_x,
							   const float kernel_fov_y,
							   const float kernel_fov_z,
							   const float kernel_voxel_size,
							   const float tan_fovx, float tan_fovy,
							   const float focal_x, float focal_y,
							   int3 *radii,
							   float3 *points_xy_image,
							   float *depths,
							   float *cov3Ds,
							   float *rgb,
							   float *conic_opacity,
							   const dim3 grid,
							   uint32_t *tiles_touched,
							   bool prefiltered,
							   bool antialiasing,
							   float *betas)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;
	assert(idx < P);

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = make_int3(0, 0, 0);
	tiles_touched[idx] = 0;

	// Perform near culling, quit if outside.
	float3 p_view;
	// if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
	// 	return;

	// Transform point by projecting
	float3 p_orig = {orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]};
	float4 p_hom = transformPoint4x4(p_orig, viewmatrix);
	// float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = {p_hom.x, p_hom.y, p_hom.z};

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters.
	const float *cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}

	glm::mat3 T = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	const float dVoxel_x = kernel_fov_x / W;
	const float dVoxel_y = kernel_fov_y / H;
	const float dVoxel_z = kernel_fov_z / H;
	const float voxel_size = kernel_voxel_size; // 1 index step = voxel_size meters

	// Convert covariance from voxel indices to meters.
	glm::mat3 S_i2m = glm::mat3(
		voxel_size, 0.f, 0.f,
		0.f, voxel_size, 0.f,
		0.f, 0.f, voxel_size);

	// Covariance in meters^2, in view axes
	glm::mat3 cov_m = glm::transpose(T) * (S_i2m * Vrk * glm::transpose(S_i2m)) * T;

	// (B) meters -> (px, m, px):
	// x,z convert to pixels; y stays meters
	glm::mat3 S_m2pmP = glm::mat3(
		1.f / dVoxel_x, 0.f, 0.f,
		0.f, 1.f / dVoxel_y, 0.f,
		0.f, 0.f, 1.f / dVoxel_z);

	// Final covariance in mixed units: (px, m, px)^2
	glm::mat3 cov1 = S_m2pmP * cov_m * glm::transpose(S_m2pmP);

	float hata = cov1[0][0];
	float hatb = cov1[0][1];
	float hatc = cov1[0][2];
	float hatd = cov1[1][1];
	float hate = cov1[1][2];
	float hatf = cov1[2][2];

	float det = hata * hatd * hatf + 2 * hatb * hatc * hate - hata * hate * hate - hatf * hatb * hatb - hatd * hatc * hatc;
	if (det < 1e-8f)
		return;

	float det_inv = 1.f / det;
	float inv_a = (hatd * hatf - hate * hate) * det_inv;
	float inv_b = (hatc * hate - hatb * hatf) * det_inv;
	float inv_c = (hatb * hate - hatc * hatd) * det_inv;
	float inv_d = (hata * hatf - hatc * hatc) * det_inv;
	float inv_e = (hatb * hatc - hata * hate) * det_inv;
	float inv_f = (hata * hatd - hatb * hatb) * det_inv;

	// 计算包围盒

	float vx = hatd * hatf - hate * hate; // Σ22*Σ33 - Σ23^2
	float vy = hata * hatf - hatc * hatc; // Σ11*Σ33 - Σ13^2
	float vz = hata * hatd - hatb * hatb; // Σ11*Σ22 - Σ12^2

	const float chi2 = 7.815f; // 举例：95% 置信椭球

	float lambda = chi2 / det;

	const float pad = 1.f; // 轻微膨胀，防 mosaic
	float rx = pad * sqrtf(chi2 / fmaxf(inv_a, 1e-12f));
	float ry = pad * sqrtf(chi2 / fmaxf(inv_d, 1e-12f));
	float rz = pad * sqrtf(chi2 / fmaxf(inv_f, 1e-12f));
	int rx_i = max(4, (int)ceilf(rx));
	int ry_i = max(4, (int)ceilf(ry));
	int rz_i = max(4, (int)ceilf(rz));

	int3 my_radius = make_int3(rx_i, ry_i, rz_i);

	float3 point_image = {(p_proj.x + kernel_fov_x / 2) / dVoxel_x,
						  (p_proj.y) / dVoxel_y - (0.f) / dVoxel_y,
						  (p_proj.z) / dVoxel_z};

	uint2 rect_min, rect_max;
	getRect(point_image, make_int3(int(my_radius.x), int(my_radius.y), int(my_radius.z)), rect_min, rect_max, grid);
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;


	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
		glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3 *)orig_points, *cam_pos, shs, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}
	betas[idx] = beta_in != nullptr ? beta_in[idx] : 0.0f;

	// Store some useful helper data for the next steps.
	depths[idx] = p_orig.z + 0.5f;
	radii[idx] = make_int3(int(my_radius.x), int(my_radius.y), int(my_radius.z));
	points_xy_image[idx] = point_image;
	// Inverse 2D covariance and opacity neatly pack into one float4
	// float opacity = opacities[idx];

	// conic_opacity[idx] = { conic.x, conic.y, conic.z, opacity * h_convolution_scaling };
	conic_opacity[idx * 7 + 0] = inv_a;
	conic_opacity[idx * 7 + 1] = inv_b;
	conic_opacity[idx * 7 + 2] = inv_c;
	conic_opacity[idx * 7 + 3] = inv_d;
	conic_opacity[idx * 7 + 4] = inv_e;
	conic_opacity[idx * 7 + 5] = inv_f;
	conic_opacity[idx * 7 + 6] = opacities[idx];

	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching
// and rasterizing data.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X *BLOCK_Y)
	renderCUDA(
		const uint2 *__restrict__ ranges,
		const uint32_t *__restrict__ point_list,
		int W, int H,
		const float3 *__restrict__ points_xy_image,
		const float *__restrict__ features,
		const float *__restrict__ conic_opacity,
		float *__restrict__ final_T,
		uint32_t *__restrict__ n_contrib,
	const float *__restrict__ bg_color,
	float *__restrict__ out_color,
	const float *__restrict__ depths,
	float *__restrict__ invdepth,
	const float *__restrict__ beta,
	const bool attenuation_shared_weight,
	const int render_equation,
	const float ultragauss_alpha_bg,
	const float ultragauss_c_bg,
	float *__restrict__ ultragauss_denom)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = {block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y};
	uint2 pix_max = {min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y, H)};
	uint2 pix = {pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y};
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = {(float)pix.x, (float)pix.y};

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W && pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float3 collected_xy[BLOCK_SIZE];
	__shared__ float collected_conic_a[BLOCK_SIZE];
	__shared__ float collected_conic_b[BLOCK_SIZE];
	__shared__ float collected_conic_c[BLOCK_SIZE];
	__shared__ float collected_conic_d[BLOCK_SIZE];
	__shared__ float collected_conic_e[BLOCK_SIZE];
	__shared__ float collected_conic_f[BLOCK_SIZE];
	__shared__ float collected_o[BLOCK_SIZE];

	// Initialize helper variables
		float tau = 0.0f;

	float T = 0.0f; // alpha_all
	float alpha_sum = 0.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = {0};

	float expected_invdepth = 0.0f;
	float max_g = -1000.f;
	float min_g = 0.0f;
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
			collected_conic_a[block.thread_rank()] = conic_opacity[coll_id * 7 + 0];
			collected_conic_b[block.thread_rank()] = conic_opacity[coll_id * 7 + 1];
			collected_conic_c[block.thread_rank()] = conic_opacity[coll_id * 7 + 2];
			collected_conic_d[block.thread_rank()] = conic_opacity[coll_id * 7 + 3];
			collected_conic_e[block.thread_rank()] = conic_opacity[coll_id * 7 + 4];
			collected_conic_f[block.thread_rank()] = conic_opacity[coll_id * 7 + 5];
			collected_o[block.thread_rank()] = conic_opacity[coll_id * 7 + 6];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{

			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface
			// Splatting" by Zwicker et al., 2001)
			float3 xy = collected_xy[j];
			float3 d = {xy.x - pixf.x, xy.y, xy.z - pixf.y};
			float conic_a = collected_conic_a[j];
			float conic_b = collected_conic_b[j];
			float conic_c = collected_conic_c[j];
			float conic_d = collected_conic_d[j];
			float conic_e = collected_conic_e[j];
			float conic_f = collected_conic_f[j];
			float opa = collected_o[j];

			float power = -0.5 * (conic_a * d.x * d.x + conic_d * d.y * d.y + conic_f * d.z * d.z) - conic_b * d.x * d.y - conic_c * d.x * d.z - conic_e * d.y * d.z;

			if (power > max_g)
				max_g = power;
			if (power < min_g)
				min_g = power;


			if (power > 0.0f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix).

			// ---- spatial Gaussian weight (still needed) ----
			opa = max(opa, 0.f);
			float w = min(0.99f, opa * exp(power));
			alpha_sum += w;


			for (int ch = 0; ch < CHANNELS; ch++)
			{
				float rho = features[collected_id[j] * CHANNELS + ch]; // echo density
				C[ch] += rho * w;
			}

			// ---- update tau using opa as beta ----
			float single_beta = beta[collected_id[j]];
			float attenuation_weight = attenuation_shared_weight ? w : exp(power);
			tau += max(0.f, single_beta) * attenuation_weight;
			//

			// ---- optional clamp to avoid numeric death ----
			T = tau;
			last_contributor = contributor;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		// final_T[pix_id] = T+0.0000001f;
		final_T[pix_id] = T;
		if (ultragauss_denom)
			ultragauss_denom[pix_id] = max(alpha_sum + ultragauss_alpha_bg, 1e-12f);

		n_contrib[pix_id] = last_contributor; // last_contributor换成C[0]
		for (int ch = 0; ch < CHANNELS; ch++)
		{
			if (render_equation == 3)
				out_color[ch * H * W + pix_id] = (C[ch] + ultragauss_alpha_bg * ultragauss_c_bg) / max(alpha_sum + ultragauss_alpha_bg, 1e-12f);
			else
				out_color[ch * H * W + pix_id] = C[ch]; // bg_color[ch] / final_T[pix_id]
		}

		if (invdepth)
			invdepth[pix_id] = expected_invdepth; // 1. / (expected_depth + T * 1e3);
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2 *ranges,
	const uint32_t *point_list,
	int W, int H,
	const float3 *means2D,
	const float *colors,
	const float *conic_opacity,
	float *final_T,
	uint32_t *n_contrib,
	const float *bg_color,
	float *out_color,
	float *depths,
	float *depth,
	float *betas,
	bool attenuation_shared_weight,
	int render_equation,
	float ultragauss_alpha_bg,
	float ultragauss_c_bg,
	float* ultragauss_denom)
{
	renderCUDA<NUM_CHANNELS><<<grid, block>>>(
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
		depths,
		depth,
		betas,
		attenuation_shared_weight,
		render_equation,
		ultragauss_alpha_bg,
		ultragauss_c_bg,
		ultragauss_denom);
}

void FORWARD::preprocess(int P, int D, int M,
						 const float *means3D,
						 const glm::vec3 *scales,
						 const float scale_modifier,
						 const glm::vec4 *rotations,
						 const float *opacities,
						 const float *shs,
						 const float *beta_in,
						 bool *clamped,
						 const float *cov3D_precomp,
						 const float *colors_precomp,
						 const float *viewmatrix,
						 const float *projmatrix,
						 const glm::vec3 *cam_pos,
						 const int W, int H,
						 const float kernel_fov_x,
						 const float kernel_fov_y,
						 const float kernel_fov_z,
						 const float kernel_voxel_size,
						 const float focal_x, float focal_y,
						 const float tan_fovx, float tan_fovy,
						 int3 *radii,
						 float3 *means2D,
						 float *depths,
						 float *cov3Ds,
						 float *rgb,
						 float *conic_opacity,
						 const dim3 grid,
						 uint32_t *tiles_touched,
						 bool prefiltered,
						 bool antialiasing,
						 float *betas)
{
	preprocessCUDA<NUM_CHANNELS><<<(P + 255) / 256, 256>>>(
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		opacities,
		shs,
		beta_in,
		clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix,
		projmatrix,
		cam_pos,
		W, H,
		kernel_fov_x,
		kernel_fov_y,
		kernel_fov_z,
		kernel_voxel_size,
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
		antialiasing,
		betas);
}
