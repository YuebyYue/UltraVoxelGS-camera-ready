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

#include "rasterizer_impl.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include "auxiliary.h"
#include "forward.h"
#include "backward.h"

#ifndef GS_A_MIN
#define GS_A_MIN 1e-4f
#endif

#ifndef GS_ATTEN_EXP_SCALE
#define GS_ATTEN_EXP_SCALE 2.0f
#endif

#ifndef GS_ATTEN_DZ
#define GS_ATTEN_DZ (1.0f / 320.0f)
#endif

__global__ void reduce_sum_sumsq(
    const float* __restrict__ x,
    int N,
    double* __restrict__ out_sum,
    double* __restrict__ out_sumsq
){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float v = x[idx];
    if (!isfinite(v)) return;  // 防止 NaN 污染

    atomicAdd(out_sum,   (double)v);
    atomicAdd(out_sumsq,(double)v * (double)v);
}

template <uint32_t C>
__global__ void compute_dL_dA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float3* __restrict__ points_xy_image,
    const float* __restrict__ colors,
    const float* __restrict__ conic_opacity,
    const float* __restrict__ dL_dpix,
    float* __restrict__ dL_dA_map,
    const float* __restrict__ A_map,
    const int render_equation,
    const float ultragauss_alpha_bg,
    const float ultragauss_c_bg,
    const float* __restrict__ ultragauss_denom
){
    auto block = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;

    uint2 pix_min = { block.group_index().x * BLOCK_X,
                      block.group_index().y * BLOCK_Y };
    uint2 pix = { pix_min.x + block.thread_index().x,
                  pix_min.y + block.thread_index().y };

    if (pix.x >= W || pix.y >= H) return;

    uint32_t pix_id = pix.y * W + pix.x;
    float2 pixf = { (float)pix.x, (float)pix.y };

    uint2 range = ranges[block.group_index().y * horizontal_blocks
                        + block.group_index().x];

    float dL_dA = 0.0f;
    const float A_MIN = GS_A_MIN;
    float Csum[C] = {0.0f};

    for (uint32_t k = range.x; k < range.y; ++k){
        uint32_t gid = point_list[k];
        float3 xy = points_xy_image[gid];

        float3 d = { xy.x - pixf.x, xy.y, xy.z - pixf.y };

        const float* co = &conic_opacity[gid * 7];
        float power =
            -0.5f * (co[0]*d.x*d.x + co[3]*d.y*d.y + co[5]*d.z*d.z)
            -        (co[1]*d.x*d.y + co[2]*d.x*d.z + co[4]*d.y*d.z);

        if (power > 0.0f) continue;

        float G = __expf(power);
        float alpha = min(0.99f, co[6] * G);

        #pragma unroll
        for (int c = 0; c < C; ++c){
            float rho   = colors[gid * C + c];
            if (render_equation == 3)
                Csum[c] += rho * alpha;
            else
                dL_dA += dL_dpix[c * H * W + pix_id] * rho * alpha;
        }
    }

    if (render_equation == 3) {
        float denom = ultragauss_denom ? max(ultragauss_denom[pix_id], 1e-12f) : 1e-12f;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            float echo_norm = (Csum[c] + ultragauss_alpha_bg * ultragauss_c_bg) / denom;
            dL_dA += dL_dpix[c * H * W + pix_id] * echo_norm;
        }
    }

    // ⭐ visibility gate (branchless, pixel-level)
    float vis = (A_map[pix_id] >= A_MIN) ? 1.0f : 0.0f;
    dL_dA_map[pix_id] = vis * dL_dA;
}



__global__ void prefixAttenuationBackwardY(
    const float* __restrict__ A_map,
    const float* __restrict__ dL_dA_map,
    float* __restrict__ dL_dBeta_map,
    int W, int H,
    float dz
){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;

    float accum = 0.0f;

    for (int y = H - 1; y >= 0; --y){
        int idx = y * W + x;
        dL_dBeta_map[idx] = -GS_ATTEN_EXP_SCALE * dz * accum;
        accum += dL_dA_map[idx] * A_map[idx];
    }
}


__global__ void prefixAttenuationBackwardY_v1(
    const float* __restrict__ A_map,
    const float* __restrict__ dL_dA_map,
    float* __restrict__ dL_dBeta_map,      // 原 backward 输出
    const float* __restrict__ dL_dBeta_reg,// ⭐ 正则项梯度
    int W, int H,
    float dz
){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;

    float accum = 0.0f;
	const float A_MIN = GS_A_MIN;   // 可调，物理上相当于 -2tau≈-9

    for (int y = H - 1; y >= 0; --y){
        int idx = y * W + x;

		if (A_map[idx] < A_MIN) {
        dL_dBeta_map[idx] = 0.0f;
        continue; // 不再累计
    }

        float grad_base = -GS_ATTEN_EXP_SCALE * dz * accum;
        float grad_reg  = dL_dBeta_reg ? dL_dBeta_reg[idx] : 0.0f;

        dL_dBeta_map[idx] = grad_base + grad_reg;

        accum += dL_dA_map[idx] * A_map[idx];
    }
}


__global__ void prefixAttenuationY_v1(
    float* __restrict__ beta_map,     // 可能与 A_map 同地址
    float* __restrict__ A_map,        // 写 A
    float* __restrict__ beta_backup,  // 第三块地址：存原 β
    int W, int H,
    float dz
){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;

    float tau = 0.0f;

    for (int y = 0; y < H; ++y){
        int idx = y * W + x;

        float beta = beta_map[idx];

        // ---- 先备份 β ----
        beta_backup[idx] = beta;

        // ---- 写 A ----
        A_map[idx] = expf(-GS_ATTEN_EXP_SCALE * tau);
		
		// 更新 tau
		tau += beta*dz;
        // tau += fminf(4.0f, beta) * dz;
        // tau  = fminf(tau, 6.0f);
    }
}

__global__ void prefixAttenuationY(
    float* __restrict__ beta_map,  // final_T 输出的 beta (H*W)
    float* __restrict__ A_map,           // 输出 A (H*W)
    int W, int H,
    float dz
){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;

    float tau = 0.0f; // tau(y)=sum_{k<y} beta(k)*dz

    // y=0: empty product => A=1
    for (int y = 0; y < H; ++y){
        int idx = y * W + x;

        // A(y) uses prefix up to y-1
        float beta = beta_map[idx];
		A_map[idx] = expf(-GS_ATTEN_EXP_SCALE * tau);
		
		tau += beta*dz;
		// tau += min(4.0f,beta)*dz;

        // 可选：避免数值下溢（你之前 tau_cap=6 对应 exp(-12)）
        // tau = fminf(tau, 6.0f);
    }
}

template<int CHANNELS>
__global__ void applyAttenuationToColor(
    float* __restrict__ out_color,     // CHW
    const float* __restrict__ A_map,   // HW
    int W, int H
){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = W * H;
    if (idx >= N) return;

    float a = A_map[idx];
    #pragma unroll
    for (int ch = 0; ch < CHANNELS; ++ch){
        out_color[ch * N + idx] *= a;
    }
}


template<int CHANNELS>
__global__ void applyAttenuationToColor_v1(
    float* __restrict__ out_color,     // CHW, 写：衰减后
    float* __restrict__ backup_color,  // HW, 写：只存一份
    const float* __restrict__ A_map,   // HW
    int W, int H
){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = W * H;
    if (idx >= N) return;

    float a = A_map[idx];

    // 先只保存一份（假设 CHW，且所有通道一致）
    float v = out_color[idx];       // 取 ch=0 通道
    backup_color[idx] = v;          // 只存一次，HW 大小即可
	const float A_MIN = GS_A_MIN;   // 可调，物理上相当于 -2tau≈-9

    #pragma unroll
    for (int ch = 0; ch < CHANNELS; ++ch){
        int offset = ch * N + idx;
		float a_eff = (a >= A_MIN) ? a : 0.0f;
		out_color[offset] *= a_eff;

    }
}



// Helper function to find the next-highest bit of the MSB
// on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// Wrapper method to call auxiliary coarse frustum containment test.
// Mark all Gaussians that pass it.
__global__ void checkFrustum(int P,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool* present)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	float3 p_view;
	present[idx] = in_frustum(idx, orig_points, viewmatrix, projmatrix, false, p_view);
}

// Generates one key/value pair for all Gaussian / tile overlaps. 
// Run once per Gaussian (1:N mapping).
__global__ void duplicateWithKeys(
	int P,
	const float3* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int3* radii,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Generate no key/value pair for invisible Gaussians
	if (radii[idx].x > 0 || radii[idx].y > 0 || radii[idx].z > 0)
	{
		// Find this Gaussian's offset in buffer for writing keys/values.
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		uint2 rect_min, rect_max;

		getRect(points_xy[idx], radii[idx], rect_min, rect_max, grid);

		// For each tile that the bounding rect overlaps, emit a 
		// key/value pair. The key is |  tile ID  |      depth      |,
		// and the value is the ID of the Gaussian. Sorting the values 
		// with this key yields Gaussian IDs in a list, such that they
		// are first sorted by tile and then by depth. 
		for (int y = rect_min.y; y < rect_max.y; y++)
		{
			for (int x = rect_min.x; x < rect_max.x; x++)
			{
				uint64_t key = y * grid.x + x;
				key <<= 32;
				key |= *((uint32_t*)&depths[idx]);
				gaussian_keys_unsorted[off] = key;
				gaussian_values_unsorted[off] = idx;
				off++;
			}
		}
	}
}

// Check keys to see if it is at the start/end of one tile's range in 
// the full sorted list. If yes, write start/end of this tile. 
// Run once per instanced (duplicated) Gaussian ID.
__global__ void identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;

	// Read tile ID from key. Update start/end of tile range if at limit.
	uint64_t key = point_list_keys[idx];
	uint32_t currtile = key >> 32;
	if (idx == 0)
		ranges[currtile].x = 0;
	else
	{
		uint32_t prevtile = point_list_keys[idx - 1] >> 32;
		if (currtile != prevtile)
		{
			ranges[prevtile].y = idx;
			ranges[currtile].x = idx;
		}
	}
	if (idx == L - 1)
		ranges[currtile].y = L;
}

// Mark Gaussians as visible/invisible, based on view frustum testing
void CudaRasterizer::Rasterizer::markVisible(
	int P,
	float* means3D,
	float* viewmatrix,
	float* projmatrix,
	bool* present)
{
	checkFrustum << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		viewmatrix, projmatrix,
		present);
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P)
{
	GeometryState geom;
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.clamped, P * 3, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.means2D, P, 128);
	obtain(chunk, geom.cov3D, P * 6, 128);
	obtain(chunk, geom.conic_opacity, P*7, 128);
	obtain(chunk, geom.rgb, P * 3, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
	cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
	obtain(chunk, geom.scanning_space, geom.scan_size, 128);
	obtain(chunk, geom.point_offsets, P, 128);
	obtain(chunk, geom.beta, P, 128);

	return geom;
}

CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(char*& chunk, size_t N)
{
	ImageState img;
	obtain(chunk, img.accum_alpha, N, 128);
	obtain(chunk, img.n_contrib, N, 128);
	obtain(chunk, img.ranges, N, 128);
	obtain(chunk, img.aux1, N, 128);
	obtain(chunk, img.aux2,N, 128);
	obtain(chunk, img.aux3, N, 128);
	return img;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P)
{
	BinningState binning;
	obtain(chunk, binning.point_list, P, 128);
	obtain(chunk, binning.point_list_unsorted, P, 128);
	obtain(chunk, binning.point_list_keys, P, 128);
	obtain(chunk, binning.point_list_keys_unsorted, P, 128);
	cub::DeviceRadixSort::SortPairs(
		nullptr, binning.sorting_size,
		binning.point_list_keys_unsorted, binning.point_list_keys,
		binning.point_list_unsorted, binning.point_list, P);
	obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
	return binning;
}

// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forward(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	const int P, int D, int M,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* beta,
	const float* colors_precomp,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* cam_pos,
	const float tan_fovx, float tan_fovy,
	const bool prefiltered,
	float* out_color,
	float* depth,
	bool antialiasing,
	float kernel_fov_x,
	float kernel_fov_y,
	float kernel_fov_z,
	float kernel_voxel_size,
	bool attenuation_shared_weight,
	int render_equation,
	float ultragauss_alpha_bg,
	float ultragauss_c_bg,
	int3* radii,
	bool debug)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	size_t img_chunk_size = required<ImageState>(width * height);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		beta,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		kernel_fov_x,
		kernel_fov_y,
		kernel_fov_z,
		kernel_voxel_size,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		radii,
		geomState.means2D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		tile_grid,
		geomState.tiles_touched,
		prefiltered,
		antialiasing,
		geomState.beta
	), debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	// For each instance to be rendered, produce adequate [ tile | depth ] key 
	// and corresponding dublicated Gaussian indices to be sorted
	duplicateWithKeys << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		radii,
		tile_grid)
	CHECK_CUDA(, debug)

	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	// Sort complete list of (duplicated) Gaussian indices by keys
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	// Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

	// Let each tile blend its range of Gaussians independently in parallel
	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	CHECK_CUDA(FORWARD::render(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		geomState.means2D,
		feature_ptr,
		geomState.conic_opacity,
		imgState.accum_alpha,
		imgState.n_contrib,
			background,
			out_color,
			geomState.depths,
			depth,
			geomState.beta,
			attenuation_shared_weight,
			render_equation,
			ultragauss_alpha_bg,
			ultragauss_c_bg,
			imgState.aux3), debug);


		// --- Post: beta_map -> A_map (reuse 'depth' as A_map) ---
	{
		const float dz = GS_ATTEN_DZ;
		dim3 grid_x((width + 255) / 256, 1, 1);
		dim3 block_x(256, 1, 1);

		prefixAttenuationY_v1<<<grid_x, block_x>>>(
			imgState.accum_alpha,  // beta_map (HW)
			imgState.accum_alpha,                 // reuse depth as A_map (HW)
			depth,			   // backup original beta (HW)
			width, height,
			dz
		);
		CHECK_CUDA(, debug);

		// --- Post: out_color *= A_map ---
		int N = width * height;
		dim3 grid_n((N + 255) / 256, 1, 1);
		dim3 block_n(256, 1, 1);

		applyAttenuationToColor_v1<NUM_CHANNELS><<<grid_n, block_n>>>(
			out_color,
			imgState.aux1,   // A_map
			imgState.accum_alpha,      // A_map
			width, height
		);
		CHECK_CUDA(, debug);
	}


	return num_rendered;
}

// Produce necessary gradients for optimization, corresponding
// to forward render pass
void CudaRasterizer::Rasterizer::backward(
	const int P, int D, int M, int R,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* pred_colors,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* campos,
	const float tan_fovx, float tan_fovy,
	const int3* radii,
	char* geom_buffer,
	char* binning_buffer,
	char* img_buffer,
	const float* dL_dpix,
	const float* dL_invdepths,
	float* dL_dmean2D,
	float* dL_dconic,
	float* dL_dopacity,
	float* dL_dcolor,
	float* dL_dinvdepth,
	float* dL_dmean3D,
	float* dL_dcov3D,
	float* dL_dsh,
	float* dL_dbeta,
	float* dL_dscale,
	float* dL_drot,
	bool antialiasing,
	float kernel_fov_x,
	float kernel_fov_y,
	float kernel_fov_z,
	float kernel_voxel_size,
	const float* beta,
	bool attenuation_shared_weight,
	int render_equation,
	float ultragauss_alpha_bg,
	float ultragauss_c_bg,
	bool debug)
{
	GeometryState geomState = GeometryState::fromChunk(geom_buffer, P);
	BinningState binningState = BinningState::fromChunk(binning_buffer, R);
	ImageState imgState = ImageState::fromChunk(img_buffer, width * height);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	const dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Compute loss gradients w.r.t. 2D mean position, conic matrix,
	// opacity and RGB of Gaussians from per-pixel loss gradients.
	// If we were given precomputed colors and not SHs, use them.
	const float* color_ptr = (colors_precomp != nullptr) ? colors_precomp : geomState.rgb;

	// ------------------------------
	// prefix attenuation backward
	// ------------------------------

	// dL_dA(x,y) = dL/ds(x,y) * G(x,y)
	// ⚠️ G(x,y) 在 render backward 中会重新算
	// 这里我们只准备 dL_dA buffer
	float* dL_dA_map = imgState.aux1;
	float* dL_dBeta  = imgState.aux2; // 覆盖写
	const float* A_map = imgState.accum_alpha;

	compute_dL_dA<NUM_CHANNELS><<<tile_grid, block>>>(
    imgState.ranges,
    binningState.point_list,
    width, height,
    geomState.means2D,
    color_ptr,
    geomState.conic_opacity,
    dL_dpix,
    dL_dA_map,
	A_map,
	render_equation,
	ultragauss_alpha_bg,
	ultragauss_c_bg,
	imgState.aux3
);








	const float dz = GS_ATTEN_DZ;

	const int block_x = 256;
	const int grid_x  = (width + block_x - 1) / block_x;

	prefixAttenuationBackwardY_v1<<<grid_x, block_x>>>(
		A_map,
		dL_dA_map,
		dL_dBeta,
		dL_invdepths,
		width, height,
		dz
	);




	CHECK_CUDA(BACKWARD::render(
		tile_grid,
		block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		kernel_fov_x,
		kernel_fov_y,
		kernel_fov_z,
		background,
		geomState.means2D,
		geomState.conic_opacity,
		color_ptr,
		pred_colors,
		geomState.depths,
		imgState.accum_alpha,
		imgState.n_contrib,
		dL_dpix,
		dL_invdepths,
		(float3*)dL_dmean2D,
		dL_dconic,
		dL_dopacity,
		dL_dcolor,
			dL_dinvdepth,
		    dL_dBeta,
			dL_dsh,
			M,
			dL_dbeta,
			geomState.beta,
			attenuation_shared_weight,
			render_equation,
			ultragauss_alpha_bg,
			ultragauss_c_bg,
			imgState.aux3), debug);

	// Take care of the rest of preprocessing. Was the precomputed covariance
	// given to us or a scales/rot pair? If precomputed, pass that. If not,
	// use the one we computed ourselves.
	const float* cov3D_ptr = (cov3D_precomp != nullptr) ? cov3D_precomp : geomState.cov3D;
	CHECK_CUDA(BACKWARD::preprocess(P, D, M,
		(float3*)means3D,
		radii,
		shs,
		geomState.clamped,
		opacities,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		cov3D_ptr,
		viewmatrix,
		projmatrix,
		width, height,
		kernel_fov_x,
		kernel_fov_y,
		kernel_fov_z,
		kernel_voxel_size,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		(glm::vec3*)campos,
		(float3*)dL_dmean2D,
		dL_dconic,
		dL_dinvdepth,
		dL_dopacity,
		(glm::vec3*)dL_dmean3D,
		dL_dcolor,
		dL_dcov3D,
		dL_dsh,
		(glm::vec3*)dL_dscale,
		(glm::vec4*)dL_drot,
		antialiasing), debug);
}
