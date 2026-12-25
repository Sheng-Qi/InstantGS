#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include "common/formats.h"

namespace launch_graph { class List; }

enum class ColorTransformMode : int
{
	kNone = 0,
	kCamera = 1,
	kBilateral = 2,
};

struct ColorTransformArgs
{
	ColorTransformMode mode = ColorTransformMode::kNone;
	int num_cameras = 0;
	int grid_W = 8;
	int grid_Y = 16;
	int grid_X = 16;
	float* params = nullptr;   // Bilateral: [C, 12, W, Y, X]; Camera: [C, 12] (residual W, b)
	float* grad = nullptr;
	float* m1 = nullptr;
	float* v2 = nullptr;
	float lr = 0.0f;
	float tv_weight = 1.0f;
	float beta1 = 0.9f;
	float beta2 = 0.999f;
	float eps = 1e-8f;
	float inv_bc1 = 1.0f;
	float inv_bc2_sqrt = 1.0f;
	bool use_alpha = true;
	bool use_rendered_alpha = false;  // true when background.enabled=true
	int camera_ids[kMaxBatchViews] = {-1, -1, -1, -1, -1, -1, -1, -1};
	int valid_h[kMaxBatchViews] = {};
	int valid_w[kMaxBatchViews] = {};
	const uint8_t* fg_mask[kMaxBatchViews] = {};
};

struct BgGridArgs
{
	bool enabled = false;
	int num_cameras = 0;
	int grid_W = 8;
	int grid_Y = 16;
	int grid_X = 16;
	float* params = nullptr;   // [C, 12, W, Y, X]
	float* grad = nullptr;
	float* m1 = nullptr;
	float* v2 = nullptr;
	float lr = 0.0f;
	float tv_weight = 1.0f;
	float beta1 = 0.9f;
	float beta2 = 0.999f;
	float eps = 1e-8f;
	float inv_bc1 = 1.0f;
	float inv_bc2_sqrt = 1.0f;
	int camera_ids[kMaxBatchViews] = {-1, -1, -1, -1, -1, -1, -1, -1};
	int valid_h[kMaxBatchViews] = {};
	int valid_w[kMaxBatchViews] = {};
	const uint8_t* bg_u8[kMaxBatchViews] = {};
	const uint8_t* trusted_mask[kMaxBatchViews] = {};
	float* bg_f32[kMaxBatchViews] = {};
};

namespace COLOR_TRANSFORM
{
void forward(int B, int H, int W, const __half2* in_px2, const uint32_t* n_contrib,
	__half2* out_px2, const ColorTransformArgs& args,
	cudaStream_t stream, launch_graph::List* record);

void backwardAndStep(int B, int H, int W, const __half2* in_px2, const uint32_t* n_contrib,
	__half2* grad_px2, const ColorTransformArgs& args,
	cudaStream_t stream, launch_graph::List* record);

void bgGridForward(int B, int H, int W, const BgGridArgs& args,
	cudaStream_t stream, launch_graph::List* record);

void bgGridBackwardAndStep(int B, int H, int W, const uint32_t* n_contrib, const __half2* dL_dx_px2,
	const BgGridArgs& args, cudaStream_t stream, launch_graph::List* record);

void unpackPx2ToNchw(int B, int H, int W, const __half2* in_px2, __half* out_nchw, cudaStream_t stream);

void addNchwGradToPx2(int B, int H, int W, const __half* grad_nchw, __half2* grad_px2, cudaStream_t stream);
}
