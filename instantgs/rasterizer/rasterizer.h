#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <tuple>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "common/formats.h"

namespace launch_graph { class List; }
struct AdamStep;
struct ShAdamState;
struct LoadScratch;

struct __align__(8) RGBOpacity
{
	__half2 rg;
	__half2 bo;
};
static_assert(sizeof(RGBOpacity) == 8, "RGBOpacity must stay an 8B record");

struct __align__(16) Mean2DConicOpacity
{
	float2 xy;
	__half2 conic_ab;
	__half2 conic_c_opacity;
};
static_assert(sizeof(Mean2DConicOpacity) == 16, "Mean2DConicOpacity must stay a 16B record");

struct __align__(16) Mean2DConicColorGrad
{
	float2 dL_dmean2D;
	float3 dL_dconic2D;
	float3 dL_dcolors;
};
static_assert(sizeof(Mean2DConicColorGrad) == 32, "Mean2DConicColorGrad must stay a 32B record");

namespace projected_grads
{
constexpr int kRecordVectors = sizeof(Mean2DConicColorGrad) / sizeof(float4);
static_assert(kRecordVectors == 2);
constexpr int kRecordFloats = (int)(sizeof(Mean2DConicColorGrad) / sizeof(float));
constexpr int kAbsFloats = 2;
__host__ __device__ __forceinline__ size_t absOffset(const int B, const int P) { return (size_t)B * P * kRecordFloats; }
__host__ __device__ __forceinline__ size_t opacityOffset(const int B, const int P)
{
	return (size_t)B * P * (kRecordFloats + kAbsFloats);
}
__host__ __device__ __forceinline__ size_t depthOffset(const int B, const int P)
{
	return opacityOffset(B, P) + (size_t)B * (size_t)P;
}
__host__ __device__ __forceinline__ size_t flowOffset(const int B, const int P, const bool with_depth = false)
{
	return opacityOffset(B, P) + (size_t)B * (size_t)P * (with_depth ? 2u : 1u);
}
__host__ __device__ __forceinline__ size_t atomicFloats(const int B, const int P, const bool with_depth = false,
	const bool with_flow = false)
{
	return flowOffset(B, P, with_depth) + (with_flow ? (size_t)B * (size_t)P * 2u : 0u);
}
}

struct SpatialBg
{
	const uint8_t* ptr[kMaxBatchViews] = {};
	const float* bg_f32[kMaxBatchViews] = {};
	float solid_rgb[kMaxBatchViews][3] = {};
	bool use_solid[kMaxBatchViews] = {};
};

struct DepthSupervision
{
	const float* gt_depth[kMaxBatchViews] = {};
	int valid_h[kMaxBatchViews] = {};
	int valid_w[kMaxBatchViews] = {};
	float weight = 0.0f;
	bool enabled() const
	{
		if (!(weight > 0.0f))
			return false;
		for (int v = 0; v < kMaxBatchViews; ++v)
			if (gt_depth[v] != nullptr)
				return true;
		return false;
	}
};

struct FlowSupervision
{
	const float* gt_flow[kMaxBatchViews] = {};
	int valid_h[kMaxBatchViews] = {};
	int valid_w[kMaxBatchViews] = {};
	float weight = 0.0f;
	bool enabled() const
	{
		if (!(weight > 0.0f))
			return false;
		for (int v = 0; v < kMaxBatchViews; ++v)
			if (gt_flow[v] != nullptr)
				return true;
		return false;
	}
};

struct Temporal4DArgs
{
	float* t_center = nullptr;
	float* t_scale = nullptr;
	float* motions = nullptr;
	float* t_center_m1 = nullptr;
	float* t_center_v2 = nullptr;
	float* t_scale_m1 = nullptr;
	float* t_scale_v2 = nullptr;
	float* motions_m1 = nullptr;
	float* motions_v2 = nullptr;
	float timestamps[kMaxBatchViews] = {};
	float* delta_time = nullptr;
	float* delta_time_m1 = nullptr;
	float* delta_time_v2 = nullptr;
	float* delta_time_grad = nullptr;
	int num_time_cameras = 0;
	int time_camera_ids[kMaxBatchViews] = {-1, -1, -1, -1, -1, -1, -1, -1};
	float delta_time_lr = 0.0f;
	float time_reg_weight = 1e-4f;
	// Optional per-camera learnable 6-DoF pose gradient accumulation (train_camera=true)
	float* pose_grad = nullptr;   // [num_pose_cameras, 12]: 9 for dL/dR_w2c (row-major), 3 for dL/dt_w2c
	int pose_camera_ids[kMaxBatchViews] = {-1, -1, -1, -1, -1, -1, -1, -1};
	float t_center_lr = 0.0f;
	float t_scale_lr = 0.0f;
	float motion_lr = 0.0f;
	float beta1 = 0.9f;
	float beta2 = 0.999f;
	float eps = 1e-8f;
	float inv_bc1 = 1.0f;
	float inv_bc2_sqrt = 1.0f;
	float t_scale_min = -1e9f;
	float t_scale_weight = 0.0f;
	float reg_opacity_weight = 0.0f;
	int sparse = 1;
};

namespace CudaRasterizer
{
	size_t requiredGeometryStateBytes(size_t Pflat);
	size_t requiredImageStateBytes(int B, int height, int width);
	void drainPairCounts();
	void invalidateBinningCounterReuse();
	void resetRasterizerState();
	void invalidateSortLookbackReuse();
	unsigned int* setPairOverflowReplayEnabled(bool on, cudaStream_t stream);
	void abortPairOverflowReplay() noexcept;
	unsigned int* trainingCapacityFaultWord();
	struct PairOverflow { int64_t call; };
	int64_t checkPairOverflow();
	void clearPairOverflow(cudaStream_t stream);
	bool trainingOverflowed();

	struct GeometryStatisticsView
	{
		const Mean2DConicOpacity* means2D_conic_opacity;
		const uint32_t* visibility_filter_bits;
	};

	GeometryStatisticsView geometryStatisticsView(char* geom_chunk, size_t Pflat);
	const uint32_t* geometryVisibilityWords(char* geom_chunk, size_t Pflat);

	struct BackwardVariant
	{
		int64_t batch;
		bool abs_grad, cov2D;
		auto key() const { return std::tie(batch, abs_grad, cov2D); }
		bool operator==(const BackwardVariant& other) const { return key() == other.key(); }
	};

	void prepareTrainingRoutes(int device, const std::vector<BackwardVariant>& variants);
	void prewarmForward(int views, const LoadScratch& scratch);
	void prewarmBackward(int device, int views, bool abs_grad, bool statistics);
	void prewarmEntropy();
	void setRenderBackground(int device, float red, float green, float blue, bool force_background = false);

	void clearProjectedGrads(int B, int P, const unsigned int* visibility_filter_bits, float* projected_grads,
		float2* dL_dmean2D_abs, bool clear_depth, bool clear_flow, int* entropy_counts, int* entropy_reset,
		float* entropy_reciprocals, cudaStream_t stream, launch_graph::List* record);

	class Rasterizer
	{
	public:
		struct Cameras
		{
			int B;
			const float* viewmatrix;
			const float* campos;
			const float* tan_fovx;
			const float* tan_fovy;
			CameraImageIndices image_indices;
			float depth_scale = 0.0f;
			const float* cx = nullptr;
			const float* cy = nullptr;
			const float* timestamps = nullptr;
			const float* delta_time = nullptr;
			const int* time_camera_ids = nullptr;
		};

		struct GaussianInputs
		{
			int P, D;
			const float* means3D;
			const float* dc;
			const signed char* sh_rest;
			const float* opacities;
			const float* scales;
			const float* rotations;
			float compact_box_mult;
			const float* t_center = nullptr;
			const float* t_scale = nullptr;
			const float* motions = nullptr;
		};

		struct ImageSettings
		{
			int width, height;
			const float* background;
			SpatialBg spatial_bg{};
		};

		template <typename Buffer>
		struct StateBuffers
		{
			Buffer geometry, binning, image, sample;
		};

		using ResizeBuffer = std::function<char*(size_t)>;
		using ResizeBuffers = StateBuffers<ResizeBuffer>;

		struct TileOrder
		{
			uint32_t* cache[kMaxBatchViews];
			uint32_t* target[kMaxBatchViews];
			bool ready[kMaxBatchViews];
			bool stale[kMaxBatchViews];
		};

		struct ForwardResult {
			int sort_capacity;
			int bucket_word;
			int pair_slot;  // Readback sequence, or -1 when absent.
			int render_record;
		};

		static ForwardResult forward(const ResizeBuffers& buffers, const Cameras& cams,
			const GaussianInputs& scene, const ImageSettings& image, __half* out_color, float* cov2D_depth,
			float2* flows2d, const TileOrder& order, int64_t training_sequence, int device,
			cudaStream_t stream, launch_graph::List& pending);

		static void backward(const Cameras& cams, const GaussianInputs& scene, const ImageSettings& image,
			int sort_capacity, int bucket_word, const unsigned int* visibility_filter_bits, StateBuffers<char*> buffers,
			const __half2* out_color, const uint32_t* dL_dpixels_px2, float* dL_dmean2D_conic_color,
			float* dL_dmean2D_abs, float* dL_dopacity, float* dL_ddepth, float2* dL_dflows2d,
			float* freq_cov2D_depth, const float* depth_cov2D_depth, const float2* flows2d,
			const DepthSupervision& depth_sup, const FlowSupervision& flow_sup, float* aux_pix_scratch,
			float* aux_bucket_scratch, int pair_slot,
			const ShAdamState& sh, const AdamStep& step, const Temporal4DArgs& temporal,
			uint32_t freq_transmittance_gate, int device, cudaStream_t stream, launch_graph::List* record);

		template <FORWARD::Variant VARIANT>
		static void fillBackground(int width, int height, const float* background, void* out_color, cudaStream_t stream);

		template <FORWARD::Variant VARIANT>
		static void forwardRender(const ResizeBuffers& buffers, const Cameras& cams,
			const GaussianInputs& scene, const ImageSettings& image, void* out_color,
			int device, cudaStream_t stream);

		static void forwardRenderDepth(const ResizeBuffers& buffers, const Cameras& cams,
			const GaussianInputs& scene, const ImageSettings& image, void* out_color, float* out_depth,
			float* cov2D_depth, int device, cudaStream_t stream);

		static void forwardRenderFlow(const ResizeBuffers& buffers, const Cameras& cams,
			const GaussianInputs& scene, const ImageSettings& image, void* out_color, float* out_flow,
			float2* flows2d, int device, cudaStream_t stream);

		static void forwardRenderAll(const ResizeBuffers& buffers, const Cameras& cams,
			const GaussianInputs& scene, const ImageSettings& image, void* out_color, float* out_alpha,
			float* out_depth, float* out_flow, float* cov2D_depth, float2* flows2d,
			int device, cudaStream_t stream);

		// Draws once and returns its pair slot (-1: none); a slot that renderOverflowed reports needs forwardRender.
		static int forwardRenderDeferred(const ResizeBuffers& buffers, const Cameras& cams, const GaussianInputs& scene,
			const ImageSettings& image, void* out_color, int device, cudaStream_t stream);
		static bool renderOverflowed(int slot);
	};
}
