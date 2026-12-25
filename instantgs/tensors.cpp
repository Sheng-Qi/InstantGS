#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include "common/cuda.h"
#include "common/launch_graph.h"
#include "rasterizer/buffers.h"
#include "rasterizer/rasterizer.h"
#include "tensors.h"
#include "scene.h"
#include "training/camera_pose.h"
#include "training/color_transform.h"
#include "training/execution.h"
#include "training/optimizer.h"


namespace
{
constexpr double kScratchHeadroom = 0.125;

template <typename Entry>
Entry driverEntry(const char* name)
{
	static void* const driver = dlopen("libcuda.so.1", RTLD_NOW);
	void* const entry = driver ? dlsym(driver, name) : nullptr;
	TORCH_CHECK(entry != nullptr, name, ": ", dlerror());
	return reinterpret_cast<Entry>(entry);
}
#define DRIVER(name) driverEntry<decltype(&name)>(#name)

const char* driverErrorString(const CUresult result)
{
	const char* text = "unknown error";
	DRIVER(cuGetErrorString)(result, &text);
	return text;
}

void driverCheck(const CUresult result, const char* operation)
{
	TORCH_CHECK(result == CUDA_SUCCESS, operation, ": ", driverErrorString(result));
}

struct DeviceRange
{
	struct Handle { size_t bytes; CUmemGenericAllocationHandle handle; };
	CUdeviceptr base = 0;
	size_t reserved = 0, mapped = 0, granularity = 0;
	CUmemAllocationProp prop = {};
	std::vector<Handle> handles;
	decltype(&cuMemUnmap) unmap = DRIVER(cuMemUnmap);
	decltype(&cuMemRelease) release = DRIVER(cuMemRelease);
	decltype(&cuMemAddressFree) address_free = DRIVER(cuMemAddressFree);
};
size_t g_device_range_bytes = 0;

DeviceRange* reserveDeviceRange(const int device)
{
	auto range = std::make_unique<DeviceRange>();
	range->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
	range->prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
	static const auto granularity = DRIVER(cuMemGetAllocationGranularity);
	driverCheck(granularity(&range->granularity, &range->prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
		"cuMemGetAllocationGranularity");
	size_t free_bytes = 0, total_bytes = 0;
	C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
	range->reserved = (total_bytes + range->granularity - 1) / range->granularity * range->granularity;
	static const auto reserve = DRIVER(cuMemAddressReserve);
	driverCheck(reserve(&range->base, range->reserved, 0, 0, 0), "cuMemAddressReserve");
	return range.release();
}

void mapDeviceRange(DeviceRange& range, const size_t bytes, const char* field)
{
	if (bytes <= range.mapped)
		return;
	const size_t handle_bytes = (bytes - range.mapped + range.granularity - 1) / range.granularity * range.granularity;
	TORCH_CHECK(range.mapped + handle_bytes <= range.reserved, "state buffer ", field, " must be at most ",
		range.reserved, " bytes, got ", bytes);
	static const auto create = DRIVER(cuMemCreate);
	static const auto map = DRIVER(cuMemMap);
	static const auto set_access = DRIVER(cuMemSetAccess);
	if (range.handles.size() == range.handles.capacity())
		range.handles.reserve(2 * range.handles.size() + 1);
	CUmemGenericAllocationHandle handle = 0;
	CUresult created = create(&handle, handle_bytes, &range.prop, 0);
	if (created == CUDA_ERROR_OUT_OF_MEMORY)
	{
		c10::cuda::CUDACachingAllocator::emptyCache();
		created = create(&handle, handle_bytes, &range.prop, 0);
	}
	TORCH_CHECK(created == CUDA_SUCCESS, "cuMemCreate of ", handle_bytes, " bytes for state buffer ", field, ": ",
		driverErrorString(created));
	const CUdeviceptr at = range.base + range.mapped;
	const CUresult mapped = map(at, handle_bytes, 0, handle, 0);
	if (mapped != CUDA_SUCCESS)
	{
		range.release(handle);
		driverCheck(mapped, "cuMemMap");
	}
	const CUmemAccessDesc access = {range.prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
	const CUresult accessible = set_access(at, handle_bytes, &access, 1);
	if (accessible != CUDA_SUCCESS)
	{
		range.unmap(at, handle_bytes);
		range.release(handle);
		driverCheck(accessible, "cuMemSetAccess");
	}
	range.handles.push_back({handle_bytes, handle});
	range.mapped += handle_bytes;
	g_device_range_bytes += handle_bytes;
}

void releaseDeviceRange(void* context) noexcept
{
	DeviceRange* const range = static_cast<DeviceRange*>(context);
	cudaDeviceSynchronize();
	CUdeviceptr at = range->base;
	for (const DeviceRange::Handle& handle : range->handles)
	{
		range->unmap(at, handle.bytes);
		range->release(handle.handle);
		at += handle.bytes;
	}
	range->address_free(range->base, range->reserved);
	g_device_range_bytes -= range->mapped;
	delete range;
}

void growInPlace(at::Tensor& t, const size_t n, const char* field)
{
	DeviceRange* range = t.storage().data_ptr().cast_context<DeviceRange>(&releaseDeviceRange);
	const int64_t size = (int64_t)n, none = 0;
	if (range == nullptr)
	{
		range = reserveDeviceRange((int)t.get_device());
		t.set_(c10::Storage(c10::Storage::use_byte_size_t(), 0,
			at::DataPtr(reinterpret_cast<void*>(range->base), range, &releaseDeviceRange, t.device())),
			0, at::IntArrayRef(&none, 1));
	}
	const size_t bytes = n * t.element_size();
	mapDeviceRange(*range, bytes, field);
	t.storage().set_nbytes(bytes);
	t.set_(t.storage(), 0, at::IntArrayRef(&size, 1));
}

void ensureScratch(at::Tensor& t, size_t N, const char* field)
{
	if ((size_t)t.numel() < N)
		growInPlace(t, N + (size_t)((double)N * kScratchHeadroom), field);
}

CudaRasterizer::Rasterizer::ResizeBuffer resizeFunctional(at::Tensor& t, const char* field)
{
	return [&t, field](size_t N) {
		ensureScratch(t, N, field);
		return reinterpret_cast<char*>(t.data_ptr());
	};
}

at::Tensor bufferPrefix(at::Tensor& t, const int64_t n, const char* field)
{
	ensureScratch(t, (size_t)n, field);
	return t.narrow(0, 0, n);
}

void recordProjectedGradClear(launch_graph::List* list, int B, int P, const unsigned int* visibility_filter_bits,
	float* projected_grads, float* absolute, bool clear_depth, bool clear_flow, const AdamBinding& bound,
	Optimizer& optimizer, cudaStream_t stream)
{
	float2* const dL_dmeans2D_abs = reinterpret_cast<float2*>(absolute);
	int* const entropy_counts = bound.entropy_counts;
	int* const entropy_reset =
		entropy_counts != nullptr ? optimizer.entropyCountsSlot(1 - bound.entropy_slot) : nullptr;
	CudaRasterizer::clearProjectedGrads(B, P, visibility_filter_bits, projected_grads, dL_dmeans2D_abs, clear_depth,
		clear_flow, entropy_counts, entropy_reset, bound.entropy_reciprocals, stream, list);
	if (entropy_reset != nullptr)
		optimizer.entropy_last_slot = bound.entropy_slot;
}
}

void ReserveStateBufferCUDA(at::Tensor& buffer, const int64_t n, const char* field)
{
	if (buffer.numel() < n)
		growInPlace(buffer, (size_t)n, field);
}

int64_t StateBufferBytesCUDA()
{
	return (int64_t)g_device_range_bytes;
}

namespace
{

const STORAGE::ShRestValue* shRestPtr(const at::Tensor& tensor)
{
	return tensor.numel() == 0 ? nullptr : static_cast<const STORAGE::ShRestValue*>(tensor.data_ptr());
}

CameraImageIndices cameraImageIndices(const std::vector<int64_t>& image_indices)
{
	CameraImageIndices indices{};
	for (size_t v = 0; v < image_indices.size(); ++v)
		indices.index[v] = (int)image_indices[v];
	return indices;
}

CudaRasterizer::Rasterizer::ResizeBuffers forwardBuffers(at::Tensor& geom, at::Tensor& binning,
	at::Tensor& image, at::Tensor& sample)
{
	if (binning.numel() == 0)
		CudaRasterizer::invalidateBinningCounterReuse();
	return {resizeFunctional(geom, "geometry"), resizeFunctional(binning, "binning"),
		resizeFunctional(image, "image"), resizeFunctional(sample, "samples")};
}

CudaRasterizer::Rasterizer::GaussianInputs gaussianInputs(int points, int degree, const at::Tensor& means3D,
	const at::Tensor& dc, const at::Tensor& sh_rest, const at::Tensor& opacity,
	const at::Tensor& scales, const at::Tensor& rotations, float compact_box_mult)
{
	return {points, degree, means3D.data_ptr<STORAGE::Parameter>(),
		dc.data_ptr<STORAGE::Parameter>(),
		shRestPtr(sh_rest), opacity.data_ptr<STORAGE::Parameter>(), scales.data_ptr<STORAGE::Parameter>(),
		rotations.data_ptr<STORAGE::Parameter>(), compact_box_mult};
}

CudaRasterizer::Rasterizer::TileOrder tileOrder(const std::vector<at::Tensor>& tile_caches,
	const TileCacheStates& tile_cache_states, const int64_t tiles_per_camera, const bool replay)
{
	CudaRasterizer::Rasterizer::TileOrder order{};
	for (size_t cam = 0; cam < tile_caches.size(); ++cam)
	{
		const at::Tensor& cache = tile_caches[cam];
		const int64_t saved = tile_cache_states.entries[cam];
		const int64_t encoded_order = replay && tileOrderKind(saved) != kTileOrderReady ? tileOrderSlot(saved) : saved;
		const int64_t kind = tileOrderKind(encoded_order);
		uint32_t* const slots = reinterpret_cast<uint32_t*>(cache.data_ptr<int>());
		uint32_t* const current = slots + tileOrderSlot(encoded_order) * tiles_per_camera;
		order.target[cam] = slots + tileOrderTargetSlot(encoded_order) * tiles_per_camera;
		order.cache[cam] = kind == kTileOrderNone ? order.target[cam] : current;
		order.ready[cam] = kind == kTileOrderReady;
		order.stale[cam] = kind == kTileOrderStale;
	}
	return order;
}

const uint32_t* imageStateNContrib(const at::Tensor& imgBuffer, int B, int H, int W)
{
	const size_t words = CudaRasterizer::contributorWords(B, W, H);
	const int total_tiles = B * horizontalTiles(W) * verticalTiles(H);
	auto cursor = reinterpret_cast<std::uintptr_t>(imgBuffer.data_ptr());
	auto imgState = CudaRasterizer::ImageState::fromChunk(cursor, words, total_tiles, B == 1);
	return imgState.n_contrib;
}

CameraPoseArgs buildCameraPoseArgs(const TrainingSceneArgs& s, const TrainingDrawArgs* d, const Optimizer* optimizer)
{
	CameraPoseArgs a{};
	if (s.num_pose_cameras <= 0 || !s.delta_rot.defined() || s.delta_rot.numel() == 0)
		return a;
	a.num_cameras = s.num_pose_cameras;
	a.num_views = s.stacked_views.defined() ? static_cast<int>(s.stacked_views.size(0)) : 0;
	a.init_R0 = s.pose_R0.data_ptr<float>();
	a.init_T0 = s.pose_T0.data_ptr<float>();
	a.delta_rot = s.delta_rot.data_ptr<float>();
	a.delta_trans = s.delta_trans.data_ptr<float>();
	a.delta_rot_m1 = s.delta_rot_m1.data_ptr<float>();
	a.delta_rot_v2 = s.delta_rot_v2.data_ptr<float>();
	a.delta_trans_m1 = s.delta_trans_m1.data_ptr<float>();
	a.delta_trans_v2 = s.delta_trans_v2.data_ptr<float>();
	a.pose_steps = s.pose_steps.defined() ? s.pose_steps.data_ptr<int>() : nullptr;
	a.pose_grad = s.pose_grad.data_ptr<float>();
	a.stacked_views = s.stacked_views.defined() ? s.stacked_views.data_ptr<float>() : nullptr;
	a.stacked_centers = s.stacked_centers.defined() ? s.stacked_centers.data_ptr<float>() : nullptr;
	a.view_to_pose_cam = s.view_to_pose_cam.defined() ? s.view_to_pose_cam.data_ptr<int>() : nullptr;
	a.rot_lr = s.cam_rot_lr;
	a.trans_lr = s.cam_trans_lr;
	a.rot_reg_weight = s.cam_rot_reg;
	a.trans_reg_weight = s.cam_trans_reg;
	if (d != nullptr)
	{
		const int B = static_cast<int>(d->tan_fovx.size());
		for (int v = 0; v < B && v < (int)d->pose_camera_ids.size(); ++v)
			a.batch_pose_ids[v] = d->pose_camera_ids[v];
	}
	if (optimizer != nullptr)
	{
		const double step_idx = static_cast<double>(std::max<unsigned int>(optimizer->step.adam_step, 1u));
		const double frac = std::min(1.0, std::max(0.0, step_idx / static_cast<double>(std::max(s.total_iterations, 1))));
		a.rot_lr = s.cam_rot_lr * static_cast<float>(std::pow(static_cast<double>(s.cam_rot_lr_decay), frac));
		a.trans_lr = s.cam_trans_lr * static_cast<float>(std::pow(static_cast<double>(s.cam_trans_lr_decay), frac));
		// Use standard smooth Adam betas (0.9, 0.999) for 6-DoF camera pose (matches PyTorch opt_camera).
		a.beta1 = 0.9f;
		a.beta2 = 0.999f;
		a.eps = s.eps;
		a.inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(a.beta1), step_idx)));
		a.inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(a.beta2), step_idx)));
	}
	return a;
}

ColorTransformArgs buildColorTransformArgs(const TrainingSceneArgs& s, const TrainingDrawArgs& d, const Optimizer& optimizer)
{
	ColorTransformArgs a{};
	if (s.color_tf_mode <= 0 || !s.color_tf_params.defined() || s.color_tf_params.numel() == 0)
		return a;
	const int B = static_cast<int>(d.tan_fovx.size());
	const double step_idx = static_cast<double>(std::max<unsigned int>(optimizer.step.adam_step, 1u));
	a.mode = static_cast<ColorTransformMode>(s.color_tf_mode);
	a.num_cameras = s.num_color_cameras;
	a.grid_W = s.color_tf_grid_w;
	a.grid_Y = s.color_tf_grid_y;
	a.grid_X = s.color_tf_grid_x;
	a.params = s.color_tf_params.data_ptr<float>();
	a.grad = s.color_tf_grad.data_ptr<float>();
	a.m1 = s.color_tf_m1.data_ptr<float>();
	a.v2 = s.color_tf_v2.data_ptr<float>();
	a.lr = s.color_tf_lr;
	a.tv_weight = s.color_tf_tv_weight;
	a.beta1 = s.beta1;
	a.beta2 = s.beta2;
	a.eps = s.eps;
	a.inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(s.beta1), step_idx)));
	a.inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(s.beta2), step_idx)));
	a.use_alpha = s.color_tf_use_alpha;
	a.use_rendered_alpha = s.use_spatial_bg;
	for (int v = 0; v < B; ++v)
	{
		a.camera_ids[v] = v < (int)d.color_camera_ids.size() ? d.color_camera_ids[v] : -1;
		a.valid_h[v] = v < (int)d.valid_heights.size() ? d.valid_heights[v] : d.image_height;
		a.valid_w[v] = v < (int)d.valid_widths.size() ? d.valid_widths[v] : d.image_width;
		if (v < (int)d.fg_masks.size() && d.fg_masks[v].defined() && d.fg_masks[v].numel() > 0)
			a.fg_mask[v] = d.fg_masks[v].data_ptr<uint8_t>();
	}
	return a;
}

BgGridArgs buildBgGridArgs(const TrainingSceneArgs& s, const TrainingDrawArgs& d, float* bg_f32_base,
	int H, int W, const Optimizer* optimizer)
{
	BgGridArgs a{};
	if (!s.bg_grid_enabled || !s.bg_grid_params.defined() || s.bg_grid_params.numel() == 0 || bg_f32_base == nullptr)
		return a;
	const int B = static_cast<int>(d.tan_fovx.size());
	bool any_bg = false;
	const size_t view_floats = (size_t)3u * (size_t)H * (size_t)W;
	for (int v = 0; v < B && v < (int)d.bg_images.size(); ++v)
	{
		if (d.bg_images[v].defined() && d.bg_images[v].numel() > 0)
		{
			a.bg_u8[v] = d.bg_images[v].data_ptr<uint8_t>();
			a.bg_f32[v] = bg_f32_base + (size_t)v * view_floats;
			any_bg = true;
		}
		if (v < (int)d.bg_trusted_masks.size() && d.bg_trusted_masks[v].defined() && d.bg_trusted_masks[v].numel() > 0)
			a.trusted_mask[v] = d.bg_trusted_masks[v].data_ptr<uint8_t>();
		a.camera_ids[v] = v < (int)d.color_camera_ids.size() ? d.color_camera_ids[v] : -1;
		a.valid_h[v] = v < (int)d.valid_heights.size() ? d.valid_heights[v] : H;
		a.valid_w[v] = v < (int)d.valid_widths.size() ? d.valid_widths[v] : W;
	}
	if (!any_bg)
		return a;
	a.enabled = true;
	a.num_cameras = s.num_color_cameras;
	a.grid_W = s.bg_grid_w;
	a.grid_Y = s.bg_grid_y;
	a.grid_X = s.bg_grid_x;
	a.params = s.bg_grid_params.data_ptr<float>();
	a.grad = s.bg_grid_grad.data_ptr<float>();
	a.m1 = s.bg_grid_m1.data_ptr<float>();
	a.v2 = s.bg_grid_v2.data_ptr<float>();
	a.lr = s.bg_grid_lr;
	a.tv_weight = s.bg_grid_tv_weight;
	if (optimizer != nullptr)
	{
		const double step_idx = static_cast<double>(std::max<unsigned int>(optimizer->step.adam_step, 1u));
		a.beta1 = s.beta1;
		a.beta2 = s.beta2;
		a.eps = s.eps;
		a.inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(s.beta1), step_idx)));
		a.inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(s.beta2), step_idx)));
	}
	return a;
}

SpatialBg buildSpatialBg(const TrainingDrawArgs& d, int B, float* bg_f32_base, int H, int W)
{
	SpatialBg spatial_bg{};
	const size_t view_floats = (size_t)3u * (size_t)H * (size_t)W;
	for (int v = 0; v < B; ++v)
	{
		if (v < (int)d.bg_images.size() && d.bg_images[v].defined() && d.bg_images[v].numel() > 0)
		{
			spatial_bg.ptr[v] = d.bg_images[v].data_ptr<uint8_t>();
			if (bg_f32_base != nullptr)
				spatial_bg.bg_f32[v] = bg_f32_base + (size_t)v * view_floats;
		}
		if (d.bg_colors.size() >= (size_t)(v + 1) * 3u && d.bg_colors[v * 3] >= 0.0f)
		{
			spatial_bg.use_solid[v] = true;
			spatial_bg.solid_rgb[v][0] = d.bg_colors[v * 3 + 0];
			spatial_bg.solid_rgb[v][1] = d.bg_colors[v * 3 + 1];
			spatial_bg.solid_rgb[v][2] = d.bg_colors[v * 3 + 2];
		}
	}
	return spatial_bg;
}

SpatialBg buildSingleCameraSpatialBg(const instantgs::Camera& camera)
{
	SpatialBg spatial_bg{};
	if (camera.bg_image.defined() && camera.bg_image.numel() > 0)
		spatial_bg.ptr[0] = camera.bg_image.data_ptr<uint8_t>();
	if (camera.bg_color[0] >= 0.0f)
	{
		spatial_bg.use_solid[0] = true;
		spatial_bg.solid_rgb[0][0] = camera.bg_color[0];
		spatial_bg.solid_rgb[0][1] = camera.bg_color[1];
		spatial_bg.solid_rgb[0][2] = camera.bg_color[2];
	}
	return spatial_bg;
}

}

TrainingForwardResult trainingForward(Execution& execution, TrainingCall& call, const bool replay)
{
	TrainingSceneArgs& s = *call.scene;
	const TrainingDrawArgs& d = *call.draw;
	launchPendingIteration(execution);
	const int B = static_cast<int>(d.tan_fovx.size());
	const int P = s.means3D.size(0);
	const int H = d.image_height;
	const int W = d.image_width;
	const CameraImageIndices image_indices = cameraImageIndices(d.image_indices);
	bool has_depth = d.depth_weight > 0.0f;
	if (has_depth)
	{
		has_depth = false;
		for (int v = 0; v < B && v < (int)d.depth_images.size(); ++v)
			if (d.depth_images[v].defined() && d.depth_images[v].numel() > 0)
				has_depth = true;
	}
	bool has_flow = d.flow_weight > 0.0f && s.motions.defined() && s.motions.numel() > 0;
	if (has_flow)
	{
		has_flow = false;
		for (int v = 0; v < B && v < (int)d.flow_images.size(); ++v)
			if (d.flow_images[v].defined() && d.flow_images[v].numel() > 0)
				has_flow = true;
	}
	auto projected_grads = bufferPrefix(s.projectedGradBuffer,
		(int64_t)projected_grads::atomicFloats(B, P, has_depth, has_flow), "projected gradients");

	const at::Tensor& out_color = d.color_buffer;
	at::Tensor cov2D_depth;
	if (d.freq_statistics || has_depth)
		cov2D_depth = bufferPrefix(s.cov2D_depth_buffer, (int64_t)B * P * kCov2DDepthFloats, "covariance and depth")
			.view({B, P, kCov2DDepthFloats});
	at::Tensor flows2d;
	if (has_flow)
		flows2d = bufferPrefix(s.flow2d_buffer, (int64_t)B * P * 2, "projected flows").view({B, P, 2});

	using CudaRasterizer::Rasterizer;
	const auto buffers = forwardBuffers(s.geomBuffer, s.binningBuffer, s.imgBuffer, s.sampleBuffer);

	const auto order = tileOrder(d.tile_caches, call.tile_cache_states, horizontalTiles(W) * verticalTiles(H), replay);
	const float* const delta_time_ptr = (s.delta_time.defined() && s.delta_time.numel() > 0)
		? s.delta_time.data_ptr<float>() : nullptr;
	const Rasterizer::Cameras cams = {
		B, d.viewmatrix.data_ptr<float>(), d.campos.data_ptr<float>(), d.tan_fovx.data(), d.tan_fovy.data(),
		image_indices, execution.depth_scale,
		d.cx.empty() ? nullptr : d.cx.data(),
		d.cy.empty() ? nullptr : d.cy.data(),
		d.timestamps.empty() ? nullptr : d.timestamps.data(),
		delta_time_ptr,
		d.time_camera_ids.empty() ? nullptr : d.time_camera_ids.data()};
	auto scene = gaussianInputs(P, d.degree, s.means3D, s.dc, s.sh_rest, s.opacity,
		s.scales, s.rotations, s.compact_box_mult);
	if (s.t_center.defined() && s.t_center.numel() > 0)
	{
		scene.t_center = s.t_center.data_ptr<STORAGE::Parameter>();
		scene.t_scale = s.t_scale.data_ptr<STORAGE::Parameter>();
		scene.motions = s.motions.data_ptr<STORAGE::Parameter>();
	}
	const cudaStream_t cur_stream = c10::cuda::getCurrentCUDAStream().stream();
	const auto pose_fwd = buildCameraPoseArgs(s, &d, nullptr);
	if (pose_fwd.enabled())
		CAMERA_POSE::updateStackedViews(pose_fwd, cur_stream, nullptr);

	float* bg_f32_ptr = nullptr;
	if (s.bg_grid_enabled)
	{
		bool has_bg_img = false;
		for (int v = 0; v < B && v < (int)d.bg_images.size(); ++v)
			if (d.bg_images[v].defined() && d.bg_images[v].numel() > 0)
				has_bg_img = true;
		if (has_bg_img)
		{
			auto bg_f32 = bufferPrefix(s.bg_f32_buffer, (int64_t)B * 3 * H * W, "bg f32");
			bg_f32_ptr = bg_f32.data_ptr<float>();
			const auto bg_args = buildBgGridArgs(s, d, bg_f32_ptr, H, W, nullptr);
			COLOR_TRANSFORM::bgGridForward(B, H, W, bg_args, cur_stream, nullptr);
		}
	}

	const SpatialBg spatial_bg = buildSpatialBg(d, B, bg_f32_ptr, H, W);
	const Rasterizer::ImageSettings image{W, H, s.background.data_ptr<float>(), spatial_bg};
	const auto result = Rasterizer::forward(
		buffers, cams, scene, image, reinterpret_cast<__half*>(out_color.data_ptr()),
		cov2D_depth.defined() ? cov2D_depth.data_ptr<float>() : nullptr,
		flows2d.defined() ? reinterpret_cast<float2*>(flows2d.data_ptr<float>()) : nullptr,
		order, call.sequence,
		s.means3D.get_device(), cur_stream, execution.list);
	if (execution.list.count > 0)
		markForwardPending(execution, B, {&s.background, &s.means3D, &s.opacity, &s.scales, &s.rotations, &d.viewmatrix,
			&d.campos, &s.dc, &s.sh_rest, &out_color, &cov2D_depth, &flows2d, &s.geomBuffer, &s.binningBuffer,
			&s.imgBuffer, &s.sampleBuffer, &projected_grads, &s.bg_f32_buffer}, d.tile_caches);
	return {{s, d, image_indices, std::move(cov2D_depth), std::move(flows2d), result.sort_capacity, result.bucket_word,
		result.pair_slot, result.render_record}, std::move(projected_grads)};
}

namespace
{
void joinBackwardGraph(launch_graph::List& chain, const int render_record, const int clear_record, const int clear_end)
{
	const bool clear_beside_loss = clear_record >= 2;
	if (clear_beside_loss)
	{
		chain.setDependencies(clear_record, launch_graph::recordBit(render_record));
		for (int k = clear_record; k < clear_end; ++k)
			chain.markBackground(k);
		chain.recs[clear_end].deps = 0u;
	}
	joinAfter(chain, clear_record);
	if (clear_beside_loss)
		chain.recs[clear_end].deps |= launch_graph::recordBit(clear_end - 1);
}
}

TrainingForwardStatistics geometryStatistics(const at::Tensor& geomBuffer, const at::Tensor& cov2D_depth, int B, int P)
{
	char* const base = reinterpret_cast<char*>(geomBuffer.data_ptr());
	const auto geom = CudaRasterizer::geometryStatisticsView(base, (size_t)B * P);
	const auto plane = [&](const void* p, const int64_t bytes) {
		return geomBuffer.narrow(0, reinterpret_cast<const char*>(p) - base, bytes);
	};
	const int64_t words = visibilityWords<int64_t>(P);
	const at::Tensor means2D_conic_opacity = plane(geom.means2D_conic_opacity,
		(int64_t)B * P * sizeof(Mean2DConicOpacity)).view(at::kFloat);
	const at::Tensor visibility_filter_bits = plane(geom.visibility_filter_bits, B * words * 4)
		.view(at::kInt).view({B, words});
	return {cov2D_depth, means2D_conic_opacity, visibility_filter_bits};
}

at::Tensor projectedGradTensor(const at::Tensor& projected_grads, int64_t views, int64_t points)
{
	constexpr int64_t width = projected_grads::kRecordFloats;
	return projected_grads.as_strided({views, points, width}, {points * width, width, 1});
}

void backwardAndApplyAdam(Execution& execution, const ForwardContext& c, const at::Tensor& projected_grad_tensor,
	const at::Tensor& raster_gradient, Optimizer& optimizer)
{
	launch_graph::List& chain = execution.list;
	const TrainingSceneArgs& s = c.scene;
	const TrainingDrawArgs& d = c.draw;
	const CameraImageIndices& image_indices = c.image_indices;
	const int B = static_cast<int>(d.tan_fovx.size());
	const int P = (int)s.means3D.size(0);
	const int H = d.image_height;
	const int W = d.image_width;

	const bool graph = backwardJoinsPendingForward(execution, B);
	if (!graph)
	{
		launchPendingIteration(execution);
		launchRemainingLoss(execution);
	}

	DepthSupervision depth_sup{};
	depth_sup.weight = d.depth_weight;
	for (int v = 0; v < B && v < (int)d.depth_images.size(); ++v)
	{
		if (d.depth_images[v].defined() && d.depth_images[v].numel() > 0)
			depth_sup.gt_depth[v] = d.depth_images[v].data_ptr<float>();
		depth_sup.valid_h[v] = v < (int)d.valid_heights.size() ? d.valid_heights[v] : H;
		depth_sup.valid_w[v] = v < (int)d.valid_widths.size() ? d.valid_widths[v] : W;
	}
	const bool has_depth = depth_sup.enabled();

	FlowSupervision flow_sup{};
	flow_sup.weight = (s.motions.defined() && s.motions.numel() > 0) ? d.flow_weight : 0.0f;
	for (int v = 0; v < B && v < (int)d.flow_images.size(); ++v)
	{
		if (d.flow_images[v].defined() && d.flow_images[v].numel() > 0)
			flow_sup.gt_flow[v] = d.flow_images[v].data_ptr<float>();
		flow_sup.valid_h[v] = v < (int)d.valid_heights.size() ? d.valid_heights[v] : H;
		flow_sup.valid_w[v] = v < (int)d.valid_widths.size() ? d.valid_widths[v] : W;
	}
	const bool has_flow = flow_sup.enabled() && c.flows2d.defined();

	float* const projected_grads = projected_grad_tensor.data_ptr<float>();
	float* const dL_dmeans2D_abs = d.abs_grad ? projected_grads + projected_grads::absOffset(B, P) : nullptr;
	float* const dL_dopacity = projected_grads + projected_grads::opacityOffset(B, P);
	float* const dL_ddepth = has_depth ? projected_grads + projected_grads::depthOffset(B, P) : nullptr;
	float2* const dL_dflows2d = has_flow
		? reinterpret_cast<float2*>(projected_grads + projected_grads::flowOffset(B, P, has_depth)) : nullptr;

	const unsigned int* const visibility_filter_bits = CudaRasterizer::geometryVisibilityWords(
		reinterpret_cast<char*>(s.geomBuffer.data_ptr()), (size_t)B * P);
	const cudaStream_t stream = graph ? nullptr : c10::cuda::getCurrentCUDAStream().stream();
	const int clear_record = chain.count;
	recordProjectedGradClear(graph ? &chain : nullptr, B, P, visibility_filter_bits, projected_grads, dL_dmeans2D_abs,
		has_depth, has_flow, optimizer.binding, optimizer, stream);
	const int clear_end = chain.count;

	// Native ColorTransform (CameraColorTransform / BilateralGrid) & Background BilateralGrid backward + Adam
	const uint32_t* const n_contrib_ptr = imageStateNContrib(s.imgBuffer, B, H, W);
	const auto ctf_args = buildColorTransformArgs(s, d, optimizer);
	if (ctf_args.mode != ColorTransformMode::kNone)
	{
		COLOR_TRANSFORM::backwardAndStep(B, H, W, reinterpret_cast<const __half2*>(d.color_buffer.data_ptr()),
			n_contrib_ptr, reinterpret_cast<__half2*>(const_cast<void*>(raster_gradient.data_ptr())),
			ctf_args, stream, graph ? &chain : nullptr);
	}

	float* bg_f32_ptr = nullptr;
	if (s.bg_grid_enabled && s.bg_f32_buffer.defined() && s.bg_f32_buffer.numel() >= (int64_t)B * 3 * H * W)
	{
		bg_f32_ptr = s.bg_f32_buffer.data_ptr<float>();
		const auto bg_args = buildBgGridArgs(s, d, bg_f32_ptr, H, W, &optimizer);
		if (bg_args.enabled)
		{
			COLOR_TRANSFORM::bgGridBackwardAndStep(B, H, W, n_contrib_ptr,
				reinterpret_cast<const __half2*>(raster_gradient.data_ptr()),
				bg_args, stream, graph ? &chain : nullptr);
		}
	}

	const float* const delta_time_ptr = (s.delta_time.defined() && s.delta_time.numel() > 0)
		? s.delta_time.data_ptr<float>() : nullptr;
	const CudaRasterizer::Rasterizer::Cameras cams = {
		B, d.viewmatrix.data_ptr<float>(), d.campos.data_ptr<float>(), d.tan_fovx.data(), d.tan_fovy.data(),
			image_indices, 0.0f,
			d.cx.empty() ? nullptr : d.cx.data(),
			d.cy.empty() ? nullptr : d.cy.data(),
			d.timestamps.empty() ? nullptr : d.timestamps.data(),
			delta_time_ptr,
			d.time_camera_ids.empty() ? nullptr : d.time_camera_ids.data()};
	using CudaRasterizer::Rasterizer;
	Rasterizer::GaussianInputs scene{};
	scene.P = P;
	scene.D = d.degree;
	scene.means3D = s.means3D.data_ptr<STORAGE::Parameter>();
	scene.sh_rest = shRestPtr(s.sh_rest);
	scene.scales = s.scales.data_ptr<STORAGE::Parameter>();
	scene.rotations = s.rotations.data_ptr<STORAGE::Parameter>();
	const SpatialBg spatial_bg = buildSpatialBg(d, B, bg_f32_ptr, H, W);
	const Rasterizer::ImageSettings image{W, H, nullptr, spatial_bg};
	Temporal4DArgs temporal{};
	temporal.reg_opacity_weight = s.reg_opacity_weight;
	if (s.t_center.defined() && s.t_center.numel() > 0)
	{
		temporal.t_center = s.t_center.data_ptr<float>();
		temporal.t_scale = s.t_scale.data_ptr<float>();
		temporal.motions = s.motions.data_ptr<float>();
		temporal.t_center_m1 = s.t_center_m1.data_ptr<float>();
		temporal.t_center_v2 = s.t_center_v2.data_ptr<float>();
		temporal.t_scale_m1 = s.t_scale_m1.data_ptr<float>();
		temporal.t_scale_v2 = s.t_scale_v2.data_ptr<float>();
		temporal.motions_m1 = s.motions_m1.data_ptr<float>();
		temporal.motions_v2 = s.motions_v2.data_ptr<float>();
		for (int v = 0; v < B && v < (int)d.timestamps.size(); ++v)
			temporal.timestamps[v] = d.timestamps[v];
		const double step_idx = static_cast<double>(std::max<unsigned int>(optimizer.step.adam_step, 1u));
		temporal.beta1 = s.beta1;
		temporal.beta2 = s.beta2;
		temporal.eps = s.eps;
		temporal.inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(s.beta1), step_idx)));
		temporal.inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(s.beta2), step_idx)));
		temporal.t_center_lr = s.t_center_lr;
		temporal.t_scale_lr = s.t_scale_lr;
		temporal.motion_lr = s.motion_lr;
		temporal.t_scale_min = s.t_scale_min;
		temporal.t_scale_weight = s.t_scale_weight;
		temporal.sparse = optimizer.step.sparse;
		if (s.delta_time.defined() && s.delta_time.numel() > 0 && s.delta_time_lr > 0.0f)
		{
			temporal.delta_time = s.delta_time.data_ptr<float>();
			temporal.delta_time_m1 = s.delta_time_m1.data_ptr<float>();
			temporal.delta_time_v2 = s.delta_time_v2.data_ptr<float>();
			temporal.delta_time_grad = s.delta_time_grad.data_ptr<float>();
			temporal.num_time_cameras = (int)s.delta_time.numel();
			temporal.delta_time_lr = s.delta_time_lr;
			temporal.time_reg_weight = s.time_reg_weight;
			for (int v = 0; v < B && v < (int)d.time_camera_ids.size(); ++v)
				temporal.time_camera_ids[v] = d.time_camera_ids[v];
		}
	}
	const auto pose_args = buildCameraPoseArgs(s, &d, &optimizer);
	if (pose_args.enabled())
	{
		temporal.pose_grad = pose_args.pose_grad;
		for (int v = 0; v < B; ++v)
			temporal.pose_camera_ids[v] = pose_args.batch_pose_ids[v];
	}

	float* aux_pix_ptr = nullptr;
	float* aux_bucket_ptr = nullptr;
	if (has_depth || has_flow)
	{
		const unsigned int bucket_cap = static_cast<unsigned int>(c.bucket_word) >> FORWARD::kBucketShiftBits;
		const int64_t pix_stride = 1 + (has_depth ? 2 : 0) + (has_flow ? 4 : 0);
		const int64_t bkt_stride = 1 + (has_depth ? 1 : 0) + (has_flow ? 2 : 0);
		auto& s_mut = const_cast<TrainingSceneArgs&>(s);
		auto aux_pix = bufferPrefix(s_mut.aux_pix_buffer, (int64_t)B * H * W * pix_stride, "aux pix");
		auto aux_bkt = bufferPrefix(s_mut.aux_bucket_buffer, (int64_t)bucket_cap * bkt_stride * BLOCK_SIZE, "aux bucket");
		aux_pix_ptr = aux_pix.data_ptr<float>();
		aux_bucket_ptr = aux_bkt.data_ptr<float>();
	}

	const Rasterizer::StateBuffers<char*> buffers{
		reinterpret_cast<char*>(s.geomBuffer.data_ptr()), reinterpret_cast<char*>(s.binningBuffer.data_ptr()),
		reinterpret_cast<char*>(s.imgBuffer.data_ptr()), reinterpret_cast<char*>(s.sampleBuffer.data_ptr())};
	// Each word packs two vertically adjacent FP16 values. The single-camera view omits its camera axis.
	const uint32_t* const dL_dout_color = reinterpret_cast<const uint32_t*>(raster_gradient.data_ptr());
	float* const cov_ptr = c.cov2D_depth.defined() ? c.cov2D_depth.data_ptr<float>() : nullptr;
	const float2* const flow_ptr = c.flows2d.defined() ? reinterpret_cast<const float2*>(c.flows2d.data_ptr<float>()) : nullptr;
	Rasterizer::backward(cams, scene, image, c.sort_capacity, c.bucket_word, visibility_filter_bits, buffers,
		reinterpret_cast<const __half2*>(d.color_buffer.data_ptr()), dL_dout_color, projected_grads, dL_dmeans2D_abs,
		dL_dopacity, dL_ddepth, dL_dflows2d, d.freq_statistics ? cov_ptr : nullptr, cov_ptr, flow_ptr,
		depth_sup, flow_sup, aux_pix_ptr, aux_bucket_ptr, c.pair_slot,
		optimizer.sh, optimizer.step, temporal, execution.freq_transmittance_gate, s.means3D.get_device(), stream,
		graph ? &chain : nullptr);
	if (pose_args.enabled())
		CAMERA_POSE::stepCameraPoseAdam(B, pose_args, stream, graph ? &chain : nullptr);
	if (graph)
	{
		joinBackwardGraph(chain, c.render_record, clear_record, clear_end);
		launchIteration(execution);
	}
	optimizer.consumeStep();
}

namespace instantgs {
template <FORWARD::Variant VARIANT>
at::Tensor renderForward(const at::Tensor& background, const GaussianParameters& parameters,
	const Camera& camera, const int degree, const float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& color_buffer, const float depth_scale)
{
	const int image_height = camera.image_height, image_width = camera.image_width;
	const auto& means3D = parameters.xyz;
	const auto& opacity = parameters.opacity;
	const auto& scales = parameters.scaling;
	const auto& rotations = parameters.rotation;
	const auto& dc = parameters.dc;
	const auto& sh_rest = parameters.sh_rest;
	const c10::cuda::CUDAGuard device(means3D.device());
	auto* output = color_buffer.data_ptr();
	const auto color = background.contiguous();
	const int P = means3D.size(0);
	if (P == 0)
	{
		CudaRasterizer::Rasterizer::fillBackground<VARIANT>(image_width, image_height, color.data_ptr<float>(), output,
			c10::cuda::getCurrentCUDAStream());
		return color_buffer;
	}
	const auto xyz = means3D.contiguous();
	const auto opacities = opacity.contiguous();
	const auto scaling = scales.contiguous();
	const auto rotation = rotations.contiguous();
	auto& [geom, binning, image, sample] = scratch;
	const auto buffers = forwardBuffers(geom, binning, image, sample);
	const CudaRasterizer::Rasterizer::Cameras cams = {
		1, camera.world_view_transform.data_ptr<float>(), camera.camera_center.data_ptr<float>(),
		&camera.tanfovx, &camera.tanfovy, CameraImageIndices{}, depth_scale,
		&camera.cx, &camera.cy, &camera.timestamp};
	auto scene = gaussianInputs(P, degree, xyz, dc, sh_rest, opacities, scaling, rotation, compact_box_mult);
	at::Tensor tc_c, ts_c, mot_c;
	if (parameters.t_center.defined() && parameters.t_center.numel() > 0)
	{
		tc_c = parameters.t_center.contiguous();
		ts_c = parameters.t_scale.contiguous();
		mot_c = parameters.motions.contiguous();
		scene.t_center = tc_c.data_ptr<STORAGE::Parameter>();
		scene.t_scale = ts_c.data_ptr<STORAGE::Parameter>();
		scene.motions = mot_c.data_ptr<STORAGE::Parameter>();
	}
	const SpatialBg spatial_bg = buildSingleCameraSpatialBg(camera);
	const CudaRasterizer::Rasterizer::ImageSettings image_settings{image_width, image_height, color.data_ptr<float>(), spatial_bg};
	CudaRasterizer::Rasterizer::forwardRender<VARIANT>(buffers, cams, scene, image_settings, output, xyz.get_device(),
		c10::cuda::getCurrentCUDAStream());
	return color_buffer;
}

template RenderForward renderForward<FORWARD::Variant::kRender>;
template RenderForward renderForward<FORWARD::Variant::kRenderFP16>;

std::pair<at::Tensor, at::Tensor> renderForwardWithDepth(const at::Tensor& background,
	const GaussianParameters& parameters, const Camera& camera, const int degree, const float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& color_out, const at::Tensor& depth_out, const float depth_scale)
{
	const int image_height = camera.image_height, image_width = camera.image_width;
	const auto& means3D = parameters.xyz;
	const c10::cuda::CUDAGuard device(means3D.device());
	const auto color = background.contiguous();
	const int P = means3D.size(0);
	if (P == 0)
	{
		CudaRasterizer::Rasterizer::fillBackground<FORWARD::Variant::kRenderFP16>(image_width, image_height,
			color.data_ptr<float>(), color_out.data_ptr(), c10::cuda::getCurrentCUDAStream());
		depth_out.zero_();
		return {color_out, depth_out};
	}
	const auto xyz = means3D.contiguous();
	const auto opacities = parameters.opacity.contiguous();
	const auto scaling = parameters.scaling.contiguous();
	const auto rotation = parameters.rotation.contiguous();
	auto& [geom, binning, image, sample] = scratch;
	const auto buffers = forwardBuffers(geom, binning, image, sample);
	const CudaRasterizer::Rasterizer::Cameras cams = {
		1, camera.world_view_transform.data_ptr<float>(), camera.camera_center.data_ptr<float>(),
		&camera.tanfovx, &camera.tanfovy, CameraImageIndices{}, depth_scale,
		&camera.cx, &camera.cy, &camera.timestamp};
	auto scene = gaussianInputs(P, degree, xyz, parameters.dc, parameters.sh_rest, opacities, scaling, rotation,
		compact_box_mult);
	at::Tensor tc_c, ts_c, mot_c;
	if (parameters.t_center.defined() && parameters.t_center.numel() > 0)
	{
		tc_c = parameters.t_center.contiguous();
		ts_c = parameters.t_scale.contiguous();
		mot_c = parameters.motions.contiguous();
		scene.t_center = tc_c.data_ptr<STORAGE::Parameter>();
		scene.t_scale = ts_c.data_ptr<STORAGE::Parameter>();
		scene.motions = mot_c.data_ptr<STORAGE::Parameter>();
	}
	const SpatialBg spatial_bg = buildSingleCameraSpatialBg(camera);
	const CudaRasterizer::Rasterizer::ImageSettings image_settings{image_width, image_height, color.data_ptr<float>(), spatial_bg};
	auto cov_depth = at::empty({(int64_t)P * kCov2DDepthFloats}, xyz.options().dtype(at::kFloat));
	CudaRasterizer::Rasterizer::forwardRenderDepth(buffers, cams, scene, image_settings, color_out.data_ptr(),
		depth_out.data_ptr<float>(), cov_depth.data_ptr<float>(), xyz.get_device(), c10::cuda::getCurrentCUDAStream());
	return {color_out, depth_out};
}

std::pair<at::Tensor, at::Tensor> renderForwardWithFlow(const at::Tensor& background,
	const GaussianParameters& parameters, const Camera& camera, const int degree, const float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& color_out, const at::Tensor& flow_out, const float depth_scale)
{
	const int image_height = camera.image_height, image_width = camera.image_width;
	const auto& means3D = parameters.xyz;
	const c10::cuda::CUDAGuard device(means3D.device());
	const auto color = background.contiguous();
	const int P = means3D.size(0);
	if (P == 0)
	{
		CudaRasterizer::Rasterizer::fillBackground<FORWARD::Variant::kRenderFP16>(image_width, image_height,
			color.data_ptr<float>(), color_out.data_ptr(), c10::cuda::getCurrentCUDAStream());
		flow_out.zero_();
		return {color_out, flow_out};
	}
	const auto xyz = means3D.contiguous();
	const auto opacities = parameters.opacity.contiguous();
	const auto scaling = parameters.scaling.contiguous();
	const auto rotation = parameters.rotation.contiguous();
	auto& [geom, binning, image, sample] = scratch;
	const auto buffers = forwardBuffers(geom, binning, image, sample);
	const CudaRasterizer::Rasterizer::Cameras cams = {
		1, camera.world_view_transform.data_ptr<float>(), camera.camera_center.data_ptr<float>(),
		&camera.tanfovx, &camera.tanfovy, CameraImageIndices{}, depth_scale,
		&camera.cx, &camera.cy, &camera.timestamp};
	auto scene = gaussianInputs(P, degree, xyz, parameters.dc, parameters.sh_rest, opacities, scaling, rotation,
		compact_box_mult);
	at::Tensor tc_c, ts_c, mot_c;
	if (parameters.t_center.defined() && parameters.t_center.numel() > 0)
	{
		tc_c = parameters.t_center.contiguous();
		ts_c = parameters.t_scale.contiguous();
		mot_c = parameters.motions.contiguous();
		scene.t_center = tc_c.data_ptr<STORAGE::Parameter>();
		scene.t_scale = ts_c.data_ptr<STORAGE::Parameter>();
		scene.motions = mot_c.data_ptr<STORAGE::Parameter>();
	}
	const SpatialBg spatial_bg = buildSingleCameraSpatialBg(camera);
	const CudaRasterizer::Rasterizer::ImageSettings image_settings{image_width, image_height, color.data_ptr<float>(), spatial_bg};
	auto flows2d = at::empty({(int64_t)P * 2}, xyz.options().dtype(at::kFloat));
	CudaRasterizer::Rasterizer::forwardRenderFlow(buffers, cams, scene, image_settings, color_out.data_ptr(),
		flow_out.data_ptr<float>(), reinterpret_cast<float2*>(flows2d.data_ptr<float>()), xyz.get_device(),
		c10::cuda::getCurrentCUDAStream());
	return {color_out, flow_out};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> renderForwardAll(const at::Tensor& background,
	const GaussianParameters& parameters, const Camera& camera, const int degree, const float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& color_out, const at::Tensor& alpha_out,
	const at::Tensor& depth_out, const at::Tensor& flow_out, const float depth_scale)
{
	const int image_height = camera.image_height, image_width = camera.image_width;
	const auto& means3D = parameters.xyz;
	const c10::cuda::CUDAGuard device(means3D.device());
	const auto color = background.contiguous();
	const int P = means3D.size(0);
	const bool need_depth = depth_out.defined() && depth_out.numel() > 0;
	const bool need_flow = flow_out.defined() && flow_out.numel() > 0;
	if (P == 0)
	{
		CudaRasterizer::Rasterizer::fillBackground<FORWARD::Variant::kRenderFP16>(image_width, image_height,
			color.data_ptr<float>(), color_out.data_ptr(), c10::cuda::getCurrentCUDAStream());
		alpha_out.zero_();
		if (need_depth) depth_out.zero_();
		if (need_flow) flow_out.zero_();
		return {color_out, alpha_out, depth_out, flow_out};
	}
	const auto xyz = means3D.contiguous();
	const auto opacities = parameters.opacity.contiguous();
	const auto scaling = parameters.scaling.contiguous();
	const auto rotation = parameters.rotation.contiguous();
	auto& [geom, binning, image, sample] = scratch;
	const auto buffers = forwardBuffers(geom, binning, image, sample);
	const CudaRasterizer::Rasterizer::Cameras cams = {
		1, camera.world_view_transform.data_ptr<float>(), camera.camera_center.data_ptr<float>(),
		&camera.tanfovx, &camera.tanfovy, CameraImageIndices{}, depth_scale,
		&camera.cx, &camera.cy, &camera.timestamp};
	auto scene = gaussianInputs(P, degree, xyz, parameters.dc, parameters.sh_rest, opacities, scaling, rotation,
		compact_box_mult);
	at::Tensor tc_c, ts_c, mot_c;
	if (parameters.t_center.defined() && parameters.t_center.numel() > 0)
	{
		tc_c = parameters.t_center.contiguous();
		ts_c = parameters.t_scale.contiguous();
		mot_c = parameters.motions.contiguous();
		scene.t_center = tc_c.data_ptr<STORAGE::Parameter>();
		scene.t_scale = ts_c.data_ptr<STORAGE::Parameter>();
		scene.motions = mot_c.data_ptr<STORAGE::Parameter>();
	}
	const SpatialBg spatial_bg = buildSingleCameraSpatialBg(camera);
	const CudaRasterizer::Rasterizer::ImageSettings image_settings{image_width, image_height, color.data_ptr<float>(), spatial_bg};
	at::Tensor cov_depth, flows2d;
	if (need_depth)
		cov_depth = at::empty({(int64_t)P * kCov2DDepthFloats}, xyz.options().dtype(at::kFloat));
	if (need_flow)
		flows2d = at::empty({(int64_t)P * 2}, xyz.options().dtype(at::kFloat));
	CudaRasterizer::Rasterizer::forwardRenderAll(buffers, cams, scene, image_settings, color_out.data_ptr(),
		alpha_out.data_ptr<float>(),
		need_depth ? depth_out.data_ptr<float>() : nullptr,
		need_flow ? flow_out.data_ptr<float>() : nullptr,
		need_depth ? cov_depth.data_ptr<float>() : nullptr,
		need_flow ? reinterpret_cast<float2*>(flows2d.data_ptr<float>()) : nullptr,
		xyz.get_device(), c10::cuda::getCurrentCUDAStream());
	return {color_out, alpha_out, depth_out, flow_out};
}
}
