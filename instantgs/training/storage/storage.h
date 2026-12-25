#pragma once
#include <ATen/core/Tensor.h>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>
#include "scene.h"
#include "training/optimizer.h"
#include "training/storage/storage_kernels.h"

constexpr at::ScalarType kParamDtype = c10::CppTypeToScalarType<STORAGE::Parameter>::value;
constexpr at::ScalarType kShRestValueDtype = c10::CppTypeToScalarType<STORAGE::ShRestValue>::value;
constexpr at::ScalarType kAdamElementDtype = c10::CppTypeToScalarType<STORAGE::AdamElementWord>::value;
constexpr at::ScalarType kAdamRgbDtype = c10::CppTypeToScalarType<STORAGE::AdamRgbWord>::value;
constexpr at::ScalarType kAdamExponentDtype = c10::CppTypeToScalarType<STORAGE::AdamExponent>::value;

inline const long long* int64Data(const at::Tensor& t) { return (const long long*)t.data_ptr<int64_t>(); }

namespace instantgs { struct TrainingStorage; }

namespace STORAGE
{
struct InitialAttributes {
	at::Tensor features_dc, sh_rest, scales, rotations, opacity_logits;
};
InitialAttributes CreateFromPcdCUDA(
	const at::Tensor &colors, const at::Tensor &dist2, const double min_dist2, const double opacity,
	const double sh_c0);
void AppendBboxFacesCUDA(at::Tensor &xyz, at::Tensor &features_dc, at::Tensor &sh_rest,
	at::Tensor &scaling, at::Tensor &rotation, at::Tensor &opacity, int64_t start,
	const std::vector<double> &low, const std::vector<double> &high, int64_t grid, double opacity_value);

void ZeroTensorsCUDA(const std::vector<at::Tensor> &tensors);
using GatherTensors = std::pair<at::Tensor, at::Tensor>;

struct GatherCopy {
	GatherTensors tensors;
	GatherMode mode;
};
enum class MomentGroup { Xyz, Sh, Opacity, Scale, Rotation };
struct GatherState {
	MomentGroup group;
	GatherTensors moments, exponents;
};
struct GatherWave {
	std::vector<GatherCopy> copies;
	std::vector<GatherState> states;
};
struct GatherArgs {
	std::vector<GatherWave> waves;
	int64_t sh_rest_coefficients = 0, adam_coefficients = 0;
	unsigned int rounding_step = 0;
	bool moment_reset = false;
	at::Tensor moment_reset_mask;
	int64_t moment_reset_from = 0;
};
void GatherGaussiansMappedCUDA(const GatherArgs& gather, const at::Tensor &indices,
	const ShRestSourceMap &sh_rest_sources);
void CopyStorageRangeCUDA(const at::Tensor &source, const at::Tensor &destination, const int64_t elements,
	const bool zero_tail);
void CompactProbeTensorsCUDA(const std::vector<at::Tensor> &sources, const std::vector<at::Tensor> &destinations,
	at::Tensor &slot, const int64_t n);
void DecayOpacityCUDA(at::Tensor &opacity, const double decay, const std::vector<at::Tensor> &moment_tensors);
void ResetOpacityCUDA(at::Tensor &opacity, const double ceiling,
	const std::vector<at::Tensor> &moment_tensors, at::Tensor &slot);

void AssignProbeSlotsCUDA(at::Tensor &slots, const int64_t first);

enum StorageTensor {
	kXyz, kDc, kRest, kOpacity, kScale, kRotation,
	kDensity, kFreqStats, kProbeCount, kProbeLossgrad, kProbeSlot,
	kXyzMoments, kXyzExponents, kShRest, kShExponents, kOpacityMoments, kOpacityExponents,
	kScaleMoments, kScaleExponents, kRotationMoments, kRotationExponents,
	// Optional 4D dynamic Gaussian attributes and FP32 Adam moments
	kTCenter, kTScale, kMotions,
	kTCenterM1, kTCenterV2, kTScaleM1, kTScaleV2, kMotionsM1, kMotionsV2,
	kStorageTensorCount
};
using StorageTensors = std::array<at::Tensor, kStorageTensorCount>;

inline bool probeSlotIndexed(StorageTensor slot)
{
	return slot == kProbeCount || slot == kProbeLossgrad;
}

// Gathers write only the active coefficients of the SH records, so every buffer of them starts as zeros.
inline bool shRecords(StorageTensor slot)
{
	return slot == kRest || slot == kShRest || slot == kShExponents;
}

struct StorageView {
	at::Tensor view;
	StorageTensor tensor;
};

// A scratch buffer serves tensors that share a per-Gaussian shape, dtype and Adam state slot.
struct ScratchKey {
	std::vector<int64_t> shape;
	at::ScalarType dtype;
	StorageTensor state_tensor;
	auto tied() const { return std::tie(shape, dtype, state_tensor); }
	bool operator<(const ScratchKey& other) const { return tied() < other.tied(); }
	bool operator==(const ScratchKey& other) const { return tied() == other.tied(); }
	bool operator!=(const ScratchKey& other) const { return tied() != other.tied(); }
};
using ScratchTensors = std::map<ScratchKey, at::Tensor>;
ScratchKey scratchKey(std::vector<int64_t> shape, at::ScalarType dtype,
	StorageTensor state_tensor = kStorageTensorCount);
ScratchKey scratchKey(const at::Tensor& tensor, StorageTensor state_tensor = kStorageTensorCount);

struct GatherAdamField {
	MomentGroup group;
	bool moments;
};

struct GatherTensor {
	StorageTensor tensor;
	std::variant<GatherMode, GatherAdamField> field;
};

struct GatherGroup {
	ScratchKey scratch_key;
	std::vector<GatherTensor> tensors;
};

struct GatherStorageTensor {
	StorageTensor tensor;
	at::Tensor source;
};

struct GatherRotation {
	ScratchKey scratch_key;
	at::Tensor first;
	std::vector<GatherStorageTensor> tensors;
};

struct GatherRequest {
	const std::vector<GatherGroup>* groups;
	size_t waves;
	bool skip_moments;
	int64_t adam_coefficients, parameter_coefficients;
	bool moment_reset;
	at::Tensor moment_reset_mask;
	int64_t moment_reset_from;
	unsigned int rounding_step;
};

struct PreparedGather {
	GatherArgs args;
	std::vector<GatherRotation> rotation;
};

PreparedGather prepareGather(const instantgs::TrainingStorage& storage, const GatherRequest& request,
	bool reblock_only);
void gatherGaussians(instantgs::TrainingStorage& storage, PreparedGather gather, const at::Tensor& indices,
	const ShRestSourceMap& sh_rest_sources);
void compactProbeTensors(instantgs::TrainingStorage& storage, int64_t gaussian_count);

}

namespace instantgs {

struct RetainedStatistics {
	bool structure, densification;
};

struct TrainingStatistics {
	at::Tensor densification_statistics, freq_stats, probe_count, probe_lossgrad_sum, probe_slot;
};

struct Temporal4DStorage {
	at::Tensor t_center, t_scale, motions;
	at::Tensor t_center_m1, t_center_v2;
	at::Tensor t_scale_m1, t_scale_v2;
	at::Tensor motions_m1, motions_v2;
	bool enabled() const { return t_center.defined() && t_center.numel() > 0; }
};

struct RasterModelBindings {
	GaussianParameters parameters;
	TrainingStatistics statistics;
	MainAdamTensors adam;
	ShAdamTensors sh;
	Temporal4DStorage temporal;
};

struct TrainingGaussians {
	TrainingStorage& storage;
	const RasterModelBindings& model;
	MainAdamSteps& adam;
	int64_t live;
	bool probes;
};

struct GatherGroups {
	std::vector<STORAGE::GatherGroup> groups;
	size_t waves = 0;
};

struct TrainingStorage {
	STORAGE::StorageTensors tensors;
	STORAGE::ScratchTensors scratch;
	std::vector<STORAGE::StorageView> bindings;
	MainAdamSteps adam;
	at::Tensor opacity, empty_indices;
	int64_t gaussian_count, capacity, probe_slots_used, moments_zeroed_step = 0;
	RasterModelBindings raster_bindings;
	at::Tensor optimizer_prune_workspace;
	bool probes;
	bool is_4d = false;
	double t_center_lr = 0.0, t_scale_lr = 0.0, motion_lr = 0.0;
	double t_scale_min = -1e9, t_scale_weight = 0.0, reg_opacity_weight = 0.0;
	double delta_time_lr = 0.0, time_reg_weight = 1e-4;
	int num_time_cameras = 0;
	// Native ColorTransform (CameraColorTransform / BilateralGrid) & Background BilateralGrid
	int color_tf_mode = 0;  // 0=none, 1=camera, 2=bilateral
	int num_color_cameras = 0;
	int color_tf_grid_w = 8, color_tf_grid_y = 16, color_tf_grid_x = 16;
	double color_tf_lr = 0.0, color_tf_tv_weight = 1.0;
	bool color_tf_use_alpha = true;
	at::Tensor init_color_tf_params;
	bool bg_grid_enabled = false;
	int bg_grid_w = 8, bg_grid_y = 16, bg_grid_x = 16;
	double bg_grid_lr = 0.0, bg_grid_tv_weight = 1.0;
	at::Tensor init_bg_grid_params;
	// Native 6-DoF Camera Pose optimization (train_camera=true)
	int num_pose_cameras = 0;
	double cam_rot_lr = 0.0, cam_trans_lr = 0.0;
	double cam_rot_lr_decay = 0.2, cam_trans_lr_decay = 0.2;
	double cam_rot_reg = 1e-4, cam_trans_reg = 1e-4;
	at::Tensor init_pose_R0, init_pose_T0, view_to_pose_cam;
	std::map<std::pair<bool, bool>, GatherGroups> gather_groups;

	const GatherGroups& gather(RetainedStatistics retain);
	void markOptimizerPrune(at::Tensor prune, const at::Tensor& parents, int64_t iteration, double prune_fraction,
		double min_opacity, float denominator_floor, bool release);
};

struct StorageSettings {
	double probe_split_ratio_threshold, adam_beta1, adam_beta2, adam_eps, feature_lr, feature_rest_lr, opacity_lr;
	double t_center_lr = 0.0, t_scale_lr = 0.0, motion_lr = 0.0;
	double t_scale_min = -1e9, t_scale_weight = 0.0, reg_opacity_weight = 0.0;
	double delta_time_lr = 0.0, time_reg_weight = 1e-4;
	int num_time_cameras = 0;
	int color_tf_mode = 0;
	int num_color_cameras = 0;
	int color_tf_grid_w = 8, color_tf_grid_y = 16, color_tf_grid_x = 16;
	double color_tf_lr = 0.0, color_tf_tv_weight = 1.0;
	bool color_tf_use_alpha = true;
	at::Tensor init_color_tf_params;
	bool bg_grid_enabled = false;
	int bg_grid_w = 8, bg_grid_y = 16, bg_grid_x = 16;
	double bg_grid_lr = 0.0, bg_grid_tv_weight = 1.0;
	at::Tensor init_bg_grid_params;
	int num_pose_cameras = 0;
	double cam_rot_lr = 0.0, cam_trans_lr = 0.0;
	double cam_rot_lr_decay = 0.2, cam_trans_lr_decay = 0.2;
	double cam_rot_reg = 1e-4, cam_trans_reg = 1e-4;
	at::Tensor init_pose_R0, init_pose_T0, view_to_pose_cam;
};

std::shared_ptr<TrainingStorage> createTrainingStorage(const GaussianParameters& model, const StorageSettings& settings,
		RetainedStatistics statistics, int64_t initial_capacity, const std::vector<double>& xyz_lr,
		const std::vector<double>& scaling_lr, const std::vector<double>& rotation_lr);
void addInitialGaussians(TrainingStorage& storage, int degree, bool sample_bbox_faces, const at::Tensor& points);
TrainingGaussians trainingGaussians(TrainingStorage& storage);
void releaseParameterScratch(TrainingStorage& storage);
int64_t growStorage(TrainingStorage& storage, int64_t old_capacity, int64_t need, int64_t gaussian_count,
		int64_t probe_slots_used);
void rebindGaussians(TrainingStorage& storage, int64_t live, int64_t probe_slots_used);
void rebindDensityGaussians(TrainingStorage& storage, int64_t live);
std::vector<at::Tensor> momentTensors(const STORAGE::StorageTensors& tensors, int64_t gaussian_count);
STORAGE::GatherRequest historyGatherRequest(TrainingStorage& storage, RetainedStatistics retain, int64_t coefficients,
		int64_t iteration);

}
