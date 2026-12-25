#pragma once

#include <cuda_runtime_api.h>
#include "common/formats.h"

namespace launch_graph { class List; }

struct CameraPoseArgs
{
	int num_cameras = 0;          // total unique pose cameras (C)
	int num_views = 0;            // total stacked views (S)
	const float* init_R0 = nullptr;     // [C, 9] row-major R0 (from InitCameraInfo.R, i.e. c2w rot)
	const float* init_T0 = nullptr;     // [C, 3] initial T0 (w2c translation)
	float* delta_rot = nullptr;         // [C, 3] Rodrigues axis-angle
	float* delta_trans = nullptr;       // [C, 3] translation delta
	float* delta_rot_m1 = nullptr;      // [C, 3]
	float* delta_rot_v2 = nullptr;      // [C, 3]
	float* delta_trans_m1 = nullptr;    // [C, 3]
	float* delta_trans_v2 = nullptr;    // [C, 3]
	int* pose_steps = nullptr;          // [C] per-camera Adam visit step count
	float* pose_grad = nullptr;         // [C, 12]: 9 for dL/d(R_w2c row-major), 3 for dL/d(t_w2c)
	float* stacked_views = nullptr;     // [S, 16] column-major W2C (world_view_transform)
	float* stacked_centers = nullptr;   // [S, 3] camera_center = -R_w2c^T @ t_w2c
	const int* view_to_pose_cam = nullptr; // [S] -> pose camera index in [0..C-1]
	int batch_pose_ids[kMaxBatchViews] = {-1, -1, -1, -1, -1, -1, -1, -1};
	float rot_lr = 0.0f;
	float trans_lr = 0.0f;
	float rot_reg_weight = 1e-4f;
	float trans_reg_weight = 1e-4f;
	float beta1 = 0.9f;
	float beta2 = 0.999f;
	float eps = 1e-8f;
	float inv_bc1 = 1.0f;
	float inv_bc2_sqrt = 1.0f;
	bool enabled() const { return num_cameras > 0 && delta_rot != nullptr && (rot_lr > 0.0f || trans_lr > 0.0f); }
};

namespace CAMERA_POSE
{
void updateStackedViews(const CameraPoseArgs& args, cudaStream_t stream, launch_graph::List* record);
void stepCameraPoseAdam(int B, const CameraPoseArgs& args, cudaStream_t stream, launch_graph::List* record);
}
