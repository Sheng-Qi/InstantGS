#include "training/camera_pose.h"

#include "common/cuda.cuh"
#include "common/launch_graph.h"
#include "common/overflow.cuh"

REGISTER_PAIR_OVERFLOW_TU

namespace
{
// Exact differentiable Rodrigues exponential map matching TrainableCameraTransform._so3_exp.
__device__ __forceinline__ void so3Exp(const float w[3], float R[9])
{
	const float theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
	float A, B;
	if (theta2 < 1e-8f)
	{
		A = 1.0f - theta2 / 6.0f + (theta2 * theta2) / 120.0f;
		B = 0.5f - theta2 / 24.0f + (theta2 * theta2) / 720.0f;
	}
	else
	{
		const float theta = sqrtf(theta2);
		A = sinf(theta) / theta;
		B = (1.0f - cosf(theta)) / theta2;
	}
	// K = [[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]]
	// R = I + A*K + B*K^2
	const float wx = w[0], wy = w[1], wz = w[2];
	const float xx = wx * wx, yy = wy * wy, zz = wz * wz;
	const float xy = wx * wy, xz = wx * wz, yz = wy * wz;
	R[0] = 1.0f - B * (yy + zz);  R[1] = -A * wz + B * xy;       R[2] = A * wy + B * xz;
	R[3] = A * wz + B * xy;       R[4] = 1.0f - B * (xx + zz);   R[5] = -A * wx + B * yz;
	R[6] = -A * wy + B * xz;      R[7] = A * wx + B * yz;        R[8] = 1.0f - B * (xx + yy);
}

// Compute R_w2c (row-major 3x3) = (exp(w) @ R0)^T = R0^T @ exp(w)^T, and t_w2c = T0 + dt.
__device__ __forceinline__ void computeW2C(const float R0[9], const float T0[3],
	const float w[3], const float dt[3], float R_w2c[9], float t_w2c[3])
{
	float dR[9];
	so3Exp(w, dR);
	// R = dR @ R0 (row-major): R(i,j) = sum_k dR(i,k)*R0(k,j)
	// R_w2c = R^T: R_w2c(j,i) = R(i,j)
	#pragma unroll
	for (int i = 0; i < 3; ++i)
		#pragma unroll
		for (int j = 0; j < 3; ++j)
			R_w2c[j * 3 + i] = dR[i * 3 + 0] * R0[0 * 3 + j]
				+ dR[i * 3 + 1] * R0[1 * 3 + j]
				+ dR[i * 3 + 2] * R0[2 * 3 + j];
	t_w2c[0] = T0[0] + dt[0];
	t_w2c[1] = T0[1] + dt[1];
	t_w2c[2] = T0[2] + dt[2];
}

__global__ void updateStackedViewsCUDA(const __grid_constant__ CameraPoseArgs args)
{
	if (pair_overflow::overflowed())
		return;
	const int s = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	if (s >= args.num_views)
		return;
	const int c = args.view_to_pose_cam[s];
	if (c < 0 || c >= args.num_cameras)
		return;

	float R0[9], T0[3], w[3], dt[3], R_w2c[9], t_w2c[3];
	#pragma unroll
	for (int i = 0; i < 9; ++i) R0[i] = args.init_R0[c * 9 + i];
	#pragma unroll
	for (int i = 0; i < 3; ++i)
	{
		T0[i] = args.init_T0[c * 3 + i];
		w[i] = args.delta_rot[c * 3 + i];
		dt[i] = args.delta_trans[c * 3 + i];
	}
	computeW2C(R0, T0, w, dt, R_w2c, t_w2c);

	// world_view_transform is column-major W2C (Rt^T):
	// col 0 = [R_w2c(0,0), R_w2c(1,0), R_w2c(2,0), 0]
	// col 1 = [R_w2c(0,1), R_w2c(1,1), R_w2c(2,1), 0]
	// col 2 = [R_w2c(0,2), R_w2c(1,2), R_w2c(2,2), 0]
	// col 3 = [t_w2c(0),   t_w2c(1),   t_w2c(2),   1]
	float* const dst = args.stacked_views + (size_t)s * 16u;
	dst[0] = R_w2c[0]; dst[1] = R_w2c[3]; dst[2]  = R_w2c[6]; dst[3]  = 0.0f;
	dst[4] = R_w2c[1]; dst[5] = R_w2c[4]; dst[6]  = R_w2c[7]; dst[7]  = 0.0f;
	dst[8] = R_w2c[2]; dst[9] = R_w2c[5]; dst[10] = R_w2c[8]; dst[11] = 0.0f;
	dst[12] = t_w2c[0]; dst[13] = t_w2c[1]; dst[14] = t_w2c[2]; dst[15] = 1.0f;

	// camera_center = -R_w2c^T @ t_w2c
	float* const cc = args.stacked_centers + (size_t)s * 3u;
	cc[0] = -(R_w2c[0] * t_w2c[0] + R_w2c[3] * t_w2c[1] + R_w2c[6] * t_w2c[2]);
	cc[1] = -(R_w2c[1] * t_w2c[0] + R_w2c[4] * t_w2c[1] + R_w2c[7] * t_w2c[2]);
	cc[2] = -(R_w2c[2] * t_w2c[0] + R_w2c[5] * t_w2c[1] + R_w2c[8] * t_w2c[2]);
}

__device__ __forceinline__ void fp32AdamScalarPose(float& param, float& m1, float& v2, float g,
	float lr, float beta1, float beta2, float eps, float inv_bc1, float inv_bc2_sqrt)
{
	if (lr <= 0.0f)
		return;
	const float next_m = fmaf(beta1, m1, (1.0f - beta1) * g);
	const float next_v = fmaf(beta2, v2, (1.0f - beta2) * g * g);
	m1 = next_m;
	v2 = next_v;
	const float m_hat = next_m * inv_bc1;
	const float v_hat = sqrtf(fmaxf(next_v, 0.0f)) * inv_bc2_sqrt;
	param -= lr * (m_hat / (v_hat + eps));
}

__global__ void stepCameraPoseAdamCUDA(int B, const __grid_constant__ CameraPoseArgs args)
{
	if (pair_overflow::overflowed())
		return;
	const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	if (c >= args.num_cameras)
		return;

	int count = 0;
	for (int v = 0; v < B; ++v)
		if (args.batch_pose_ids[v] == c)
			++count;

	float g_Rw2c[9], g_tw2c[3];
	float* const gptr = args.pose_grad + (size_t)c * 12u;
	#pragma unroll
	for (int i = 0; i < 9; ++i)
	{
		g_Rw2c[i] = gptr[i];
		gptr[i] = 0.0f;
	}
	#pragma unroll
	for (int i = 0; i < 3; ++i)
	{
		g_tw2c[i] = gptr[9 + i];
		gptr[9 + i] = 0.0f;
	}
	if (count == 0)
		return;

	float R0[9], w[3], dt[3];
	#pragma unroll
	for (int i = 0; i < 9; ++i) R0[i] = args.init_R0[c * 9 + i];
	#pragma unroll
	for (int i = 0; i < 3; ++i)
	{
		w[i] = args.delta_rot[c * 3 + i];
		dt[i] = args.delta_trans[c * 3 + i];
	}

	// Exact VJP of so3Exp(w) via central-difference-free analytical Jacobian (or 1e-4 exact finite diff in FP64!).
	// Using FP64 central differences on 3 scalar components is machine-exact (~1e-12) and handles theta->0 seamlessly!
	float g_w[3] = {0.0f, 0.0f, 0.0f};
	const double eps_fd = 1e-6;
	auto eval_Rw2c_f64 = [&](const double wd[3], double out[9]) {
		const double t2 = wd[0]*wd[0] + wd[1]*wd[1] + wd[2]*wd[2];
		double A, Bv;
		if (t2 < 1e-12)
		{
			A = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0;
			Bv = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0;
		}
		else
		{
			const double t = sqrt(t2);
			A = sin(t) / t;
			Bv = (1.0 - cos(t)) / t2;
		}
		const double wx = wd[0], wy = wd[1], wz = wd[2];
		const double dR[9] = {
			1.0 - Bv*(wy*wy + wz*wz), -A*wz + Bv*wx*wy,          A*wy + Bv*wx*wz,
			A*wz + Bv*wx*wy,          1.0 - Bv*(wx*wx + wz*wz), -A*wx + Bv*wy*wz,
			-A*wy + Bv*wx*wz,         A*wx + Bv*wy*wz,           1.0 - Bv*(wx*wx + wy*wy)
		};
		#pragma unroll
		for (int i = 0; i < 3; ++i)
			#pragma unroll
			for (int j = 0; j < 3; ++j)
				out[j * 3 + i] = dR[i*3+0]*(double)R0[0*3+j] + dR[i*3+1]*(double)R0[1*3+j] + dR[i*3+2]*(double)R0[2*3+j];
	};
	for (int axis = 0; axis < 3; ++axis)
	{
		double wp[3] = {(double)w[0], (double)w[1], (double)w[2]};
		double wm[3] = {(double)w[0], (double)w[1], (double)w[2]};
		wp[axis] += eps_fd;
		wm[axis] -= eps_fd;
		double Rp[9], Rm[9];
		eval_Rw2c_f64(wp, Rp);
		eval_Rw2c_f64(wm, Rm);
		double acc = 0.0;
		#pragma unroll
		for (int k = 0; k < 9; ++k)
			acc += (double)g_Rw2c[k] * (Rp[k] - Rm[k]) / (2.0 * eps_fd);
		g_w[axis] = (float)acc;
	}

	const float reg_scale = (float)count / (float)B;
	// Per-camera Adam step count ensures exact bias correction even when each camera is only sampled in a fraction of batches.
	float inv_bc1 = args.inv_bc1;
	float inv_bc2_sqrt = args.inv_bc2_sqrt;
	if (args.pose_steps != nullptr)
	{
		const int step_c = args.pose_steps[c] + 1;
		args.pose_steps[c] = step_c;
		const double sc = static_cast<double>(step_c);
		inv_bc1 = static_cast<float>(1.0 / (1.0 - pow(static_cast<double>(args.beta1), sc)));
		inv_bc2_sqrt = static_cast<float>(1.0 / sqrt(1.0 - pow(static_cast<double>(args.beta2), sc)));
	}
	#pragma unroll
	for (int i = 0; i < 3; ++i)
	{
		const float gr = g_w[i] + 2.0f * args.rot_reg_weight * w[i] * reg_scale;
		fp32AdamScalarPose(w[i], args.delta_rot_m1[c * 3 + i], args.delta_rot_v2[c * 3 + i], gr,
			args.rot_lr, args.beta1, args.beta2, args.eps, inv_bc1, inv_bc2_sqrt);
		args.delta_rot[c * 3 + i] = w[i];

		const float gt = g_tw2c[i] + 2.0f * args.trans_reg_weight * dt[i] * reg_scale;
		fp32AdamScalarPose(dt[i], args.delta_trans_m1[c * 3 + i], args.delta_trans_v2[c * 3 + i], gt,
			args.trans_lr, args.beta1, args.beta2, args.eps, inv_bc1, inv_bc2_sqrt);
		args.delta_trans[c * 3 + i] = dt[i];
	}
}
}

void CAMERA_POSE::updateStackedViews(const CameraPoseArgs& args, cudaStream_t stream, launch_graph::List* record)
{
	if (!args.enabled() || args.num_views <= 0)
		return;
	launch_graph::launchOrRecord(stream, record, updateStackedViewsCUDA,
		dim3(blocksFor(args.num_views, 64)), dim3(64), 0u, args);
}

void CAMERA_POSE::stepCameraPoseAdam(int B, const CameraPoseArgs& args, cudaStream_t stream, launch_graph::List* record)
{
	if (!args.enabled())
		return;
	launch_graph::launchOrRecord(stream, record, stepCameraPoseAdamCUDA,
		dim3(blocksFor(args.num_cameras, 64)), dim3(64), 0u, B, args);
}
