#include "rasterizer/kernels.h"

#include "common/cuda.cuh"
#include "common/overflow.cuh"
#include "rasterizer/projection.cuh"
#include "training/adam.cuh"

#include <algorithm>
#include <cuda_pipeline.h>
namespace cg = cooperative_groups;
REGISTER_PAIR_OVERFLOW_TU

__device__ __forceinline__ float length2D(const float x, const float y)
{
	return sqrtApprox(x * x + y * y);
}

namespace
{

__device__ __forceinline__ unsigned long long descendingBlockThreadRank()
{
	return (unsigned long long)(gridDim.x - 1u - blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ vec3 colorGradient(
	const Mean2DConicColorGrad* dL_dmean2D_conic_color, const uint32_t* clamped_bits, const int clamp_plane,
		const int idx)
{
	const float4 tail = reinterpret_cast<const float4*>(dL_dmean2D_conic_color + idx)[1];
	vec3 dL_dRGB(tail.y, tail.z, tail.w);
	const uint32_t* const clamp_word = clamped_bits + (idx >> 5);
	const uint32_t bit = 1u << (idx & 31);
	dL_dRGB.x *= (clamp_word[0] & bit) ? 0 : 1;
	dL_dRGB.y *= (clamp_word[clamp_plane] & bit) ? 0 : 1;
	dL_dRGB.z *= (clamp_word[2 * clamp_plane] & bit) ? 0 : 1;
	return dL_dRGB;
}

__device__ void computeColorFromSHPositionGradient(int idx, int deg, const vec3 pos,
	vec3 campos, const signed char* sh_rest, const vec3 dL_dRGB, vec3& direction_out,
	vec3& dL_dmean_accum)
{
	float inv_dir_len;
	const vec3 dir = viewDirection(pos - campos, inv_dir_len);

	ShRestReader sh(sh_rest, idx);

	direction_out = dir;

	vec3 dL_ddir(0.0f);
	const ShDirection d(dir);

	const auto add = [&](int k)
	{
		const vec3 derivative = shRestBasis<true>(k, d);
		const vec3 coefficient = sh[k];
		dL_ddir += derivative * dot(coefficient, dL_dRGB);
	};
	forEachRestCoefficient(deg, add);

	dL_dmean_accum += dnormvdv(dir, dL_ddir, inv_dir_len);
}

__device__ __forceinline__ float inverseDiagonalNumerator(const float opposite_diag, const float mixed,
	const float determinant_residual, const float direct_grad, const float off_diag_grad,
	const float opposite_grad)
{
	const float direct = -opposite_diag * opposite_diag * direct_grad;
	const float coupling = mixed * off_diag_grad;
	return (direct + coupling) + determinant_residual * opposite_grad;
}

// The mean gradient arrives in NDC units and picks up the focal length and inverse depth.

__device__ __forceinline__ float3 computeCov2DBackward(const int idx, const float3 mean, const vec3 scale,
	const mat3& R, const ViewIntrinsics& intrinsics, const float* view_matrix,
	const Mean2DConicColorGrad* dL_dmean2D_conic_color, const float2 grad2d, const float dL_dz,
	mat3& grad_scaled_rotation, float* out_dL_dRw2c = nullptr, float* out_dL_dtw2c = nullptr)
{
	const float h_x = intrinsics.focal_x, h_y = intrinsics.focal_y;
	const float limx = intrinsics.limx, limy = intrinsics.limy;
	const float3 dL_dconic = dL_dmean2D_conic_color[idx].dL_dconic2D;
	const float3 mean_view = transformPoint4x3(mean, view_matrix);

	const float inv_tz = rcpApprox(mean_view.z);
	const float2 ratios = perspectiveRatios(mean_view, inv_tz);
	const float3 t = clampCovarianceMean(ratios, mean_view.z, intrinsics);

	const float x_grad_mul = (ratios.x < -limx || ratios.x > limx) ? 0.0f : 1.0f;
	const float y_grad_mul = (ratios.y < -limy || ratios.y > limy) ? 0.0f : 1.0f;

	const ProjectedCov pc = projectCov(t, inv_tz, intrinsics, scale, R, view_matrix);
	const vec3 T0 = pc.T0, T1 = pc.T1;

	const float3 cov = pc.entries();
	const float a = cov.x + kFilterVariance;
	const float b = cov.y;
	const float c = cov.z + kFilterVariance;
	const float denom = a * c - b * b;
	constexpr float kInverseRegularizer = 0.0000001f;
	const float denom2inv = rcpApprox((denom * denom) + kInverseRegularizer);
	float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
	if (denom2inv != 0.0f)
	{
		const float determinant_residual = denom - a * c;
		dL_da = denom2inv * inverseDiagonalNumerator(c, 2 * b * c, determinant_residual,
			dL_dconic.x, dL_dconic.y, dL_dconic.z);
		dL_dc = denom2inv * inverseDiagonalNumerator(a, 2 * a * b, determinant_residual,
			dL_dconic.z, dL_dconic.y, dL_dconic.x);

		const float cross_from_x = b * c * dL_dconic.x;
		const float cross_from_z = a * b * dL_dconic.z;
		const float cross_from_y = (denom + 2 * b * b) * dL_dconic.y;
		dL_db = (denom2inv * 2) * ((cross_from_x - cross_from_y) + cross_from_z);
	}

	const vec3 dL_du0 = (2.0f * dL_da) * pc.u0 + dL_db * pc.u1;
	const vec3 dL_du1 = (2.0f * dL_dc) * pc.u1 + dL_db * pc.u0;
	#pragma unroll
	for (int k = 0; k < 3; ++k)
	{
		grad_scaled_rotation[k] += dL_du0 * T0[k];
		grad_scaled_rotation[k] += dL_du1 * T1[k];
	}

	const vec3 depth_axis = projectAxis(scale, R, vec3(view_matrix[2], view_matrix[6], view_matrix[10]));
	const float dL_dJ02 = dot(depth_axis, dL_du0);
	const float dL_dJ12 = dot(depth_axis, dL_du1);
	const float inv_tz2 = inv_tz * inv_tz;
	const float gx = grad2d.x * intrinsics.inv_tan_fovx;
	const float gy = grad2d.y * intrinsics.inv_tan_fovy;
	const float dL_dtx = x_grad_mul * -h_x * inv_tz2 * dL_dJ02 + gx * inv_tz;
	const float dL_dty = y_grad_mul * -h_y * inv_tz2 * dL_dJ12 + gy * inv_tz;
	// Along a camera ray the projected mean is fixed and unfiltered covariance scales as z^-2.
	const float radial = cov.x * dL_da + cov.y * dL_db + cov.z * dL_dc;
	const float dL_dtz = -2.0f * inv_tz * radial - (ratios.x * dL_dtx + ratios.y * dL_dty) + dL_dz;

	if (out_dL_dRw2c != nullptr && out_dL_dtw2c != nullptr)
	{
		// 1. Translation grad: dL/dt_w2c = dL/d(mean_view)
		out_dL_dtw2c[0] += dL_dtx;
		out_dL_dtw2c[1] += dL_dty;
		out_dL_dtw2c[2] += dL_dtz;
		// 2. Mean projection rotation grad: outer(dL/d(mean_view), mean)
		out_dL_dRw2c[0] += dL_dtx * mean.x; out_dL_dRw2c[1] += dL_dtx * mean.y; out_dL_dRw2c[2] += dL_dtx * mean.z;
		out_dL_dRw2c[3] += dL_dty * mean.x; out_dL_dRw2c[4] += dL_dty * mean.y; out_dL_dRw2c[5] += dL_dty * mean.z;
		out_dL_dRw2c[6] += dL_dtz * mean.x; out_dL_dRw2c[7] += dL_dtz * mean.y; out_dL_dRw2c[8] += dL_dtz * mean.z;
		// 3. Covariance projection rotation grad: dL/dT0 = R * (scale * dL_du0), dL/dT1 = R * (scale * dL_du1)
		const vec3 s0 = scale * dL_du0;
		const vec3 s1 = scale * dL_du1;
		const vec3 dL_dT0 = R[0] * s0.x + R[1] * s0.y + R[2] * s0.z;
		const vec3 dL_dT1 = R[0] * s1.x + R[1] * s1.y + R[2] * s1.z;
		const float J00 = h_x * inv_tz;
		const float J02 = -(h_x * t.x) * inv_tz2;
		const float J11 = h_y * inv_tz;
		const float J12 = -(h_y * t.y) * inv_tz2;
		out_dL_dRw2c[0] += J00 * dL_dT0.x; out_dL_dRw2c[1] += J00 * dL_dT0.y; out_dL_dRw2c[2] += J00 * dL_dT0.z;
		out_dL_dRw2c[3] += J11 * dL_dT1.x; out_dL_dRw2c[4] += J11 * dL_dT1.y; out_dL_dRw2c[5] += J11 * dL_dT1.z;
		out_dL_dRw2c[6] += J02 * dL_dT0.x + J12 * dL_dT1.x;
		out_dL_dRw2c[7] += J02 * dL_dT0.y + J12 * dL_dT1.y;
		out_dL_dRw2c[8] += J02 * dL_dT0.z + J12 * dL_dT1.z;
	}

	return transformVec4x3Transpose({ dL_dtx, dL_dty, dL_dtz }, view_matrix);
}

struct GaussianActivations
{
	vec3 scale;
	vec4 rotation;
	float rotation_inv_norm;
	bool rotation_clamped;
};

__device__ __forceinline__ GaussianActivations activateGaussian(const vec3 scale_raw, const vec4 rotation_raw)
{
	const float norm_squared = rotationNormSquared(rotation_raw);
	const float inv_norm = rotationInverseNorm(norm_squared);
	return {activateScale(scale_raw), rotation_raw * inv_norm, inv_norm, norm_squared < kRotationNormSquaredFloor};
}

__device__ __forceinline__ vec4 quaternionNormalizationBackward(const vec4 rotation, const float inv_norm,
	const vec4 grad_normalized, const bool clamped)
{
	const float g_dot_q = clamped ? 0.0f : dot(grad_normalized, rotation);
	return (grad_normalized - rotation * g_dot_q) * inv_norm;
}

__device__ __forceinline__ void scaleRotationGrad(const GaussianActivations& act, const mat3& R,
	const mat3& grad_scaled_rotation, vec3& grad_scale, vec4& grad_rotation)
{
	const mat3 Rt = transpose(R);
	const mat3 dL_dMt = transpose(grad_scaled_rotation);
	const mat3 dL_dRt(dL_dMt[0] * act.scale.x, dL_dMt[1] * act.scale.y, dL_dMt[2] * act.scale.z);
	grad_scale = vec3(dot(Rt[0], dL_dRt[0]), dot(Rt[1], dL_dRt[1]), dot(Rt[2], dL_dRt[2]));
	grad_rotation = quatToRotationBackward(act.rotation, dL_dRt);
	grad_rotation = quaternionNormalizationBackward(act.rotation, act.rotation_inv_norm, grad_rotation, act.rotation_clamped);
}

__device__ __forceinline__ float2 meanGrad2D(const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color,
	const size_t f)
{
	return dL_dmean2D_conic_color[f].dL_dmean2D;
}
__device__ __forceinline__ float2 absGrad2D(const float2* __restrict__ dL_dmean2D_abs, const size_t f)
{
	return dL_dmean2D_abs != nullptr ? dL_dmean2D_abs[f] : make_float2(0.f, 0.f);
}

__device__ __forceinline__ void addDensificationStats(DensificationStats& stats, const float2 grad,
	const float2 abs_grad)
{
	stats.xyz_gradient_accum += length2D(grad.x, grad.y);
	stats.xyz_gradient_accum_abs += length2D(abs_grad.x, abs_grad.y);
	++stats.denom;
}

template<int B>
struct CovarianceBackwardResult
{
	float3 mean_gradient;
	float3 motion_gradient;
	float t_center_pos_gradient;
	float t_center_pos_views[B];
	unsigned int update_mask;
	OpacityEntropy opacity_only;
};

template<int B>
__device__ __forceinline__ bool renderGradientIsZero(
	const float* __restrict__ projected_grads, const float* __restrict__ dL_ddepth,
	const float2* __restrict__ dL_dflows2d, const int P, const int idx, const unsigned int visible_views)
{
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(visible_views, v))
			continue;
		if (projected_grads[projected_grads::opacityOffset(B, P) + (size_t)v * (size_t)P + (size_t)idx] != 0.f)
			return false;
		if (dL_ddepth != nullptr && dL_ddepth[(size_t)v * (size_t)P + (size_t)idx] != 0.f)
			return false;
		if (dL_dflows2d != nullptr)
		{
			const float2 vf = dL_dflows2d[(size_t)v * (size_t)P + (size_t)idx];
			if (vf.x != 0.f || vf.y != 0.f)
				return false;
		}
		const float4* const record = reinterpret_cast<const float4*>(projected_grads)
			+ projected_grads::kRecordVectors * ((size_t)v * (size_t)P + (size_t)idx);
		const float4 a = record[0], b = record[1];
		const uint32_t bits = __float_as_uint(a.x) | __float_as_uint(a.y) | __float_as_uint(a.z) | __float_as_uint(a.w)
			| __float_as_uint(b.x) | __float_as_uint(b.y) | __float_as_uint(b.z) | __float_as_uint(b.w);
		if ((bits & 0x7fffffffu) != 0u)
			return false;
	}
	return true;
}

__device__ __forceinline__ float viewTimestamp(const Temporal4DArgs& temporal, const int v)
{
	const int tcam = temporal.time_camera_ids[v];
	return temporal.timestamps[v] + (temporal.delta_time != nullptr && tcam >= 0 ? temporal.delta_time[tcam] : 0.0f);
}

__device__ __forceinline__ void fp32AdamScalar(float& param, float& m1, float& v2, const float g,
	const float lr, const float beta1, const float beta2, const float eps,
	const float inv_bc1, const float inv_bc2_sqrt)
{
	if (lr <= 0.0f)
		return;
	const float next_m = fmaf(beta1, m1, (1.0f - beta1) * g);
	const float next_v = fmaf(beta2, v2, (1.0f - beta2) * g * g);
	m1 = next_m;
	v2 = next_v;
	const float m_hat = next_m * inv_bc1;
	const float v_hat_sqrt = sqrtf(fmaxf(next_v, 0.0f)) * inv_bc2_sqrt;
	param -= lr * (m_hat / (v_hat_sqrt + eps));
}

template<int B>
struct BatchIntrinsics
{
	ViewIntrinsics view[B];
};
}

template<int B>
__device__ __forceinline__ CovarianceBackwardResult<B> computeCov2DAndStep(const int idx, const int P,
	const unsigned int visible_views, const float3* __restrict__ means, const vec3* __restrict__ scales,
	const vec4* __restrict__ rotations, const BatchIntrinsics<B>& intrinsics, const float* __restrict__ viewmatrix,
	const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color, const float2* __restrict__ dL_dmean2D_abs,
	const float* __restrict__ dL_ddepth, const float2* __restrict__ dL_dflows2d,
	const CameraImageIndicesFor<B>& image_indices, const AdamStep& step,
	const Temporal4DArgs& temporal, float3& mean, float& t_c, float& t_s, float3& vel)
{
	__shared__ float scale_gradient_warp[kShBatchThreads / 32][warpScratchFloats(3)];
	__shared__ float rotation_gradient_warp[kShBatchThreads / 32][warpScratchFloats(4)];
	const int lane = (int)(threadIdx.x & 31);
	const int warp = (int)(threadIdx.x >> 5);
	const bool valid = idx < P;
	const bool visible_any = visible_views != 0u;
	const bool is_4d = temporal.t_center != nullptr;
	CovarianceBackwardResult<B> result{};
	if (__any_sync(kFullMask, valid && (step.sparse == 0 || visible_any)))
		covAdamPrefetchWarpGaussians(step, idx - lane);
	vec3 scale_raw(0.0f);
	vec4 rotation_raw(0.0f);
	if (visible_any)
	{
		scale_raw = scales[idx];
		rotation_raw = loadRotation(rotations, idx);
		mean = means[idx];
		if (is_4d)
		{
			t_c = temporal.t_center[idx];
			t_s = temporal.t_scale[idx];
			vel = {temporal.motions[3 * idx + 0], temporal.motions[3 * idx + 1], temporal.motions[3 * idx + 2]};
		}
	}
	const bool skip_main_update = visible_any && step.sparse != 0
		&& renderGradientIsZero<B>(reinterpret_cast<const float*>(dL_dmean2D_conic_color), dL_ddepth, dL_dflows2d,
			P, idx, visible_views);
	mat3 R;
	GaussianActivations activations{};
	if (visible_any && !skip_main_update)
	{
		activations = activateGaussian(scale_raw, rotation_raw);
		R = quatToRotation(activations.rotation);
	}
	const unsigned int cov_views = skip_main_update ? 0u : visible_views;
	if (skip_main_update && step.entropy_weight != 0.0f)
	{
		const float raw = step.opacity_param[idx];
		result.opacity_only = opacityEntropy<B>(step, sigmoidApprox(raw), raw, visible_views);
	}

	static_assert(kRegisterViews == 2, "the register views below");
	const float2 grad2d_views[kRegisterViews] = {
		viewVisible(visible_views, 0) ? meanGrad2D(dL_dmean2D_conic_color, idx) : make_float2(0.f, 0.f),
		viewVisible(visible_views, 1) ? meanGrad2D(dL_dmean2D_conic_color, (size_t)P + idx) : make_float2(0.f, 0.f)};
	const auto grad2d = [&](const int v)
	{
		return v < kRegisterViews ? grad2d_views[v] : meanGrad2D(dL_dmean2D_conic_color, (size_t)P * (size_t)v + idx);
	};
	mat3 grad_scaled_rotation(0.0f);
	float3 mean_grad = {0.0f, 0.0f, 0.0f};
	float3 motion_grad = {0.0f, 0.0f, 0.0f};
	float tc_pos_grad = 0.0f;
	const bool track_pose = temporal.pose_grad != nullptr;
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		float p_Rw2c[9] = {0,0,0,0,0,0,0,0,0};
		float p_tw2c[3] = {0,0,0};
		const bool vis_v = viewVisible(cov_views, v);
		if (vis_v)
		{
			const float dt = is_4d ? (viewTimestamp(temporal, v) - t_c) : 0.0f;
			const float3 mean_v = is_4d
				? make_float3(fmaf(dt, vel.x, mean.x), fmaf(dt, vel.y, mean.y), fmaf(dt, vel.z, mean.z))
				: mean;
			const float dL_dz = dL_ddepth != nullptr ? dL_ddepth[(size_t)P * (size_t)v + (size_t)idx] : 0.0f;
			const float* const view_v = viewmatrix + 16u * (unsigned)image_indices.index[v];
			float3 mean_grad_v = computeCov2DBackward(idx, mean_v, activations.scale, R, intrinsics.view[v],
				view_v, dL_dmean2D_conic_color + (size_t)P * (size_t)v, grad2d(v), dL_dz, grad_scaled_rotation,
				track_pose ? p_Rw2c : nullptr, track_pose ? p_tw2c : nullptr);
			if (dL_dflows2d != nullptr && is_4d)
			{
				const float2 vf = dL_dflows2d[(size_t)P * (size_t)v + (size_t)idx];
				if (vf.x != 0.0f || vf.y != 0.0f)
				{
					const float3 mv = transformPoint4x3(mean_v, view_v);
					const float mcx = view_v[0] * vel.x + view_v[4] * vel.y + view_v[8] * vel.z;
					const float mcy = view_v[1] * vel.x + view_v[5] * vel.y + view_v[9] * vel.z;
					const float mcz = view_v[2] * vel.x + view_v[6] * vel.y + view_v[10] * vel.z;
					const float iz = rcpApprox(mv.z);
					const float iz2 = iz * iz;
					const float iz3 = iz * iz2;
					const float fx = intrinsics.view[v].focal_x;
					const float fy = intrinsics.view[v].focal_y;
					const float v_mcx = vf.x * fx * iz;
					const float v_mcy = vf.y * fy * iz;
					const float v_mcz = vf.x * (-fx * mv.x * iz2) + vf.y * (-fy * mv.y * iz2);
					const float3 v_mot_w = transformVec4x3Transpose({v_mcx, v_mcy, v_mcz}, view_v);
					motion_grad.x += v_mot_w.x;
					motion_grad.y += v_mot_w.y;
					motion_grad.z += v_mot_w.z;
					const float v_mvx = vf.x * (-fx * iz2 * mcz);
					const float v_mvy = vf.y * (-fy * iz2 * mcz);
					const float v_mvz = vf.x * (-fx * mcx * iz2 + 2.0f * fx * mv.x * mcz * iz3)
						+ vf.y * (-fy * mcy * iz2 + 2.0f * fy * mv.y * mcz * iz3);
					const float3 v_pos_w = transformVec4x3Transpose({v_mvx, v_mvy, v_mvz}, view_v);
					mean_grad_v.x += v_pos_w.x;
					mean_grad_v.y += v_pos_w.y;
					mean_grad_v.z += v_pos_w.z;
					if (track_pose)
					{
						p_tw2c[0] += v_mvx; p_tw2c[1] += v_mvy; p_tw2c[2] += v_mvz;
						p_Rw2c[0] += v_mvx * mean_v.x + v_mcx * vel.x;
						p_Rw2c[1] += v_mvx * mean_v.y + v_mcx * vel.y;
						p_Rw2c[2] += v_mvx * mean_v.z + v_mcx * vel.z;
						p_Rw2c[3] += v_mvy * mean_v.x + v_mcy * vel.x;
						p_Rw2c[4] += v_mvy * mean_v.y + v_mcy * vel.y;
						p_Rw2c[5] += v_mvy * mean_v.z + v_mcy * vel.z;
						p_Rw2c[6] += v_mvz * mean_v.x + v_mcz * vel.x;
						p_Rw2c[7] += v_mvz * mean_v.y + v_mcz * vel.y;
						p_Rw2c[8] += v_mvz * mean_v.z + v_mcz * vel.z;
					}
				}
			}
			mean_grad.x += mean_grad_v.x;
			mean_grad.y += mean_grad_v.y;
			mean_grad.z += mean_grad_v.z;
			if (is_4d)
			{
				motion_grad.x = fmaf(dt, mean_grad_v.x, motion_grad.x);
				motion_grad.y = fmaf(dt, mean_grad_v.y, motion_grad.y);
				motion_grad.z = fmaf(dt, mean_grad_v.z, motion_grad.z);
				const float tc_v = -(mean_grad_v.x * vel.x + mean_grad_v.y * vel.y + mean_grad_v.z * vel.z);
				tc_pos_grad += tc_v;
				result.t_center_pos_views[v] = tc_v;
			}
		}
		if (track_pose)
		{
			const int pcam = temporal.pose_camera_ids[v];
			if (pcam >= 0 && __any_sync(kFullMask, vis_v))
			{
				float* const gdst = temporal.pose_grad + (size_t)pcam * 12u;
				#pragma unroll
				for (int k = 0; k < 9; ++k)
				{
					float val = p_Rw2c[k];
					#pragma unroll
					for (int off = 16; off > 0; off >>= 1)
						val += __shfl_xor_sync(kFullMask, val, off);
					if (lane == 0 && val != 0.0f)
						atomicAdd(gdst + k, val);
				}
				#pragma unroll
				for (int k = 0; k < 3; ++k)
				{
					float val = p_tw2c[k];
					#pragma unroll
					for (int off = 16; off > 0; off >>= 1)
						val += __shfl_xor_sync(kFullMask, val, off);
					if (lane == 0 && val != 0.0f)
						atomicAdd(gdst + 9 + k, val);
				}
			}
		}
	}
	if (step.densification_stats != nullptr && visible_any)
	{
		DensificationStats stats = step.densification_stats[idx];
		#pragma unroll
		for (int v = 0; v < B; ++v)
			if (viewVisible(visible_views, v))
				addDensificationStats(stats, grad2d(v), absGrad2D(dL_dmean2D_abs, (size_t)P * (size_t)v + idx));
		stats.ever_visible = 1;
		step.densification_stats[idx] = stats;
	}
	if (visible_any && !skip_main_update)
	{
		result.mean_gradient = mean_grad;
		result.motion_gradient = motion_grad;
		result.t_center_pos_gradient = tc_pos_grad;
	}

	const bool update = valid && (step.sparse == 0 || visible_any) && !skip_main_update;
	vec3 grad_scale(0.f);
	vec4 grad_rotation(0.f);
	if (update && visible_any)
		scaleRotationGrad(activations, R, grad_scaled_rotation, grad_scale, grad_rotation);
	float* scale_warp = scale_gradient_warp[warp];
	float* rotation_warp = rotation_gradient_warp[warp];
	stageWarpGradient<3>(scale_warp, lane, {grad_scale.x, grad_scale.y, grad_scale.z});
	stageWarpGradient<4>(rotation_warp, lane, {grad_rotation.x, grad_rotation.y, grad_rotation.z, grad_rotation.w});
	const unsigned int update_mask = __ballot_sync(kFullMask, update);
	__syncwarp();
	mainAdamStepWarpGaussians<3, true>(step, step.scale_param, step.scale_moments, step.scale_exponents,
		idx, P, ScratchGradient{scale_warp}, update_mask, step.scale_step, kAdamStreamScale, 0.0f,
		step.ema_scaling);
	mainAdamStepWarpGaussians<4>(step, step.rotation_param, step.rotation_moments, step.rotation_exponents,
		idx, P, ScratchGradient{rotation_warp}, update_mask, step.rotation_step, kAdamStreamRotation, 0.0f);
	result.update_mask = update_mask;
	return result;
}

template<int B>
__device__ __forceinline__ void computeColorFromSHAndStep(const int idx, const int P, const unsigned int visible_views,
	const float3 mean, const float t_c, const float t_s, const float3 vel, const CovarianceBackwardResult<B>& covariance,
	const int degree, const float* __restrict__ viewmatrix, const signed char* __restrict__ sh_rest,
	const uint32_t* __restrict__ clamped_bits,
	const vec3* __restrict__ campos, const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color,
	const float* __restrict__ dL_dopacity, const CameraImageIndicesFor<B>& image_indices,
	const ShAdamState& sh_adam, const AdamStep& step, const Temporal4DArgs& temporal)
{
	extern __shared__ float sh_batch_view_stage[];
	const bool visible_any = visible_views != 0u;
	const bool is_4d = temporal.t_center != nullptr;
	const bool update_self = viewVisible(covariance.update_mask, threadIdx.x & 31);
	const unsigned int color_views = update_self ? visible_views : 0u;
	const bool warp_update_color = __any_sync(kFullMask, update_self);
	const vec3 pos(mean.x, mean.y, mean.z);
	vec3 xyz_accum(0.f);
	float3 motion_accum = {0.f, 0.f, 0.f};
	float tc_accum = 0.f;
	float tc_views[B];
	#pragma unroll
	for (int v = 0; v < B; ++v)
		tc_views[v] = visible_any ? covariance.t_center_pos_views[v] : 0.f;
	if (visible_any)
	{
		xyz_accum = vec3(covariance.mean_gradient.x, covariance.mean_gradient.y, covariance.mean_gradient.z);
		motion_accum = covariance.motion_gradient;
		tc_accum = covariance.t_center_pos_gradient;
	}
	constexpr int EARLY = B < 4 ? B : 4;
	vec3 color_gradient[EARLY];
	#pragma unroll
	for (int v = 0; v < EARLY; ++v)
		if (viewVisible(color_views, v))
			color_gradient[v] = colorGradient(dL_dmean2D_conic_color + (size_t)P * (size_t)v,
				clamped_bits + v * visibilityWords(P), B * visibilityWords(P), idx);
	const bool warp_visible = __any_sync(kFullMask, color_views != 0u);
	if (degree > 0 && warp_visible)
		shAdamPrefetchWarpGaussians(sh_adam, idx - (int)(threadIdx.x & 31), degree);
	if (warp_update_color)
	{
		const int lane = (int)(threadIdx.x & 31);
		const int warp_first_gaussian = idx - lane;
		const void* line = nullptr;
		if (lane == 0) line = step.opacity_param + warp_first_gaussian;
		else if (lane == 1) line = step.opacity_moments + warp_first_gaussian;
		if (line != nullptr)
			prefetchL2(line);
	}
	if (degree > 0 && warp_visible)
		shAdamPrefetchWarpValues(sh_adam, idx - (int)(threadIdx.x & 31), degree);
	if (warp_update_color)
		mainAdamPrefetchWarpGaussians(step, idx - (int)(threadIdx.x & 31));

	vec3 direction[kRegisterViews] = {vec3(0.f), vec3(0.f)};
	vec3 gradient[kRegisterViews] = {vec3(0.f), vec3(0.f)};
	const bool track_pose_sh = degree > 0 && temporal.pose_grad != nullptr;
	const int lane_sh = (int)(threadIdx.x & 31);
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		const bool cv = viewVisible(color_views, v);
		vec3 sh_pos_grad(0.f);
		if (cv)
		{
			vec3 direction_v(0.f);
			const vec3 gradient_v = v < EARLY ? color_gradient[v]
				: colorGradient(dL_dmean2D_conic_color + (size_t)P * (size_t)v, clamped_bits + v * visibilityWords(P),
					B * visibilityWords(P), idx);
			if (degree > 0)
			{
				const float dt = is_4d ? (viewTimestamp(temporal, v) - t_c) : 0.0f;
				const vec3 pos_v = is_4d
					? vec3(fmaf(dt, vel.x, pos.x), fmaf(dt, vel.y, pos.y), fmaf(dt, vel.z, pos.z))
					: pos;
				computeColorFromSHPositionGradient(idx, degree, pos_v, campos[image_indices.index[v]], sh_rest,
					gradient_v, direction_v, sh_pos_grad);
				xyz_accum += sh_pos_grad;
				if (is_4d)
				{
					motion_accum.x = fmaf(dt, sh_pos_grad.x, motion_accum.x);
					motion_accum.y = fmaf(dt, sh_pos_grad.y, motion_accum.y);
					motion_accum.z = fmaf(dt, sh_pos_grad.z, motion_accum.z);
					const float tc_sh = -(sh_pos_grad.x * vel.x + sh_pos_grad.y * vel.y + sh_pos_grad.z * vel.z);
					tc_accum += tc_sh;
					tc_views[v] += tc_sh;
				}
			}
			if (v < kRegisterViews)
			{
				direction[v] = direction_v;
				gradient[v] = gradient_v;
			}
			else
				shStoreBatchStage(sh_batch_view_stage, v - kRegisterViews, direction_v, gradient_v);
		}
		if (track_pose_sh)
		{
			const int pcam = temporal.pose_camera_ids[v];
			if (pcam >= 0 && __any_sync(kFullMask, cv))
			{
				float gx = sh_pos_grad.x, gy = sh_pos_grad.y, gz = sh_pos_grad.z;
				#pragma unroll
				for (int off = 16; off > 0; off >>= 1)
				{
					gx += __shfl_xor_sync(kFullMask, gx, off);
					gy += __shfl_xor_sync(kFullMask, gy, off);
					gz += __shfl_xor_sync(kFullMask, gz, off);
				}
				if (lane_sh == 0 && (gx != 0.0f || gy != 0.0f || gz != 0.0f))
				{
					// campos = -R_w2c^T @ t_w2c, dL/dcampos = -sh_pos_grad
					// => dL/dt_w2c += R_w2c @ sh_pos_grad, dL/dR_w2c += outer(t_w2c, sh_pos_grad)
					const float* const vm = viewmatrix + 16u * (unsigned)image_indices.index[v];
					const float tx = vm[12], ty = vm[13], tz = vm[14];
					const float dtx = vm[0] * gx + vm[4] * gy + vm[8] * gz;
					const float dty = vm[1] * gx + vm[5] * gy + vm[9] * gz;
					const float dtz = vm[2] * gx + vm[6] * gy + vm[10] * gz;
					float* const gdst = temporal.pose_grad + (size_t)pcam * 12u;
					atomicAdd(gdst + 0, tx * gx); atomicAdd(gdst + 1, tx * gy); atomicAdd(gdst + 2, tx * gz);
					atomicAdd(gdst + 3, ty * gx); atomicAdd(gdst + 4, ty * gy); atomicAdd(gdst + 5, ty * gz);
					atomicAdd(gdst + 6, tz * gx); atomicAdd(gdst + 7, tz * gy); atomicAdd(gdst + 8, tz * gz);
					atomicAdd(gdst + 9, dtx); atomicAdd(gdst + 10, dty); atomicAdd(gdst + 11, dtz);
				}
			}
		}
	}

	vec3 dc_gradient(0.f);
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(color_views, v))
			continue;
		vec3 gradient_v;
		if (v < kRegisterViews)
			gradient_v = gradient[v];
		else
			gradient_v = stagedGradient(shBatchStageBase(sh_batch_view_stage, v - kRegisterViews));
		dc_gradient = B == 1 ? SH_C0 * gradient_v : dc_gradient + SH_C0 * gradient_v;
	}
	__shared__ float xyz_gradient_warp[kShBatchThreads / 32][warpScratchFloats(3)];
	float* xyz_scratch = xyz_gradient_warp[threadIdx.x >> 5];
	stageWarpGradient<3>(xyz_scratch, (int)(threadIdx.x & 31), {xyz_accum.x, xyz_accum.y, xyz_accum.z});
	const unsigned int update_mask = covariance.update_mask;
	__syncwarp();
	const float dc_gradients[3] = {dc_gradient.x, dc_gradient.y, dc_gradient.z};
	dcAdamStepGaussian(step, idx, P, dc_gradients, update_self, update_mask);
	mainAdamStepWarpGaussians<3>(step, step.xyz_param, step.xyz_moments, step.xyz_exponents,
		idx, P, ScratchGradient{xyz_scratch}, update_mask, step.xyz_step, kAdamStreamXyz, 0.0f);

	float opacity_gradient = 0.0f;
	float opacity_entropy = 0.0f;
	bool opacity_step = update_self;
	if (covariance.opacity_only.applies)
	{
		opacity_step = true;
		opacity_entropy = covariance.opacity_only.gradient;
	}
	float ts_accum = 0.0f;
	if (update_self)
	{
		const float raw = step.opacity_param[idx];
		const float sig = sigmoidApprox(raw);
		if (!is_4d)
		{
			float accumulated = 0.0f;
			#pragma unroll
			for (int v = 0; v < B; ++v)
			{
				if (viewVisible(visible_views, v))
				{
					accumulated += dL_dopacity[(size_t)v * (size_t)P + (size_t)idx];
					if (temporal.reg_opacity_weight > 0.0f)
						accumulated += temporal.reg_opacity_weight / (float)(B * P);
				}
			}
			opacity_gradient = accumulated * (1.0f - sig) * sig;
		}
		else
		{
			const float inv_ts = exp2Approx(-t_s * kLog2e);
			float dL_do = 0.0f;
			#pragma unroll
			for (int v = 0; v < B; ++v)
			{
				if (!viewVisible(visible_views, v))
					continue;
				const float dt = viewTimestamp(temporal, v) - t_c;
				const float dt_s = dt * inv_ts;
				const float dt_s2 = dt_s * dt_s;
				const float trbf = exp2Approx(-dt_s2 * kLog2e);
				const float g_eff = dL_dopacity[(size_t)v * (size_t)P + (size_t)idx];
				dL_do = fmaf(g_eff, trbf, dL_do);
				const float eff_term = g_eff * sig * trbf;
				const float tc_op = eff_term * 2.0f * dt_s * inv_ts;
				tc_accum += tc_op;
				tc_views[v] += tc_op;
				ts_accum = fmaf(eff_term, 2.0f * dt_s2, ts_accum);
				if (temporal.reg_opacity_weight > 0.0f)
					dL_do += (temporal.reg_opacity_weight / (float)(B * P)) * trbf;
			}
			opacity_gradient = dL_do * (1.0f - sig) * sig;
		}
		if (step.entropy_weight != 0.0f)
			opacity_entropy = opacityEntropy<B>(step, sig, raw, visible_views).gradient;
	}
	mainAdamStepWarpGaussians<1>(step, step.opacity_param, step.opacity_moments, step.opacity_exponents, idx, P,
		RegisterGradient{opacity_gradient}, __ballot_sync(kFullMask, opacity_step), step.opacity_step,
		kAdamStreamOpacity, opacity_entropy, step.ema_opacity);

	if (is_4d && update_self)
	{
		if (temporal.t_scale_weight > 0.0f && t_s < temporal.t_scale_min)
		{
			const float deficit = temporal.t_scale_min - t_s;
			ts_accum -= 2.0f * temporal.t_scale_weight * deficit / (float)P;
		}
		float next_tc = t_c, next_ts = t_s;
		fp32AdamScalar(next_tc, temporal.t_center_m1[idx], temporal.t_center_v2[idx], tc_accum,
			temporal.t_center_lr, temporal.beta1, temporal.beta2, temporal.eps,
			temporal.inv_bc1, temporal.inv_bc2_sqrt);
		fp32AdamScalar(next_ts, temporal.t_scale_m1[idx], temporal.t_scale_v2[idx], ts_accum,
			temporal.t_scale_lr, temporal.beta1, temporal.beta2, temporal.eps,
			temporal.inv_bc1, temporal.inv_bc2_sqrt);
		temporal.t_center[idx] = next_tc;
		temporal.t_scale[idx] = next_ts;
		float vx = vel.x, vy = vel.y, vz = vel.z;
		fp32AdamScalar(vx, temporal.motions_m1[3 * idx + 0], temporal.motions_v2[3 * idx + 0], motion_accum.x,
			temporal.motion_lr, temporal.beta1, temporal.beta2, temporal.eps,
			temporal.inv_bc1, temporal.inv_bc2_sqrt);
		fp32AdamScalar(vy, temporal.motions_m1[3 * idx + 1], temporal.motions_v2[3 * idx + 1], motion_accum.y,
			temporal.motion_lr, temporal.beta1, temporal.beta2, temporal.eps,
			temporal.inv_bc1, temporal.inv_bc2_sqrt);
		fp32AdamScalar(vz, temporal.motions_m1[3 * idx + 2], temporal.motions_v2[3 * idx + 2], motion_accum.z,
			temporal.motion_lr, temporal.beta1, temporal.beta2, temporal.eps,
			temporal.inv_bc1, temporal.inv_bc2_sqrt);
		temporal.motions[3 * idx + 0] = vx;
		temporal.motions[3 * idx + 1] = vy;
		temporal.motions[3 * idx + 2] = vz;
	}

	if (is_4d && temporal.delta_time_grad != nullptr)
	{
		#pragma unroll
		for (int v = 0; v < B; ++v)
		{
			const int tcam = temporal.time_camera_ids[v];
			if (tcam < 0)
				continue;
			float val = (update_self && viewVisible(visible_views, v)) ? -tc_views[v] : 0.0f;
			#pragma unroll
			for (int off = 16; off > 0; off >>= 1)
				val += __shfl_xor_sync(kFullMask, val, off);
			if ((threadIdx.x & 31) == 0 && val != 0.0f)
				atomicAdd(temporal.delta_time_grad + tcam, val);
		}
	}

	shAdamStepGaussian<B>(sh_adam, idx, degree, direction, gradient, color_views, sh_batch_view_stage,
		step.sh_step, step.inv_bias_correction2_sqrt, step.adam_step);
}

template<int B>
__global__ void __launch_bounds__(kShBatchThreads) preprocessAndStepCUDA(const int P, const int degree,
	const float3* __restrict__ means, const unsigned int* __restrict__ visibility_filter_bits,
	const vec3* __restrict__ scales, const vec4* __restrict__ rotations, const BatchIntrinsics<B> intrinsics,
	const float* __restrict__ viewmatrix, const signed char* __restrict__ sh_rest,
	const uint32_t* __restrict__ clamped_bits, const vec3* __restrict__ campos,
	const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color, const float2* __restrict__ dL_dmean2D_abs,
	const float* __restrict__ dL_dopacity, const float* __restrict__ dL_ddepth, const float2* __restrict__ dL_dflows2d,
	const CameraImageIndicesFor<B> image_indices,
	const __grid_constant__ ShAdamState sh_adam, const __grid_constant__ AdamStep step,
	const __grid_constant__ Temporal4DArgs temporal)
{
	if (pair_overflow::overflowed())
		return;
	static_assert(B >= 1 && B <= kMaxBatchViews, "one to kMaxBatchViews views");
	const int idx = (int)descendingBlockThreadRank();
	unsigned int visible_views = 0u;
	if constexpr (B == 1)
		visible_views = idx < P && gaussianVisible(visibility_filter_bits, idx);
	else if (idx < P)
	{
		#pragma unroll
		for (int v = 0; v < B; ++v)
			visible_views |= (unsigned int)gaussianVisible(visibility_filter_bits + v * visibilityWords(P), idx) << v;
	}
	float3 mean = {0.0f, 0.0f, 0.0f};
	float t_c = 0.0f, t_s = 0.0f;
	float3 vel = {0.0f, 0.0f, 0.0f};
	const auto covariance = computeCov2DAndStep<B>(idx, P, visible_views, means, scales,
		rotations, intrinsics, viewmatrix, dL_dmean2D_conic_color, dL_dmean2D_abs, dL_ddepth, dL_dflows2d,
		image_indices, step, temporal, mean, t_c, t_s, vel);
	computeColorFromSHAndStep<B>(idx, P, visible_views, mean, t_c, t_s, vel, covariance, degree, viewmatrix, sh_rest,
		clamped_bits, campos, dL_dmean2D_conic_color, dL_dopacity, image_indices, sh_adam, step, temporal);
}

__global__ void stepDeltaTimeAdamCUDA(const int B, const __grid_constant__ Temporal4DArgs temporal)
{
	if (pair_overflow::overflowed())
		return;
	const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	if (c >= temporal.num_time_cameras)
		return;
	int count = 0;
	for (int v = 0; v < B; ++v)
		if (temporal.time_camera_ids[v] == c)
			++count;
	const float g_render = temporal.delta_time_grad[c];
	temporal.delta_time_grad[c] = 0.0f;
	if (count == 0)
		return;
	float dt_val = temporal.delta_time[c];
	const float g_reg = 2.0f * temporal.time_reg_weight * dt_val * ((float)count / (float)B);
	fp32AdamScalar(dt_val, temporal.delta_time_m1[c], temporal.delta_time_v2[c], g_render + g_reg,
		temporal.delta_time_lr, temporal.beta1, temporal.beta2, temporal.eps,
		temporal.inv_bc1, temporal.inv_bc2_sqrt);
	temporal.delta_time[c] = dt_val;
}

void BACKWARD::preprocessAndStep(int B, int P, int degree, const float3* means,
	const unsigned int* visibility_filter_bits, const vec3* scales, const vec4* rotations, int width, int height,
	const float* tan_fovx, const float* tan_fovy, const float* cx, const float* cy, const float* viewmatrix,
	const signed char* sh_rest, const uint32_t* clamped_bits, const vec3* campos,
	const Mean2DConicColorGrad* dL_dmean2D_conic_color, const float2* dL_dmean2D_abs, const float* dL_dopacity,
	const float* dL_ddepth, const float2* dL_dflows2d, const CameraImageIndices& image_indices, const ShAdamState& sh,
	const AdamStep& step, const Temporal4DArgs& temporal, cudaStream_t stream, launch_graph::List* record)
{
	dispatchBatch<1>(B, [&](auto b) {
		constexpr int batch = decltype(b)::value;
		BatchIntrinsics<batch> intrinsics;
		for (int v = 0; v < batch; ++v)
			intrinsics.view[v] = viewIntrinsics(width, height, tan_fovx[v], tan_fovy[v],
				cx != nullptr ? cx[v] : -1.0f, cy != nullptr ? cy[v] : -1.0f);
		launch_graph::launchOrRecord(stream, record, preprocessAndStepCUDA<batch>, dim3(blocksFor(P, kShBatchThreads)),
			dim3(kShBatchThreads), shBatchStageBytes(batch),
			P, degree, means, visibility_filter_bits, scales, rotations,
			intrinsics, viewmatrix, sh_rest, clamped_bits, campos, dL_dmean2D_conic_color, dL_dmean2D_abs,
			dL_dopacity, dL_ddepth, dL_dflows2d, CameraImageIndicesFor<batch>(image_indices), sh, step, temporal);
	});
}

void BACKWARD::stepDeltaTimeAdam(int B, const Temporal4DArgs& temporal, cudaStream_t stream, launch_graph::List* record)
{
	if (temporal.delta_time == nullptr || temporal.num_time_cameras <= 0 || temporal.delta_time_lr <= 0.0f)
		return;
	constexpr int kThreads = 64;
	launch_graph::launchOrRecord(stream, record, stepDeltaTimeAdamCUDA,
		dim3(blocksFor(temporal.num_time_cameras, kThreads)), dim3(kThreads), 0u, B, temporal);
}

void BACKWARD::loadStepKernels(int B)
{
	dispatchBatch<1>(B, [](auto b) { loadKernels("backward kernel load", preprocessAndStepCUDA<decltype(b)::value>); });
}
