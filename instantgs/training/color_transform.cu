#include "training/color_transform.h"

#include "common/cuda.cuh"
#include "common/launch_graph.h"
#include "common/overflow.cuh"
#include "rasterizer/projection.cuh"

REGISTER_PAIR_OVERFLOW_TU

namespace
{
constexpr float kLumaR = 0.299f;
constexpr float kLumaG = 0.587f;
constexpr float kLumaB = 0.114f;
constexpr int kMaxGridW = 16;

__device__ __forceinline__ size_t bilGridIndex(int cam, int ch, int w, int y, int x,
	int GW, int GY, int GX)
{
	return ((((size_t)cam * 12u + (size_t)ch) * (size_t)GW + (size_t)w) * (size_t)GY + (size_t)y) * (size_t)GX
		+ (size_t)x;
}

struct TrilinearWeights
{
	int x0, x1, y0, y1, w0, w1;
	float wx0, wx1, wy0, wy1, ww0, ww1;
	float luma_in_range;
};

__device__ __forceinline__ TrilinearWeights computeTrilinear(float px, float py, float r, float g, float b,
	int vW, int vH, int GX, int GY, int GW)
{
	const float nx = fminf(fmaxf((px + 0.5f) / (float)vW, 0.0f), 1.0f);
	const float ny = fminf(fmaxf((py + 0.5f) / (float)vH, 0.0f), 1.0f);
	const float luma_raw = kLumaR * r + kLumaG * g + kLumaB * b;
	const float luma_in = (luma_raw > 0.0f && luma_raw < 1.0f) ? 1.0f : 0.0f;
	const float nz = fminf(fmaxf(luma_raw, 0.0f), 1.0f);

	const float fx = nx * (float)(GX - 1);
	const float fy = ny * (float)(GY - 1);
	const float fw = nz * (float)(GW - 1);

	const int x0 = min(max((int)floorf(fx), 0), GX - 1);
	const int y0 = min(max((int)floorf(fy), 0), GY - 1);
	const int w0 = min(max((int)floorf(fw), 0), GW - 1);
	const int x1 = min(x0 + 1, GX - 1);
	const int y1 = min(y0 + 1, GY - 1);
	const int w1 = min(w0 + 1, GW - 1);
	const float tx = fx - (float)x0;
	const float ty = fy - (float)y0;
	const float tw = fw - (float)w0;
	return {x0, x1, y0, y1, w0, w1, 1.0f - tx, tx, 1.0f - ty, ty, 1.0f - tw, tw, luma_in};
}

__device__ __forceinline__ void sampleBilateralAffine(const float* __restrict__ grid, int cam,
	int GW, int GY, int GX, const TrilinearWeights& tw, float (&a)[12], float (&da_dw)[12])
{
	const float c00 = tw.wy0 * tw.wx0;
	const float c01 = tw.wy0 * tw.wx1;
	const float c10 = tw.wy1 * tw.wx0;
	const float c11 = tw.wy1 * tw.wx1;
	const float w_scale = (float)(GW - 1) * tw.luma_in_range;
	#pragma unroll
	for (int k = 0; k < 12; ++k)
	{
		const float v000 = grid[bilGridIndex(cam, k, tw.w0, tw.y0, tw.x0, GW, GY, GX)];
		const float v001 = grid[bilGridIndex(cam, k, tw.w0, tw.y0, tw.x1, GW, GY, GX)];
		const float v010 = grid[bilGridIndex(cam, k, tw.w0, tw.y1, tw.x0, GW, GY, GX)];
		const float v011 = grid[bilGridIndex(cam, k, tw.w0, tw.y1, tw.x1, GW, GY, GX)];
		const float v100 = grid[bilGridIndex(cam, k, tw.w1, tw.y0, tw.x0, GW, GY, GX)];
		const float v101 = grid[bilGridIndex(cam, k, tw.w1, tw.y0, tw.x1, GW, GY, GX)];
		const float v110 = grid[bilGridIndex(cam, k, tw.w1, tw.y1, tw.x0, GW, GY, GX)];
		const float v111 = grid[bilGridIndex(cam, k, tw.w1, tw.y1, tw.x1, GW, GY, GX)];
		const float s0 = c00 * v000 + c01 * v001 + c10 * v010 + c11 * v011;
		const float s1 = c00 * v100 + c01 * v101 + c10 * v110 + c11 * v111;
		a[k] = tw.ww0 * s0 + tw.ww1 * s1;
		da_dw[k] = (s1 - s0) * w_scale;
	}
}

__device__ __forceinline__ float loadExitTransmittance(const uint32_t* __restrict__ n_contrib,
	int v, int H, int W, int y, int x)
{
	const uint32_t px2_count = (uint32_t)W * (uint32_t)pixel2Rows(H);
	const uint32_t state_base = (uint32_t)v * 2u * px2_count;
	const uint2* const pairs = reinterpret_cast<const uint2*>(n_contrib + state_base);
	const uint2 words = pairs[(size_t)(y >> 1) * W + x];
	const uint32_t word = (y & 1) ? words.y : words.x;
	const __half T_h = __ushort_as_half((unsigned short)(word >> kContributorBits));
	return fminf(fmaxf(__half2float(T_h) * kHalfColorInvScale, 0.0f), 1.0f);
}

__device__ __forceinline__ float alphaGate(const ColorTransformArgs& args, const uint32_t* __restrict__ n_contrib,
	int v, int H, int W, int y, int x)
{
	if (args.use_rendered_alpha && n_contrib != nullptr)
		return 1.0f - loadExitTransmittance(n_contrib, v, H, W, y, x);
	if (args.use_alpha && args.fg_mask[v] != nullptr)
		return byteToNormalized(args.fg_mask[v][(size_t)y * W + x]);
	return 1.0f;
}

__device__ __forceinline__ void cellPixelRange(int g, int G, int vDim, int& lo, int& hi)
{
	if (G <= 1)
	{
		lo = 0;
		hi = vDim - 1;
		return;
	}
	const float inv = (float)vDim / (float)(G - 1);
	lo = (g == 0) ? 0 : max(0, (int)floorf((float)(g - 1) * inv - 0.5f) - 1);
	hi = (g == G - 1) ? (vDim - 1) : min(vDim - 1, (int)ceilf((float)(g + 1) * inv - 0.5f) + 1);
}

__global__ void colorTransformForwardCUDA(int B, int H, int W,
	const __half2* __restrict__ in_px2, const uint32_t* __restrict__ n_contrib,
	__half2* __restrict__ out_px2, const __grid_constant__ ColorTransformArgs args)
{
	if (pair_overflow::overflowed())
		return;
	const int px2_rows = pixel2Rows(H);
	const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	const int ry = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	const int v = (int)blockIdx.z;
	if (x >= W || ry >= px2_rows || v >= B)
		return;

	const size_t px2_count = (size_t)W * (size_t)px2_rows;
	const size_t base = (size_t)v * 3u * px2_count + (size_t)ry * W + x;
	const __half2 hr = in_px2[base + 0u * px2_count];
	const __half2 hg = in_px2[base + 1u * px2_count];
	const __half2 hb = in_px2[base + 2u * px2_count];

	const int cid = args.camera_ids[v];
	if (cid < 0 || cid >= args.num_cameras || args.params == nullptr || args.mode == ColorTransformMode::kNone)
	{
		out_px2[base + 0u * px2_count] = hr;
		out_px2[base + 1u * px2_count] = hg;
		out_px2[base + 2u * px2_count] = hb;
		return;
	}

	const int vW = args.valid_w[v] > 0 ? args.valid_w[v] : W;
	const int vH = args.valid_h[v] > 0 ? args.valid_h[v] : H;
	float r_in[2] = {__low2float(hr), __high2float(hr)};
	float g_in[2] = {__low2float(hg), __high2float(hg)};
	float b_in[2] = {__low2float(hb), __high2float(hb)};
	float r_out[2], g_out[2], b_out[2];

	#pragma unroll
	for (int m = 0; m < 2; ++m)
	{
		const int y = 2 * ry + m;
		if (y >= vH || x >= vW)
		{
			r_out[m] = r_in[m];
			g_out[m] = g_in[m];
			b_out[m] = b_in[m];
			continue;
		}
		const float r = r_in[m], g = g_in[m], b = b_in[m];
		float yr, yg, yb;
		if (args.mode == ColorTransformMode::kBilateral)
		{
			const TrilinearWeights tw = computeTrilinear((float)x, (float)y, r, g, b, vW, vH,
				args.grid_X, args.grid_Y, args.grid_W);
			float a[12], da_dw[12];
			sampleBilateralAffine(args.params, cid, args.grid_W, args.grid_Y, args.grid_X, tw, a, da_dw);
			yr = a[0] * r + a[1] * g + a[2] * b + a[3];
			yg = a[4] * r + a[5] * g + a[6] * b + a[7];
			yb = a[8] * r + a[9] * g + a[10] * b + a[11];
		}
		else
		{
			const float* p = args.params + (size_t)cid * 12u;
			yr = r + p[0] * r + p[1] * g + p[2] * b + p[3];
			yg = g + p[4] * r + p[5] * g + p[6] * b + p[7];
			yb = b + p[8] * r + p[9] * g + p[10] * b + p[11];
		}
		const float alpha = alphaGate(args, n_contrib, v, H, W, y, x);
		r_out[m] = fmaf(alpha, yr - r, r);
		g_out[m] = fmaf(alpha, yg - g, g);
		b_out[m] = fmaf(alpha, yb - b, b);
	}

	out_px2[base + 0u * px2_count] = __floats2half2_rn(r_out[0], r_out[1]);
	out_px2[base + 1u * px2_count] = __floats2half2_rn(g_out[0], g_out[1]);
	out_px2[base + 2u * px2_count] = __floats2half2_rn(b_out[0], b_out[1]);
}

// Contention-free cell-parallel bilateral grid gradient accumulation:
// 1 block per (gx, gy, v) accumulates all 12*GW entries in shared memory, then emits ONE atomicAdd per entry.
__global__ void __launch_bounds__(256) bilateralGridGradCellCUDA(int B, int H, int W,
	const __half2* __restrict__ in_px2, const uint32_t* __restrict__ n_contrib,
	const __half2* __restrict__ grad_px2, const __grid_constant__ ColorTransformArgs args)
{
	if (pair_overflow::overflowed())
		return;
	const int gx = (int)blockIdx.x;
	const int gy = (int)blockIdx.y;
	const int v = (int)blockIdx.z;
	const int cid = args.camera_ids[v];
	if (cid < 0 || cid >= args.num_cameras)
		return;

	const int GW = args.grid_W;
	const int GY = args.grid_Y;
	const int GX = args.grid_X;
	const int n_smem = 12 * GW;
	__shared__ float s_acc[12 * kMaxGridW];
	for (int i = (int)threadIdx.x; i < n_smem; i += (int)blockDim.x)
		s_acc[i] = 0.0f;
	__syncthreads();

	const int vW = args.valid_w[v] > 0 ? args.valid_w[v] : W;
	const int vH = args.valid_h[v] > 0 ? args.valid_h[v] : H;
	int x_lo, x_hi, y_lo, y_hi;
	cellPixelRange(gx, GX, vW, x_lo, x_hi);
	cellPixelRange(gy, GY, vH, y_lo, y_hi);
	const int span_x = x_hi - x_lo + 1;
	const int span_y = y_hi - y_lo + 1;
	const int total_px = span_x * span_y;

	const int px2_rows = pixel2Rows(H);
	const size_t px2_count = (size_t)W * (size_t)px2_rows;
	const size_t view_base = (size_t)v * 3u * px2_count;
	const float inv_grad_scale = 1.0f / ((float)B * pixelGradientScale(H * W));

	for (int idx = (int)threadIdx.x; idx < total_px; idx += (int)blockDim.x)
	{
		const int y = y_lo + idx / span_x;
		const int x = x_lo + idx % span_x;
		const size_t off = view_base + (size_t)(y >> 1) * W + x;
		const __half2 hr = in_px2[off + 0u * px2_count];
		const __half2 hg = in_px2[off + 1u * px2_count];
		const __half2 hb = in_px2[off + 2u * px2_count];
		const __half2 dhr = grad_px2[off + 0u * px2_count];
		const __half2 dhg = grad_px2[off + 1u * px2_count];
		const __half2 dhb = grad_px2[off + 2u * px2_count];
		const bool odd = (y & 1) != 0;
		const float r = odd ? __high2float(hr) : __low2float(hr);
		const float g = odd ? __high2float(hg) : __low2float(hg);
		const float b = odd ? __high2float(hb) : __low2float(hb);
		const float dr = odd ? __high2float(dhr) : __low2float(dhr);
		const float dg = odd ? __high2float(dhg) : __low2float(dhg);
		const float db = odd ? __high2float(dhb) : __low2float(dhb);

		const float alpha = alphaGate(args, n_contrib, v, H, W, y, x);
		const float scale = alpha * inv_grad_scale;
		const float sr = dr * scale, sg = dg * scale, sb = db * scale;
		if (sr == 0.0f && sg == 0.0f && sb == 0.0f)
			continue;

		const TrilinearWeights tw = computeTrilinear((float)x, (float)y, r, g, b, vW, vH, GX, GY, GW);
		const float wx = (tw.x0 == gx ? tw.wx0 : 0.0f) + (tw.x1 == gx ? tw.wx1 : 0.0f);
		const float wy = (tw.y0 == gy ? tw.wy0 : 0.0f) + (tw.y1 == gy ? tw.wy1 : 0.0f);
		const float wxy = wx * wy;
		if (wxy == 0.0f)
			continue;

		const float ga[12] = {
			sr * r, sr * g, sr * b, sr,
			sg * r, sg * g, sg * b, sg,
			sb * r, sb * g, sb * b, sb
		};
		const float w0_f = wxy * tw.ww0;
		const float w1_f = wxy * tw.ww1;
		#pragma unroll
		for (int k = 0; k < 12; ++k)
		{
			if (w0_f != 0.0f) atomicAdd(s_acc + k * GW + tw.w0, ga[k] * w0_f);
			if (w1_f != 0.0f) atomicAdd(s_acc + k * GW + tw.w1, ga[k] * w1_f);
		}
	}
	__syncthreads();

	for (int i = (int)threadIdx.x; i < n_smem; i += (int)blockDim.x)
	{
		const float val = s_acc[i];
		if (val != 0.0f)
		{
			const int k = i / GW;
			const int gw = i % GW;
			atomicAdd(args.grad + bilGridIndex(cid, k, gw, gy, gx, GW, GY, GX), val);
		}
	}
}

// Block-reduced gradient accumulation for CameraColorTransform (12 params/cam).
__global__ void __launch_bounds__(256) cameraColorGradBlockCUDA(int B, int H, int W,
	const __half2* __restrict__ in_px2, const uint32_t* __restrict__ n_contrib,
	const __half2* __restrict__ grad_px2, const __grid_constant__ ColorTransformArgs args)
{
	if (pair_overflow::overflowed())
		return;
	const int v = (int)blockIdx.y;
	const int cid = args.camera_ids[v];
	if (cid < 0 || cid >= args.num_cameras)
		return;

	__shared__ float s_acc[12];
	if (threadIdx.x < 12)
		s_acc[threadIdx.x] = 0.0f;
	__syncthreads();

	const int vW = args.valid_w[v] > 0 ? args.valid_w[v] : W;
	const int vH = args.valid_h[v] > 0 ? args.valid_h[v] : H;
	const int px2_rows = pixel2Rows(H);
	const size_t px2_count = (size_t)W * (size_t)px2_rows;
	const size_t view_base = (size_t)v * 3u * px2_count;
	const float inv_grad_scale = 1.0f / ((float)B * pixelGradientScale(H * W));

	float loc[12] = {};
	const int total_px = vW * vH;
	const int stride = (int)(gridDim.x * blockDim.x);
	for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < total_px; idx += stride)
	{
		const int y = idx / vW;
		const int x = idx % vW;
		const size_t off = view_base + (size_t)(y >> 1) * W + x;
		const __half2 hr = in_px2[off + 0u * px2_count];
		const __half2 hg = in_px2[off + 1u * px2_count];
		const __half2 hb = in_px2[off + 2u * px2_count];
		const __half2 dhr = grad_px2[off + 0u * px2_count];
		const __half2 dhg = grad_px2[off + 1u * px2_count];
		const __half2 dhb = grad_px2[off + 2u * px2_count];
		const bool odd = (y & 1) != 0;
		const float r = odd ? __high2float(hr) : __low2float(hr);
		const float g = odd ? __high2float(hg) : __low2float(hg);
		const float b = odd ? __high2float(hb) : __low2float(hb);
		const float dr = odd ? __high2float(dhr) : __low2float(dhr);
		const float dg = odd ? __high2float(dhg) : __low2float(dhg);
		const float db = odd ? __high2float(dhb) : __low2float(dhb);
		const float scale = alphaGate(args, n_contrib, v, H, W, y, x) * inv_grad_scale;
		const float sr = dr * scale, sg = dg * scale, sb = db * scale;
		loc[0] += sr * r; loc[1] += sr * g; loc[2] += sr * b; loc[3] += sr;
		loc[4] += sg * r; loc[5] += sg * g; loc[6] += sg * b; loc[7] += sg;
		loc[8] += sb * r; loc[9] += sb * g; loc[10] += sb * b; loc[11] += sb;
	}
	#pragma unroll
	for (int k = 0; k < 12; ++k)
	{
		float wsum = loc[k];
		#pragma unroll
		for (int off_s = 16; off_s > 0; off_s >>= 1)
			wsum += __shfl_down_sync(kFullMask, wsum, off_s);
		if ((threadIdx.x & 31) == 0 && wsum != 0.0f)
			atomicAdd(s_acc + k, wsum);
	}
	__syncthreads();
	if (threadIdx.x < 12 && s_acc[threadIdx.x] != 0.0f)
		atomicAdd(args.grad + (size_t)cid * 12u + threadIdx.x, s_acc[threadIdx.x]);
}

// Zero-atomic pixel VJP: overwrites grad_px2 with dL/d(raw_color).
__global__ void colorTransformBackwardPixelsCUDA(int B, int H, int W,
	const __half2* __restrict__ in_px2, const uint32_t* __restrict__ n_contrib,
	__half2* __restrict__ grad_px2, const __grid_constant__ ColorTransformArgs args)
{
	if (pair_overflow::overflowed())
		return;
	const int px2_rows = pixel2Rows(H);
	const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	const int ry = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	const int v = (int)blockIdx.z;
	if (x >= W || ry >= px2_rows || v >= B)
		return;

	const int cid = args.camera_ids[v];
	if (cid < 0 || cid >= args.num_cameras || args.params == nullptr || args.mode == ColorTransformMode::kNone)
		return;

	const size_t px2_count = (size_t)W * (size_t)px2_rows;
	const size_t base = (size_t)v * 3u * px2_count + (size_t)ry * W + x;
	const __half2 hr = in_px2[base + 0u * px2_count];
	const __half2 hg = in_px2[base + 1u * px2_count];
	const __half2 hb = in_px2[base + 2u * px2_count];
	const __half2 dhr = grad_px2[base + 0u * px2_count];
	const __half2 dhg = grad_px2[base + 1u * px2_count];
	const __half2 dhb = grad_px2[base + 2u * px2_count];

	const int vW = args.valid_w[v] > 0 ? args.valid_w[v] : W;
	const int vH = args.valid_h[v] > 0 ? args.valid_h[v] : H;
	float r_in[2] = {__low2float(hr), __high2float(hr)};
	float g_in[2] = {__low2float(hg), __high2float(hg)};
	float b_in[2] = {__low2float(hb), __high2float(hb)};
	float gr_in[2] = {__low2float(dhr), __high2float(dhr)};
	float gg_in[2] = {__low2float(dhg), __high2float(dhg)};
	float gb_in[2] = {__low2float(dhb), __high2float(dhb)};
	float gr_out[2], gg_out[2], gb_out[2];

	#pragma unroll
	for (int m = 0; m < 2; ++m)
	{
		const int y = 2 * ry + m;
		if (y >= vH || x >= vW)
		{
			gr_out[m] = gr_in[m];
			gg_out[m] = gg_in[m];
			gb_out[m] = gb_in[m];
			continue;
		}
		const float r = r_in[m], g = g_in[m], b = b_in[m];
		const float dr = gr_in[m], dg = gg_in[m], db = gb_in[m];
		const float alpha = alphaGate(args, n_contrib, v, H, W, y, x);
		const float dyr = dr * alpha, dyg = dg * alpha, dyb = db * alpha;
		const float pass = 1.0f - alpha;

		if (args.mode == ColorTransformMode::kBilateral)
		{
			const TrilinearWeights tw = computeTrilinear((float)x, (float)y, r, g, b, vW, vH,
				args.grid_X, args.grid_Y, args.grid_W);
			float a[12], da_dw[12];
			sampleBilateralAffine(args.params, cid, args.grid_W, args.grid_Y, args.grid_X, tw, a, da_dw);
			float dxr = a[0] * dyr + a[4] * dyg + a[8] * dyb;
			float dxg = a[1] * dyr + a[5] * dyg + a[9] * dyb;
			float dxb = a[2] * dyr + a[6] * dyg + a[10] * dyb;
			const float d_luma = dyr * (da_dw[0] * r + da_dw[1] * g + da_dw[2] * b + da_dw[3])
				+ dyg * (da_dw[4] * r + da_dw[5] * g + da_dw[6] * b + da_dw[7])
				+ dyb * (da_dw[8] * r + da_dw[9] * g + da_dw[10] * b + da_dw[11]);
			dxr += d_luma * kLumaR;
			dxg += d_luma * kLumaG;
			dxb += d_luma * kLumaB;
			gr_out[m] = dxr + pass * dr;
			gg_out[m] = dxg + pass * dg;
			gb_out[m] = dxb + pass * db;
		}
		else
		{
			const float* p = args.params + (size_t)cid * 12u;
			const float dxr = (1.0f + p[0]) * dyr + p[4] * dyg + p[8] * dyb;
			const float dxg = p[1] * dyr + (1.0f + p[5]) * dyg + p[9] * dyb;
			const float dxb = p[2] * dyr + p[6] * dyg + (1.0f + p[10]) * dyb;
			gr_out[m] = dxr + pass * dr;
			gg_out[m] = dxg + pass * dg;
			gb_out[m] = dxb + pass * db;
		}
	}

	grad_px2[base + 0u * px2_count] = __floats2half2_rn(gr_out[0], gr_out[1]);
	grad_px2[base + 1u * px2_count] = __floats2half2_rn(gg_out[0], gg_out[1]);
	grad_px2[base + 2u * px2_count] = __floats2half2_rn(gb_out[0], gb_out[1]);
}

__global__ void stepBilateralGridAdamCUDA(int C, int GW, int GY, int GX,
	float* __restrict__ params, float* __restrict__ grad, float* __restrict__ m1, float* __restrict__ v2,
	float lr, float tv_weight, float beta1, float beta2, float eps, float inv_bc1, float inv_bc2_sqrt)
{
	if (pair_overflow::overflowed())
		return;
	const size_t total = (size_t)C * 12u * (size_t)GW * (size_t)GY * (size_t)GX;
	const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= total)
		return;

	size_t rem = idx;
	const int x = (int)(rem % (size_t)GX); rem /= (size_t)GX;
	const int y = (int)(rem % (size_t)GY); rem /= (size_t)GY;
	const int w = (int)(rem % (size_t)GW); rem /= (size_t)GW;
	const int k = (int)(rem % 12u); rem /= 12u;
	const int c = (int)rem;

	float g = grad[idx];
	grad[idx] = 0.0f;

	const float val = params[idx];
	if (tv_weight > 0.0f)
	{
		float g_tv = 0.0f;
		if (GX > 1)
		{
			const float sx = 2.0f / (float)((size_t)C * 12u * GW * GY * (GX - 1));
			float d = 0.0f;
			if (x > 0) d += val - params[bilGridIndex(c, k, w, y, x - 1, GW, GY, GX)];
			if (x + 1 < GX) d += val - params[bilGridIndex(c, k, w, y, x + 1, GW, GY, GX)];
			g_tv += sx * d;
		}
		if (GY > 1)
		{
			const float sy = 2.0f / (float)((size_t)C * 12u * GW * (GY - 1) * GX);
			float d = 0.0f;
			if (y > 0) d += val - params[bilGridIndex(c, k, w, y - 1, x, GW, GY, GX)];
			if (y + 1 < GY) d += val - params[bilGridIndex(c, k, w, y + 1, x, GW, GY, GX)];
			g_tv += sy * d;
		}
		if (GW > 1)
		{
			const float sw = 2.0f / (float)((size_t)C * 12u * (GW - 1) * GY * GX);
			float d = 0.0f;
			if (w > 0) d += val - params[bilGridIndex(c, k, w - 1, y, x, GW, GY, GX)];
			if (w + 1 < GW) d += val - params[bilGridIndex(c, k, w + 1, y, x, GW, GY, GX)];
			g_tv += sw * d;
		}
		g += tv_weight * g_tv;
	}

	if (lr > 0.0f)
	{
		const float next_m = fmaf(beta1, m1[idx], (1.0f - beta1) * g);
		const float next_v = fmaf(beta2, v2[idx], (1.0f - beta2) * g * g);
		m1[idx] = next_m;
		v2[idx] = next_v;
		const float m_hat = next_m * inv_bc1;
		const float v_hat = sqrtf(fmaxf(next_v, 0.0f)) * inv_bc2_sqrt;
		params[idx] = val - lr * (m_hat / (v_hat + eps));
	}
}

__global__ void stepCameraColorAdamCUDA(int total,
	float* __restrict__ params, float* __restrict__ grad, float* __restrict__ m1, float* __restrict__ v2,
	float lr, float beta1, float beta2, float eps, float inv_bc1, float inv_bc2_sqrt)
{
	if (pair_overflow::overflowed())
		return;
	const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	if (idx >= total)
		return;
	const float g = grad[idx];
	grad[idx] = 0.0f;
	if (lr > 0.0f)
	{
		const float next_m = fmaf(beta1, m1[idx], (1.0f - beta1) * g);
		const float next_v = fmaf(beta2, v2[idx], (1.0f - beta2) * g * g);
		m1[idx] = next_m;
		v2[idx] = next_v;
		const float m_hat = next_m * inv_bc1;
		const float v_hat = sqrtf(fmaxf(next_v, 0.0f)) * inv_bc2_sqrt;
		params[idx] -= lr * (m_hat / (v_hat + eps));
	}
}

__global__ void bgGridForwardCUDA(int B, int H, int W, const __grid_constant__ BgGridArgs args)
{
	if (pair_overflow::overflowed())
		return;
	const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	const int v = (int)blockIdx.z;
	if (x >= W || y >= H || v >= B)
		return;
	const uint8_t* const src = args.bg_u8[v];
	float* const dst = args.bg_f32[v];
	if (src == nullptr || dst == nullptr)
		return;

	const size_t plane = (size_t)H * (size_t)W;
	const size_t off = (size_t)y * W + x;
	const float r = byteToNormalized(src[0u * plane + off]);
	const float g = byteToNormalized(src[1u * plane + off]);
	const float b = byteToNormalized(src[2u * plane + off]);

	const int cid = args.camera_ids[v];
	const int vW = args.valid_w[v] > 0 ? args.valid_w[v] : W;
	const int vH = args.valid_h[v] > 0 ? args.valid_h[v] : H;
	if (cid < 0 || cid >= args.num_cameras || x >= vW || y >= vH)
	{
		dst[0u * plane + off] = r;
		dst[1u * plane + off] = g;
		dst[2u * plane + off] = b;
		return;
	}
	const TrilinearWeights tw = computeTrilinear((float)x, (float)y, r, g, b, vW, vH,
		args.grid_X, args.grid_Y, args.grid_W);
	float a[12], da_dw[12];
	sampleBilateralAffine(args.params, cid, args.grid_W, args.grid_Y, args.grid_X, tw, a, da_dw);
	dst[0u * plane + off] = a[0] * r + a[1] * g + a[2] * b + a[3];
	dst[1u * plane + off] = a[4] * r + a[5] * g + a[6] * b + a[7];
	dst[2u * plane + off] = a[8] * r + a[9] * g + a[10] * b + a[11];
}

// Contention-free cell-parallel background bilateral grid gradient accumulation.
__global__ void __launch_bounds__(256) bgGridBackwardCellCUDA(int B, int H, int W,
	const uint32_t* __restrict__ n_contrib, const __half2* __restrict__ dL_dx_px2,
	const __grid_constant__ BgGridArgs args)
{
	if (pair_overflow::overflowed())
		return;
	const int gx = (int)blockIdx.x;
	const int gy = (int)blockIdx.y;
	const int v = (int)blockIdx.z;
	const uint8_t* const src = args.bg_u8[v];
	const int cid = args.camera_ids[v];
	if (src == nullptr || cid < 0 || cid >= args.num_cameras)
		return;

	const int GW = args.grid_W;
	const int GY = args.grid_Y;
	const int GX = args.grid_X;
	const int n_smem = 12 * GW;
	__shared__ float s_acc[12 * kMaxGridW];
	for (int i = (int)threadIdx.x; i < n_smem; i += (int)blockDim.x)
		s_acc[i] = 0.0f;
	__syncthreads();

	const int vW = args.valid_w[v] > 0 ? args.valid_w[v] : W;
	const int vH = args.valid_h[v] > 0 ? args.valid_h[v] : H;
	int x_lo, x_hi, y_lo, y_hi;
	cellPixelRange(gx, GX, vW, x_lo, x_hi);
	cellPixelRange(gy, GY, vH, y_lo, y_hi);
	const int span_x = x_hi - x_lo + 1;
	const int span_y = y_hi - y_lo + 1;
	const int total_px = span_x * span_y;

	const size_t plane = (size_t)H * (size_t)W;
	const int px2_rows = pixel2Rows(H);
	const size_t px2_count = (size_t)W * (size_t)px2_rows;
	const size_t view_base = (size_t)v * 3u * px2_count;
	const float inv_grad_scale = 1.0f / ((float)B * pixelGradientScale(H * W));

	for (int idx = (int)threadIdx.x; idx < total_px; idx += (int)blockDim.x)
	{
		const int y = y_lo + idx / span_x;
		const int x = x_lo + idx % span_x;
		const size_t off = (size_t)y * W + x;
		if (args.trusted_mask[v] != nullptr && args.trusted_mask[v][off] == 0u)
			continue;
		const float T = loadExitTransmittance(n_contrib, v, H, W, y, x);
		if (T <= 0.0f)
			continue;

		const size_t p_off = view_base + (size_t)(y >> 1) * W + x;
		const __half2 hr = dL_dx_px2[p_off + 0u * px2_count];
		const __half2 hg = dL_dx_px2[p_off + 1u * px2_count];
		const __half2 hb = dL_dx_px2[p_off + 2u * px2_count];
		const bool odd = (y & 1) != 0;
		const float gr = odd ? __high2float(hr) : __low2float(hr);
		const float gg = odd ? __high2float(hg) : __low2float(hg);
		const float gb = odd ? __high2float(hb) : __low2float(hb);
		const float scale = T * inv_grad_scale;
		const float sr = gr * scale, sg = gg * scale, sb = gb * scale;
		if (sr == 0.0f && sg == 0.0f && sb == 0.0f)
			continue;

		const float r = byteToNormalized(src[0u * plane + off]);
		const float g = byteToNormalized(src[1u * plane + off]);
		const float b = byteToNormalized(src[2u * plane + off]);
		const TrilinearWeights tw = computeTrilinear((float)x, (float)y, r, g, b, vW, vH, GX, GY, GW);
		const float wx = (tw.x0 == gx ? tw.wx0 : 0.0f) + (tw.x1 == gx ? tw.wx1 : 0.0f);
		const float wy = (tw.y0 == gy ? tw.wy0 : 0.0f) + (tw.y1 == gy ? tw.wy1 : 0.0f);
		const float wxy = wx * wy;
		if (wxy == 0.0f)
			continue;

		const float ga[12] = {
			sr * r, sr * g, sr * b, sr,
			sg * r, sg * g, sg * b, sg,
			sb * r, sb * g, sb * b, sb
		};
		const float w0_f = wxy * tw.ww0;
		const float w1_f = wxy * tw.ww1;
		#pragma unroll
		for (int k = 0; k < 12; ++k)
		{
			if (w0_f != 0.0f) atomicAdd(s_acc + k * GW + tw.w0, ga[k] * w0_f);
			if (w1_f != 0.0f) atomicAdd(s_acc + k * GW + tw.w1, ga[k] * w1_f);
		}
	}
	__syncthreads();

	for (int i = (int)threadIdx.x; i < n_smem; i += (int)blockDim.x)
	{
		const float val = s_acc[i];
		if (val != 0.0f)
		{
			const int k = i / GW;
			const int gw = i % GW;
			atomicAdd(args.grad + bilGridIndex(cid, k, gw, gy, gx, GW, GY, GX), val);
		}
	}
}

__global__ void unpackPx2ToNchwCUDA(int B, int H, int W, const __half2* __restrict__ in_px2, __half* __restrict__ out_nchw)
{
	const int px2_rows = pixel2Rows(H);
	const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	const int ry = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	const int vc = (int)blockIdx.z;
	if (x >= W || ry >= px2_rows || vc >= B * 3)
		return;
	const size_t px2_count = (size_t)W * (size_t)px2_rows;
	const __half2 h = in_px2[(size_t)vc * px2_count + (size_t)ry * W + x];
	const size_t plane = (size_t)H * (size_t)W;
	const size_t y0 = (size_t)(2 * ry);
	out_nchw[(size_t)vc * plane + y0 * W + x] = __low2half(h);
	if (y0 + 1u < (size_t)H)
		out_nchw[(size_t)vc * plane + (y0 + 1u) * W + x] = __high2half(h);
}

__global__ void addNchwGradToPx2CUDA(int B, int H, int W, const __half* __restrict__ grad_nchw,
	__half2* __restrict__ grad_px2, float scale)
{
	const int px2_rows = pixel2Rows(H);
	const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	const int ry = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	const int vc = (int)blockIdx.z;
	if (x >= W || ry >= px2_rows || vc >= B * 3)
		return;
	const size_t px2_count = (size_t)W * (size_t)px2_rows;
	const size_t plane = (size_t)H * (size_t)W;
	const size_t y0 = (size_t)(2 * ry);
	const float g0 = __half2float(grad_nchw[(size_t)vc * plane + y0 * W + x]) * scale;
	const float g1 = (y0 + 1u < (size_t)H)
		? __half2float(grad_nchw[(size_t)vc * plane + (y0 + 1u) * W + x]) * scale : 0.0f;
	const size_t dst = (size_t)vc * px2_count + (size_t)ry * W + x;
	const __half2 cur = grad_px2[dst];
	grad_px2[dst] = __floats2half2_rn(__low2float(cur) + g0, __high2float(cur) + g1);
}
}

void COLOR_TRANSFORM::forward(int B, int H, int W, const __half2* in_px2, const uint32_t* n_contrib,
	__half2* out_px2, const ColorTransformArgs& args, cudaStream_t stream, launch_graph::List* record)
{
	if (args.mode == ColorTransformMode::kNone || args.params == nullptr)
		return;
	const dim3 block(16, 16, 1);
	const dim3 grid(blocksFor(W, 16), blocksFor(pixel2Rows(H), 16), (unsigned int)B);
	launch_graph::launchOrRecord(stream, record, colorTransformForwardCUDA, grid, block, 0u,
		B, H, W, in_px2, n_contrib, out_px2, args);
}

void COLOR_TRANSFORM::backwardAndStep(int B, int H, int W, const __half2* in_px2, const uint32_t* n_contrib,
	__half2* grad_px2, const ColorTransformArgs& args, cudaStream_t stream, launch_graph::List* record)
{
	if (args.mode == ColorTransformMode::kNone || args.params == nullptr)
		return;
	// 1. Accumulate parameter gradients FIRST while grad_px2 still holds dL/d(transformed).
	if (args.lr > 0.0f && args.grad != nullptr)
	{
		if (args.mode == ColorTransformMode::kBilateral)
		{
			const dim3 cell_grid((unsigned int)args.grid_X, (unsigned int)args.grid_Y, (unsigned int)B);
			launch_graph::launchOrRecord(stream, record, bilateralGridGradCellCUDA, cell_grid, dim3(256), 0u,
				B, H, W, in_px2, n_contrib, grad_px2, args);
		}
		else
		{
			const dim3 red_grid(64u, (unsigned int)B, 1u);
			launch_graph::launchOrRecord(stream, record, cameraColorGradBlockCUDA, red_grid, dim3(256), 0u,
				B, H, W, in_px2, n_contrib, grad_px2, args);
		}
	}
	// 2. Transform grad_px2 in-place to dL/d(raw_color) (zero atomics!).
	const dim3 block(16, 16, 1);
	const dim3 grid(blocksFor(W, 16), blocksFor(pixel2Rows(H), 16), (unsigned int)B);
	launch_graph::launchOrRecord(stream, record, colorTransformBackwardPixelsCUDA, grid, block, 0u,
		B, H, W, in_px2, n_contrib, grad_px2, args);
	// 3. Apply FP32 Adam + TV regularization on color transform parameters.
	if (args.lr > 0.0f && args.grad != nullptr)
	{
		if (args.mode == ColorTransformMode::kBilateral)
		{
			const int total = args.num_cameras * 12 * args.grid_W * args.grid_Y * args.grid_X;
			launch_graph::launchOrRecord(stream, record, stepBilateralGridAdamCUDA,
				dim3(blocksFor(total, 256)), dim3(256), 0u,
				args.num_cameras, args.grid_W, args.grid_Y, args.grid_X,
				args.params, args.grad, args.m1, args.v2, args.lr, args.tv_weight,
				args.beta1, args.beta2, args.eps, args.inv_bc1, args.inv_bc2_sqrt);
		}
		else
		{
			const int total = args.num_cameras * 12;
			launch_graph::launchOrRecord(stream, record, stepCameraColorAdamCUDA,
				dim3(blocksFor(total, 64)), dim3(64), 0u,
				total, args.params, args.grad, args.m1, args.v2, args.lr,
				args.beta1, args.beta2, args.eps, args.inv_bc1, args.inv_bc2_sqrt);
		}
	}
}

void COLOR_TRANSFORM::bgGridForward(int B, int H, int W, const BgGridArgs& args,
	cudaStream_t stream, launch_graph::List* record)
{
	if (!args.enabled || args.params == nullptr)
		return;
	const dim3 block(16, 16, 1);
	const dim3 grid(blocksFor(W, 16), blocksFor(H, 16), (unsigned int)B);
	launch_graph::launchOrRecord(stream, record, bgGridForwardCUDA, grid, block, 0u, B, H, W, args);
}

void COLOR_TRANSFORM::bgGridBackwardAndStep(int B, int H, int W, const uint32_t* n_contrib,
	const __half2* dL_dx_px2, const BgGridArgs& args, cudaStream_t stream, launch_graph::List* record)
{
	if (!args.enabled || args.params == nullptr || args.grad == nullptr || args.lr <= 0.0f)
		return;
	const dim3 cell_grid((unsigned int)args.grid_X, (unsigned int)args.grid_Y, (unsigned int)B);
	launch_graph::launchOrRecord(stream, record, bgGridBackwardCellCUDA, cell_grid, dim3(256), 0u,
		B, H, W, n_contrib, dL_dx_px2, args);
	const int total = args.num_cameras * 12 * args.grid_W * args.grid_Y * args.grid_X;
	launch_graph::launchOrRecord(stream, record, stepBilateralGridAdamCUDA,
		dim3(blocksFor(total, 256)), dim3(256), 0u,
		args.num_cameras, args.grid_W, args.grid_Y, args.grid_X,
		args.params, args.grad, args.m1, args.v2, args.lr, args.tv_weight,
		args.beta1, args.beta2, args.eps, args.inv_bc1, args.inv_bc2_sqrt);
}

void COLOR_TRANSFORM::unpackPx2ToNchw(int B, int H, int W, const __half2* in_px2, __half* out_nchw, cudaStream_t stream)
{
	const dim3 block(16, 16, 1);
	const dim3 grid(blocksFor(W, 16), blocksFor(pixel2Rows(H), 16), (unsigned int)(B * 3));
	launch_graph::launchKernel(stream, unpackPx2ToNchwCUDA, grid, block, 0u, B, H, W, in_px2, out_nchw);
}

void COLOR_TRANSFORM::addNchwGradToPx2(int B, int H, int W, const __half* grad_nchw, __half2* grad_px2,
	cudaStream_t stream)
{
	const float scale = (float)B * pixelGradientScale(H * W);
	const dim3 block(16, 16, 1);
	const dim3 grid(blocksFor(W, 16), blocksFor(pixel2Rows(H), 16), (unsigned int)(B * 3));
	launch_graph::launchKernel(stream, addNchwGradToPx2CUDA, grid, block, 0u, B, H, W, grad_nchw, grad_px2, scale);
}
