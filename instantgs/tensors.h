#pragma once
#include <ATen/core/Tensor.h>
#include <array>
#include <cstdint>
#include "common/formats.h"

namespace instantgs {
struct GaussianParameters;
constexpr at::ScalarType renderImageDtype(FORWARD::Variant variant)
{
	return variant == FORWARD::Variant::kRenderFP16 ? at::kHalf : at::kByte;
}

struct Camera;
struct ForwardScratch;

using RenderForward = at::Tensor(const at::Tensor& background, const GaussianParameters& parameters,
	const Camera& camera, int degree, float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& out, float depth_scale);

template <FORWARD::Variant VARIANT>
RenderForward renderForward;

std::pair<at::Tensor, at::Tensor> renderForwardWithDepth(const at::Tensor& background,
	const GaussianParameters& parameters, const Camera& camera, int degree, float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& color_out, const at::Tensor& depth_out, float depth_scale);

std::pair<at::Tensor, at::Tensor> renderForwardWithFlow(const at::Tensor& background,
	const GaussianParameters& parameters, const Camera& camera, int degree, float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& color_out, const at::Tensor& flow_out, float depth_scale);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> renderForwardAll(const at::Tensor& background,
	const GaussianParameters& parameters, const Camera& camera, int degree, float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& color_out, const at::Tensor& alpha_out,
	const at::Tensor& depth_out, const at::Tensor& flow_out, float depth_scale);
}

void ReserveStateBufferCUDA(at::Tensor& buffer, const int64_t n, const char* field);
int64_t StateBufferBytesCUDA();
