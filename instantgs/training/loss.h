#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace launch_graph { struct Record; }

void recordLoss(launch_graph::Record& record, const __half2* pixels, const uint8_t* const* targets,
                const uint8_t* const* fg_masks, const int* valid_heights, const int* valid_widths,
                uint32_t mask_composite_bits, const float* bg_colors_per_view, const float* bg_color_default,
                __half2* gradient, int views, int channels, int height, int width,
                float C1, float C2, float lambda_l1, float lambda_dssim, float lambda_l2);
cudaError_t loadLossKernel(int views);
