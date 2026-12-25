#include "training/training.h"
#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "rasterizer/buffers.h"
#include "rasterizer/rasterizer.h"
#include "training/color_transform.h"
#include "training/loss.h"

namespace instantgs {

namespace {
const uint32_t* stateNContribPtr(const at::Tensor& imgBuffer, int B, int H, int W)
{
  const size_t words = CudaRasterizer::contributorWords(B, W, H);
  const int total_tiles = B * horizontalTiles(W) * verticalTiles(H);
  auto cursor = reinterpret_cast<std::uintptr_t>(imgBuffer.data_ptr());
  auto imgState = CudaRasterizer::ImageState::fromChunk(cursor, words, total_tiles, B == 1);
  return imgState.n_contrib;
}

ColorTransformArgs makeColorTransformForwardArgs(const TrainingSceneArgs& s, const TrainingDrawArgs& d)
{
  ColorTransformArgs a{};
  if (s.color_tf_mode == 0 || !s.color_tf_params.defined() || s.color_tf_params.numel() == 0)
    return a;
  const int B = static_cast<int>(d.tan_fovx.size());
  a.mode = static_cast<ColorTransformMode>(s.color_tf_mode);
  a.num_cameras = s.num_color_cameras;
  a.grid_W = s.color_tf_grid_w;
  a.grid_Y = s.color_tf_grid_y;
  a.grid_X = s.color_tf_grid_x;
  a.params = s.color_tf_params.data_ptr<float>();
  a.use_alpha = s.color_tf_use_alpha;
  a.use_rendered_alpha = s.use_spatial_bg;
  for (int v = 0; v < B; ++v) {
    a.camera_ids[v] = v < (int)d.color_camera_ids.size() ? d.color_camera_ids[v] : -1;
    a.valid_h[v] = v < (int)d.valid_heights.size() ? d.valid_heights[v] : d.image_height;
    a.valid_w[v] = v < (int)d.valid_widths.size() ? d.valid_widths[v] : d.image_width;
    if (v < (int)d.fg_masks.size() && d.fg_masks[v].defined() && d.fg_masks[v].numel() > 0)
      a.fg_mask[v] = d.fg_masks[v].data_ptr<uint8_t>();
  }
  return a;
}
}

void TrainingState::train_step(size_t iteration)
{
  const auto& camera_batch = camera_batches.at(iteration).value();
  const auto& settings = camera_batch.settings;
  const auto& pixels = camera_batch.pixels;
  const MainAdamBindArgs bind{
      settings.use_sparse_adam, static_cast<int64_t>(iteration), settings.entropy_weight,
      settings.collect_densification_stats ? statistics.densification_statistics : at::Tensor{},
      settings.scale_reg, adam.schedule[iteration]};
  const auto gaussian_count = parameters.xyz.size(0);
  TrainingCall& call = [&]() -> TrainingCall& {
    if (adam.registered_model == &adam_tensors && adam.registered_gaussians == gaussian_count)
      return bindTrainingStep(execution, optimizer, bind);
    at::NoGradGuard no_grad;
    optimizer.registerGaussians(adam_tensors, gaussian_count, adam);
    return bindTrainingStep(execution, optimizer, bind);
  }();
  auto render_pkg = render(call, camera_batch);
  sh_degree->value = settings.sh_degree;

  const auto& targets = camera_batch.targets;
  const int views = targets.size(), channels = targets[0].size(0);
  const int height = targets[0].size(1), width = targets[0].size(2);

  const auto ctf_args = makeColorTransformForwardArgs(scene_args, camera_batch.draw);
  const __half2* loss_input_px2 = reinterpret_cast<const __half2*>(pixels.color_px2.data_ptr());
  if (ctf_args.mode != ColorTransformMode::kNone && pixels.transformed_px2.defined()) {
    const bool graph = execution.list.count > 0;
    const cudaStream_t stream = graph ? nullptr : c10::cuda::getCurrentCUDAStream().stream();
    COLOR_TRANSFORM::forward(views, height, width, loss_input_px2,
        stateNContribPtr(scene_args.imgBuffer, views, height, width),
        reinterpret_cast<__half2*>(pixels.transformed_px2.data_ptr()),
        ctf_args, stream, graph ? &execution.list : nullptr);
    loss_input_px2 = reinterpret_cast<const __half2*>(pixels.transformed_px2.data_ptr());
  }

  const uint8_t* target_data[kMaxBatchViews];
  const uint8_t* fg_mask_data[kMaxBatchViews];
  for (int view = 0; view < views; ++view) {
    target_data[view] = targets[view].data_ptr<uint8_t>();
    const auto& mask = camera_batch.draw.fg_masks[view];
    fg_mask_data[view] = (mask.defined() && mask.numel() > 0) ? mask.data_ptr<uint8_t>() : nullptr;
  }
  const int loss_record = execution.list.count;
  recordLoss(execution.list.recs[loss_record], loss_input_px2,
      target_data, fg_mask_data, camera_batch.draw.valid_heights.data(), camera_batch.draw.valid_widths.data(),
      camera_batch.draw.mask_composite_bits,
      camera_batch.draw.bg_colors.empty() ? nullptr : camera_batch.draw.bg_colors.data(),
      bg_color.data(),
      reinterpret_cast<__half2*>(pixels.gradient_px2.data_ptr()), views, channels, height, width,
      loss.c1, loss.c2, loss.lambda_l1, loss.lambda_dssim, loss.lambda_l2);
  ++execution.list.count;
  logTrainingLoss(execution, call, loss_record, targets, pixels.gradient_px2, pixels.gradient);

  backwardAndApplyAdam(execution, render_pkg.context, render_pkg.projected_grads, pixels.gradient, optimizer);
  if (camera_batch.freq_cameras) {
    const auto& context = render_pkg.context;
    const int B = static_cast<int>(context.draw.tan_fovx.size());
    const int P = context.scene.means3D.size(0);
    const auto forward_statistics = geometryStatistics(context.scene.geomBuffer, context.cov2D_depth, B, P);
    const auto projected_grads = projectedGradTensor(render_pkg.projected_grads, B, P);
    UpdateFreqStatsCUDA(call, *camera_batch.freq_cameras, camera_batch.draw.tan_fovx, camera_batch.draw.tan_fovy,
        camera_batch.draw.cx, camera_batch.draw.cy,
        freq_settings, forward_statistics, parameters,
        projected_grads, pixels.gradient_px2, statistics, probes);
  }
  completeTrainingStep(execution, optimizer);
  if (camera_batch.ema_order == EmaOrder::AfterAdamWithoutDensity) {
    CheckPairOverflowCUDA(execution, optimizer, PairCountMode::Consume);
    optimizer.startEma(parameters.opacity, parameters.scaling, tail);
  }
}

at::Tensor TrainingState::forward_loss_step(size_t iteration)
{
  const auto& camera_batch = camera_batches.at(iteration).value();
  const auto& settings = camera_batch.settings;
  const auto& pixels = camera_batch.pixels;
  const MainAdamBindArgs bind{
      settings.use_sparse_adam, static_cast<int64_t>(iteration), settings.entropy_weight,
      settings.collect_densification_stats ? statistics.densification_statistics : at::Tensor{},
      settings.scale_reg, adam.schedule[iteration]};
  const auto gaussian_count = parameters.xyz.size(0);
  TrainingCall& call = [&]() -> TrainingCall& {
    if (adam.registered_model == &adam_tensors && adam.registered_gaussians == gaussian_count)
      return bindTrainingStep(execution, optimizer, bind);
    at::NoGradGuard no_grad;
    optimizer.registerGaussians(adam_tensors, gaussian_count, adam);
    return bindTrainingStep(execution, optimizer, bind);
  }();
  auto render_pkg = render(call, camera_batch);
  sh_degree->value = settings.sh_degree;

  const auto& targets = camera_batch.targets;
  const int views = targets.size(), channels = targets[0].size(0);
  const int height = targets[0].size(1), width = targets[0].size(2);

  const auto ctf_args = makeColorTransformForwardArgs(scene_args, camera_batch.draw);
  const __half2* loss_input_px2 = reinterpret_cast<const __half2*>(pixels.color_px2.data_ptr());
  if (ctf_args.mode != ColorTransformMode::kNone && pixels.transformed_px2.defined()) {
    const bool graph = execution.list.count > 0;
    const cudaStream_t stream = graph ? nullptr : c10::cuda::getCurrentCUDAStream().stream();
    COLOR_TRANSFORM::forward(views, height, width, loss_input_px2,
        stateNContribPtr(scene_args.imgBuffer, views, height, width),
        reinterpret_cast<__half2*>(pixels.transformed_px2.data_ptr()),
        ctf_args, stream, graph ? &execution.list : nullptr);
    loss_input_px2 = reinterpret_cast<const __half2*>(pixels.transformed_px2.data_ptr());
  }

  const uint8_t* target_data[kMaxBatchViews];
  const uint8_t* fg_mask_data[kMaxBatchViews];
  for (int view = 0; view < views; ++view) {
    target_data[view] = targets[view].data_ptr<uint8_t>();
    const auto& mask = camera_batch.draw.fg_masks[view];
    fg_mask_data[view] = (mask.defined() && mask.numel() > 0) ? mask.data_ptr<uint8_t>() : nullptr;
  }
  const int loss_record = execution.list.count;
  recordLoss(execution.list.recs[loss_record], loss_input_px2,
      target_data, fg_mask_data, camera_batch.draw.valid_heights.data(), camera_batch.draw.valid_widths.data(),
      camera_batch.draw.mask_composite_bits,
      camera_batch.draw.bg_colors.empty() ? nullptr : camera_batch.draw.bg_colors.data(),
      bg_color.data(),
      reinterpret_cast<__half2*>(pixels.gradient_px2.data_ptr()), views, channels, height, width,
      loss.c1, loss.c2, loss.lambda_l1, loss.lambda_dssim, loss.lambda_l2);
  ++execution.list.count;
  logTrainingLoss(execution, call, loss_record, targets, pixels.gradient_px2, pixels.gradient);

  // Flush forward + colortf + L1/DSSIM loss directly onto stream so PyTorch LPIPS sees ready pixels
  launchPendingIteration(execution);
  launchRemainingLoss(execution);

  const int64_t need = static_cast<int64_t>(views) * 3 * height * width;
  if (buffers.lpips_nchw.numel() < need)
    buffers.lpips_nchw = buffers.lpips_nchw.new_empty({need});
  auto out_nchw = buffers.lpips_nchw.slice(0, 0, need).view({views, 3, height, width});
  COLOR_TRANSFORM::unpackPx2ToNchw(views, height, width, loss_input_px2,
      reinterpret_cast<__half*>(out_nchw.data_ptr()), c10::cuda::getCurrentCUDAStream());

  pending_split_render.emplace(std::move(render_pkg));
  pending_split_call = &call;
  return out_nchw;
}

void TrainingState::backward_step(size_t iteration, const std::optional<at::Tensor>& extra_grad_nchw)
{
  TORCH_CHECK(pending_split_render.has_value() && pending_split_call != nullptr,
      "backward_step called without matching forward_loss_step");
  const auto& camera_batch = camera_batches.at(iteration).value();
  const auto& pixels = camera_batch.pixels;
  auto render_pkg = std::move(*pending_split_render);
  pending_split_render.reset();
  TrainingCall& call = *pending_split_call;
  pending_split_call = nullptr;

  if (extra_grad_nchw.has_value() && extra_grad_nchw->defined() && extra_grad_nchw->numel() > 0) {
    const auto g = extra_grad_nchw->to(at::kHalf).contiguous();
    const int views = static_cast<int>(camera_batch.targets.size());
    const int height = static_cast<int>(camera_batch.targets[0].size(1));
    const int width = static_cast<int>(camera_batch.targets[0].size(2));
    COLOR_TRANSFORM::addNchwGradToPx2(views, height, width,
        reinterpret_cast<const __half*>(g.data_ptr()),
        reinterpret_cast<__half2*>(pixels.gradient_px2.data_ptr()),
        c10::cuda::getCurrentCUDAStream());
  }

  backwardAndApplyAdam(execution, render_pkg.context, render_pkg.projected_grads, pixels.gradient, optimizer);
  if (camera_batch.freq_cameras) {
    const auto& context = render_pkg.context;
    const int B = static_cast<int>(context.draw.tan_fovx.size());
    const int P = context.scene.means3D.size(0);
    const auto forward_statistics = geometryStatistics(context.scene.geomBuffer, context.cov2D_depth, B, P);
    const auto projected_grads = projectedGradTensor(render_pkg.projected_grads, B, P);
    UpdateFreqStatsCUDA(call, *camera_batch.freq_cameras, camera_batch.draw.tan_fovx, camera_batch.draw.tan_fovy,
        camera_batch.draw.cx, camera_batch.draw.cy,
        freq_settings, forward_statistics, parameters,
        projected_grads, pixels.gradient_px2, statistics, probes);
  }
  completeTrainingStep(execution, optimizer);
  if (camera_batch.ema_order == EmaOrder::AfterAdamWithoutDensity) {
    CheckPairOverflowCUDA(execution, optimizer, PairCountMode::Consume);
    optimizer.startEma(parameters.opacity, parameters.scaling, tail);
  }
}

inline TrainingForwardResult TrainingState::render(TrainingCall& call, const TrainingCameraBatch& camera_batch)
{
  TileCacheStates states;
  size_t cache_index = 0;
  for (auto index : camera_batch.tile_indices)
    states.entries[cache_index++] = tile_orders[index].encodedOrder();

  call.scene = &scene_args;
  call.draw = &camera_batch.draw;
  call.tile_cache_states = states;

  for (;;) {
    try {
      auto render_pkg = trainingForward(execution, call, false);
      for (size_t i = 0; i < camera_batch.tile_indices.size(); ++i) {
        auto& tile = tile_orders[camera_batch.tile_indices[i]];
        if (tile.ready)
          continue;
        tile.ready = true;
        tile.assigned = true;
        tile.slot = tileOrderTargetSlot(states.entries[i]);
      }
      return render_pkg;
    } catch (const CudaRasterizer::PairOverflow& overflow) {
      replayTrainingCalls(execution, optimizer, overflow.call);
    }
  }
}

void TrainingState::densify_and_prune(size_t iteration)
{
  const auto& event = camera_batches.at(iteration).value().density_event.value();
  at::NoGradGuard no_grad;
  const auto& plan = event.plan;
  const bool starts_ema = plan.ema_order == EmaOrder::AfterDensity;
  CheckPairOverflowCUDA(execution, optimizer,
    plan.moves_gaussians || starts_ema ? PairCountMode::Consume : PairCountMode::CheckOnly);
  if (event.iteration == downscaled_release_iteration)
    for (auto& draw : camera_batches)
      if (draw && draw->downscaled_target)
        draw->targets.clear();
  densifyAndPruneGaussians(storage, probes, density_settings, event);
  if (plan.invalidates_tile_order)
    for (auto& tile : tile_orders)
      tile.ready = false;
  if (plan.moves_gaussians)
    optimizer.registerSh(sh_adam, parameters.xyz.size(0), adam);
  if (event.iteration == density_settings.structure_stats_until_iter) {
    for (size_t index : freq_draws)
      camera_batches[index]->freq_cameras.reset();
    freq_draws.clear();
  }
  if (starts_ema)
    optimizer.startEma(parameters.opacity, parameters.scaling, tail);
}

int64_t TrainingState::prune_mask(const at::Tensor& keep_mask, size_t iteration)
{
  at::NoGradGuard no_grad;
  CheckPairOverflowCUDA(execution, optimizer, PairCountMode::Consume);
  const bool retain_struct = static_cast<int64_t>(iteration) < density_settings.structure_stats_until_iter;
  const bool retain_dens = static_cast<int64_t>(iteration) < density_settings.densification_stats_until_iter;
  const int64_t live = pruneGaussiansByMask(storage, keep_mask, sh_degree->value,
      retain_struct, retain_dens, static_cast<int64_t>(iteration));
  for (auto& tile : tile_orders)
    tile.ready = false;
  optimizer.registerSh(sh_adam, live, adam);
  return live;
}

void TrainingState::finalize_training()
{
  const c10::cuda::CUDAGuard guard(scene_args.background.device());
  sh_degree->value = final_sh_degree;
  CheckPairOverflowCUDA(execution, optimizer, PairCountMode::Consume);
  DrainPairCountsCUDA(execution);
  SetPairOverflowReplayEnabledCUDA(execution, false);
  optimizer.finishEma();
  launchPendingIteration(execution);
  optimizer.unbindStep();
  optimizer.registration = {};
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  execution.graph.clear();
  optimizer.clearSh();
  adam.invalidateGaussians();
}

void TrainingState::release_buffers()
{
  const c10::cuda::CUDAGuard guard(scene_args.background.device());
  freq_draws.clear();
  camera_batches.clear();
  buffers.views.clear();
  for (auto* buffer : {&buffers.geom, &buffers.binning, &buffers.img, &buffers.sample,
                       &buffers.projected_grads, &buffers.cov_buffer, &buffers.flow_buffer,
                       &buffers.aux_pix_buffer, &buffers.aux_bucket_buffer, &buffers.bg_f32_buffer,
                       &buffers.color, &buffers.transformed, &buffers.gradient, &buffers.lpips_nchw})
    buffer->set_(buffer->new_empty({0}));
}

}
