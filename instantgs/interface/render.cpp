#include "scene.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/ops/empty.h>
#include "tensors.h"

namespace instantgs {

struct RenderState {
  using Variant = FORWARD::Variant;
  ForwardSettings settings;
  GaussianParameters parameters;
  ForwardScratch scratch;
  int sh_degree;
  float depth_scale;
  Variant rgb_output;

  RenderState(GaussianParameters parameters, at::Tensor background, float compact_box_mult, int sh_degree,
                  double extent, bool fp16_image)
      : settings{std::move(background), compact_box_mult},
        parameters(std::move(parameters)), scratch(settings.background.options()),
        sh_degree(sh_degree), depth_scale(static_cast<float>(extent)),
        rgb_output(fp16_image ? Variant::kRenderFP16 : Variant::kRender) {}

  void setGaussians(GaussianParameters parameters, int sh_degree)
  {
    this->parameters = std::move(parameters);
    this->sh_degree = sh_degree;
  }

  at::Tensor renderImage(const Camera& viewpoint_camera, Variant variant, std::optional<at::Tensor> out)
  {
    const int image_height = viewpoint_camera.image_height, image_width = viewpoint_camera.image_width;
    const auto dtype = renderImageDtype(variant);
    const std::array<int64_t, 3> shape{NUM_CHANNELS, image_height, image_width};
    if (out) {
      if (out->device() != parameters.xyz.device())
        throw py::value_error(c10::str("out device must be ", parameters.xyz.device(), ", got ", out->device()));
      if (out->scalar_type() != dtype)
        throw py::value_error(c10::str("out dtype must be ", dtype, ", got ", out->scalar_type()));
      if (!out->sizes().equals(shape))
        throw py::value_error(c10::str("out shape must be ", at::IntArrayRef(shape), ", got ", out->sizes()));
      if (!out->is_contiguous())
        throw py::value_error(c10::str("out must be contiguous, got strides ", out->strides()));
    } else {
      out = at::empty(shape, settings.background.options().dtype(dtype));
    }
    const auto forward = variant == Variant::kRenderFP16 ? renderForward<Variant::kRenderFP16>
               : renderForward<Variant::kRender>;
    return forward(settings.background, parameters, viewpoint_camera, sh_degree, settings.compact_box_mult,
                   scratch, *out, depth_scale);
  }

  at::Tensor render(const Camera& viewpoint_camera, std::optional<at::Tensor> out)
  {
    return renderImage(viewpoint_camera, rgb_output, std::move(out));
  }

  std::pair<at::Tensor, at::Tensor> render_with_depth(const Camera& viewpoint_camera)
  {
    const int h = viewpoint_camera.image_height, w = viewpoint_camera.image_width;
    auto color_out = at::empty({NUM_CHANNELS, h, w}, settings.background.options().dtype(at::kHalf));
    auto depth_out = at::empty({h, w}, settings.background.options().dtype(at::kFloat));
    return renderForwardWithDepth(settings.background, parameters, viewpoint_camera, sh_degree,
                                  settings.compact_box_mult, scratch, color_out, depth_out, depth_scale);
  }

  std::pair<at::Tensor, at::Tensor> render_with_flow(const Camera& viewpoint_camera)
  {
    const int h = viewpoint_camera.image_height, w = viewpoint_camera.image_width;
    auto color_out = at::empty({NUM_CHANNELS, h, w}, settings.background.options().dtype(at::kHalf));
    auto flow_out = at::empty({2, h, w}, settings.background.options().dtype(at::kFloat));
    return renderForwardWithFlow(settings.background, parameters, viewpoint_camera, sh_degree,
                                 settings.compact_box_mult, scratch, color_out, flow_out, depth_scale);
  }

  std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> render_all(
      const Camera& viewpoint_camera, bool need_depth, bool need_flow)
  {
    const int h = viewpoint_camera.image_height, w = viewpoint_camera.image_width;
    auto color_out = at::empty({NUM_CHANNELS, h, w}, settings.background.options().dtype(at::kHalf));
    auto alpha_out = at::empty({h, w}, settings.background.options().dtype(at::kFloat));
    auto depth_out = need_depth ? at::empty({h, w}, settings.background.options().dtype(at::kFloat)) : at::Tensor{};
    auto flow_out = need_flow ? at::empty({2, h, w}, settings.background.options().dtype(at::kFloat)) : at::Tensor{};
    return renderForwardAll(settings.background, parameters, viewpoint_camera, sh_degree,
                            settings.compact_box_mult, scratch, color_out, alpha_out, depth_out, flow_out, depth_scale);
  }

  py::list render_byte_images(const py::sequence& views)
  {
    py::list images(views.size());
    size_t index = 0;
    for (auto view : views)
      images[index++] = py::cast(renderImage(view.cast<const Camera&>(), Variant::kRender, std::nullopt));
    return images;
  }
};

void bindRenderState(py::module_& raster)
{
  py::class_<RenderState>(raster, "RenderState")
    .def(py::init<GaussianParameters, at::Tensor, float, int, double, bool>(), py::arg("parameters"),
         py::arg("background"), py::arg("compact_box_mult"), py::arg("sh_degree"), py::arg("extent"),
         py::kw_only(), py::arg("fp16_image") = false)
    .def_property_readonly("image_dtype", [](const RenderState& raster) {
      return renderImageDtype(raster.rgb_output);
    })
    .def("set_gaussians", [](RenderState& raster, const py::object& gaussians) {
      raster.setGaussians(gaussians.attr("gaussian_parameters").cast<GaussianParameters>(),
                          gaussians.attr("active_sh_degree").cast<int>());
    }, py::arg("gaussians"))
    .def("render", &RenderState::render, py::arg("camera"), py::kw_only(), py::arg("out") = std::nullopt)
    .def("render_with_depth", &RenderState::render_with_depth, py::arg("camera"))
    .def("render_with_flow", &RenderState::render_with_flow, py::arg("camera"))
    .def("render_all", &RenderState::render_all, py::arg("camera"),
         py::arg("need_depth") = false, py::arg("need_flow") = false)
    .def("render_byte_images", &RenderState::render_byte_images);
}

}
