#include <torch/extension.h>
#include "ConvDeepReuseForward/convDR_forward.h"
#include "ConvDeepReuseBackward/convDR_backward.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("reuse_forward", &reuse_forward, "Reuse forward");
  m.def("first_round_reuse_forward", &first_round_reuse_forward, "First Round Reuse forward");
  m.def("cross_round_reuse_forward", &cross_round_reuse_forward, "Cross Round Reuse forward");
  m.def("conv_deep_reuse_forward", &conv_deep_reuse_forward, "DeepReuse forward");
  m.def("conv_deep_reuse_backward", &conv_deep_reuse_backward, "DeepReuse backward");
}