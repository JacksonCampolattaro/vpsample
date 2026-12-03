#include "voxel_subsample.h"
#include "voxel_subsample_deterministic.h"

TORCH_LIBRARY(vpsample, m) {
    m.def("voxel_subsample(Tensor pos, float voxel_size, float hash_size=1.0, *, Generator? generator=None) -> Tensor");
    m.def(
        "voxel_subsample_deterministic(Tensor pos, float voxel_size, float hash_size=1.0, int pick=0, "
        "*, Generator? generator=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(vpsample, CPU, m) {
    m.impl("voxel_subsample", &random_voxel_subsample::voxel_subsample);
    m.impl("voxel_subsample_deterministic", &deterministic_voxel_subsample::voxel_subsample);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "C++ kernels backing vpsample; use the Python package instead.";
}
