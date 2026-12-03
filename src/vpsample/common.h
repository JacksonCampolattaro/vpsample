#pragma once
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace vpsample {

// Chunks smaller than this are not worth the per-thread hash tables.
inline constexpr uint64_t min_points_per_thread = 1 << 14;

[[nodiscard]] inline std::optional<at::Generator> resolve_generator(std::optional<at::Generator> generator) {
    if (!generator)
        return at::detail::getDefaultCPUGenerator();
    TORCH_CHECK(generator->device().is_cpu(), "voxel_subsample expects a CPU generator");
    return generator;
}

[[nodiscard]] inline uint32_t draw_seed(const std::optional<at::Generator>& generator) {
    return static_cast<uint32_t>(
        at::randint(0, std::numeric_limits<int32_t>::max(), {1}, generator, at::kLong).item<int64_t>());
}

[[nodiscard]] inline int64_t thread_count(uint64_t num_points) {
#ifdef INTRA_OP_PARALLEL
    return std::clamp<int64_t>(static_cast<int64_t>(num_points / min_points_per_thread), 1,
                               at::get_num_threads());
#else
    // Without a parallel backend, at::parallel_for silently runs serially.
    return 1;
#endif
}

inline void validate_inputs(const torch::Tensor& pos, double voxel_size, double hash_size,
                            std::string_view op_name) {
    TORCH_CHECK(pos.is_cpu(), op_name, " expects a CPU tensor");
    TORCH_CHECK(pos.scalar_type() == torch::kFloat32, op_name, " expects float32 positions");
    TORCH_CHECK(pos.dim() == 2 && pos.size(1) == 3, op_name, " expects an N x 3 tensor");
    TORCH_CHECK(pos.is_contiguous(), op_name, " expects a contiguous tensor");
    TORCH_CHECK(voxel_size > 0 && std::isfinite(voxel_size), "voxel_size must be positive and finite");
    TORCH_CHECK(hash_size > 0 && std::isfinite(hash_size), "hash_size must be positive and finite");
    TORCH_CHECK(pos.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                op_name, " supports at most 2^32 - 1 points");
}

[[nodiscard]] inline torch::Tensor empty_indices() {
    return torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
}

/// Integer voxel coordinate packed into a hash key. Components mix through
/// unsigned overflow, relying on the step sizes to keep cells distinguishable.
[[nodiscard]] inline uint64_t cell_key(const float* pos, uint64_t i, double grid_size, uint64_t x_step,
                                       uint64_t z_step) noexcept {
    const auto quantize = [&](uint64_t axis) {
        const double scaled = static_cast<double>(pos[i * 3 + axis]) * grid_size;
        return std::bit_cast<uint64_t>(static_cast<int64_t>(scaled));
    };
    return quantize(0) * x_step + quantize(1) + quantize(2) * z_step;
}

/// Releases the GIL for the duration of an operation when it is held by the
/// calling thread. Torch's Python op dispatch may already have released it.
class ReleaseGilIfHeld {
public:
    ReleaseGilIfHeld() {
        if (PyGILState_Check())
            guard_.emplace();
    }

private:
    std::optional<pybind11::gil_scoped_release> guard_;
};

}  // namespace vpsample
