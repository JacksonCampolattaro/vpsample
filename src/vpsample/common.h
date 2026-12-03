#pragma once
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace vpsample {
    // Chunks smaller than this are not worth the per-thread hash tables.
    constexpr uint64_t min_points_per_thread = 1 << 14;

    inline std::optional<at::Generator> resolve_generator(std::optional<at::Generator> generator) {
        if (!generator)
            return at::detail::getDefaultCPUGenerator();
        TORCH_CHECK(generator->device().is_cpu(), "voxel_subsample expects a CPU generator");
        return generator;
    }

    inline uint32_t draw_seed(const std::optional<at::Generator>& generator) {
        return static_cast<uint32_t>(
            at::randint(0, std::numeric_limits<int32_t>::max(), {1}, generator, at::kLong).item<int64_t>());
    }

    inline int64_t thread_count(const uint64_t num_points) {
#ifdef INTRA_OP_PARALLEL
        return std::clamp<int64_t>(num_points / min_points_per_thread, 1, at::get_num_threads());
#else
        // Without a parallel backend, at::parallel_for silently runs serially.
        return 1;
#endif
    }

    inline uint64_t cell_key(const float* pos, const uint64_t i, const double grid_size, const uint64_t x_step,
                             const uint64_t z_step) {
        const auto d2u = [](double x) {
            int64_t tmp = x;
            return *(uint64_t*)&tmp;
        };
        return (d2u(pos[i * 3] * grid_size) * x_step) + (d2u(pos[i * 3 + 1] * grid_size)) + (d2u(
            pos[i * 3 + 2] * grid_size) * z_step);
    }

    /// Releases the GIL for the duration of an operation when it is held by the
    /// calling thread. Torch's Python op dispatch may already have released it.
    struct maybe_release_gil {
        std::optional<pybind11::gil_scoped_release> guard;

        maybe_release_gil() {
            if (PyGILState_Check())
                guard.emplace();
        }
    };
}
