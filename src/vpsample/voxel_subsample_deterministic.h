#pragma once
#include "common.h"
#include "voxel_grid.h"

namespace vpsample::deterministic {
namespace grid = detail;

/// Returns one point index per occupied voxel, in slow-hash insertion order
/// (implementation-defined, not input order). `pick == 0` selects the first
/// point in each voxel and is independent of the RNG. `pick == k > 0` selects
/// the (k + 1)-th point when a voxel has that many points, and otherwise the
/// point with the highest random weight.
[[nodiscard]] inline torch::Tensor voxel_subsample(const torch::Tensor& pos, const double voxel_size,
                                                   const double hash_size, const int64_t pick,
                                                   std::optional<at::Generator> generator) {
    TORCH_CHECK(pick >= 0 && pick <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                "pick must be between 0 and 2^32 - 1");
    const auto pick32 = static_cast<uint32_t>(pick);
    vpsample::validate_inputs(pos, voxel_size, hash_size, "voxel_subsample_deterministic");

    const vpsample::ReleaseGilIfHeld no_gil;
    const uint64_t point_count = static_cast<uint64_t>(pos.size(0));
    if (point_count == 0)
        return vpsample::empty_indices();

    const grid::GridGeometry geometry = grid::deterministic_geometry(point_count, voxel_size, hash_size);
    const grid::VoxelIndexer key{pos.data_ptr<float>(), geometry.grid_size, geometry.x_step, geometry.z_step};
    const int64_t num_threads = vpsample::thread_count(point_count);

    // pick > 0 selects the (pick + 1)-th point across the whole cloud, which
    // depends on the global point order and cannot be merged chunk-wise.
    if (pick32 != 0 || num_threads == 1) {
        const uint32_t seed = pick32 == 0 ? 0 : vpsample::draw_seed(vpsample::resolve_generator(generator));
        return grid::serial_sample(
            grid::DeterministicSampler(geometry.buckets, point_count, pick32, seed), point_count, key);
    }

    // pick == 0 is order-independent across chunks: merging the per-chunk first
    // occurrences in chunk order yields the global first point per voxel.
    return grid::parallel_sample<grid::DeterministicSampler>(
        point_count, num_threads,
        [&](uint64_t chunk_size, int64_t) {
            return grid::DeterministicSampler(grid::hash_bucket_count(chunk_size, hash_size), chunk_size, 0, 0);
        },
        [&] { return grid::DeterministicSampler(geometry.buckets, point_count, 0, 0); }, key);
}

}  // namespace vpsample::deterministic
