#pragma once
#include "common.h"
#include "voxel_grid.h"

namespace vpsample::random {
namespace grid = detail;

/// Returns one point index per occupied voxel, in slow-hash insertion order
/// (implementation-defined, not input order).
[[nodiscard]] inline torch::Tensor voxel_subsample(const torch::Tensor& pos, const double voxel_size,
                                                   const double hash_size,
                                                   std::optional<at::Generator> generator) {
    vpsample::validate_inputs(pos, voxel_size, hash_size, "voxel_subsample");

    const vpsample::ReleaseGilIfHeld no_gil;
    const uint64_t point_count = static_cast<uint64_t>(pos.size(0));
    if (point_count == 0)
        return vpsample::empty_indices();

    const grid::GridGeometry geometry = grid::random_geometry(point_count, voxel_size, hash_size);
    const grid::VoxelIndexer key{pos.data_ptr<float>(), geometry.grid_size, geometry.x_step, geometry.z_step};
    const int64_t num_threads = vpsample::thread_count(point_count);

    if (num_threads == 1) {
        return grid::serial_sample(
            grid::RandomSampler(geometry.buckets, point_count,
                                vpsample::draw_seed(vpsample::resolve_generator(generator))),
            point_count, key);
    }

    const std::optional<at::Generator> gen = vpsample::resolve_generator(generator);
    std::vector<uint32_t> seeds(static_cast<size_t>(num_threads));
    for (auto& seed : seeds)
        seed = vpsample::draw_seed(gen);

    return grid::parallel_sample<grid::RandomSampler>(
        point_count, num_threads,
        [&](uint64_t chunk_size, int64_t t) {
            return grid::RandomSampler(grid::hash_bucket_count(chunk_size, hash_size), chunk_size,
                                       seeds[static_cast<size_t>(t)]);
        },
        [&] { return grid::RandomSampler(geometry.buckets, point_count, 0); }, key);
}

}  // namespace vpsample::random
