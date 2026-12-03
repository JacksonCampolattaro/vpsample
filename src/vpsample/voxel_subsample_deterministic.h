#pragma once
#include "common.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <vector>

namespace deterministic_voxel_subsample {
    struct Cell {
        uint64_t key;
        uint32_t idx;
        uint32_t weight;
        uint32_t running_weight;
        uint32_t count;
        Cell* next;
    };

    struct SlowHash {
        std::vector<Cell*>& table;
        std::vector<Cell>& storage;
        uint64_t size;
        uint64_t multiplier;
        uint64_t count;
        uint32_t pick;
        uint64_t capacity;
        std::mt19937 rand;

        SlowHash(std::vector<Cell*>& table, std::vector<Cell>& storage, const uint64_t capacity,
                 const uint32_t pick, const uint32_t seed)
            : table(table), storage(storage), size(table.size()), multiplier(~0ull / size + 1), count(0),
              pick(pick), capacity(capacity), rand(seed) {
            TORCH_CHECK(size > 0, "voxel subsample hash table must not be empty");
        }

        void insert(const uint64_t key, const uint32_t idx) {
            const uint64_t slow_idx = __uint128_t(key * multiplier) * size >> 64;
            Cell** cell = &table[slow_idx];
            for (; *cell && (*cell)->key != key; cell = &(*cell)->next);
            if (*cell == nullptr) {
                TORCH_CHECK(count < capacity, "voxel subsample storage exhausted");
                *cell = &storage[count];
                ++count;
                (*cell)->next = nullptr;
                (*cell)->key = key;
                (*cell)->count = 0;
                (*cell)->idx = idx;
                // pick == 0 is fully deterministic and must not consume the RNG.
                if (pick == 0) {
                    (*cell)->weight = (*cell)->running_weight = std::numeric_limits<uint32_t>::max();
                }
                else {
                    (*cell)->weight = (*cell)->running_weight = rand();
                }
            }
            else {
                if (++(*cell)->count == pick) {
                    (*cell)->weight = std::numeric_limits<uint32_t>::max();
                    (*cell)->idx = idx;
                    return;
                }
                uint32_t new_weight = (*cell)->running_weight * (uint32_t)31 + (uint32_t)1857864947;
                if (new_weight > (*cell)->weight) {
                    (*cell)->weight = new_weight;
                    (*cell)->idx = idx;
                }
                (*cell)->running_weight = new_weight;
            }
        }

        torch::Tensor finalize() {
            auto indices = torch::empty({static_cast<int64_t>(count)}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
            int64_t* pindices = indices.data_ptr<int64_t>();
            for (uint64_t i = 0; i < count; ++i)
                pindices[i] = storage[i].idx;
            return indices;
        }
    };

    /// Returns one point index per occupied voxel, in slow-hash insertion order
    /// (implementation-defined, not input order). ``pick == 0`` selects the first
    /// point in each voxel and is independent of the RNG. ``pick == k > 0`` selects
    /// the (k + 1)-th point when a voxel has that many points, and otherwise the
    /// point with the highest random weight.
    torch::Tensor voxel_subsample(const torch::Tensor& pos, const double voxel_size, const double hash_size,
                                  const int64_t pick, std::optional<at::Generator> generator) {
        TORCH_CHECK(pick >= 0 && pick <= std::numeric_limits<uint32_t>::max(),
                    "pick must be between 0 and 2^32 - 1");
        const uint32_t pick32 = static_cast<uint32_t>(pick);
        TORCH_CHECK(pos.is_cpu(), "voxel_subsample_deterministic expects a CPU tensor");
        TORCH_CHECK(pos.scalar_type() == torch::kFloat32,
                    "voxel_subsample_deterministic expects float32 positions");
        TORCH_CHECK(pos.dim() == 2 && pos.size(1) == 3,
                    "voxel_subsample_deterministic expects an N x 3 tensor");
        TORCH_CHECK(pos.is_contiguous(), "voxel_subsample_deterministic expects a contiguous tensor");
        TORCH_CHECK(voxel_size > 0 && std::isfinite(voxel_size),
                    "voxel_size must be positive and finite");
        TORCH_CHECK(hash_size > 0 && std::isfinite(hash_size), "hash_size must be positive and finite");
        TORCH_CHECK(pos.size(0) <= std::numeric_limits<uint32_t>::max(),
                    "voxel_subsample_deterministic supports at most 2^32 - 1 points");

        const vpsample::maybe_release_gil no_gil;
        const double grid_size = 1 / static_cast<double>(static_cast<float>(voxel_size));
        const uint64_t pc_size = pos.size(0);
        if (pc_size == 0)
            return torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        // Keep the table non-empty for empty inputs; hash_size is a multiplier for the point count.
        const uint64_t slow_hash_size = std::max<uint64_t>(1, std::ceil(pc_size * hash_size));
        const float* pc = pos.data_ptr<float>();
        const uint64_t x_step = ((1ull << 42) / slow_hash_size * slow_hash_size + uint64_t(slow_hash_size * 0.292135));
        const uint64_t z_step = ((1ull << 21) / slow_hash_size * slow_hash_size + uint64_t(slow_hash_size * 0.559518));
        const auto key = [&](const uint64_t i) {
            return vpsample::cell_key(pc, i, grid_size, x_step, z_step);
        };

        const int64_t num_threads = vpsample::thread_count(pc_size);
        // pick > 0 selects the (pick + 1)-th point across the whole cloud, which
        // depends on the global point order and cannot be merged chunk-wise.
        if (pick32 != 0 || num_threads == 1) {
            std::vector<Cell*> table(slow_hash_size, nullptr);
            std::vector<Cell> storage(pc_size);
            const uint32_t seed = pick32 == 0 ? 0 : vpsample::draw_seed(vpsample::resolve_generator(generator));
            SlowHash slow_hash(table, storage, pc_size, pick32, seed);
            for (uint64_t i = 0; i < pc_size; ++i)
                slow_hash.insert(key(i), i);
            return slow_hash.finalize();
        }

        // pick == 0 is order-independent across chunks: merging the per-chunk first
        // occurrences in chunk order yields the global first point per voxel.
        struct Chunk {
            std::vector<Cell*> table;
            std::vector<Cell> storage;
            uint64_t count = 0;
        };
        std::vector<Chunk> chunks(num_threads);
        at::parallel_for(0, num_threads, 1, [&](const int64_t begin, const int64_t end) {
            for (int64_t t = begin; t < end; ++t) {
                const uint64_t start = pc_size * t / num_threads;
                const uint64_t stop = pc_size * (t + 1) / num_threads;
                Chunk& chunk = chunks[t];
                chunk.table.assign(std::max<uint64_t>(1, std::ceil((stop - start) * hash_size)), nullptr);
                chunk.storage.resize(stop - start);
                SlowHash slow_hash(chunk.table, chunk.storage, stop - start, 0, 0);
                for (uint64_t i = start; i < stop; ++i)
                    slow_hash.insert(key(i), i);
                chunk.count = slow_hash.count;
            }
        });

        std::vector<Cell*> table(slow_hash_size, nullptr);
        std::vector<Cell> storage(pc_size);
        SlowHash slow_hash(table, storage, pc_size, 0, 0);
        for (auto& chunk : chunks) {
            for (uint64_t i = 0; i < chunk.count; ++i)
                slow_hash.insert(chunk.storage[i].key, chunk.storage[i].idx);
            chunk.table.clear();
            chunk.table.shrink_to_fit();
        }
        return slow_hash.finalize();
    }
}
