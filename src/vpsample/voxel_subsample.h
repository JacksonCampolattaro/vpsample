#pragma once
#include "common.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <vector>

namespace random_voxel_subsample {
    struct Cell {
        uint64_t key;
        uint32_t idx;
        uint32_t weight;
        Cell* next;
    };

    struct SlowHash {
        std::vector<Cell*>& table;
        std::vector<Cell>& storage;
        uint64_t size;
        uint64_t multiplier;
        uint64_t count;
        uint64_t capacity;

        SlowHash(std::vector<Cell*>& table, std::vector<Cell>& storage, const uint64_t capacity)
            : table(table), storage(storage), size(table.size()), multiplier(~0ull / size + 1), count(0),
              capacity(capacity) {
            TORCH_CHECK(size > 0, "voxel subsample hash table must not be empty");
        }

        void insert(const uint64_t key, const uint32_t idx, const uint32_t weight) {
            const uint64_t slow_idx = __uint128_t(key * multiplier) * size >> 64;
            Cell** cell = &table[slow_idx];
            for (; *cell && (*cell)->key != key; cell = &(*cell)->next);
            if (*cell && (*cell)->weight >= weight)
                return;
            if (*cell == nullptr) {
                TORCH_CHECK(count < capacity, "voxel subsample storage exhausted");
                *cell = &storage[count];
                ++count;
                (*cell)->next = nullptr;
            }
            (*cell)->idx = idx;
            (*cell)->key = key;
            (*cell)->weight = weight;
        }

        torch::Tensor finalize() {
            auto indices = torch::empty({static_cast<int64_t>(count)}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
            int64_t* pindices = indices.data_ptr<int64_t>();
            for (uint64_t i = 0; i < count; ++i)
                pindices[i] = storage[i].idx;
            return indices;
        }
    };

    template <uint64_t hash_size>
    struct FastHash {
        uint32_t indices[hash_size];
        uint64_t key[hash_size];
        uint32_t weight[hash_size];
        uint32_t running_weight[hash_size];
        SlowHash* slow_hash;
        std::mt19937 rand;

        FastHash(SlowHash& slow_hash, const uint32_t seed)
            : slow_hash(&slow_hash), rand(seed) {
            for (uint64_t i = 0; i < hash_size; ++i)
                key[i] = ~0ull;
        }

        void insert(const uint64_t key_, const uint32_t idx_) {
            const uint64_t fast_idx = key_ % hash_size;
            if (key[fast_idx] == key_) {
                uint32_t new_weight = running_weight[fast_idx] * (uint32_t)31 + (uint32_t)1857864947;
                if (new_weight > weight[fast_idx]) {
                    weight[fast_idx] = new_weight;
                    indices[fast_idx] = idx_;
                }
                running_weight[fast_idx] = new_weight;
            }
            else {
                if (key[fast_idx] != ~0ull)
                    slow_hash->insert(key[fast_idx], indices[fast_idx], weight[fast_idx]);
                key[fast_idx] = key_;
                indices[fast_idx] = idx_;
                weight[fast_idx] = running_weight[fast_idx] = rand();
            }
        }

        void finalize() {
            for (uint64_t i = 0; i < hash_size; ++i)
                if (key[i] != ~0ull)
                    slow_hash->insert(key[i], indices[i], weight[i]);
        }
    };

    /// Returns one point index per occupied voxel, in slow-hash insertion order
    /// (implementation-defined, not input order).
    torch::Tensor voxel_subsample(const torch::Tensor& pos, const double voxel_size, const double hash_size,
                                  std::optional<at::Generator> generator) {
        TORCH_CHECK(pos.is_cpu(), "voxel_subsample expects a CPU tensor");
        TORCH_CHECK(pos.scalar_type() == torch::kFloat32, "voxel_subsample expects float32 positions");
        TORCH_CHECK(pos.dim() == 2 && pos.size(1) == 3, "voxel_subsample expects an N x 3 tensor");
        TORCH_CHECK(pos.is_contiguous(), "voxel_subsample expects a contiguous tensor");
        TORCH_CHECK(voxel_size > 0 && std::isfinite(voxel_size), "voxel_size must be positive and finite");
        TORCH_CHECK(hash_size > 0 && std::isfinite(hash_size), "hash_size must be positive and finite");
        TORCH_CHECK(pos.size(0) <= std::numeric_limits<uint32_t>::max(),
                    "voxel_subsample supports at most 2^32 - 1 points");

        const vpsample::maybe_release_gil no_gil;
        const double grid_size = 1 / static_cast<double>(static_cast<float>(voxel_size));
        const uint64_t pc_size = pos.size(0);
        if (pc_size == 0)
            return torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        // Keep the table non-empty for empty inputs; hash_size is a multiplier for the point count.
        const uint64_t slow_hash_size = std::max<uint64_t>(1, std::ceil(pc_size * hash_size));
        constexpr uint64_t fast_hash_size = 2048;
        const float* pc = pos.data_ptr<float>();
        // Keys must be identical across threads, so both step sizes use the global table size.
        const uint64_t x_step = ((1ull << 42) / slow_hash_size * slow_hash_size + uint64_t(slow_hash_size * 0.292135)) /
            fast_hash_size * fast_hash_size + 1913;
        const uint64_t z_step = ((1ull << 21) / slow_hash_size * slow_hash_size + uint64_t(slow_hash_size * 0.559518)) /
            fast_hash_size * fast_hash_size + 1187;

        const int64_t num_threads = vpsample::thread_count(pc_size);
        if (num_threads == 1) {
            // Each cell holds at least one point, so the point count bounds the number of cells.
            std::vector<Cell*> table(slow_hash_size, nullptr);
            std::vector<Cell> storage(pc_size);
            SlowHash slow_hash(table, storage, pc_size);
            FastHash<fast_hash_size> fast_hash(slow_hash, vpsample::draw_seed(vpsample::resolve_generator(generator)));
            for (uint64_t i = 0; i < pc_size; ++i)
                fast_hash.insert(vpsample::cell_key(pc, i, grid_size, x_step, z_step), i);
            fast_hash.finalize();
            return slow_hash.finalize();
        }

        struct Chunk {
            std::vector<Cell*> table;
            std::vector<Cell> storage;
            uint64_t count = 0;
        };

        const auto gen = vpsample::resolve_generator(generator);
        std::vector<uint32_t> seeds(num_threads);
        for (auto& seed : seeds)
            seed = vpsample::draw_seed(gen);
        std::vector<Chunk> chunks(num_threads);
        at::parallel_for(0, num_threads, 1, [&](const int64_t begin, const int64_t end) {
            for (int64_t t = begin; t < end; ++t) {
                const uint64_t start = pc_size * t / num_threads;
                const uint64_t stop = pc_size * (t + 1) / num_threads;
                Chunk& chunk = chunks[t];
                chunk.table.assign(std::max<uint64_t>(1, std::ceil((stop - start) * hash_size)), nullptr);
                chunk.storage.resize(stop - start);
                SlowHash slow_hash(chunk.table, chunk.storage, stop - start);
                FastHash<fast_hash_size> fast_hash(slow_hash, seeds[t]);
                for (uint64_t i = start; i < stop; ++i)
                    fast_hash.insert(vpsample::cell_key(pc, i, grid_size, x_step, z_step), i);
                fast_hash.finalize();
                chunk.count = slow_hash.count;
            }
        });

        std::vector<Cell*> table(slow_hash_size, nullptr);
        std::vector<Cell> storage(pc_size);
        SlowHash slow_hash(table, storage, pc_size);
        for (auto& chunk : chunks) {
            for (uint64_t i = 0; i < chunk.count; ++i)
                slow_hash.insert(chunk.storage[i].key, chunk.storage[i].idx, chunk.storage[i].weight);
            chunk.table.clear();
            chunk.table.shrink_to_fit();
        }
        return slow_hash.finalize();
    }
}
