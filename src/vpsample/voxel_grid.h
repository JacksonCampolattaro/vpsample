#pragma once
#include "common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace vpsample::detail {

inline constexpr size_t fast_hash_size = 2048;
inline constexpr uint32_t weight_multiplier = 31;
inline constexpr uint32_t weight_increment = 1857864947;
inline constexpr uint32_t max_weight = std::numeric_limits<uint32_t>::max();
inline constexpr uint64_t empty_key = std::numeric_limits<uint64_t>::max();

struct RandomCell {
    uint64_t key = empty_key;
    uint32_t idx = 0;
    uint32_t weight = 0;
    RandomCell* next = nullptr;
};

struct DeterministicCell {
    uint64_t key = empty_key;
    uint32_t idx = 0;
    uint32_t weight = 0;
    uint32_t running_weight = 0;
    uint32_t count = 0;
    DeterministicCell* next = nullptr;
};

/// High 64 bits of a 64x64-bit product.
[[nodiscard]] inline uint64_t multiply_high(uint64_t a, uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#else
    const uint64_t a_lo = a & 0xffffffff, b_lo = b & 0xffffffff;
    const uint64_t a_hi = a >> 32, b_hi = b >> 32;
    const uint64_t lo = a_lo * b_lo;
    const uint64_t mid1 = a_hi * b_lo + (lo >> 32);
    const uint64_t mid2 = a_lo * b_hi + (mid1 & 0xffffffff);
    return a_hi * b_hi + (mid1 >> 32) + (mid2 >> 32);
#endif
}

/// Separate-chaining hash table with pre-allocated cell storage. The bucket
/// array stores non-owning links into `storage_`, so copies are disabled.
template <typename Cell>
class HashTable {
public:
    HashTable(size_t bucket_count, size_t capacity)
        : buckets_(bucket_count, nullptr), storage_(capacity), multiplier_(compute_multiplier(bucket_count)) {
        TORCH_CHECK(bucket_count > 0, "voxel subsample hash table must not be empty");
    }

    HashTable(const HashTable&) = delete;
    HashTable& operator=(const HashTable&) = delete;
    HashTable(HashTable&&) noexcept = default;
    HashTable& operator=(HashTable&&) noexcept = default;

    /// Returns the cell for `key`, creating it if absent.
    [[nodiscard]] std::pair<Cell&, bool> find_or_insert(uint64_t key) {
        Cell** link = &buckets_[bucket_for(key)];
        while (*link && (*link)->key != key)
            link = &(*link)->next;
        if (*link)
            return {**link, false};

        TORCH_CHECK(size_ < storage_.size(), "voxel subsample storage exhausted");
        Cell& cell = storage_[size_++];
        cell.key = key;
        cell.next = nullptr;
        *link = &cell;
        return {cell, true};
    }

    [[nodiscard]] std::span<const Cell> cells() const noexcept {
        return {storage_.data(), size_};
    }

    [[nodiscard]] torch::Tensor indices() const {
        torch::Tensor result = torch::empty(
            {static_cast<int64_t>(size_)},
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        std::ranges::transform(cells(), result.mutable_data_ptr<int64_t>(), &Cell::idx);
        return result;
    }

private:
    [[nodiscard]] uint64_t bucket_for(uint64_t key) const noexcept {
        // The wrapping 64-bit product is intentional: it matches the original
        // multi-level hash and must remain stable across bucket counts.
        return multiply_high(key * multiplier_, buckets_.size());
    }

    [[nodiscard]] static uint64_t compute_multiplier(size_t bucket_count) noexcept {
        return bucket_count > 1 ? std::numeric_limits<uint64_t>::max() / bucket_count + 1 : 0;
    }

    std::vector<Cell*> buckets_;
    std::vector<Cell> storage_;
    uint64_t multiplier_;
    size_t size_ = 0;
};

/// Small per-thread cache that resolves most duplicate voxel keys without
/// touching the chained table.
template <size_t N>
class FastHash {
    struct Entry {
        uint64_t key = empty_key;
        uint32_t idx = 0;
        uint32_t weight = 0;
        uint32_t running_weight = 0;
    };

public:
    explicit FastHash(uint32_t seed) : rng_(seed) {
        for (auto& entry : entries_)
            entry.key = empty_key;
    }

    void insert(HashTable<RandomCell>& table, uint64_t key, uint32_t idx) {
        Entry& entry = entries_[key % N];
        if (entry.key == key) {
            const uint32_t weight = entry.running_weight * weight_multiplier + weight_increment;
            if (weight > entry.weight) {
                entry.weight = weight;
                entry.idx = idx;
            }
            entry.running_weight = weight;
            return;
        }

        if (entry.key != empty_key)
            flush(table, entry);
        entry.key = key;
        entry.idx = idx;
        entry.weight = entry.running_weight = rng_();
    }

    void finalize(HashTable<RandomCell>& table) {
        for (const auto& entry : entries_)
            if (entry.key != empty_key)
                flush(table, entry);
    }

private:
    static void flush(HashTable<RandomCell>& table, const Entry& entry) {
        auto [cell, inserted] = table.find_or_insert(entry.key);
        if (inserted || entry.weight > cell.weight) {
            cell.idx = entry.idx;
            cell.weight = entry.weight;
        }
    }

    std::array<Entry, N> entries_{};
    std::mt19937 rng_;
};

class RandomSampler {
public:
    using Cell = RandomCell;

    RandomSampler(size_t buckets, size_t capacity, uint32_t seed)
        : table_(buckets, capacity), fast_hash_(seed) {}

    void insert(uint64_t key, uint32_t idx) { fast_hash_.insert(table_, key, idx); }

    void merge(const RandomCell& cell) {
        auto [target, inserted] = table_.find_or_insert(cell.key);
        if (inserted || cell.weight > target.weight) {
            target.idx = cell.idx;
            target.weight = cell.weight;
        }
    }

    void finalize() { fast_hash_.finalize(table_); }

    [[nodiscard]] std::span<const RandomCell> cells() const noexcept { return table_.cells(); }
    [[nodiscard]] torch::Tensor indices() const { return table_.indices(); }

private:
    HashTable<RandomCell> table_;
    FastHash<fast_hash_size> fast_hash_;
};

class DeterministicSampler {
public:
    using Cell = DeterministicCell;

    DeterministicSampler(size_t buckets, size_t capacity, uint32_t pick, uint32_t seed)
        : table_(buckets, capacity), pick_(pick), rng_(seed) {}

    void insert(uint64_t key, uint32_t idx) {
        auto [cell, inserted] = table_.find_or_insert(key);
        if (inserted) {
            cell.count = 0;
            cell.idx = idx;
            // pick == 0 is fully deterministic and must not consume the RNG.
            if (pick_ == 0)
                cell.weight = cell.running_weight = max_weight;
            else
                cell.weight = cell.running_weight = rng_();
            return;
        }

        if (++cell.count == pick_) {
            cell.weight = max_weight;
            cell.idx = idx;
            return;
        }

        const uint32_t weight = cell.running_weight * weight_multiplier + weight_increment;
        if (weight > cell.weight) {
            cell.weight = weight;
            cell.idx = idx;
        }
        cell.running_weight = weight;
    }

    void merge(const DeterministicCell& cell) { insert(cell.key, cell.idx); }

    void finalize() noexcept {}

    [[nodiscard]] std::span<const DeterministicCell> cells() const noexcept { return table_.cells(); }
    [[nodiscard]] torch::Tensor indices() const { return table_.indices(); }

private:
    HashTable<DeterministicCell> table_;
    uint32_t pick_;
    std::mt19937 rng_;
};

struct GridGeometry {
    double grid_size;
    uint64_t buckets;
    uint64_t x_step;
    uint64_t z_step;
};

[[nodiscard]] inline double grid_size_from(double voxel_size) {
    return 1 / static_cast<double>(static_cast<float>(voxel_size));
}

// Keep the table non-empty for empty inputs; hash_size is a multiplier for the point count.
[[nodiscard]] inline uint64_t hash_bucket_count(uint64_t point_count, double hash_size) {
    return std::max<uint64_t>(
        1, static_cast<uint64_t>(std::ceil(static_cast<double>(point_count) * hash_size)));
}

[[nodiscard]] inline uint64_t grid_step(uint64_t base, uint64_t buckets, double fraction, uint64_t alignment,
                                        uint64_t offset) {
    return (base / buckets * buckets + static_cast<uint64_t>(static_cast<double>(buckets) * fraction)) /
               alignment * alignment +
           offset;
}

[[nodiscard]] inline GridGeometry random_geometry(uint64_t point_count, double voxel_size, double hash_size) {
    const uint64_t buckets = hash_bucket_count(point_count, hash_size);
    return {
        .grid_size = grid_size_from(voxel_size),
        .buckets = buckets,
        // Keys must be identical across threads, so both step sizes use the global table size.
        .x_step = grid_step(uint64_t{1} << 42, buckets, 0.292135, fast_hash_size, 1913),
        .z_step = grid_step(uint64_t{1} << 21, buckets, 0.559518, fast_hash_size, 1187),
    };
}

[[nodiscard]] inline GridGeometry deterministic_geometry(uint64_t point_count, double voxel_size,
                                                         double hash_size) {
    const uint64_t buckets = hash_bucket_count(point_count, hash_size);
    return {
        .grid_size = grid_size_from(voxel_size),
        .buckets = buckets,
        .x_step = grid_step(uint64_t{1} << 42, buckets, 0.292135, 1, 0),
        .z_step = grid_step(uint64_t{1} << 21, buckets, 0.559518, 1, 0),
    };
}

class VoxelIndexer {
public:
    VoxelIndexer(const float* positions, double grid_size, uint64_t x_step, uint64_t z_step) noexcept
        : positions_(positions), grid_size_(grid_size), x_step_(x_step), z_step_(z_step) {}

    [[nodiscard]] uint64_t operator()(uint64_t i) const noexcept {
        return cell_key(positions_, i, grid_size_, x_step_, z_step_);
    }

private:
    const float* positions_;
    double grid_size_;
    uint64_t x_step_;
    uint64_t z_step_;
};

template <typename S>
concept Sampler = requires(S sampler, const S const_sampler, uint64_t key, uint32_t idx,
                           const typename S::Cell& cell) {
    sampler.insert(key, idx);
    sampler.merge(cell);
    sampler.finalize();
    { sampler.indices() } -> std::same_as<torch::Tensor>;
    const_sampler.cells();
};

struct PointRange {
    uint64_t first;
    uint64_t last;
};

[[nodiscard]] inline PointRange chunk_range(uint64_t point_count, int64_t chunk, int64_t chunk_count) noexcept {
    const auto index = static_cast<uint64_t>(chunk);
    const auto count = static_cast<uint64_t>(chunk_count);
    return {point_count * index / count, point_count * (index + 1) / count};
}

template <Sampler S, typename Key>
[[nodiscard]] torch::Tensor serial_sample(S sampler, uint64_t point_count, const Key& key) {
    for (uint64_t i = 0; i < point_count; ++i)
        sampler.insert(key(i), static_cast<uint32_t>(i));
    sampler.finalize();
    return sampler.indices();
}

/// Samples independent point ranges in parallel, then merges their cells in
/// chunk order to reproduce the serial insertion order.
template <Sampler S, typename MakeChunk, typename MakeMerged, typename Key>
[[nodiscard]] torch::Tensor parallel_sample(uint64_t point_count, int64_t num_threads, MakeChunk make_chunk,
                                            MakeMerged make_merged, const Key& key) {
    std::vector<S> chunks;
    chunks.reserve(static_cast<size_t>(num_threads));
    for (int64_t t = 0; t < num_threads; ++t) {
        const auto [first, last] = chunk_range(point_count, t, num_threads);
        chunks.emplace_back(make_chunk(last - first, t));
    }

    at::parallel_for(0, num_threads, 1, [&](int64_t begin, int64_t end) {
        for (int64_t t = begin; t < end; ++t) {
            const auto [first, last] = chunk_range(point_count, t, num_threads);
            auto& chunk = chunks[static_cast<size_t>(t)];
            for (uint64_t i = first; i < last; ++i)
                chunk.insert(key(i), static_cast<uint32_t>(i));
            chunk.finalize();
        }
    });

    S merged = make_merged();
    for (auto& chunk : chunks)
        for (const auto& cell : chunk.cells())
            merged.merge(cell);
    merged.finalize();
    return merged.indices();
}

}  // namespace vpsample::detail
