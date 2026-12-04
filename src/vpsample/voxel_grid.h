#pragma once
#include "common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <tuple>
#include <utility>

namespace vpsample::detail {

inline constexpr size_t cache_line_size = 64;

/// Columns are tiled by slot blocks. Every field of a cell lives in the same
/// block, so a lookup touches a few adjacent cache lines instead of one line per
/// field scattered across the whole table.
inline constexpr size_t column_block_size = 16;

[[nodiscard]] inline size_t block_count(size_t capacity) noexcept {
    return (capacity + column_block_size - 1) / column_block_size;
}

/// Cache-line aligned array. Storage is intentionally left uninitialized: every
/// element is written before it is read, so zero-filling large columns only
/// costs memory bandwidth.
template <typename T>
class AlignedArray {
public:
    explicit AlignedArray(size_t size)
        : data_(static_cast<T*>(::operator new(size * sizeof(T), std::align_val_t{cache_line_size}))),
          size_(size) {}

    ~AlignedArray() { ::operator delete(data_, std::align_val_t{cache_line_size}); }

    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;

    AlignedArray(AlignedArray&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

    AlignedArray& operator=(AlignedArray&& other) noexcept {
        if (this != &other) {
            ::operator delete(data_, std::align_val_t{cache_line_size});
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    [[nodiscard]] T& operator[](size_t i) noexcept { return data_[i]; }
    [[nodiscard]] const T& operator[](size_t i) const noexcept { return data_[i]; }
    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }

private:
    T* data_;
    size_t size_;
};

template <typename T>
using AlignedVector = AlignedArray<T>;

inline constexpr size_t fast_hash_size = 2048;
inline constexpr uint32_t weight_multiplier = 31;
inline constexpr uint32_t weight_increment = 1857864947;
inline constexpr uint32_t max_weight = std::numeric_limits<uint32_t>::max();
inline constexpr uint64_t empty_key = std::numeric_limits<uint64_t>::max();

/// Blocked struct-of-arrays storage. `Fields` are the column types, in the order
/// exposed by `Ref`; the first two are the key and point index.
template <typename CellRef, size_t Padding, typename... Fields>
class BlockedColumns {
    struct Block {
        std::tuple<std::array<Fields, column_block_size>...> fields;
        // Break the power-of-two block stride so consecutive blocks do not all
        // map to the same cache sets.
        [[no_unique_address]] std::array<char, Padding> padding;
    };

public:
    using Ref = CellRef;

    explicit BlockedColumns(size_t capacity) : blocks_(block_count(capacity)) {}

    [[nodiscard]] uint64_t key_at(size_t i) const noexcept {
        return std::get<0>(fields(i))[i % column_block_size];
    }

    void set_key(size_t i, uint64_t key) noexcept { std::get<0>(fields(i))[i % column_block_size] = key; }

    [[nodiscard]] uint32_t idx_at(size_t i) const noexcept {
        return std::get<1>(fields(i))[i % column_block_size];
    }

    [[nodiscard]] Ref operator[](size_t i) noexcept {
        auto& block = blocks_[i / column_block_size];
        const size_t j = i % column_block_size;
        return std::apply([j](auto&... column) { return Ref{column[j]...}; }, block.fields);
    }

private:
    using FieldTuple = std::tuple<std::array<Fields, column_block_size>...>;

    [[nodiscard]] FieldTuple& fields(size_t i) noexcept { return blocks_[i / column_block_size].fields; }

    [[nodiscard]] const FieldTuple& fields(size_t i) const noexcept {
        return blocks_[i / column_block_size].fields;
    }

    AlignedVector<Block> blocks_;
};

struct RandomCell {
    uint64_t& key;
    uint32_t& idx;
    uint32_t& weight;
};

struct DeterministicCell {
    uint64_t& key;
    uint32_t& idx;
    uint32_t& weight;
    uint32_t& running_weight;
    uint32_t& count;
};

/// pick == 0 only needs the first point in each voxel, so it can avoid the
/// weight and count columns used by the general deterministic sampler.
struct FirstPointCell {
    uint64_t& key;
    uint32_t& idx;
};

using RandomColumns = BlockedColumns<RandomCell, cache_line_size, uint64_t, uint32_t, uint32_t>;
using DeterministicColumns =
    BlockedColumns<DeterministicCell, 0, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t>;
using FirstPointColumns = BlockedColumns<FirstPointCell, 0, uint64_t, uint32_t>;

/// Small, fast PRNG for per-cell weights. Cheaper than std::mt19937 and its
/// large seeded state; only the statistical quality of the weights matters.
class SplitMix64 {
public:
    explicit SplitMix64(uint32_t seed) noexcept : state_(seed) {}

    [[nodiscard]] uint32_t operator()() noexcept {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<uint32_t>(z ^ (z >> 31));
    }

private:
    uint64_t state_;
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

/// Separate-chaining hash table with pre-allocated column storage. Buckets and
/// chain links are 32-bit slot indices (slot + 1, so zero means empty).
template <typename Columns>
class HashTable {
public:
    using Ref = typename Columns::Ref;

    HashTable(size_t bucket_count, size_t capacity)
        : buckets_(bucket_count), next_(capacity), columns_(capacity),
          multiplier_(compute_multiplier(bucket_count)), bucket_count_(bucket_count) {
        TORCH_CHECK(bucket_count > 0, "voxel subsample hash table must not be empty");
        std::fill_n(buckets_.data(), bucket_count, 0);
    }

    HashTable(const HashTable&) = delete;
    HashTable& operator=(const HashTable&) = delete;
    HashTable(HashTable&&) noexcept = default;
    HashTable& operator=(HashTable&&) noexcept = default;

    /// Returns the cell for `key`, creating it if absent.
    [[nodiscard]] std::pair<Ref, bool> find_or_insert(uint64_t key) {
        uint32_t* link = &buckets_[bucket_for(key)];
        while (*link) {
            const uint32_t slot = *link - 1;
            if (columns_.key_at(slot) == key)
                return {columns_[slot], false};
            link = &next_[slot];
        }

        TORCH_INTERNAL_ASSERT_DEBUG_ONLY(size_ < next_.size());
        const auto slot = static_cast<uint32_t>(size_++);
        columns_.set_key(slot, key);
        next_[slot] = 0;
        *link = slot + 1;
        return {columns_[slot], true};
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }

    [[nodiscard]] torch::Tensor indices() const {
        torch::Tensor result = torch::empty(
            {static_cast<int64_t>(size_)},
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        auto* dst = result.mutable_data_ptr<int64_t>();
        for (size_t i = 0; i < size_; ++i)
            dst[i] = static_cast<int64_t>(columns_.idx_at(i));
        return result;
    }

private:
    [[nodiscard]] uint64_t bucket_for(uint64_t key) const noexcept {
        // The wrapping 64-bit product is intentional: it matches the original
        // multi-level hash and must remain stable across bucket counts.
        return multiply_high(key * multiplier_, bucket_count_);
    }

    [[nodiscard]] static uint64_t compute_multiplier(size_t bucket_count) noexcept {
        return bucket_count > 1 ? std::numeric_limits<uint64_t>::max() / bucket_count + 1 : 0;
    }

    AlignedVector<uint32_t> buckets_;
    AlignedVector<uint32_t> next_;
    Columns columns_;
    uint64_t multiplier_;
    uint64_t bucket_count_;
    size_t size_ = 0;
};

/// Small cache that resolves most duplicate voxel keys without touching the
/// chained table.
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

    void insert(HashTable<RandomColumns>& table, uint64_t key, uint32_t idx) {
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

    void finalize(HashTable<RandomColumns>& table) {
        for (const auto& entry : entries_)
            if (entry.key != empty_key)
                flush(table, entry);
    }

private:
    static void flush(HashTable<RandomColumns>& table, const Entry& entry) {
        auto [cell, inserted] = table.find_or_insert(entry.key);
        if (inserted || entry.weight > cell.weight) {
            cell.idx = entry.idx;
            cell.weight = entry.weight;
        }
    }

    std::array<Entry, N> entries_{};
    SplitMix64 rng_;
};

class RandomSampler {
public:
    RandomSampler(size_t buckets, size_t capacity, uint32_t seed)
        : table_(buckets, capacity), fast_hash_(seed) {}

    void insert(uint64_t key, uint32_t idx) { fast_hash_.insert(table_, key, idx); }

    void finalize() { fast_hash_.finalize(table_); }

    [[nodiscard]] torch::Tensor indices() const { return table_.indices(); }

private:
    HashTable<RandomColumns> table_;
    FastHash<fast_hash_size> fast_hash_;
};

class FirstPointSampler {
public:
    FirstPointSampler(size_t buckets, size_t capacity) : table_(buckets, capacity) {}

    void insert(uint64_t key, uint32_t idx) {
        auto [cell, inserted] = table_.find_or_insert(key);
        if (inserted)
            cell.idx = idx;
    }

    void finalize() noexcept {}

    [[nodiscard]] torch::Tensor indices() const { return table_.indices(); }

private:
    HashTable<FirstPointColumns> table_;
};

class DeterministicSampler {
public:
    DeterministicSampler(size_t buckets, size_t capacity, uint32_t pick, uint32_t seed)
        : table_(buckets, capacity), pick_(pick), rng_(seed) {}

    void insert(uint64_t key, uint32_t idx) {
        auto [cell, inserted] = table_.find_or_insert(key);
        if (inserted) {
            cell.count = 0;
            cell.idx = idx;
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

    void finalize() noexcept {}

    [[nodiscard]] torch::Tensor indices() const { return table_.indices(); }

private:
    HashTable<DeterministicColumns> table_;
    uint32_t pick_;
    SplitMix64 rng_;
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
concept Sampler = requires(S sampler, uint64_t key, uint32_t idx) {
    sampler.insert(key, idx);
    sampler.finalize();
    { sampler.indices() } -> std::same_as<torch::Tensor>;
};

template <Sampler S, typename Key>
[[nodiscard]] torch::Tensor sample(S sampler, uint64_t point_count, const Key& key) {
    for (uint64_t i = 0; i < point_count; ++i)
        sampler.insert(key(i), static_cast<uint32_t>(i));
    sampler.finalize();
    return sampler.indices();
}

}  // namespace vpsample::detail
