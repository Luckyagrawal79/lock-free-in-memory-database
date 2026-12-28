#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "lfdb/core/config.hpp"
#include "lfdb/core/hash.hpp"
#include "lfdb/core/status.hpp"
#include "lfdb/index/hash_index.hpp"
#include "lfdb/memory/arena.hpp"

namespace lfdb::index {

/// Each shard occupies a contiguous slice of one arena. High hash bits pick
/// the shard and low bits pick the first slot within it.
/// Concurrent operations accept 62-bit payloads and any key except UINT64_MAX.
class ShardedIndex {
 public:
  ShardedIndex() = default;
  ShardedIndex(ShardedIndex&&) noexcept = default;
  ShardedIndex& operator=(ShardedIndex&&) noexcept = default;

  [[nodiscard]] static Result<ShardedIndex> create(const DatabaseConfig& config,
                                                   const ArenaOptions& arena_options = {}) {
    if (const ConfigCheck check = validate(config); !check.ok()) return check.status;
    ShardedIndex idx;
    idx.layout_ = plan_index_layout(config);
    Result<Arena> arena = Arena::create(idx.layout_.index_bytes, arena_options);
    if (!arena) return arena.status();
    idx.arena_ = std::move(arena).value();
    idx.shards_ = std::make_unique<HashIndex[]>(idx.layout_.shard_count);
    const std::size_t shard_bytes = HashIndex::required_bytes(idx.layout_.slots_per_shard);
    for (std::size_t s = 0; s < idx.layout_.shard_count; ++s) {
      idx.shards_[s].init(idx.arena_.data() + s * shard_bytes, idx.layout_.slots_per_shard,
                          config.max_probe);
    }
    return Result<ShardedIndex>{std::move(idx)};
  }

  [[nodiscard]] bool find(std::uint64_t key, std::uint64_t& payload) const noexcept {
    if (!is_valid_user_key(key)) return false;
    const std::uint64_t h = mix64(key);
    return shard(h).find(encode_key(key), h, payload);
  }

  [[nodiscard]] Status insert(std::uint64_t key, std::uint64_t payload,
                              std::uint64_t* existing = nullptr) noexcept {
    if (!is_valid_user_key(key) || payload > kMaxPayload) return Status::InvalidArgument;
    const std::uint64_t h = mix64(key);
    return shard(h).insert(encode_key(key), h, payload, existing);
  }

  [[nodiscard]] Status erase(std::uint64_t key, std::uint64_t* old = nullptr) noexcept {
    if (!is_valid_user_key(key)) return Status::NotFound;
    const std::uint64_t h = mix64(key);
    return shard(h).erase(encode_key(key), h, old);
  }

  [[nodiscard]] Status compare_erase(std::uint64_t key, std::uint64_t expected) noexcept {
    if (!is_valid_user_key(key)) return Status::NotFound;
    const std::uint64_t h = mix64(key);
    return shard(h).compare_erase(encode_key(key), h, expected);
  }

  [[nodiscard]] Status compare_exchange(std::uint64_t key, std::uint64_t& expected,
                                        std::uint64_t desired) noexcept {
    if (!is_valid_user_key(key) || desired > kMaxPayload) return Status::InvalidArgument;
    const std::uint64_t h = mix64(key);
    return shard(h).compare_exchange(encode_key(key), h, expected, desired);
  }

  [[nodiscard]] Status exchange(std::uint64_t key, std::uint64_t desired,
                                std::uint64_t* old = nullptr) noexcept {
    if (!is_valid_user_key(key) || desired > kMaxPayload) return Status::InvalidArgument;
    const std::uint64_t h = mix64(key);
    return shard(h).exchange(encode_key(key), h, desired, old);
  }

  [[nodiscard]] std::size_t count_live() const noexcept {
    std::size_t n = 0;
    for (std::size_t s = 0; s < layout_.shard_count; ++s) n += shards_[s].count_live();
    return n;
  }
  [[nodiscard]] std::size_t count_claimed() const noexcept {
    std::size_t n = 0;
    for (std::size_t s = 0; s < layout_.shard_count; ++s) n += shards_[s].count_claimed();
    return n;
  }
  [[nodiscard]] const IndexLayout& layout() const noexcept { return layout_; }
  [[nodiscard]] std::size_t reserved_bytes() const noexcept { return arena_.size(); }

 private:
  [[nodiscard]] HashIndex& shard(std::uint64_t hash) const noexcept {
    return shards_[shard_of(hash, layout_.shard_bits)];
  }

  Arena arena_;
  std::unique_ptr<HashIndex[]> shards_;
  IndexLayout layout_{};
};

}  // namespace lfdb::index
