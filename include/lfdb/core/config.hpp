#pragma once

#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "lfdb/core/status.hpp"

namespace lfdb {

inline constexpr std::size_t kMaxThreadsHardLimit = 256;

// A handle has 32 bits for the block index.
inline constexpr std::uint64_t kMaxRecordsHardLimit = 0xFFFF'FFFFULL;

inline constexpr std::size_t kIndexSlotBytes = 16;  // One key word and one value word.

inline constexpr std::size_t kMinSlotsPerShard = 16;

/// The index and storage pools are sized once, when the store opens.
struct DatabaseConfig {
  // Table allocates this many records. KvStore uses it to size its pools.
  std::size_t max_records = 1'000'000;

  // Set to zero to skip the budget check at creation.
  std::size_t memory_limit_bytes = 0;

  // The high bits of the hash pick a shard, so the count must be a power of two.
  std::size_t shard_count = 64;

  // Lower values leave more empty slots for shorter probes.
  double max_load_factor = 0.5;

  // An insert returns ShardFull if it runs out of probes.
  std::size_t max_probe = 64;

  // Each open KvStore session needs one slot in the epoch registry.
  std::size_t max_threads = 64;

  std::size_t max_key_bytes = 256;
  std::size_t max_value_bytes = 4096;

  // Touch pages at startup to avoid first-touch faults during lookups.
  bool prefault_memory = true;

  // mlock may require a higher locked-memory limit.
  bool lock_memory = false;
};

struct ConfigCheck {
  Status status = Status::Ok;
  std::string_view reason{};
  [[nodiscard]] constexpr bool ok() const noexcept { return status == Status::Ok; }
};

/// Checks the shared settings. KvStore also checks that keys and values fit its pools.
[[nodiscard]] constexpr ConfigCheck validate(const DatabaseConfig& c) noexcept {
  if (c.max_records == 0)
    return {Status::InvalidArgument, "max_records must be at least 1"};
  if (static_cast<std::uint64_t>(c.max_records) > kMaxRecordsHardLimit)
    return {Status::InvalidArgument, "max_records exceeds 4,294,967,295 (32-bit record handles)"};
  if (!std::has_single_bit(c.shard_count))
    return {Status::InvalidArgument, "shard_count must be a power of two (1, 2, 4, ...)"};
  if (c.shard_count > 65'536)
    return {Status::InvalidArgument, "shard_count must be at most 65,536"};
  if (!(c.max_load_factor > 0.05 && c.max_load_factor <= 0.9))  // Also rejects NaN.
    return {Status::InvalidArgument, "max_load_factor must be in (0.05, 0.9]"};
  if (c.max_probe < 8 || c.max_probe > 4096)
    return {Status::InvalidArgument, "max_probe must be in [8, 4096]"};
  if (c.max_threads == 0 || c.max_threads > kMaxThreadsHardLimit)
    return {Status::InvalidArgument, "max_threads must be in [1, 256]"};
  if (c.max_key_bytes == 0 || c.max_key_bytes > 65'535)
    return {Status::InvalidArgument, "max_key_bytes must be in [1, 65,535]"};
  if (c.max_value_bytes == 0 || c.max_value_bytes > (std::size_t{1} << 24))
    return {Status::InvalidArgument, "max_value_bytes must be in [1, 16 MiB]"};
  return {};
}

struct IndexLayout {
  std::size_t shard_count = 0;
  unsigned shard_bits = 0;             // High bits used to select a shard.
  std::size_t expected_per_shard = 0;  // Rounded up to a whole record.
  std::size_t headroom_per_shard = 0;  // Target record count after allowing for skew.
  std::size_t slots_per_shard = 0;
  std::size_t total_slots = 0;
  std::size_t index_bytes = 0;
  double effective_load_factor = 0.0;  // After rounding up the slot count.
};

/// Call validate() before planning the layout.
[[nodiscard]] inline IndexLayout plan_index_layout(const DatabaseConfig& c) noexcept {
  assert(validate(c).ok());
  IndexLayout L;
  L.shard_count = c.shard_count;
  L.shard_bits = static_cast<unsigned>(std::countr_zero(c.shard_count));

  const std::size_t n = c.max_records;
  L.expected_per_shard = (n + c.shard_count - 1) / c.shard_count;

  // Leave room for uneven shard sizes. For uniform hashes, sqrt(mu) bounds
  // the standard deviation. The extra eight records help with small shards.
  const double mu = static_cast<double>(L.expected_per_shard);
  const auto six_sigma = static_cast<std::size_t>(std::ceil(6.0 * std::sqrt(mu)));
  std::size_t headroom = L.expected_per_shard + six_sigma + 8;
  if (headroom > n) headroom = n;
  L.headroom_per_shard = headroom;

  const auto min_slots = static_cast<std::size_t>(
      std::ceil(static_cast<double>(headroom) / c.max_load_factor));
  // A power of two lets the index wrap probes with a bit mask.
  std::size_t slots = std::bit_ceil(min_slots);
  if (slots < kMinSlotsPerShard) slots = kMinSlotsPerShard;
  L.slots_per_shard = slots;

  L.total_slots = slots * c.shard_count;
  L.index_bytes = L.total_slots * kIndexSlotBytes;
  L.effective_load_factor = mu / static_cast<double>(slots);
  return L;
}

struct MemoryPlan {
  std::size_t index_bytes = 0;
  std::size_t record_bytes = 0;
  std::size_t metadata_bytes = 0;  // Bitmaps and generation counters.
  std::size_t total_bytes = 0;
  bool overflowed = false;
};

namespace detail {
// A wrapped size could make an oversized table pass the budget check.
[[nodiscard]] inline bool mul_overflows(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  return __builtin_mul_overflow(a, b, &out);
}
[[nodiscard]] inline bool add_overflows(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  return __builtin_add_overflow(a, b, &out);
}
}  // namespace detail

/// Estimate storage for a validated table configuration. The stride includes padding.
[[nodiscard]] inline MemoryPlan plan_memory(const DatabaseConfig& c,
                                            std::size_t record_stride_bytes) noexcept {
  MemoryPlan p;
  p.index_bytes = plan_index_layout(c).index_bytes;

  const std::size_t n = c.max_records;
  bool overflow = detail::mul_overflows(n, record_stride_bytes, p.record_bytes);

  // Each summary bit covers one 64-bit word in the allocation bitmap.
  const std::size_t bitmap_words = (n + 63) / 64;
  const std::size_t summary_words = (bitmap_words + 63) / 64;
  const std::size_t bitmap_bytes = (bitmap_words + summary_words) * sizeof(std::uint64_t);
  const std::size_t generation_bytes = n * sizeof(std::uint32_t);
  p.metadata_bytes = bitmap_bytes + generation_bytes;

  std::size_t total = 0;
  overflow |= detail::add_overflows(p.index_bytes, p.record_bytes, total);
  overflow |= detail::add_overflows(total, p.metadata_bytes, total);
  p.total_bytes = total;
  p.overflowed = overflow;
  return p;
}

[[nodiscard]] inline ConfigCheck check_memory_budget(const DatabaseConfig& c,
                                                     const MemoryPlan& p) noexcept {
  if (p.overflowed)
    return {Status::MemoryLimitExceeded, "memory plan overflows size_t (configuration is impossibly large)"};
  if (c.memory_limit_bytes != 0 && p.total_bytes > c.memory_limit_bytes)
    return {Status::MemoryLimitExceeded, "planned memory exceeds memory_limit_bytes"};
  return {};
}

}  // namespace lfdb
