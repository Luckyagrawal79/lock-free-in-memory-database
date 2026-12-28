#pragma once

#include <atomic>
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

#include "lfdb/core/status.hpp"
#include "lfdb/memory/arena.hpp"
#include "lfdb/observability/op_stats.hpp"
#include "lfdb/platform/cache_line.hpp"

namespace lfdb {

/// A contiguous range of 64-byte granules. An empty value uses a zero count.
struct GranuleRun {
  std::uint32_t first = 0;  // Index of the first granule.
  std::uint32_t count = 0;
};

/// Each allocation fits in one bitmap word, so a single CAS claims up to
/// 4 KiB. Fragmentation can prevent a claim even when enough bytes are free.
/// Concurrent allocation and release require the pool to stay alive.
class GranulePool {
 public:
  static constexpr std::size_t kGranuleBytes = 64;
  static constexpr std::size_t kMaxRunGranules = 64;  // One bitmap word.
  static constexpr std::size_t kMaxRunBytes = kGranuleBytes * kMaxRunGranules;

  [[nodiscard]] static constexpr std::size_t granules_for(std::size_t bytes) noexcept {
    return (bytes + kGranuleBytes - 1) / kGranuleBytes;
  }

  /// Space for the data region and its bitmap, including alignment padding.
  [[nodiscard]] static constexpr std::size_t required_bytes(std::size_t granule_count) noexcept {
    const std::size_t words = (granule_count + 63) / 64;
    return align_up(granule_count * kGranuleBytes, kFalseSharingRange) + words * sizeof(std::uint64_t);
  }

  GranulePool() = default;
  GranulePool(GranulePool&&) noexcept = default;
  GranulePool& operator=(GranulePool&&) noexcept = default;

  /// Create a pool of 1 to 2^32 - 1 granules before sharing it across threads.
  [[nodiscard]] static Result<GranulePool> create(std::size_t granule_count,
                                                  const ArenaOptions& arena_options = {}) noexcept {
    if (granule_count == 0 || granule_count > 0xFFFF'FFFFULL) return Status::InvalidArgument;
    Result<Arena> arena = Arena::create(required_bytes(granule_count), arena_options);
    if (!arena) return arena.status();

    GranulePool p;
    p.arena_ = std::move(arena).value();
    p.granules_ = granule_count;
    p.word_count_ = (granule_count + 63) / 64;
    p.data_ = p.arena_.data();
    p.words_ = reinterpret_cast<std::atomic<std::uint64_t>*>(
        p.arena_.data() + align_up(granule_count * kGranuleBytes, kFalseSharingRange));
    for (std::size_t w = 0; w < p.word_count_; ++w) new (p.words_ + w) std::atomic<std::uint64_t>(0);
    // Mark padding as occupied so the final run stays inside the pool.
    if (const std::size_t tail = granule_count % 64; tail != 0) {
      p.words_[p.word_count_ - 1].store(~std::uint64_t{0} << tail, std::memory_order_relaxed);
    }
    return Result<GranulePool>{std::move(p)};
  }

  /// Claim 1 to 64 adjacent granules using a thread-local word cursor.
  /// Returns CapacityExceeded if the scan finds no suitable run.
  [[nodiscard]] Result<GranuleRun> allocate(std::size_t count, std::size_t& cursor) noexcept {
    assert(count >= 1 && count <= kMaxRunGranules);
    for (std::size_t n = 0; n < word_count_; ++n) {
      const std::size_t w = (cursor + n) % word_count_;
      std::uint64_t word = words_[w].load(std::memory_order_relaxed);
      bool contended = false;
      for (;;) {
        const std::uint64_t starts = run_starts(~word, count);
        if (starts == 0) break;
        const unsigned bit = static_cast<unsigned>(std::countr_zero(starts));
        const std::uint64_t mask = run_mask(count) << bit;
        // A successful CAS acquires the previous owners' releases. On failure,
        // recompute the available runs from the word returned by the CAS.
        if (words_[w].compare_exchange_weak(word, word | mask, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
          // Move away from a contended word on the next allocation.
          cursor = contended ? (w + golden_stride()) % word_count_ : w;
          return GranuleRun{static_cast<std::uint32_t>(w * 64 + bit), static_cast<std::uint32_t>(count)};
        }
        contended = true;
        LFDB_STAT_ADD(cas_failures, 1);
      }
    }
    return Status::CapacityExceeded;
  }

  /// Return each allocated run exactly once, after all readers have finished.
  /// An empty run is a no-op.
  void free(GranuleRun run) noexcept {
    if (run.count == 0) return;
    const std::size_t w = run.first / 64;
    const unsigned bit = run.first % 64;
    assert(bit + run.count <= 64 && "a run never crosses a word");
    const std::uint64_t mask = run_mask(run.count) << bit;
    // Publish the last accesses before another thread reuses the bytes.
    [[maybe_unused]] const std::uint64_t before = words_[w].fetch_and(~mask, std::memory_order_release);
    assert((before & mask) == mask && "double free or a run that was never allocated");
  }

  /// The caller must keep the run alive while using this pointer.
  [[nodiscard]] std::byte* data(std::uint32_t first_granule) const noexcept {
    assert(first_granule < granules_);
    return data_ + static_cast<std::size_t>(first_granule) * kGranuleBytes;
  }

  /// Scan the bitmap for usage statistics. The count can change during the scan.
  [[nodiscard]] std::size_t count_in_use() const noexcept {
    std::size_t n = 0;
    for (std::size_t w = 0; w < word_count_; ++w)
      n += static_cast<std::size_t>(std::popcount(words_[w].load(std::memory_order_relaxed)));
    const std::size_t tail = granules_ % 64;
    return tail == 0 ? n : n - (64 - tail);
  }

  /// Spread thread cursors across the pool without knowing the thread count.
  [[nodiscard]] std::size_t spread_cursor(std::size_t index) const noexcept {
    return (index * golden_stride()) % word_count_;
  }

  /// The fraction 40503/65536 approximates the reciprocal of the golden ratio.
  [[nodiscard]] std::size_t golden_stride() const noexcept {
    return std::max<std::size_t>(1, (word_count_ * 40'503) >> 16);
  }

  [[nodiscard]] std::size_t granule_count() const noexcept { return granules_; }
  [[nodiscard]] std::size_t capacity_bytes() const noexcept { return granules_ * kGranuleBytes; }
  [[nodiscard]] std::size_t reserved_bytes() const noexcept { return arena_.size(); }

  /// Set the low k bits, handling a full word without shifting by 64.
  [[nodiscard]] static constexpr std::uint64_t run_mask(std::size_t k) noexcept {
    return k >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << k) - 1;
  }

  /// Set bit b if a run of k free granules fits at b within this word.
  /// Each shift doubles the length checked at every candidate position.
  /// For a partial final step, overlap two windows to cover exactly k bits.
  [[nodiscard]] static constexpr std::uint64_t run_starts(std::uint64_t free_bits, std::size_t k) noexcept {
    std::uint64_t m = free_bits;
    std::size_t len = 1;
    while (len * 2 <= k) {
      m &= m >> len;
      len *= 2;
    }
    if (len < k) m &= m >> (k - len);
    return m;
  }

 private:
  Arena arena_;
  std::byte* data_ = nullptr;
  std::atomic<std::uint64_t>* words_ = nullptr;
  std::size_t granules_ = 0;
  std::size_t word_count_ = 0;
};

}  // namespace lfdb
