#pragma once

#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>

#include "lfdb/platform/cache_line.hpp"

namespace lfdb {

/// Each set bit marks an allocated block. A second bitmap flags words that
/// appear full so a scan can skip up to 4096 blocks at a time. Only a
/// successful CAS on the underlying word grants ownership.
class AtomicBitmap {
 public:
  static constexpr std::uint64_t kAllOnes = ~std::uint64_t{0};

  /// Include padding to keep the two bitmap levels on separate cache lines.
  [[nodiscard]] static constexpr std::size_t required_bytes(std::size_t bit_count) noexcept {
    const std::size_t words = (bit_count + 63) / 64;
    const std::size_t summary = (words + 63) / 64;
    return round_up(words * 8) + round_up(summary * 8);
  }

  /// Initialize once before sharing. The caller supplies required_bytes(bit_count)
  /// bytes aligned to kFalseSharingRange and keeps them alive for the bitmap.
  void init(void* memory, std::size_t bit_count) noexcept {
    assert(bit_count > 0);
    assert(reinterpret_cast<std::uintptr_t>(memory) % kFalseSharingRange == 0);
    bits_ = bit_count;
    word_count_ = (bit_count + 63) / 64;
    summary_count_ = (word_count_ + 63) / 64;

    auto* raw = static_cast<std::byte*>(memory);
    words_ = construct_words(raw, word_count_);
    summary_ = construct_words(raw + round_up(word_count_ * 8), summary_count_);

    // Reserve unused bits at both levels so a scan stays within the pool.
    if (const std::size_t tail = bit_count % 64; tail != 0) {
      words_[word_count_ - 1].store(kAllOnes << tail, std::memory_order_relaxed);
    }
    if (const std::size_t tail = word_count_ % 64; tail != 0) {
      summary_[summary_count_ - 1].store(kAllOnes << tail, std::memory_order_relaxed);
    }
  }

  /// Claim a free block and update the calling thread's word cursor.
  /// The second pass catches some concurrent releases behind the cursor.
  /// A failed search can still miss a block freed during the scan.
  [[nodiscard]] std::optional<std::uint32_t> claim(std::size_t& cursor) noexcept {
    const std::size_t start_group = (cursor / 64) % summary_count_;
    for (int pass = 0; pass < 2; ++pass) {
      for (std::size_t scanned = 0; scanned < summary_count_; ++scanned) {
        const std::size_t group = (start_group + scanned) % summary_count_;
        std::uint64_t full = summary_[group].load(std::memory_order_acquire);
        while (full != kAllOnes) {
          const unsigned j = static_cast<unsigned>(std::countr_one(full));  // First candidate word.
          const std::size_t w = group * 64 + j;
          if (const std::optional<std::uint32_t> bit = try_claim_in_word(w)) {
            cursor = w;
            return bit;
          }
          full |= std::uint64_t{1} << j;  // Skip this word for the rest of the pass.
        }
      }
    }
    return std::nullopt;
  }

  /// Clear a claimed bit. Returns false if the bit was already clear.
  bool release(std::uint32_t bit) noexcept {
    assert(bit < bits_);
    const std::size_t w = bit / 64;
    const std::uint64_t mask = std::uint64_t{1} << (bit % 64);
    // Publish the previous owner's writes, including the generation change.
    const std::uint64_t before = words_[w].fetch_and(~mask, std::memory_order_release);
    if ((before & mask) == 0) return false;
    if (before == kAllOnes) {
      // Pair with mark_full() even if its summary bit is still clear.
      summary_[w / 64].fetch_and(~(std::uint64_t{1} << (w % 64)), std::memory_order_acq_rel);
    }
    return true;
  }

  /// The bit can change immediately after the load.
  [[nodiscard]] bool test(std::uint32_t bit) const noexcept {
    assert(bit < bits_);
    const std::uint64_t mask = std::uint64_t{1} << (bit % 64);
    return (words_[bit / 64].load(std::memory_order_acquire) & mask) != 0;
  }

  /// Scan all words for usage statistics. Concurrent updates can skew the count.
  [[nodiscard]] std::size_t count_set() const noexcept {
    std::size_t total = 0;
    for (std::size_t w = 0; w < word_count_; ++w) {
      total += static_cast<std::size_t>(std::popcount(words_[w].load(std::memory_order_relaxed)));
    }
    return total - (word_count_ * 64 - bits_);  // Exclude padding.
  }

  /// Spread initial search positions across the pool to reduce contention.
  [[nodiscard]] std::size_t spread_cursor(std::size_t index, std::size_t count) const noexcept {
    return count == 0 ? 0 : (index % count) * (word_count_ / count);
  }

  [[nodiscard]] std::size_t bit_count() const noexcept { return bits_; }
  [[nodiscard]] std::size_t word_count() const noexcept { return word_count_; }

 private:
  [[nodiscard]] static constexpr std::size_t round_up(std::size_t bytes) noexcept {
    return (bytes + kFalseSharingRange - 1) / kFalseSharingRange * kFalseSharingRange;
  }

  static std::atomic<std::uint64_t>* construct_words(std::byte* at, std::size_t count) noexcept {
    auto* first = reinterpret_cast<std::atomic<std::uint64_t>*>(at);
    for (std::size_t i = 0; i < count; ++i) new (first + i) std::atomic<std::uint64_t>(0);
    return first;
  }

  [[nodiscard]] std::optional<std::uint32_t> try_claim_in_word(std::size_t w) noexcept {
    std::uint64_t current = words_[w].load(std::memory_order_relaxed);
    while (current != kAllOnes) {
      const unsigned b = static_cast<unsigned>(std::countr_one(current));
      const std::uint64_t desired = current | (std::uint64_t{1} << b);
      // Acquire the previous owner's writes on success. A failed CAS only
      // supplies a new candidate word for the next attempt.
      if (words_[w].compare_exchange_weak(current, desired, std::memory_order_acquire,
                                          std::memory_order_relaxed)) {
        if (desired == kAllOnes) mark_full(w);
        return static_cast<std::uint32_t>(w * 64 + b);
      }
    }
    return std::nullopt;
  }

  // A release can clear the summary between the last claim and this update.
  // If the clear came first, the acquire on fetch_or makes the freed bit
  // visible to the recheck. A later clear removes the flag itself.
  void mark_full(std::size_t w) noexcept {
    const std::uint64_t bit = std::uint64_t{1} << (w % 64);
    summary_[w / 64].fetch_or(bit, std::memory_order_acq_rel);
    if (words_[w].load(std::memory_order_acquire) != kAllOnes) {
      summary_[w / 64].fetch_and(~bit, std::memory_order_acq_rel);
    }
  }

  std::atomic<std::uint64_t>* words_ = nullptr;    // One bit per block.
  std::atomic<std::uint64_t>* summary_ = nullptr;  // One bit per allocation word.
  std::size_t bits_ = 0;
  std::size_t word_count_ = 0;
  std::size_t summary_count_ = 0;
};

}  // namespace lfdb
