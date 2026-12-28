#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <thread>

#include "lfdb/observability/op_stats.hpp"
#include "lfdb/platform/cpu_relax.hpp"

// GCC and Clang expose different checks for ThreadSanitizer.
#if defined(__SANITIZE_THREAD__)
#  define LFDB_TSAN 1
#elif defined(__has_feature)
#  if __has_feature(thread_sanitizer)
#    define LFDB_TSAN 1
#  endif
#endif
#ifndef LFDB_TSAN
#  define LFDB_TSAN 0
#endif

namespace lfdb {

// From high to low bits, the sequence holds a dead flag, one spare bit,
// the 30-bit handle generation and a 32-bit version. Odd versions mark writes.
inline constexpr std::uint64_t kSeqDeadBit = std::uint64_t{1} << 63;
inline constexpr unsigned kSeqGenerationShift = 32;
inline constexpr std::uint64_t kSeqGenerationMask = (std::uint64_t{1} << 30) - 1;
inline constexpr std::uint64_t kSeqVersionMask = 0xFFFF'FFFFULL;

[[nodiscard]] constexpr std::uint32_t seq_generation(std::uint64_t s) noexcept {
  return static_cast<std::uint32_t>((s >> kSeqGenerationShift) & kSeqGenerationMask);
}
[[nodiscard]] constexpr bool seq_is_dead(std::uint64_t s) noexcept { return (s & kSeqDeadBit) != 0; }
[[nodiscard]] constexpr bool seq_is_writing(std::uint64_t s) noexcept { return (s & 1) != 0; }

[[nodiscard]] constexpr std::uint64_t seq_make(std::uint32_t generation, bool dead,
                                               std::uint64_t version) noexcept {
  return (dead ? kSeqDeadBit : 0) |
         ((std::uint64_t{generation} & kSeqGenerationMask) << kSeqGenerationShift) |
         (version & kSeqVersionMask);
}

/// Wrap the version without carrying into the generation.
[[nodiscard]] constexpr std::uint64_t seq_advance(std::uint64_t s, std::uint64_t steps) noexcept {
  return (s & ~kSeqVersionMask) | ((s + steps) & kSeqVersionMask);
}

/// Dead means the record was erased. Stale means the block has been reused.
enum class RecordState : std::uint8_t {
  Live,
  Dead,
  Stale,
};

[[nodiscard]] constexpr RecordState classify(std::uint64_t s, std::uint32_t generation) noexcept {
  if (seq_generation(s) != (generation & kSeqGenerationMask)) return RecordState::Stale;
  return seq_is_dead(s) ? RecordState::Dead : RecordState::Live;
}

namespace detail {
// Yield after a short spin in case the writer was preempted.
class Backoff {
 public:
  void pause() noexcept {
    LFDB_STAT_ADD(seqlock_waits, 1);
    if (++spins_ < 64) platform::cpu_relax();
    else std::this_thread::yield();
  }

 private:
  unsigned spins_ = 0;
};
}  // namespace detail

/// Writers take turns on this record. Readers can starve under sustained writes.
/// Atomic payload words keep overlapping reads and writes free of data races.
/// Validation assumes fewer than 2^31 completed writes during a single read.
template <std::size_t N>
class SeqRecord {
  static_assert(N >= 1, "a record needs at least one payload word");

 public:
  static constexpr std::size_t kPayloadWords = N;
  using Words = std::uint64_t[N];

  /// Pass the original sequence back to the matching unlock operation.
  struct Held {
    std::uint64_t seq_before = 0;
  };

  /// Use the snapshot in `out` only when `read` returns Live.
  [[nodiscard]] RecordState read(std::uint32_t generation, Words& out) const noexcept {
    detail::Backoff backoff;
    for (;;) {
      // Acquire the payload published by the last completed write.
      const std::uint64_t s0 = seq_.load(std::memory_order_acquire);
      if (const RecordState st = classify(s0, generation); st != RecordState::Live) return st;
      if (seq_is_writing(s0)) { backoff.pause(); continue; }

      for (std::size_t i = 0; i < N; ++i) out[i] = words_[i].load(kReaderWordOrder);

#if !LFDB_TSAN
      // If we saw any word from a newer write, this fence pairs with
      // its release fence. The odd version then precedes our final
      // sequence check, forcing a retry.
      std::atomic_thread_fence(std::memory_order_acquire);
#endif
      const std::uint64_t s1 = seq_.load(std::memory_order_relaxed);
      if (s1 == s0) return RecordState::Live;
      LFDB_STAT_ADD(seqlock_retries, 1);
    }
  }

  /// Check the generation and deletion flag without waiting for a writer.
  [[nodiscard]] RecordState peek(std::uint32_t generation) const noexcept {
    return classify(seq_.load(std::memory_order_acquire), generation);
  }

  /// Wait for the current writer. Only Live grants the lock and fills `held`.
  [[nodiscard]] RecordState try_lock(std::uint32_t generation, Held& held) noexcept {
    detail::Backoff backoff;
    std::uint64_t s = seq_.load(std::memory_order_relaxed);
    for (;;) {
      if (const RecordState st = classify(s, generation); st != RecordState::Live) return st;
      if (seq_is_writing(s)) {
        backoff.pause();
        s = seq_.load(std::memory_order_relaxed);
        continue;
      }
      // Check the generation and dead flag in the same CAS that claims
      // the record. On success, acquire the previous writer's payload.
      if (seq_.compare_exchange_weak(s, seq_advance(s, 1), std::memory_order_acquire,
                                     std::memory_order_relaxed)) {
#if !LFDB_TSAN
        // Order the odd version before any payload store.
        std::atomic_thread_fence(std::memory_order_release);
#endif
        held.seq_before = s;
        return RecordState::Live;
      }
      LFDB_STAT_ADD(cas_failures, 1);
    }
  }

  /// Requires the write lock. The acquire CAS already made the payload visible.
  void load_locked(Words& out) const noexcept {
    for (std::size_t i = 0; i < N; ++i) out[i] = words_[i].load(std::memory_order_relaxed);
  }

  /// Replace the payload while holding the write lock.
  void store_locked(const Words& in) noexcept {
    for (std::size_t i = 0; i < N; ++i) {
      words_[i].store(in[i], kWriterWordOrder);
    }
  }

  /// Publish the new payload with the next even version.
  void unlock(Held held) noexcept {
    seq_.store(seq_advance(held.seq_before, 2), std::memory_order_release);
  }

  /// Use only if the payload is unchanged so existing readers can still validate.
  void unlock_unchanged(Held held) noexcept {
    seq_.store(held.seq_before, std::memory_order_release);
  }

  /// Prevent further writes to this generation before the slab reuses the block.
  void unlock_dead(Held held) noexcept {
    seq_.store(seq_advance(held.seq_before, 2) | kSeqDeadBit, std::memory_order_release);
  }

  /// Initialize a newly claimed block under exclusive ownership. Readers with
  /// old handles can still reach it, so publish the new generation as a write.
  void begin_life(std::uint32_t generation, const Words& in) noexcept {
    // Claiming the slab block already acquired the previous owner's stores.
    const std::uint64_t s = seq_.load(std::memory_order_relaxed);
    assert(!seq_is_writing(s) && "a free block's record must not be mid-write");
    write_exclusive(seq_make(generation, false, s + 1), in);
  }

  /// Skip the CAS only when the caller can exclude all other writers.
  void store_single_writer(const Words& in) noexcept {
    const std::uint64_t s = seq_.load(std::memory_order_relaxed);
    assert(!seq_is_writing(s) && !seq_is_dead(s));
    write_exclusive(seq_advance(s, 1), in);
  }

  /// Mark an unpublished record dead before returning its block to the slab.
  void end_unpublished_life() noexcept {
    const std::uint64_t s = seq_.load(std::memory_order_relaxed);
    seq_.store(seq_advance(s, 2) | kSeqDeadBit, std::memory_order_release);
  }

  /// Return the raw sequence word for diagnostics.
  [[nodiscard]] std::uint64_t sequence() const noexcept {
    return seq_.load(std::memory_order_acquire);
  }

 private:
  // ThreadSanitizer cannot model the fence pair, so use acquire and release
  // on each payload word in instrumented builds.
#if LFDB_TSAN
  static constexpr std::memory_order kReaderWordOrder = std::memory_order_acquire;
  static constexpr std::memory_order kWriterWordOrder = std::memory_order_release;
#else
  static constexpr std::memory_order kReaderWordOrder = std::memory_order_relaxed;
  static constexpr std::memory_order kWriterWordOrder = std::memory_order_relaxed;
#endif

  void write_exclusive(std::uint64_t odd, const Words& in) noexcept {
    assert(seq_is_writing(odd));
    // Use the same ordering as try_lock and unlock for readers still in flight.
    seq_.store(odd, std::memory_order_relaxed);
#if !LFDB_TSAN
    std::atomic_thread_fence(std::memory_order_release);
#endif
    for (std::size_t i = 0; i < N; ++i) words_[i].store(in[i], kWriterWordOrder);
    seq_.store(seq_advance(odd, 1), std::memory_order_release);
  }

  std::atomic<std::uint64_t> seq_{0};
  std::atomic<std::uint64_t> words_[N]{};
};

}  // namespace lfdb
