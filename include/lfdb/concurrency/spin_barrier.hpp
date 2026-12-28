#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "lfdb/platform/cache_line.hpp"
#include "lfdb/platform/cpu_relax.hpp"

namespace lfdb {

/// Reusable barrier for short waits. Each round requires exactly `parties` arrivals.
class SpinBarrier {
 public:
  explicit SpinBarrier(std::size_t parties) noexcept : parties_(parties) {}

  void arrive_and_wait() noexcept {
    // Capture the round before our arrival can complete it.
    const std::uint64_t my_generation = generation_.value.load(std::memory_order_acquire);

    // Each arrival passes its writes to the next thread through the counter.
    if (arrived_.value.fetch_add(1, std::memory_order_acq_rel) + 1 == parties_) {
      // Publish the reset and all prior writes to the waiting threads.
      arrived_.value.store(0, std::memory_order_relaxed);
      generation_.value.fetch_add(1, std::memory_order_release);
      return;
    }
    while (generation_.value.load(std::memory_order_acquire) == my_generation) {
      platform::cpu_relax();
    }
  }

 private:
  const std::size_t parties_;
  // Keep counter updates off the cache line that waiters poll.
  CachePadded<std::atomic<std::size_t>> arrived_{};
  CachePadded<std::atomic<std::uint64_t>> generation_{};
};

}  // namespace lfdb
