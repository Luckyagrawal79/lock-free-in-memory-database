#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

#include "lfdb/core/config.hpp"
#include "lfdb/core/status.hpp"
#include "lfdb/memory/arena.hpp"
#include "lfdb/platform/cache_line.hpp"

namespace lfdb {

namespace detail {

// Order a pin before protected loads and unlinks before the seal epoch load.
// GCC's ThreadSanitizer cannot model this fence. The release and acquire
// operations below carry the happens-before edges for memory reuse.
inline void ebr_full_fence() noexcept {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wtsan"
#endif
  std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
#  pragma GCC diagnostic pop
#endif
}

}  // namespace detail

/// Delay reuse of unlinked values while readers may still be copying them.
/// A reader pinned at E permits one advance to E+1, then blocks E+2.
/// A bag sealed at E can therefore be reclaimed at E+2.
///
/// Each attached thread owns one seat and its fixed set of retirement bags.
/// Only the owner may call methods that take its seat number.
class EpochManager {
 public:
  /// Called once per reclaimed item. The callback must be nonblocking and
  /// must avoid re-entering the manager.
  using ReclaimFn = void (*)(void* context, std::uint64_t item) noexcept;

  // Batch the fence and seat scan across multiple retirements.
  static constexpr std::size_t kBagCapacity = 128;
  // Extra bags absorb delays while sealed bags wait for two epoch advances.
  static constexpr std::size_t kBagsPerSeat = 4;
  static constexpr std::size_t kMaxPendingPerSeat = kBagCapacity * kBagsPerSeat;

  struct Options {
    std::size_t max_threads = 64;   // One seat per thread, up to kMaxThreadsHardLimit.
    ReclaimFn reclaim = nullptr;    // Required.
    void* context = nullptr;        // Passed to reclaim.
    ArenaOptions arena{};
  };

  /// Only the seat owner updates these counters.
  struct SeatStats {
    std::uint64_t retired = 0;
    std::uint64_t reclaimed = 0;
    std::uint64_t seals = 0;
    std::uint64_t advances = 0;   // Successful advances by this seat.
    std::uint64_t stalls = 0;     // Failed reservations.
  };

  EpochManager() = default;
  EpochManager(EpochManager&&) noexcept = default;
  EpochManager& operator=(EpochManager&&) noexcept = default;

  [[nodiscard]] static std::size_t required_bytes(std::size_t max_threads) noexcept {
    return sizeof(GlobalLine) + max_threads * sizeof(Seat);
  }

  /// Allocate the registry and all retirement bags before threads attach.
  [[nodiscard]] static Result<EpochManager> create(const Options& o) noexcept {
    if (o.max_threads == 0 || o.max_threads > kMaxThreadsHardLimit || o.reclaim == nullptr)
      return Status::InvalidArgument;
    Result<Arena> arena = Arena::create(required_bytes(o.max_threads), o.arena);
    if (!arena) return arena.status();

    EpochManager m;
    m.arena_ = std::move(arena).value();
    m.reclaim_ = o.reclaim;
    m.context_ = o.context;
    m.max_seats_ = static_cast<std::uint32_t>(o.max_threads);
    m.global_ = new (m.arena_.data()) GlobalLine{};
    m.seats_ = reinterpret_cast<Seat*>(m.arena_.data() + sizeof(GlobalLine));
    for (std::size_t i = 0; i < o.max_threads; ++i) new (m.seats_ + i) Seat{};
    return Result<EpochManager>{std::move(m)};
  }

  /// Claim a seat or return TooManyThreads. A reused seat can still contain
  /// items waiting for a grace period from its previous owner.
  [[nodiscard]] Result<std::uint32_t> attach() noexcept {
    for (std::uint32_t i = 0; i < max_seats_; ++i) {
      std::uint32_t expected = 0;
      // Acquire the bags and counters published by the previous owner's detach().
      if (seats_[i].shared.in_use.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                                           std::memory_order_relaxed)) {
        // Extend the scan range before this seat can announce its first pin.
        std::uint32_t hw = global_->seat_high_water.load(std::memory_order_relaxed);
        while (hw < i + 1 &&
               !global_->seat_high_water.compare_exchange_weak(hw, i + 1, std::memory_order_release,
                                                               std::memory_order_relaxed)) {
        }
        return i;
      }
    }
    return Status::TooManyThreads;
  }

  /// Release an unpinned seat. Items that survive the flush stay with the seat
  /// for the next owner to reclaim.
  void detach(std::uint32_t seat) noexcept {
    Seat& s = seats_[seat];
    assert(s.priv.nesting == 0 && "detach() while pinned");
    (void)flush(seat);
    s.shared.in_use.store(0, std::memory_order_release);
  }

  /// Nested pins share the outermost pin's epoch.
  void pin(std::uint32_t seat) noexcept {
    Seat& s = seats_[seat];
    if (s.priv.nesting++ > 0) return;
    // Announcing an older epoch can delay reclamation safely.
    const std::uint64_t e = global_->epoch.load(std::memory_order_relaxed);
    // A scanner can observe this pin without seeing the preceding unpin.
    // Release publishes the previous critical section in either case.
    // In C++20 a relaxed store here would break the earlier release sequence.
    s.shared.state.store(pinned_state(e), std::memory_order_release);
    // Keep protected loads after the announcement, paired with the scan fence.
    detail::ebr_full_fence();
  }

  /// The last matching unpin ends the critical section.
  void unpin(std::uint32_t seat) noexcept {
    Seat& s = seats_[seat];
    assert(s.priv.nesting > 0 && "unpin() without pin()");
    if (--s.priv.nesting > 0) return;
    // Publish all protected reads to scanners before they permit reuse.
    s.shared.state.store(kUnpinned, std::memory_order_release);
  }

  [[nodiscard]] bool is_pinned(std::uint32_t seat) const noexcept { return seats_[seat].priv.nesting > 0; }

  /// A guard can cover a batch of operations with one pin fence.
  class Guard {
   public:
    Guard(EpochManager& m, std::uint32_t seat) noexcept : m_(&m), seat_(seat) { m_->pin(seat_); }
    ~Guard() { m_->unpin(seat_); }
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;

   private:
    EpochManager* m_;
    std::uint32_t seat_;
  };

  /// Reserve one retirement before pinning or modifying shared state.
  /// If all bags are waiting for readers, return false so the caller can
  /// report ReclaimStalled without having unlinked a value.
  [[nodiscard]] bool reserve(std::uint32_t seat) noexcept {
    Seat& s = seats_[seat];
    // A previous flush may have sealed the last available bag.
    const Bag& open = s.priv.bags[s.priv.open];
    if (!open.sealed && open.count < kBagCapacity) return true;
    if (rotate(s)) return true;
    ++s.priv.stats.stalls;
    return false;
  }

  /// Retire an unlinked item after a successful reserve(). Each reservation
  /// covers a single call on this seat.
  void retire(std::uint32_t seat, std::uint64_t item) noexcept {
    Seat& s = seats_[seat];
    Bag& b = s.priv.bags[s.priv.open];
    assert(!b.sealed && b.count < kBagCapacity && "retire() without a successful reserve()");
    b.items[b.count++] = item;
    ++s.priv.stats.retired;
    // Start the grace period now. The next reserve() retries a stalled rotation.
    if (b.count == kBagCapacity) (void)rotate(s);
  }

  /// Seal a partial bag before going idle. Return the number of items still
  /// waiting after a bounded attempt to advance the epoch.
  std::size_t flush(std::uint32_t seat) noexcept {
    Seat& s = seats_[seat];
    Bag& open = s.priv.bags[s.priv.open];
    if (!open.sealed && open.count > 0) (void)rotate(s);
    // Even the newest bag needs a chance to age by two epochs.
    for (int round = 0; round < 3; ++round) {
      collect(s);
      if (pending_in(s) == 0) break;
      (void)try_advance(s);
    }
    collect(s);
    return pending_in(s);
  }

  [[nodiscard]] std::uint64_t global_epoch() const noexcept {
    return global_->epoch.load(std::memory_order_acquire);
  }
  /// Count items awaiting reclamation on the calling thread's seat.
  [[nodiscard]] std::size_t pending(std::uint32_t seat) const noexcept { return pending_in(seats_[seat]); }
  [[nodiscard]] const SeatStats& stats(std::uint32_t seat) const noexcept { return seats_[seat].priv.stats; }
  [[nodiscard]] std::size_t max_threads() const noexcept { return max_seats_; }
  [[nodiscard]] std::size_t reserved_bytes() const noexcept { return arena_.size(); }

 private:
  // The low bit marks a pin. The remaining bits hold the announced epoch.
  static constexpr std::uint64_t kUnpinned = 0;
  [[nodiscard]] static constexpr std::uint64_t pinned_state(std::uint64_t epoch) noexcept {
    return (epoch << 1) | 1U;
  }
  [[nodiscard]] static constexpr bool is_pinned_state(std::uint64_t s) noexcept { return (s & 1U) != 0; }
  [[nodiscard]] static constexpr std::uint64_t epoch_of(std::uint64_t s) noexcept { return s >> 1; }

  // Keep the epoch read by every pin separate from the per-thread state.
  struct alignas(kFalseSharingRange) GlobalLine {
    std::atomic<std::uint64_t> epoch{0};
    std::atomic<std::uint32_t> seat_high_water{0};  // Exclusive upper bound for scans.
  };

  struct Bag {
    std::uint64_t seal_epoch = 0;
    std::uint32_t count = 0;
    bool sealed = false;           // Reclaimable at seal_epoch + 2.
    std::uint64_t items[kBagCapacity];
  };

  // Scanners read only this cache line. The owner's counters and bags
  // occupy separate lines so retirements leave the scan data undisturbed.
  struct alignas(kFalseSharingRange) SeatShared {
    std::atomic<std::uint64_t> state{kUnpinned};
    std::atomic<std::uint32_t> in_use{0};
  };
  struct SeatPrivate {
    std::uint32_t nesting = 0;  // Pin depth.
    std::uint32_t open = 0;     // Index of the current bag.
    SeatStats stats{};
    Bag bags[kBagsPerSeat]{};
  };
  struct alignas(kFalseSharingRange) Seat {
    SeatShared shared;
    SeatPrivate priv;
  };

  [[nodiscard]] static std::size_t pending_in(const Seat& s) noexcept {
    std::size_t n = 0;
    for (const Bag& b : s.priv.bags) n += b.count;
    return n;
  }

  // Seal the current bag and look for space. Bound the retries so a stalled
  // reader cannot keep a writer spinning indefinitely.
  bool rotate(Seat& s) noexcept {
    Bag& open = s.priv.bags[s.priv.open];
    if (!open.sealed && open.count > 0) seal(s, open);
    for (int round = 0; round < 3; ++round) {
      collect(s);
      for (std::uint32_t i = 0; i < kBagsPerSeat; ++i) {
        if (!s.priv.bags[i].sealed && s.priv.bags[i].count < kBagCapacity) {
          s.priv.open = i;
          return true;
        }
      }
      (void)try_advance(s);
    }
    return false;
  }

  void seal(Seat& s, Bag& b) noexcept {
    // Order every unlink in the bag before sampling its retirement epoch.
    detail::ebr_full_fence();
    b.seal_epoch = global_->epoch.load(std::memory_order_relaxed);
    b.sealed = true;
    ++s.priv.stats.seals;
    (void)try_advance(s);
  }

  void collect(Seat& s) noexcept {
    // Acquire the scan published by try_advance(). Readers that could see
    // a value have finished before we return its storage to the pool.
    const std::uint64_t now = global_->epoch.load(std::memory_order_acquire);
    for (Bag& b : s.priv.bags) {
      if (!b.sealed || now < b.seal_epoch + 2) continue;
      for (std::uint32_t i = 0; i < b.count; ++i) reclaim_(context_, b.items[i]);
      s.priv.stats.reclaimed += b.count;
      b.count = 0;
      b.sealed = false;
    }
  }

  // A reader that saw a value before its unlink must have fenced in pin()
  // before the seal() fence in the sequentially consistent order. It therefore
  // announced at most the seal epoch E. The scan advancing E+1 to E+2 fences
  // after seal() and must see that pin or a later announcement from the seat.
  // A still-active pin at E or earlier blocks the advance.
  bool try_advance(Seat& s) noexcept {
    const std::uint64_t e = global_->epoch.load(std::memory_order_acquire);
    detail::ebr_full_fence();
    const std::uint32_t hw = global_->seat_high_water.load(std::memory_order_acquire);
    for (std::uint32_t i = 0; i < hw; ++i) {
      // Acquire reads from critical sections completed before this announcement.
      const std::uint64_t st = seats_[i].shared.state.load(std::memory_order_acquire);
      if (is_pinned_state(st) && epoch_of(st) != e) return false;
    }
    // Publish the scan to collectors only if the epoch is unchanged.
    // A competing advance invalidates this scan.
    std::uint64_t expected = e;
    if (global_->epoch.compare_exchange_strong(expected, e + 1, std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
      ++s.priv.stats.advances;
      return true;
    }
    return false;
  }

  Arena arena_;
  GlobalLine* global_ = nullptr;
  Seat* seats_ = nullptr;
  ReclaimFn reclaim_ = nullptr;
  void* context_ = nullptr;
  std::uint32_t max_seats_ = 0;
};

}  // namespace lfdb
