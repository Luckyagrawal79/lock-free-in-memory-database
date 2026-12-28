#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>

#include "lfdb/core/hash.hpp"
#include "lfdb/core/status.hpp"
#include "lfdb/index/slot.hpp"
#include "lfdb/observability/op_stats.hpp"

namespace lfdb::index {

/// A fixed-capacity shard with wait-free lookups and lock-free writes.
/// Pass an encoded key and the hash of the original key. A successful CAS
/// on the value word commits the write.
/// Size for distinct keys over the lifetime of the shard. Erasing a key
/// leaves its slot reserved for that key.
class HashIndex {
 public:
  [[nodiscard]] static constexpr std::size_t required_bytes(std::size_t slot_count) noexcept {
    return slot_count * sizeof(Slot);
  }

  /// Initialize once in caller-owned, slot-aligned storage. The slot count
  /// must be a power of two and the storage must outlive the index.
  void init(void* memory, std::size_t slot_count, std::size_t max_probe) noexcept {
    assert(std::has_single_bit(slot_count));
    assert(reinterpret_cast<std::uintptr_t>(memory) % alignof(Slot) == 0);
    slots_ = static_cast<Slot*>(memory);
    // Start each atomic object's lifetime even if the arena is already zeroed.
    for (std::size_t i = 0; i < slot_count; ++i) new (slots_ + i) Slot{};
    mask_ = slot_count - 1;
    probe_limit_ = std::min(max_probe, slot_count);
  }

  /// Search up to `probe_limit_` slots. Only a live key sets `payload`.
  [[nodiscard]] bool find(std::uint64_t ekey, std::uint64_t hash, std::uint64_t& payload) const noexcept {
    const Slot* slot = locate(ekey, hash);
    if (slot == nullptr) return false;
    // Acquire the record that the writer published with this payload.
    const std::uint64_t word = slot->value.load(std::memory_order_acquire);
    if (!is_live(word)) return false;
    payload = payload_of(word);
    return true;
  }

  /// On AlreadyExists, return the live payload through `existing` if supplied.
  /// ShardFull means the search reached the probe limit.
  [[nodiscard]] Status insert(std::uint64_t ekey, std::uint64_t hash, std::uint64_t payload,
                              std::uint64_t* existing = nullptr) noexcept {
    const std::uint64_t live_word = make_live(payload);
    std::size_t i = home_slot(hash, mask_);
    for (std::size_t n = 0; n < probe_limit_; ++n, i = (i + 1) & mask_) {
      Slot& slot = slots_[i];

      std::uint64_t k = slot.key.load(std::memory_order_acquire);
      if (k == kEmptyKey) {
        // A failed CAS puts the winning key in k. If it matches, both
        // inserters must compete for the value in this same slot.
        if (slot.key.compare_exchange_strong(k, ekey, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
          k = ekey;
        } else {
          LFDB_STAT_ADD(cas_failures, 1);
        }
      }
      if (k != ekey) { LFDB_STAT_ADD(probe_steps, 1); continue; }

      // Any inserter of this key can finish publishing a claimed slot.
      std::uint64_t word = slot.value.load(std::memory_order_acquire);
      while (!is_live(word)) {
        // Release the initialized record to readers that observe this value.
        if (slot.value.compare_exchange_weak(word, live_word, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
          return Status::Ok;
        }
        LFDB_STAT_ADD(cas_failures, 1);
      }
      if (existing != nullptr) *existing = payload_of(word);
      return Status::AlreadyExists;
    }
    return Status::ShardFull;
  }

  /// Replace a live entry with a tombstone and optionally return its old payload.
  [[nodiscard]] Status erase(std::uint64_t ekey, std::uint64_t hash, std::uint64_t* old = nullptr) noexcept {
    Slot* slot = locate(ekey, hash);
    if (slot == nullptr) return Status::NotFound;
    std::uint64_t word = slot->value.load(std::memory_order_acquire);
    while (is_live(word)) {
      // Acquire the old record and publish the erase to the next inserter.
      if (slot->value.compare_exchange_weak(word, kTombstoneWord, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        if (old != nullptr) *old = payload_of(word);
        return Status::Ok;
      }
      LFDB_STAT_ADD(cas_failures, 1);
    }
    return Status::NotFound;
  }

  /// Erase just the expected payload so a concurrent replacement survives.
  /// A different live payload returns Conflict. An absent key returns NotFound.
  [[nodiscard]] Status compare_erase(std::uint64_t ekey, std::uint64_t hash,
                                     std::uint64_t expected) noexcept {
    Slot* slot = locate(ekey, hash);
    if (slot == nullptr) return Status::NotFound;
    const std::uint64_t expected_word = make_live(expected);
    std::uint64_t word = slot->value.load(std::memory_order_acquire);
    while (word == expected_word) {
      if (slot->value.compare_exchange_weak(word, kTombstoneWord, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        return Status::Ok;
      }
      LFDB_STAT_ADD(cas_failures, 1);
    }
    return is_live(word) ? Status::Conflict : Status::NotFound;
  }

  /// Replace a matching live payload. On Conflict, `expected` holds the
  /// observed payload so the caller can retry without another lookup.
  [[nodiscard]] Status compare_exchange(std::uint64_t ekey, std::uint64_t hash, std::uint64_t& expected,
                                        std::uint64_t desired) noexcept {
    Slot* slot = locate(ekey, hash);
    if (slot == nullptr) return Status::NotFound;
    std::uint64_t word = slot->value.load(std::memory_order_acquire);
    const std::uint64_t desired_word = make_live(desired);
    while (true) {
      if (!is_live(word)) return Status::NotFound;
      if (payload_of(word) != expected) {
        expected = payload_of(word);
        return Status::Conflict;
      }
      // On a mismatch, acquire the competing writer's published value.
      if (slot->value.compare_exchange_weak(word, desired_word, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        return Status::Ok;
      }
      LFDB_STAT_ADD(cas_failures, 1);
    }
  }

  /// Replace an existing value and optionally return its old payload.
  /// A missing key returns NotFound.
  [[nodiscard]] Status exchange(std::uint64_t ekey, std::uint64_t hash, std::uint64_t desired,
                                std::uint64_t* old = nullptr) noexcept {
    Slot* slot = locate(ekey, hash);
    if (slot == nullptr) return Status::NotFound;
    std::uint64_t word = slot->value.load(std::memory_order_acquire);
    const std::uint64_t desired_word = make_live(desired);
    while (is_live(word)) {
      if (slot->value.compare_exchange_weak(word, desired_word, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        if (old != nullptr) *old = payload_of(word);
        return Status::Ok;
      }
      LFDB_STAT_ADD(cas_failures, 1);
    }
    return Status::NotFound;
  }

  /// Scan all slots, including tombstones and pending inserts. Concurrent
  /// changes can make the count approximate.
  [[nodiscard]] std::size_t count_claimed() const noexcept {
    std::size_t n = 0;
    for (std::size_t i = 0; i <= mask_; ++i)
      n += slots_[i].key.load(std::memory_order_relaxed) != kEmptyKey ? 1 : 0;
    return n;
  }

  /// Count live entries in a full scan. The count can change during the scan.
  [[nodiscard]] std::size_t count_live() const noexcept {
    std::size_t n = 0;
    for (std::size_t i = 0; i <= mask_; ++i)
      n += is_live(slots_[i].value.load(std::memory_order_relaxed)) ? 1 : 0;
    return n;
  }

  [[nodiscard]] std::size_t slot_count() const noexcept { return mask_ + 1; }
  [[nodiscard]] std::size_t probe_limit() const noexcept { return probe_limit_; }

 private:
  [[nodiscard]] Slot* locate(std::uint64_t ekey, std::uint64_t hash) const noexcept {
    std::size_t i = home_slot(hash, mask_);
    for (std::size_t n = 0; n < probe_limit_; ++n, i = (i + 1) & mask_) {
      const std::uint64_t k = slots_[i].key.load(std::memory_order_acquire);
      if (k == ekey) { LFDB_STAT_ADD(probe_steps, n); return &slots_[i]; }
      // Keys never move past an empty slot.
      if (k == kEmptyKey) return nullptr;
    }
    return nullptr;
  }

  Slot* slots_ = nullptr;
  std::size_t mask_ = 0;
  std::size_t probe_limit_ = 0;
};

}  // namespace lfdb::index
