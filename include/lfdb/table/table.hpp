#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>

#include "lfdb/concurrency/seqlock.hpp"
#include "lfdb/core/config.hpp"
#include "lfdb/core/hash.hpp"
#include "lfdb/core/status.hpp"
#include "lfdb/index/sharded_index.hpp"
#include "lfdb/memory/handle.hpp"
#include "lfdb/memory/slab.hpp"
#include "lfdb/platform/cache_line.hpp"

namespace lfdb {

/// The seqlock copies records in whole 64-bit words.
template <typename T>
concept TableRecord = std::is_trivially_copyable_v<T> && sizeof(T) % 8 == 0 &&
                      alignof(T) <= 8 && sizeof(T) >= 8;

struct TableOptions {
  // Pad adjacent records to avoid false sharing when different threads
  // update them. Packing saves space for less contended tables.
  static constexpr std::size_t kPadded = kFalseSharingRange;
  static constexpr std::size_t kPacked = 8;
  std::size_t record_align = kPadded;
};

/// Fixed-capacity table keyed by 64-bit integers. Writers serialize per
/// record. Readers validate a snapshot without taking the write lock.
/// Slab blocks stay mapped for the table's lifetime. A generation check
/// detects reuse even when the same key returns to the same block.
template <TableRecord T>
class Table {
 public:
  static constexpr std::size_t kPayloadWords = sizeof(T) / 8;
  using Record = SeqRecord<kPayloadWords>;
  using Words = typename Record::Words;

  /// Slab space per record, including its sequence word and alignment padding.
  [[nodiscard]] static constexpr std::size_t record_stride(const TableOptions& o = {}) noexcept {
    return align_up(sizeof(Record), o.record_align);
  }

  Table() = default;
  Table(Table&&) noexcept = default;
  Table& operator=(Table&&) noexcept = default;

  /// Check the memory budget before reserving space for `max_records` records.
  [[nodiscard]] static Result<Table> create(const DatabaseConfig& config,
                                            const TableOptions& options = {}) {
    if (const ConfigCheck check = validate(config); !check.ok()) return check.status;
    const MemoryPlan plan = plan_memory(config, record_stride(options));
    if (const ConfigCheck budget = check_memory_budget(config, plan); !budget.ok()) return budget.status;

    ArenaOptions arena;
    arena.prefault = config.prefault_memory;
    arena.lock = config.lock_memory;
    Table t;
    Result<index::ShardedIndex> idx = index::ShardedIndex::create(config, arena);
    if (!idx) return idx.status();
    t.index_ = std::move(idx).value();

    Result<FixedSlab> slab = FixedSlab::create(FixedSlab::Options{
        .capacity = config.max_records,
        .block_bytes = sizeof(Record),
        .block_align = options.record_align,
        .arena = arena});
    if (!slab) return slab.status();
    t.slab_ = std::move(slab).value();

    // Construct the atomics once. Readers may still access a block during reuse.
    for (std::size_t i = 0; i < config.max_records; ++i) {
      new (t.slab_.block(static_cast<std::uint32_t>(i))) Record{};
    }
    return Result<Table>{std::move(t)};
  }

  /// Copy a consistent snapshot into `out`, or return NotFound.
  [[nodiscard]] Status get(std::uint64_t key, T& out) const noexcept {
    std::uint64_t payload = 0;
    if (!index_.find(key, payload)) return Status::NotFound;
    const Handle h = unpack_handle(payload);
    Words w;
    // An erase can mark the record dead before it clears the index.
    if (record(h.index).read(h.generation, w) != RecordState::Live) return Status::NotFound;
    std::memcpy(&out, w, sizeof(T));
    return Status::Ok;
  }

  [[nodiscard]] Result<T> get(std::uint64_t key) const noexcept {
    T out{};
    if (const Status s = get(key, out); s != Status::Ok) return s;
    return out;
  }

  /// Check whether the index still points to a live record.
  [[nodiscard]] bool contains(std::uint64_t key) const noexcept {
    std::uint64_t payload = 0;
    if (!index_.find(key, payload)) return false;
    const Handle h = unpack_handle(payload);
    return record(h.index).peek(h.generation) == RecordState::Live;
  }

  /// Insert a new key. UINT64_MAX is reserved. A full slab returns
  /// CapacityExceeded, and reaching the index probe limit returns ShardFull.
  [[nodiscard]] Status insert(std::uint64_t key, const T& value) noexcept {
    if (!index::is_valid_user_key(key)) return Status::InvalidArgument;

    // Start threads at different bitmap words to reduce contention. The
    // cursor is only a hint, so tables of the same type can share it.
    thread_local std::size_t cursor =
        static_cast<std::size_t>(mix64(std::hash<std::thread::id>{}(std::this_thread::get_id())));
    Result<Handle> allocated = slab_.allocate(cursor);
    if (!allocated) return allocated.status();
    const Handle h = allocated.value();

    Words w;
    std::memcpy(w, &value, sizeof(T));
    record(h.index).begin_life(h.generation, w);

    // Publishing the handle also makes the initialized record visible.
    const std::uint64_t payload = pack_handle(h);
    for (;;) {
      std::uint64_t existing = 0;
      const Status s = index_.insert(key, payload, &existing);
      if (s == Status::Ok) return Status::Ok;
      if (s != Status::AlreadyExists) {
        discard_unpublished(h);
        return s;
      }
      const Handle e = unpack_handle(existing);
      switch (record(e.index).peek(e.generation)) {
        case RecordState::Live:
          discard_unpublished(h);
          return Status::AlreadyExists;
        case RecordState::Dead:
          // An erase marked the record dead before clearing the index.
          // Remove just that handle and retry.
          (void)index_.compare_erase(key, existing);
          continue;
        case RecordState::Stale:
          // The block has already been reused. Look up the key again.
          continue;
      }
    }
  }

  /// Remove a key and optionally copy its final value into `removed`.
  [[nodiscard]] Status erase(std::uint64_t key, T* removed = nullptr) noexcept {
    std::uint64_t payload = 0;
    if (!index_.find(key, payload)) return Status::NotFound;
    const Handle h = unpack_handle(payload);
    Record& rec = record(h.index);

    typename Record::Held held;
    if (rec.try_lock(h.generation, held) != RecordState::Live) return Status::NotFound;
    if (removed != nullptr) {
      Words w;
      rec.load_locked(w);
      std::memcpy(removed, w, sizeof(T));
    }

    // The erase takes effect here, even if the index still holds the handle.
    rec.unlock_dead(held);

    // A concurrent insert may have already replaced this handle.
    (void)index_.compare_erase(key, payload);

    // Only the writer that marked the record dead can free its block.
    [[maybe_unused]] const Status freed = slab_.free(h);
    assert(freed == Status::Ok && "only the thread that set DEAD frees the block");
    return Status::Ok;
  }

  /// Overwrite an existing record or return NotFound.
  [[nodiscard]] Status put(std::uint64_t key, const T& value) noexcept {
    Words w;
    std::memcpy(w, &value, sizeof(T));
    return with_locked(key, [&](Record& rec, typename Record::Held held) {
      rec.store_locked(w);
      rec.unlock(held);
      return Status::Ok;
    });
  }

  /// Run `fn` on a private copy while holding the record's write lock.
  /// Keep the callback short. It must never throw or reenter the table.
  /// Returning false aborts the write with Conflict. If supplied, `result`
  /// receives the edited copy even when the callback rejects the change.
  template <typename Fn>
    requires std::invocable<Fn&, T&>
  [[nodiscard]] Status update(std::uint64_t key, Fn&& fn, T* result = nullptr) {
    return with_locked(key, [&](Record& rec, typename Record::Held held) {
      Words w;
      rec.load_locked(w);
      T value;
      std::memcpy(&value, w, sizeof(T));
      bool keep = true;
      if constexpr (std::is_same_v<std::invoke_result_t<Fn&, T&>, bool>) {
        keep = fn(value);
      } else {
        fn(value);
      }
      if (result != nullptr) *result = value;
      if (!keep) {
        rec.unlock_unchanged(held);
        return Status::Conflict;
      }
      std::memcpy(w, &value, sizeof(T));
      rec.store_locked(w);
      rec.unlock(held);
      return Status::Ok;
    });
  }

  /// Atomically add with wrapping arithmetic. If supplied, `previous`
  /// receives the field's value before the addition.
  template <std::integral F>
  [[nodiscard]] Status fetch_add(std::uint64_t key, F T::*field, F delta, F* previous = nullptr) {
    return update(key, [&](T& v) {
      const F old = v.*field;
      using U = std::make_unsigned_t<F>;
      v.*field = static_cast<F>(static_cast<U>(old) + static_cast<U>(delta));
      if (previous != nullptr) *previous = old;
    });
  }

  /// Replace a byte-for-byte match. Use records without padding because
  /// every byte participates. On Conflict, `current` receives the stored
  /// value if supplied.
  [[nodiscard]] Status compare_and_set(std::uint64_t key, const T& expected, const T& desired,
                                       T* current = nullptr) noexcept {
    return with_locked(key, [&](Record& rec, typename Record::Held held) {
      Words w;
      rec.load_locked(w);
      if (std::memcmp(w, &expected, sizeof(T)) != 0) {
        if (current != nullptr) std::memcpy(current, w, sizeof(T));
        rec.unlock_unchanged(held);
        return Status::Conflict;
      }
      std::memcpy(w, &desired, sizeof(T));
      rec.store_locked(w);
      rec.unlock(held);
      return Status::Ok;
    });
  }

  /// Scan the allocation bitmap, including inserts and erases in progress.
  [[nodiscard]] std::size_t size() const noexcept { return slab_.count_in_use(); }
  [[nodiscard]] std::size_t capacity() const noexcept { return slab_.capacity(); }
  [[nodiscard]] std::size_t reserved_bytes() const noexcept {
    return index_.reserved_bytes() + slab_.reserved_bytes();
  }
  [[nodiscard]] const IndexLayout& index_layout() const noexcept { return index_.layout(); }
  [[nodiscard]] std::size_t stride() const noexcept { return slab_.stride(); }

 private:
  [[nodiscard]] Record& record(std::uint32_t index) const noexcept {
    // Look up by index so the record can check stale handles itself.
    return *std::launder(reinterpret_cast<Record*>(slab_.block(index)));
  }

  /// The callback must release the record lock before returning its status.
  template <typename Body>
  [[nodiscard]] Status with_locked(std::uint64_t key, Body&& body) {
    std::uint64_t payload = 0;
    if (!index_.find(key, payload)) return Status::NotFound;
    const Handle h = unpack_handle(payload);
    Record& rec = record(h.index);
    typename Record::Held held;
    if (rec.try_lock(h.generation, held) != RecordState::Live) return Status::NotFound;
    return body(rec, held);
  }

  /// Retire an unpublished record before returning the block to the slab.
  void discard_unpublished(Handle h) noexcept {
    record(h.index).end_unpublished_life();
    [[maybe_unused]] const Status freed = slab_.free(h);
    assert(freed == Status::Ok);
  }

  index::ShardedIndex index_;
  FixedSlab slab_;
};

}  // namespace lfdb
