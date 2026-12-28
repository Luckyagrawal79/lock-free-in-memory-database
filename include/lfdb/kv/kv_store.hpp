#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "lfdb/core/config.hpp"
#include "lfdb/core/hash.hpp"
#include "lfdb/core/status.hpp"
#include "lfdb/index/slot.hpp"
#include "lfdb/memory/arena.hpp"
#include "lfdb/memory/ebr.hpp"
#include "lfdb/memory/granule_pool.hpp"
#include "lfdb/observability/op_stats.hpp"
#include "lfdb/platform/cache_line.hpp"

namespace lfdb {

struct KvOptions {
  // Budget 16 bytes plus the key length, rounded up to 8 bytes, per distinct key.
  // plan() adds chunk overhead. Zero defaults to 48 bytes per record.
  std::size_t key_arena_bytes = 0;
  // Include retired values still waiting for readers. Zero defaults to
  // 128 bytes per record plus 4 MiB.
  std::size_t value_pool_bytes = 0;
  // Zero picks a random seed when the store opens.
  std::uint64_t hash_seed = 0;
};

/// Caller-owned storage for get() and update(). A view borrows this buffer.
struct ValueBuffer {
  static constexpr std::size_t kCapacity = GranulePool::kMaxRunBytes;
  std::size_t size = 0;
  alignas(8) std::byte bytes[kCapacity];

  [[nodiscard]] std::string_view view() const noexcept {
    return {reinterpret_cast<const char*>(bytes), size};
  }
  /// An oversized value leaves the buffer unchanged.
  bool assign(std::string_view v) noexcept {
    if (v.size() > kCapacity) return false;
    if (!v.empty()) std::memcpy(bytes, v.data(), v.size());
    size = v.size();
    return true;
  }
};

struct KvMemoryPlan {
  std::size_t index_bytes = 0;
  std::size_t key_arena_bytes = 0;
  std::size_t value_pool_bytes = 0;  // granules and allocation bitmap
  std::size_t epoch_bytes = 0;       // thread registry and retired runs
  std::size_t total_bytes = 0;
};

namespace detail {
struct KvCore;

// Decoded payload of a live slot.
struct ValueRef {
  std::uint32_t granule = 0;  // unused for an empty value
  std::uint32_t length = 0;   // bytes
  std::uint32_t version = 0;
};
}  // namespace detail

/// Each distinct key keeps its index slot and key bytes for the life of the store.
/// Writers publish a fresh value with a single CAS. A reader pins its epoch
/// while copying, so the previous value stays valid even if the key changes.
class KvStore {
 public:
  static constexpr std::size_t kMaxValueBytes = GranulePool::kMaxRunBytes;

  /// Use one session per thread. The store must outlive all its sessions.
  class Session {
   public:
    Session() = default;
    Session(Session&& o) noexcept { *this = std::move(o); }
    Session& operator=(Session&& o) noexcept {
      if (this != &o) {
        close();
        core_ = std::exchange(o.core_, nullptr);
        seat_ = o.seat_;
        value_cursor_ = o.value_cursor_;
        key_next_ = o.key_next_;
        key_end_ = o.key_end_;
        spare_key_ = o.spare_key_;
        spare_units_ = o.spare_units_;
      }
      return *this;
    }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() { close(); }

    /// Close only after the last pin is released. The next owner of this
    /// seat inherits any retired values still waiting for reclamation.
    void close() noexcept;
    [[nodiscard]] bool is_open() const noexcept { return core_ != nullptr; }

    /// Reclaim what is safe to free and return the number still pending.
    std::size_t flush() noexcept;

    [[nodiscard]] const EpochManager::SeatStats& stats() const noexcept;

    /// Share one epoch pin across a short batch of operations. Holding the
    /// pin too long can stall reclamation for every writer.
    class Batch {
     public:
      explicit Batch(Session& s) noexcept;
      ~Batch();
      Batch(const Batch&) = delete;
      Batch& operator=(const Batch&) = delete;

     private:
      Session* s_;
    };

   private:
    friend class KvStore;
    detail::KvCore* core_ = nullptr;
    std::uint32_t seat_ = 0;
    std::size_t value_cursor_ = 0;   // next search position in the value bitmap
    std::uint64_t key_next_ = 0;     // chunk bounds in 8-byte units
    std::uint64_t key_end_ = 0;
    std::uint64_t spare_key_ = 0;    // unpublished block from a lost claim
    std::uint64_t spare_units_ = 0;
  };

  KvStore() = default;
  KvStore(KvStore&&) noexcept = default;
  KvStore& operator=(KvStore&&) noexcept = default;
  ~KvStore();

  /// Estimate the storage required for a valid configuration.
  [[nodiscard]] static KvMemoryPlan plan(const DatabaseConfig& config, const KvOptions& options = {}) noexcept;

  /// Check the memory budget before reserving storage.
  [[nodiscard]] static Result<KvStore> create(const DatabaseConfig& config, const KvOptions& options = {});

  /// Returns TooManyThreads when all session slots are in use.
  [[nodiscard]] Result<Session> open_session() noexcept;

  /// Copy the value and optionally its version from the same snapshot.
  [[nodiscard]] Status get(Session& s, std::string_view key, ValueBuffer& out,
                           std::uint32_t* version = nullptr) const noexcept;

  /// The string overload may allocate.
  [[nodiscard]] Status get(Session& s, std::string_view key, std::string& out) const;

  [[nodiscard]] bool contains(Session& s, std::string_view key) const noexcept;

  /// Fails with AlreadyExists if the key is live.
  [[nodiscard]] Status insert(Session& s, std::string_view key, std::string_view value) noexcept;

  /// Replace an existing value. A missing key returns NotFound.
  [[nodiscard]] Status put(Session& s, std::string_view key, std::string_view value) noexcept;

  /// On success, inserted tells the caller whether the key was absent.
  [[nodiscard]] Status upsert(Session& s, std::string_view key, std::string_view value,
                              bool* inserted = nullptr) noexcept;

  /// Optionally copy out the value that was removed.
  [[nodiscard]] Status erase(Session& s, std::string_view key, ValueBuffer* removed = nullptr) noexcept;

  /// fn(current, next) builds a replacement. The view is valid only during
  /// the call. A retry can invoke fn again, so avoid one-time side effects.
  /// Returning false cancels the write and reports Conflict. If supplied,
  /// result receives the value written or the value fn declined to change.
  template <typename Fn>
    requires std::invocable<Fn&, std::string_view, ValueBuffer&>
  [[nodiscard]] Status update(Session& s, std::string_view key, Fn&& fn, ValueBuffer* result = nullptr);

  /// Replace the value if the 17-bit version read by get() still matches.
  /// On Conflict, current_version receives the observed version if requested.
  /// Versions wrap after 131,072 changes, including erases and reinserts.
  [[nodiscard]] Status compare_and_set(Session& s, std::string_view key, std::uint32_t expected_version,
                                       std::string_view value, std::uint32_t* current_version = nullptr) noexcept;

  /// Concurrent writes can change the count during the index scan.
  [[nodiscard]] std::size_t count_live() const noexcept;
  [[nodiscard]] std::size_t value_bytes_in_use() const noexcept;  // includes retired runs
  [[nodiscard]] std::size_t key_arena_bytes_used() const noexcept;
  [[nodiscard]] std::size_t reserved_bytes() const noexcept;
  [[nodiscard]] const IndexLayout& index_layout() const noexcept;

 private:
  enum class WriteMode { InsertOnly, ReplaceOnly, Upsert };
  [[nodiscard]] Status write(Session& s, std::string_view key, std::string_view value, WriteMode mode,
                             bool* inserted) noexcept;
  [[nodiscard]] Result<index::Slot*> find_or_claim(Session& s, std::string_view key, std::uint64_t h) noexcept;
  [[nodiscard]] Result<std::uint64_t> make_key_block(Session& s, std::string_view key, std::uint64_t h) noexcept;
  [[nodiscard]] Result<detail::ValueRef> stage(Session& s, std::string_view value) noexcept;

  std::unique_ptr<detail::KvCore> core_;  // sessions need a stable address across moves
};

namespace detail {

// Value word, high to low, in bits
//   state (2) | version (17) | length (13) | first granule (32)
inline constexpr unsigned kLengthShift = 32;
inline constexpr unsigned kVersionShift = 45;
inline constexpr std::uint64_t kLengthMask = (std::uint64_t{1} << 13) - 1;
inline constexpr std::uint64_t kVersionMask = (std::uint64_t{1} << 17) - 1;
static_assert(kVersionShift + 17 == index::kStateShift, "payload fills exactly 62 bits");

[[nodiscard]] constexpr std::uint64_t pack_value(ValueRef r) noexcept {
  return (std::uint64_t{r.version & kVersionMask} << kVersionShift) |
         (std::uint64_t{r.length & kLengthMask} << kLengthShift) | r.granule;
}
[[nodiscard]] constexpr ValueRef unpack_value(std::uint64_t payload) noexcept {
  return ValueRef{static_cast<std::uint32_t>(payload),
                  static_cast<std::uint32_t>((payload >> kLengthShift) & kLengthMask),
                  static_cast<std::uint32_t>((payload >> kVersionShift) & kVersionMask)};
}
[[nodiscard]] constexpr std::uint32_t next_version(std::uint32_t v) noexcept {
  return static_cast<std::uint32_t>((v + 1) & kVersionMask);
}
[[nodiscard]] constexpr std::uint64_t live_word(ValueRef r) noexcept { return index::make_live(pack_value(r)); }
// A reinsert continues from the tombstone's version.
[[nodiscard]] constexpr std::uint64_t tombstone_word(std::uint32_t version) noexcept {
  return index::kTombstoneWord | (std::uint64_t{version & kVersionMask} << kVersionShift);
}
[[nodiscard]] constexpr std::uint32_t version_after(std::uint64_t word) noexcept {
  switch (index::state_of(word)) {
    case index::SlotState::Null: return 0;
    case index::SlotState::Tombstone: return next_version(unpack_value(index::payload_of(word)).version);
    case index::SlotState::Live:
    case index::SlotState::Moved: return next_version(unpack_value(index::payload_of(word)).version);
  }
  return 0;
}

// Each entry in the epoch manager's retirement queue holds one run.
[[nodiscard]] constexpr std::uint64_t pack_run(std::uint32_t granule, std::uint32_t count) noexcept {
  return (std::uint64_t{count} << 32) | granule;
}
[[nodiscard]] constexpr GranuleRun unpack_run(std::uint64_t item) noexcept {
  return GranuleRun{static_cast<std::uint32_t>(item), static_cast<std::uint32_t>(item >> 32)};
}

// A 16-bit tag filters probes before we follow the 48-bit key offset.
inline constexpr unsigned kTagShift = 48;
inline constexpr std::uint64_t kOffsetMask = (std::uint64_t{1} << kTagShift) - 1;

[[nodiscard]] constexpr std::uint64_t key_word(std::uint16_t tag, std::uint64_t offset_units) noexcept {
  return (std::uint64_t{tag} << kTagShift) | offset_units;  // offset zero marks an empty slot
}
[[nodiscard]] constexpr std::uint16_t tag_of(std::uint64_t kw) noexcept {
  return static_cast<std::uint16_t>(kw >> kTagShift);
}
[[nodiscard]] constexpr std::uint64_t offset_of(std::uint64_t kw) noexcept { return kw & kOffsetMask; }

// The key bytes follow this header. Both are immutable once published.
struct KeyBlockHeader {
  std::uint64_t hash;
  std::uint32_t length;
  std::uint32_t reserved;
};
static_assert(sizeof(KeyBlockHeader) == 16);

inline constexpr std::size_t kKeyUnitBytes = 8;
// Sessions draw 4 KiB chunks so only a refill touches the shared counter.
inline constexpr std::uint64_t kKeyChunkUnits = 4096 / kKeyUnitBytes;

[[nodiscard]] constexpr std::uint64_t key_block_units(std::size_t key_len) noexcept {
  return (sizeof(KeyBlockHeader) + key_len + kKeyUnitBytes - 1) / kKeyUnitBytes;
}

struct KvCore {
  DatabaseConfig config;
  IndexLayout layout{};
  std::uint64_t seed = 0;

  Arena index_arena;
  index::Slot* slots = nullptr;  // contiguous shards
  std::size_t slot_mask = 0;
  std::size_t probe_limit = 0;

  Arena key_arena;
  std::uint64_t key_units = 0;   // capacity in 8-byte units
  alignas(kFalseSharingRange) std::atomic<std::uint64_t> key_top{1};  // reserve offset zero
  alignas(kFalseSharingRange) GranulePool values;
  EpochManager epochs;

  // Keep the unused part of a chunk across sessions. Only the seat owner
  // accesses this state. detach() publishes it with release ordering and
  // the next attach() acquires it before reading the cursors.
  struct SeatKeys {
    std::uint64_t next = 0;         // remaining range [next, end)
    std::uint64_t end = 0;
    std::uint64_t spare = 0;        // unpublished key block
    std::uint64_t spare_units = 0;
  };
  std::unique_ptr<SeatKeys[]> seat_keys;

  [[nodiscard]] std::uint64_t hash(std::string_view key) const noexcept {
    return hash_bytes(key.data(), key.size(), seed);
  }
  [[nodiscard]] index::Slot* shard_base(std::uint64_t h) const noexcept {
    return slots + shard_of(h, layout.shard_bits) * layout.slots_per_shard;
  }
  [[nodiscard]] const KeyBlockHeader* key_block(std::uint64_t offset_units) const noexcept {
    return reinterpret_cast<const KeyBlockHeader*>(key_arena.data() + offset_units * kKeyUnitBytes);
  }
  [[nodiscard]] bool key_matches(std::uint64_t kw, std::string_view key, std::uint64_t h) const noexcept {
    // The caller acquired the key word, so the immutable bytes are visible.
    const KeyBlockHeader* b = key_block(offset_of(kw));
    return b->hash == h && b->length == key.size() &&
           std::memcmp(b + 1, key.data(), key.size()) == 0;
  }

  // An erase leaves the key in place, so an empty slot ends the search.
  [[nodiscard]] index::Slot* find_slot(std::string_view key, std::uint64_t h) const noexcept {
    index::Slot* base = shard_base(h);
    const std::uint16_t tag = hash_tag(h);
    std::size_t i = home_slot(h, slot_mask);
    for (std::size_t n = 0; n < probe_limit; ++n, i = (i + 1) & slot_mask) {
      const std::uint64_t kw = base[i].key.load(std::memory_order_acquire);
      if (kw == index::kEmptyKey) return nullptr;
      if (tag_of(kw) == tag && key_matches(kw, key, h)) {
        LFDB_STAT_ADD(probe_steps, n);
        return &base[i];
      }
    }
    return nullptr;
  }

  [[nodiscard]] static std::uint32_t granules_of(std::uint32_t length) noexcept {
    return static_cast<std::uint32_t>(GranulePool::granules_for(length));
  }

  static void reclaim_run(void* context, std::uint64_t item) noexcept {
    static_cast<GranulePool*>(context)->free(unpack_run(item));
  }
};

// Inside a Batch only the pin depth changes.
class OpPin {
 public:
  OpPin(KvCore& c, std::uint32_t seat) noexcept : c_(c), seat_(seat) { c_.epochs.pin(seat_); }
  ~OpPin() { c_.epochs.unpin(seat_); }
  OpPin(const OpPin&) = delete;
  OpPin& operator=(const OpPin&) = delete;

 private:
  KvCore& c_;
  std::uint32_t seat_;
};

}  // namespace detail

inline void KvStore::Session::close() noexcept {
  if (core_ == nullptr) return;
  core_->seat_keys[seat_] = detail::KvCore::SeatKeys{key_next_, key_end_, spare_key_, spare_units_};
  core_->epochs.detach(seat_);
  core_ = nullptr;
}

inline std::size_t KvStore::Session::flush() noexcept {
  assert(core_ != nullptr);
  return core_->epochs.flush(seat_);
}

inline const EpochManager::SeatStats& KvStore::Session::stats() const noexcept {
  assert(core_ != nullptr);
  return core_->epochs.stats(seat_);
}

inline KvStore::Session::Batch::Batch(Session& s) noexcept : s_(&s) { s_->core_->epochs.pin(s_->seat_); }
inline KvStore::Session::Batch::~Batch() { s_->core_->epochs.unpin(s_->seat_); }

inline KvStore::~KvStore() = default;

inline KvMemoryPlan KvStore::plan(const DatabaseConfig& c, const KvOptions& o) noexcept {
  KvMemoryPlan p;
  p.index_bytes = plan_index_layout(c).index_bytes;
  const std::size_t keys = o.key_arena_bytes != 0 ? o.key_arena_bytes : c.max_records * 48;
  // A chunk closes when the next block won't fit, leaving at most block - 1 units.
  // Allow one open chunk per seat and an extra chunk for the reserved offset.
  const std::uint64_t key_units = (keys + detail::kKeyUnitBytes - 1) / detail::kKeyUnitBytes;
  const std::uint64_t block = std::min(detail::key_block_units(c.max_key_bytes), detail::kKeyChunkUnits);
  const std::uint64_t usable = detail::kKeyChunkUnits - (block - 1);
  const std::uint64_t chunks = (key_units + usable - 1) / usable + c.max_threads + 1;
  p.key_arena_bytes = align_up(static_cast<std::size_t>(chunks * detail::kKeyChunkUnits * detail::kKeyUnitBytes),
                               Arena::page_size());
  const std::size_t values = o.value_pool_bytes != 0 ? o.value_pool_bytes
                                                     : c.max_records * 128 + (std::size_t{4} << 20);
  p.value_pool_bytes = GranulePool::required_bytes(GranulePool::granules_for(values));
  p.epoch_bytes = EpochManager::required_bytes(c.max_threads);
  p.total_bytes = p.index_bytes + p.key_arena_bytes + p.value_pool_bytes + p.epoch_bytes;
  return p;
}

inline Result<KvStore> KvStore::create(const DatabaseConfig& c, const KvOptions& o) {
  if (const ConfigCheck check = validate(c); !check.ok()) return check.status;
  // A value must fit in one run and a key block in one chunk.
  if (c.max_value_bytes > kMaxValueBytes) return Status::InvalidArgument;
  if (detail::key_block_units(c.max_key_bytes) > detail::kKeyChunkUnits) return Status::InvalidArgument;
  const KvMemoryPlan p = plan(c, o);
  if (c.memory_limit_bytes != 0 && p.total_bytes > c.memory_limit_bytes) return Status::MemoryLimitExceeded;

  ArenaOptions arena;
  arena.prefault = c.prefault_memory;
  arena.lock = c.lock_memory;

  auto core = std::make_unique<detail::KvCore>();
  core->config = c;
  core->layout = plan_index_layout(c);
  core->seed = o.hash_seed;
  if (core->seed == 0) {
    std::random_device rd;
    core->seed = (std::uint64_t{rd()} << 32) ^ rd() ^ 0x9E3779B97F4A7C15ULL;
  }

  Result<Arena> ia = Arena::create(core->layout.index_bytes, arena);
  if (!ia) return ia.status();
  core->index_arena = std::move(ia).value();
  core->slots = reinterpret_cast<index::Slot*>(core->index_arena.data());
  for (std::size_t i = 0; i < core->layout.total_slots; ++i) new (core->slots + i) index::Slot{};
  core->slot_mask = core->layout.slots_per_shard - 1;
  core->probe_limit = std::min(c.max_probe, core->layout.slots_per_shard);

  Result<Arena> ka = Arena::create(p.key_arena_bytes, arena);
  if (!ka) return ka.status();
  core->key_arena = std::move(ka).value();
  core->key_units = core->key_arena.size() / detail::kKeyUnitBytes;

  const std::size_t value_bytes = o.value_pool_bytes != 0 ? o.value_pool_bytes
                                                          : c.max_records * 128 + (std::size_t{4} << 20);
  Result<GranulePool> pool = GranulePool::create(GranulePool::granules_for(value_bytes), arena);
  if (!pool) return pool.status();
  core->values = std::move(pool).value();

  Result<EpochManager> em = EpochManager::create(EpochManager::Options{
      .max_threads = c.max_threads,
      .reclaim = &detail::KvCore::reclaim_run,
      .context = &core->values,
      .arena = arena});
  if (!em) return em.status();
  core->epochs = std::move(em).value();
  core->seat_keys = std::make_unique<detail::KvCore::SeatKeys[]>(c.max_threads);

  KvStore kv;
  kv.core_ = std::move(core);
  return Result<KvStore>{std::move(kv)};
}

inline Result<KvStore::Session> KvStore::open_session() noexcept {
  Result<std::uint32_t> seat = core_->epochs.attach();
  if (!seat) return seat.status();
  Session s;
  s.core_ = core_.get();
  s.seat_ = seat.value();
  const detail::KvCore::SeatKeys& parked = core_->seat_keys[s.seat_];
  s.key_next_ = parked.next;
  s.key_end_ = parked.end;
  s.spare_key_ = parked.spare;
  s.spare_units_ = parked.spare_units;
  // Start each session on a different part of the allocation bitmap.
  s.value_cursor_ = core_->values.spread_cursor(s.seat_);
  return Result<Session>{std::move(s)};
}

namespace detail {

[[nodiscard]] inline Result<ValueRef> stage_value(KvCore& c, std::size_t& cursor, std::string_view value) noexcept {
  ValueRef r;
  r.length = static_cast<std::uint32_t>(value.size());
  const std::uint32_t k = KvCore::granules_of(r.length);
  if (k == 0) return r;  // empty values need no storage
  Result<GranuleRun> run = c.values.allocate(k, cursor);
  if (!run) return run.status();
  r.granule = run.value().first;
  // The release CAS on the value word publishes these bytes.
  std::memcpy(c.values.data(r.granule), value.data(), value.size());
  return r;
}

// No reader could see this unpublished run, so it can be reused immediately.
inline void discard_value(KvCore& c, ValueRef r) noexcept {
  if (r.length != 0) c.values.free(GranuleRun{r.granule, KvCore::granules_of(r.length)});
}

// A pinned reader may still be copying a value we just replaced.
inline void retire_value(KvCore& c, std::uint32_t seat, ValueRef r) noexcept {
  if (r.length != 0) c.epochs.retire(seat, pack_run(r.granule, KvCore::granules_of(r.length)));
}

}  // namespace detail

inline Status KvStore::get(Session& s, std::string_view key, ValueBuffer& out,
                           std::uint32_t* version) const noexcept {
  assert(s.core_ == core_.get() && "session belongs to another store");
  detail::KvCore& c = *core_;
  if (key.size() > c.config.max_key_bytes) return Status::KeyTooLarge;
  const std::uint64_t h = c.hash(key);
  const detail::OpPin pin(c, s.seat_);
  const index::Slot* slot = c.find_slot(key, h);
  if (slot == nullptr) return Status::NotFound;
  // Acquire pairs with the publishing CAS. The pin keeps this exact run
  // alive through the copy, even if another writer replaces it.
  const std::uint64_t w = slot->value.load(std::memory_order_acquire);
  if (!index::is_live(w)) return Status::NotFound;
  const detail::ValueRef r = detail::unpack_value(index::payload_of(w));
  if (r.length != 0) std::memcpy(out.bytes, c.values.data(r.granule), r.length);
  out.size = r.length;
  if (version != nullptr) *version = r.version;
  return Status::Ok;
}

inline Status KvStore::get(Session& s, std::string_view key, std::string& out) const {
  ValueBuffer buf;
  const Status st = get(s, key, buf);
  if (st == Status::Ok) out.assign(buf.view());
  return st;
}

inline bool KvStore::contains(Session& s, std::string_view key) const noexcept {
  detail::KvCore& c = *core_;
  if (key.size() > c.config.max_key_bytes) return false;
  const std::uint64_t h = c.hash(key);
  const detail::OpPin pin(c, s.seat_);
  const index::Slot* slot = c.find_slot(key, h);
  return slot != nullptr && index::is_live(slot->value.load(std::memory_order_acquire));
}

inline Result<std::uint64_t> KvStore::make_key_block(Session& s, std::string_view key, std::uint64_t h) noexcept {
  detail::KvCore& c = *core_;
  const std::uint64_t units = detail::key_block_units(key.size());
  std::uint64_t off = 0;
  if (s.spare_units_ >= units) {
    off = s.spare_key_;
    s.spare_units_ = 0;
  } else if (s.key_next_ + units <= s.key_end_) {
    off = s.key_next_;
    s.key_next_ += units;
  } else {
    // Relaxed is enough to claim disjoint ranges. The key CAS publishes the bytes.
    const std::uint64_t start = c.key_top.fetch_add(detail::kKeyChunkUnits, std::memory_order_relaxed);
    const std::uint64_t end = std::min(start + detail::kKeyChunkUnits, c.key_units);
    if (start >= c.key_units || start + units > end) return Status::CapacityExceeded;
    off = start;
    s.key_next_ = start + units;
    s.key_end_ = end;
  }
  auto* hdr = reinterpret_cast<detail::KeyBlockHeader*>(c.key_arena.data() + off * detail::kKeyUnitBytes);
  hdr->hash = h;
  hdr->length = static_cast<std::uint32_t>(key.size());
  hdr->reserved = 0;
  if (!key.empty()) std::memcpy(hdr + 1, key.data(), key.size());
  return off;
}

// The caller holds an epoch pin through the subsequent value lookup.
inline Result<index::Slot*> KvStore::find_or_claim(Session& s, std::string_view key, std::uint64_t h) noexcept {
  detail::KvCore& c = *core_;
  index::Slot* base = c.shard_base(h);
  const std::uint16_t tag = hash_tag(h);
  std::uint64_t block = 0;
  std::size_t i = home_slot(h, c.slot_mask);
  for (std::size_t n = 0; n < c.probe_limit; ++n, i = (i + 1) & c.slot_mask) {
    std::uint64_t kw = base[i].key.load(std::memory_order_acquire);
    if (kw == index::kEmptyKey) {
      if (block == 0) {
        Result<std::uint64_t> b = make_key_block(s, key, h);
        if (!b) return b.status();
        block = b.value();
      }
      std::uint64_t expected = index::kEmptyKey;
      // Release publishes our key bytes. On failure, acquire lets us
      // inspect the winner's key before probing the next slot.
      if (base[i].key.compare_exchange_strong(expected, detail::key_word(tag, block),
                                              std::memory_order_acq_rel, std::memory_order_acquire)) {
        return &base[i];
      }
      LFDB_STAT_ADD(cas_failures, 1);
      kw = expected;  // the winner may have inserted the same key
    }
    if (detail::tag_of(kw) == tag && c.key_matches(kw, key, h)) {
      if (block != 0) {  // save the unpublished block for reuse
        s.spare_key_ = block;
        s.spare_units_ = detail::key_block_units(key.size());
      }
      return &base[i];
    }
  }
  if (block != 0) {
    s.spare_key_ = block;
    s.spare_units_ = detail::key_block_units(key.size());
  }
  return Status::ShardFull;
}

inline Result<detail::ValueRef> KvStore::stage(Session& s, std::string_view value) noexcept {
  Result<detail::ValueRef> r = detail::stage_value(*core_, s.value_cursor_, value);
  if (r || r.status() != Status::CapacityExceeded) return r;
  // Retry once after reclaiming old values. flush() can rearrange the
  // retirement bags, so callers must stage before reserving space in one.
  (void)s.flush();
  return detail::stage_value(*core_, s.value_cursor_, value);
}

inline Status KvStore::write(Session& s, std::string_view key, std::string_view value, WriteMode mode,
                             bool* inserted) noexcept {
  assert(s.core_ == core_.get() && "session belongs to another store");
  detail::KvCore& c = *core_;
  if (key.size() > c.config.max_key_bytes) return Status::KeyTooLarge;
  if (value.size() > c.config.max_value_bytes) return Status::ValueTooLarge;
  const std::uint64_t h = c.hash(key);

  Result<detail::ValueRef> staged = stage(s, value);
  if (!staged) return staged.status();
  detail::ValueRef ref = staged.value();

  // Reserve space for the old run before committing the replacement.
  // Do this before pinning so this operation doesn't delay reclamation.
  if (mode != WriteMode::InsertOnly && !c.epochs.reserve(s.seat_)) {
    detail::discard_value(c, ref);
    return Status::ReclaimStalled;
  }

  const detail::OpPin pin(c, s.seat_);
  index::Slot* slot = nullptr;
  if (mode == WriteMode::ReplaceOnly) {
    slot = c.find_slot(key, h);
    if (slot == nullptr) {
      detail::discard_value(c, ref);
      return Status::NotFound;
    }
  } else {
    Result<index::Slot*> found = find_or_claim(s, key, h);
    if (!found) {
      detail::discard_value(c, ref);
      return found.status();
    }
    slot = found.value();
  }

  std::uint64_t w = slot->value.load(std::memory_order_acquire);
  for (;;) {
    const bool live = index::is_live(w);
    if (live && mode == WriteMode::InsertOnly) {
      detail::discard_value(c, ref);
      return Status::AlreadyExists;
    }
    if (!live && mode == WriteMode::ReplaceOnly) {
      detail::discard_value(c, ref);
      return Status::NotFound;
    }
    ref.version = detail::version_after(w);
    // Publish the staged bytes and acquire the old run for retirement.
    // On failure, recheck the write mode against the newly observed word.
    if (slot->value.compare_exchange_weak(w, detail::live_word(ref), std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
      if (live) detail::retire_value(c, s.seat_, detail::unpack_value(index::payload_of(w)));
      if (inserted != nullptr) *inserted = !live;
      return Status::Ok;
    }
    LFDB_STAT_ADD(cas_failures, 1);
  }
}

inline Status KvStore::insert(Session& s, std::string_view key, std::string_view value) noexcept {
  return write(s, key, value, WriteMode::InsertOnly, nullptr);
}
inline Status KvStore::put(Session& s, std::string_view key, std::string_view value) noexcept {
  return write(s, key, value, WriteMode::ReplaceOnly, nullptr);
}
inline Status KvStore::upsert(Session& s, std::string_view key, std::string_view value, bool* inserted) noexcept {
  return write(s, key, value, WriteMode::Upsert, inserted);
}

inline Status KvStore::erase(Session& s, std::string_view key, ValueBuffer* removed) noexcept {
  assert(s.core_ == core_.get() && "session belongs to another store");
  detail::KvCore& c = *core_;
  if (key.size() > c.config.max_key_bytes) return Status::NotFound;
  const std::uint64_t h = c.hash(key);
  if (!c.epochs.reserve(s.seat_)) return Status::ReclaimStalled;
  const detail::OpPin pin(c, s.seat_);
  index::Slot* slot = c.find_slot(key, h);
  if (slot == nullptr) return Status::NotFound;
  std::uint64_t w = slot->value.load(std::memory_order_acquire);
  while (index::is_live(w)) {
    const detail::ValueRef old = detail::unpack_value(index::payload_of(w));
    if (slot->value.compare_exchange_weak(w, detail::tombstone_word(detail::next_version(old.version)),
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
      if (removed != nullptr) {
        if (old.length != 0) std::memcpy(removed->bytes, c.values.data(old.granule), old.length);
        removed->size = old.length;
      }
      detail::retire_value(c, s.seat_, old);
      return Status::Ok;
    }
    LFDB_STAT_ADD(cas_failures, 1);
  }
  return Status::NotFound;
}

template <typename Fn>
  requires std::invocable<Fn&, std::string_view, ValueBuffer&>
Status KvStore::update(Session& s, std::string_view key, Fn&& fn, ValueBuffer* result) {
  assert(s.core_ == core_.get() && "session belongs to another store");
  detail::KvCore& c = *core_;
  if (key.size() > c.config.max_key_bytes) return Status::NotFound;
  const std::uint64_t h = c.hash(key);
  ValueBuffer next;

  for (int attempt = 0;; ++attempt) {
    if (!c.epochs.reserve(s.seat_)) return Status::ReclaimStalled;
    {
      const detail::OpPin pin(c, s.seat_);
      index::Slot* slot = c.find_slot(key, h);
      if (slot == nullptr) return Status::NotFound;
      std::uint64_t w = slot->value.load(std::memory_order_acquire);
      for (;;) {
        if (!index::is_live(w)) return Status::NotFound;
        const detail::ValueRef cur = detail::unpack_value(index::payload_of(w));
        const std::string_view current(
            cur.length == 0 ? "" : reinterpret_cast<const char*>(c.values.data(cur.granule)), cur.length);
        next.size = 0;
        bool keep = true;
        if constexpr (std::is_same_v<std::invoke_result_t<Fn&, std::string_view, ValueBuffer&>, bool>) {
          keep = fn(current, next);
        } else {
          fn(current, next);
        }
        if (!keep) {
          if (result != nullptr) (void)result->assign(current);
          return Status::Conflict;
        }
        if (next.size > c.config.max_value_bytes) return Status::ValueTooLarge;
        Result<detail::ValueRef> staged = detail::stage_value(c, s.value_cursor_, next.view());
        if (!staged) {
          if (staged.status() == Status::CapacityExceeded && attempt == 0) break;  // unpin before reclaiming
          return staged.status();
        }
        detail::ValueRef ref = staged.value();
        ref.version = detail::next_version(cur.version);
        if (slot->value.compare_exchange_strong(w, detail::live_word(ref), std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
          detail::retire_value(c, s.seat_, cur);
          if (result != nullptr) (void)result->assign(next.view());
          return Status::Ok;
        }
        // The failed CAS refreshed w. Discard our private run and rebuild
        // from the value that won the race.
        LFDB_STAT_ADD(cas_failures, 1);
        detail::discard_value(c, ref);
      }
    }
    (void)s.flush();  // retry once after dropping the operation pin
  }
}

inline Status KvStore::compare_and_set(Session& s, std::string_view key, std::uint32_t expected_version,
                                       std::string_view value, std::uint32_t* current_version) noexcept {
  assert(s.core_ == core_.get() && "session belongs to another store");
  if (expected_version > detail::kVersionMask) return Status::InvalidArgument;
  detail::KvCore& c = *core_;
  if (key.size() > c.config.max_key_bytes) return Status::NotFound;
  if (value.size() > c.config.max_value_bytes) return Status::ValueTooLarge;
  const std::uint64_t h = c.hash(key);
  Result<detail::ValueRef> staged = stage(s, value);
  if (!staged) return staged.status();
  detail::ValueRef ref = staged.value();
  if (!c.epochs.reserve(s.seat_)) {
    detail::discard_value(c, ref);
    return Status::ReclaimStalled;
  }
  const detail::OpPin pin(c, s.seat_);
  index::Slot* slot = c.find_slot(key, h);
  std::uint64_t w = slot != nullptr ? slot->value.load(std::memory_order_acquire) : 0;
  for (;;) {
    if (slot == nullptr || !index::is_live(w)) {
      detail::discard_value(c, ref);
      return Status::NotFound;
    }
    const detail::ValueRef cur = detail::unpack_value(index::payload_of(w));
    if (cur.version != expected_version) {
      if (current_version != nullptr) *current_version = cur.version;
      detail::discard_value(c, ref);
      return Status::Conflict;
    }
    ref.version = detail::next_version(cur.version);
    if (slot->value.compare_exchange_weak(w, detail::live_word(ref), std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
      detail::retire_value(c, s.seat_, cur);
      return Status::Ok;
    }
    LFDB_STAT_ADD(cas_failures, 1);
  }
}

inline std::size_t KvStore::count_live() const noexcept {
  std::size_t n = 0;
  for (std::size_t i = 0; i < core_->layout.total_slots; ++i)
    n += index::is_live(core_->slots[i].value.load(std::memory_order_relaxed)) ? 1 : 0;
  return n;
}
inline std::size_t KvStore::value_bytes_in_use() const noexcept {
  return core_->values.count_in_use() * GranulePool::kGranuleBytes;
}
inline std::size_t KvStore::key_arena_bytes_used() const noexcept {
  const std::uint64_t top = core_->key_top.load(std::memory_order_relaxed);
  return static_cast<std::size_t>(std::min(top, core_->key_units)) * detail::kKeyUnitBytes;
}
inline std::size_t KvStore::reserved_bytes() const noexcept {
  return core_->index_arena.size() + core_->key_arena.size() + core_->values.reserved_bytes() +
         core_->epochs.reserved_bytes();
}
inline const IndexLayout& KvStore::index_layout() const noexcept { return core_->layout; }

}  // namespace lfdb
