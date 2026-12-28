#pragma once

#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <utility>

#include "lfdb/core/status.hpp"
#include "lfdb/memory/arena.hpp"
#include "lfdb/memory/bitmap.hpp"
#include "lfdb/memory/handle.hpp"
#include "lfdb/platform/cache_line.hpp"

namespace lfdb {

/// A fixed pool of equal-sized blocks. Threads can allocate and free blocks
/// concurrently while the slab is alive. All threads share one free bitmap.
class FixedSlab {
 public:
  struct Options {
    std::size_t capacity = 0;      // Number of blocks.
    std::size_t block_bytes = 0;   // Payload bytes per block.
    std::size_t block_align = 64;  // Power of two between 8 and the page size, inclusive.
    ArenaOptions arena{};
  };

  /// The block pool starts on a page boundary. The stride keeps each block aligned.
  /// [ blocks | generation counters | allocation bitmap | summary ]
  struct Layout {
    std::size_t stride = 0;              // Payload size rounded up to block_align.
    std::size_t generations_offset = 0;
    std::size_t bitmap_offset = 0;
    std::size_t total_bytes = 0;
    bool valid = false;
  };

  [[nodiscard]] static Layout layout_for(const Options& o) noexcept {
    Layout L;
    if (o.capacity == 0 || o.capacity > 0xFFFF'FFFFULL || o.block_bytes == 0) return L;
    if (!std::has_single_bit(o.block_align) || o.block_align < 8 ||
        o.block_align > Arena::page_size())
      return L;
    L.stride = align_up(o.block_bytes, o.block_align);
    std::size_t blocks_bytes = 0;
    if (__builtin_mul_overflow(o.capacity, L.stride, &blocks_bytes)) return L;
    L.generations_offset = align_up(blocks_bytes, kFalseSharingRange);
    L.bitmap_offset = align_up(L.generations_offset + o.capacity * sizeof(std::uint32_t),
                               kFalseSharingRange);
    L.total_bytes = L.bitmap_offset + AtomicBitmap::required_bytes(o.capacity);
    L.valid = true;
    return L;
  }

  FixedSlab() = default;
  FixedSlab(FixedSlab&&) noexcept = default;
  FixedSlab& operator=(FixedSlab&&) noexcept = default;

  [[nodiscard]] static Result<FixedSlab> create(const Options& o) noexcept {
    const Layout L = layout_for(o);
    if (!L.valid) return Status::InvalidArgument;

    Result<Arena> arena = Arena::create(L.total_bytes, o.arena);
    if (!arena) return arena.status();

    FixedSlab slab;
    slab.capacity_ = o.capacity;
    slab.stride_ = L.stride;
    slab.arena_ = std::move(arena).value();
    std::byte* base = slab.arena_.data();
    slab.blocks_ = base;

    slab.generations_ = reinterpret_cast<std::atomic<std::uint32_t>*>(base + L.generations_offset);
    for (std::size_t i = 0; i < o.capacity; ++i) {
      new (slab.generations_ + i) std::atomic<std::uint32_t>(0);
    }
    slab.bitmap_.init(base + L.bitmap_offset, o.capacity);
    return Result<FixedSlab>{std::move(slab)};
  }

  /// Use a separate cursor per thread, initially set by spread_cursor().
  /// Returns CapacityExceeded if the bitmap search finds no free block.
  [[nodiscard]] Result<Handle> allocate(std::size_t& cursor) noexcept {
    const std::optional<std::uint32_t> index = bitmap_.claim(cursor);
    if (!index) return Status::CapacityExceeded;
    // The bitmap claim acquires the previous owner's generation change.
    const std::uint32_t generation = generations_[*index].load(std::memory_order_acquire);
    return Handle{*index, generation};
  }

  /// Return a previously allocated block. A stale generation yields InvalidArgument.
  [[nodiscard]] Status free(Handle h) noexcept {
    if (h.index >= capacity_) return Status::InvalidArgument;

    // Only one free can advance a given generation. Change it before
    // releasing the bit so the next allocation sees the new generation.
    std::uint32_t expected = h.generation;
    if (!generations_[h.index].compare_exchange_strong(expected, next_generation(expected),
                                                       std::memory_order_acq_rel,
                                                       std::memory_order_relaxed)) {
      return Status::InvalidArgument;
    }

    [[maybe_unused]] const bool was_in_use = bitmap_.release(h.index);
    assert(was_in_use && "generation matched but the bit was clear: corrupted slab");
    return Status::Ok;
  }

  /// Check the generation and allocation bit for diagnostics. Callers still
  /// need to protect the block against concurrent reuse.
  [[nodiscard]] bool is_current(Handle h) const noexcept {
    return h.index < capacity_ &&
           generations_[h.index].load(std::memory_order_acquire) == h.generation &&
           bitmap_.test(h.index);
  }

  /// The caller must hold a valid block index and ensure its lifetime.
  [[nodiscard]] std::byte* block(std::uint32_t index) const noexcept {
    assert(index < capacity_);
    return blocks_ + static_cast<std::size_t>(index) * stride_;
  }

  /// Debug builds also check that the handle is current.
  [[nodiscard]] std::byte* block(Handle h) const noexcept {
    assert(is_current(h) && "stale handle: use-after-free?");
    return block(h.index);
  }

  [[nodiscard]] std::size_t spread_cursor(std::size_t thread_index,
                                          std::size_t thread_count) const noexcept {
    return bitmap_.spread_cursor(thread_index, thread_count);
  }

  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::size_t stride() const noexcept { return stride_; }
  [[nodiscard]] std::size_t reserved_bytes() const noexcept { return arena_.size(); }

  /// Count occupied blocks with a full bitmap scan.
  [[nodiscard]] std::size_t count_in_use() const noexcept { return bitmap_.count_set(); }

 private:
  Arena arena_;
  AtomicBitmap bitmap_;
  std::atomic<std::uint32_t>* generations_ = nullptr;
  std::byte* blocks_ = nullptr;
  std::size_t capacity_ = 0;
  std::size_t stride_ = 0;
};

}  // namespace lfdb
