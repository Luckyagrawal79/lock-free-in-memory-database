#pragma once

#include <sys/mman.h>
#include <unistd.h>

#include <cstddef>
#include <utility>

#include "lfdb/core/status.hpp"
#include "lfdb/platform/arch.hpp"

namespace lfdb {

struct ArenaOptions {
  bool prefault = true;     // Touch each page at startup.
  bool lock = false;        // Fail creation if mlock cannot pin the mapping.
  bool huge_pages = false;  // Request transparent huge pages on Linux.
};

/// Owns a page-aligned mapping. The caller coordinates access to its contents
/// and must finish using them before the arena is destroyed.
class Arena {
 public:
  Arena() = default;

  /// Map zero-filled memory rounded up to whole pages. A zero or overflowing
  /// size is invalid. Mapping and locking failures return OsError.
  static Result<Arena> create(std::size_t bytes, const ArenaOptions& options = {}) noexcept {
    if (bytes == 0) return Status::InvalidArgument;
    const std::size_t page = page_size();
    std::size_t rounded = 0;
    if (__builtin_add_overflow(bytes, page - 1, &rounded)) return Status::InvalidArgument;
    rounded &= ~(page - 1);  // Page sizes are powers of two.

    void* mem = mmap(nullptr, rounded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return Status::OsError;
    auto* base = static_cast<std::byte*>(mem);

#if LFDB_OS_LINUX
    // Request huge pages before the first write. The kernel may ignore the hint.
    if (options.huge_pages) (void)madvise(mem, rounded, MADV_HUGEPAGE);
#endif

    if (options.prefault) {
      // Volatile keeps the compiler from dropping writes to already zeroed pages.
      volatile std::byte* touch = base;
      for (std::size_t offset = 0; offset < rounded; offset += page) touch[offset] = std::byte{0};
    }

    if (options.lock && mlock(mem, rounded) != 0) {
      munmap(mem, rounded);
      return Status::OsError;
    }
    return Arena(base, rounded, options.lock);
  }

  Arena(Arena&& other) noexcept
      : base_(std::exchange(other.base_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        locked_(std::exchange(other.locked_, false)) {}

  Arena& operator=(Arena&& other) noexcept {
    if (this != &other) {
      release();
      base_ = std::exchange(other.base_, nullptr);
      size_ = std::exchange(other.size_, 0);
      locked_ = std::exchange(other.locked_, false);
    }
    return *this;
  }

  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  ~Arena() { release(); }

  [[nodiscard]] std::byte* data() const noexcept { return base_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool locked() const noexcept { return locked_; }

  [[nodiscard]] static std::size_t page_size() noexcept {
    static const std::size_t page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    return page;
  }

 private:
  Arena(std::byte* base, std::size_t size, bool locked) noexcept
      : base_(base), size_(size), locked_(locked) {}

  void release() noexcept {
    if (base_ == nullptr) return;
    if (locked_) munlock(base_, size_);
    munmap(base_, size_);
    base_ = nullptr;
    size_ = 0;
    locked_ = false;
  }

  std::byte* base_ = nullptr;
  std::size_t size_ = 0;
  bool locked_ = false;
};

/// Round up to a power-of-two alignment. The result must fit in size_t.
[[nodiscard]] constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
  return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace lfdb
