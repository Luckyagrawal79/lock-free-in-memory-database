#pragma once

#include <cstdint>

namespace lfdb {

inline constexpr unsigned kGenerationBits = 30;
inline constexpr std::uint32_t kGenerationMask = (std::uint32_t{1} << kGenerationBits) - 1;

/// Identifies one allocation of a slab block. Freeing the block advances
/// its generation, so an old handle can match again after 2^30 frees.
struct Handle {
  std::uint32_t index = 0;
  std::uint32_t generation = 0;

  friend constexpr bool operator==(const Handle&, const Handle&) = default;
};

[[nodiscard]] constexpr std::uint32_t next_generation(std::uint32_t generation) noexcept {
  return (generation + 1) & kGenerationMask;
}

/// The index stores its slot state in the two unused high bits.
/// [ slot state (2) | generation (30) | block index (32) ]
[[nodiscard]] constexpr std::uint64_t pack_handle(Handle h) noexcept {
  return (std::uint64_t{h.generation & kGenerationMask} << 32) | h.index;
}

/// Discard the slot state when decoding a handle.
[[nodiscard]] constexpr Handle unpack_handle(std::uint64_t word) noexcept {
  return Handle{static_cast<std::uint32_t>(word),
                static_cast<std::uint32_t>(word >> 32) & kGenerationMask};
}

}  // namespace lfdb
