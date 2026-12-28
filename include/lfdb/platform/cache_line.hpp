#pragma once

#include <cstddef>

#include "lfdb/platform/arch.hpp"

namespace lfdb {

// Assumed cache line size for this target.
inline constexpr std::size_t kCacheLineSize =
    (platform::kIsArm64 && platform::kIsMacOS) ? 128 : 64;

// Keep the alignment stable across compiler flags and large enough for
// Apple Silicon cache lines and pairs of adjacent 64-byte lines.
inline constexpr std::size_t kFalseSharingRange = 128;

// alignas also pads the stride, so array elements start on separate lines.
template <typename T>
struct alignas(kFalseSharingRange) CachePadded {
  T value{};
};

}  // namespace lfdb
