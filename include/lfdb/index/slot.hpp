#pragma once

#include <atomic>
#include <cstdint>

namespace lfdb::index {

// Zero marks an empty slot. Adding one lets callers use key zero and
// reserves UINT64_MAX, which would wrap back to zero.
inline constexpr std::uint64_t kEmptyKey = 0;
inline constexpr std::uint64_t kReservedUserKey = ~std::uint64_t{0};

[[nodiscard]] constexpr bool is_valid_user_key(std::uint64_t user_key) noexcept {
  return user_key != kReservedUserKey;
}
[[nodiscard]] constexpr std::uint64_t encode_key(std::uint64_t user_key) noexcept {
  return user_key + 1;
}

// The top two bits hold the state. A single CAS updates both the state
// and the 62-bit payload.
inline constexpr unsigned kStateShift = 62;
inline constexpr std::uint64_t kPayloadMask = (std::uint64_t{1} << kStateShift) - 1;
inline constexpr std::uint64_t kMaxPayload = kPayloadMask;

// Null includes pending inserts. Only the same key can reuse a tombstone.
// Moved is reserved for migration.
enum class SlotState : std::uint64_t { Null = 0, Live = 1, Tombstone = 2, Moved = 3 };

[[nodiscard]] constexpr SlotState state_of(std::uint64_t word) noexcept {
  return static_cast<SlotState>(word >> kStateShift);
}
[[nodiscard]] constexpr bool is_live(std::uint64_t word) noexcept {
  return state_of(word) == SlotState::Live;
}
[[nodiscard]] constexpr std::uint64_t payload_of(std::uint64_t word) noexcept {
  return word & kPayloadMask;
}
[[nodiscard]] constexpr std::uint64_t make_live(std::uint64_t payload) noexcept {
  return (static_cast<std::uint64_t>(SlotState::Live) << kStateShift) | (payload & kPayloadMask);
}
inline constexpr std::uint64_t kTombstoneWord = static_cast<std::uint64_t>(SlotState::Tombstone)
                                                << kStateShift;

// Once claimed, a slot keeps its key even after an erase.
struct Slot {
  std::atomic<std::uint64_t> key;
  std::atomic<std::uint64_t> value;
};
static_assert(sizeof(Slot) == 16, "two 8-byte words, no padding");

}  // namespace lfdb::index
