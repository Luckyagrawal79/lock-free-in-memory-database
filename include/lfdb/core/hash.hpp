#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lfdb {

// MurmurHash3's fmix64 spreads consecutive IDs across shards and slots.
[[nodiscard]] constexpr std::uint64_t mix64(std::uint64_t key) noexcept {
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdULL;
  key ^= key >> 33;
  key *= 0xc4ceb9fe1a85ec53ULL;
  key ^= key >> 33;
  return key;
}

// A single shard uses zero bits. Handle it explicitly to avoid a shift by 64.
[[nodiscard]] constexpr std::size_t shard_of(std::uint64_t hash, unsigned shard_bits) noexcept {
  return shard_bits == 0 ? 0 : static_cast<std::size_t>(hash >> (64U - shard_bits));
}

// The low bits pick a slot within the shard. The mask is slots_per_shard - 1.
[[nodiscard]] constexpr std::size_t home_slot(std::uint64_t hash, std::size_t slot_mask) noexcept {
  return static_cast<std::size_t>(hash) & slot_mask;
}

namespace detail {

__extension__ using u128 = unsigned __int128;

[[nodiscard]] inline std::uint64_t mum(std::uint64_t a, std::uint64_t b) noexcept {
  const u128 r = static_cast<u128>(a) * b;
  return static_cast<std::uint64_t>(r) ^ static_cast<std::uint64_t>(r >> 64);
}

// Keys can start at any byte offset. memcpy handles unaligned reads.
[[nodiscard]] inline std::uint64_t load64(const unsigned char* p) noexcept {
  std::uint64_t v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
[[nodiscard]] inline std::uint64_t load32(const unsigned char* p) noexcept {
  std::uint32_t v;
  std::memcpy(&v, p, sizeof v);
  return v;
}

inline constexpr std::uint64_t kWyP0 = 0x2d358dccaa6c78a5ULL;
inline constexpr std::uint64_t kWyP1 = 0x8bb84b93962eacc9ULL;

}  // namespace detail

// Based on Wang Yi's wyhash v4. This variant uses a single 16-byte loop
// for long keys, so its output can differ from the reference implementation.
[[nodiscard]] inline std::uint64_t hash_bytes(const void* data, std::size_t len, std::uint64_t seed) noexcept {
  const auto* p = static_cast<const unsigned char*>(data);
  seed ^= detail::mum(seed ^ detail::kWyP0, detail::kWyP1);
  std::uint64_t a = 0;
  std::uint64_t b = 0;
  if (len <= 16) {
    if (len >= 4) {
      // The reads from either end may overlap, but stay within the key.
      const std::size_t q = (len >> 3) << 2;
      a = (detail::load32(p) << 32) | detail::load32(p + q);
      b = (detail::load32(p + len - 4) << 32) | detail::load32(p + len - 4 - q);
    } else if (len > 0) {
      a = (std::uint64_t{p[0]} << 16) | (std::uint64_t{p[len >> 1]} << 8) | p[len - 1];
    }
  } else {
    std::size_t i = len;
    while (i > 16) {
      seed = detail::mum(detail::load64(p) ^ detail::kWyP1, detail::load64(p + 8) ^ seed);
      p += 16;
      i -= 16;
    }
    // Mix the last 16 bytes even if the previous iteration covered part of them.
    a = detail::load64(p + i - 16);
    b = detail::load64(p + i - 8);
  }
  a ^= detail::kWyP1;
  b ^= seed;
  const detail::u128 r = static_cast<detail::u128>(a) * b;
  return detail::mum(static_cast<std::uint64_t>(r) ^ detail::kWyP0 ^ len,
                     static_cast<std::uint64_t>(r >> 64) ^ detail::kWyP1);
}

// A mismatched tag lets KvStore skip the full key comparison.
[[nodiscard]] constexpr std::uint16_t hash_tag(std::uint64_t hash) noexcept {
  return static_cast<std::uint16_t>(hash >> 32);
}

}  // namespace lfdb
