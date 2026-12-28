#pragma once

#include <cassert>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace lfdb {

enum class Status : std::uint8_t {
  Ok = 0,
  NotFound,
  AlreadyExists,
  CapacityExceeded,     // No suitable space in the record, key or value pool.
  ShardFull,            // Reached the probe limit in this shard.
  MemoryLimitExceeded,  // The memory plan overflowed or exceeded the configured budget.
  InvalidArgument,
  KeyTooLarge,
  ValueTooLarge,
  TooManyThreads,       // All session slots are in use.
  OsError,
  Conflict,             // A comparison failed or the update callback declined the change.
  ReclaimStalled,       // Reclamation fell behind. The write can be retried.
};

[[nodiscard]] constexpr std::string_view to_string(Status s) noexcept {
  switch (s) {
    case Status::Ok: return "Ok";
    case Status::NotFound: return "NotFound";
    case Status::AlreadyExists: return "AlreadyExists";
    case Status::CapacityExceeded: return "CapacityExceeded";
    case Status::ShardFull: return "ShardFull";
    case Status::MemoryLimitExceeded: return "MemoryLimitExceeded";
    case Status::InvalidArgument: return "InvalidArgument";
    case Status::KeyTooLarge: return "KeyTooLarge";
    case Status::ValueTooLarge: return "ValueTooLarge";
    case Status::TooManyThreads: return "TooManyThreads";
    case Status::OsError: return "OsError";
    case Status::Conflict: return "Conflict";
    case Status::ReclaimStalled: return "ReclaimStalled";
  }
  return "Unknown";
}

/// A successful result owns its value. On failure, check status() for the reason.
template <typename T>
class [[nodiscard]] Result {
 public:
  Result(const T& value) : status_(Status::Ok), value_(value) {}
  Result(T&& value) : status_(Status::Ok), value_(std::move(value)) {}

  Result(Status failure) noexcept : status_(failure) {
    assert(failure != Status::Ok && "a successful Result must carry a value");
  }

  [[nodiscard]] bool ok() const noexcept { return status_ == Status::Ok; }
  explicit operator bool() const noexcept { return ok(); }
  [[nodiscard]] Status status() const noexcept { return status_; }

  // Calling value() requires a successful result.
  [[nodiscard]] T& value() & noexcept { assert(ok()); return *value_; }
  [[nodiscard]] const T& value() const& noexcept { assert(ok()); return *value_; }
  [[nodiscard]] T&& value() && noexcept { assert(ok()); return std::move(*value_); }

  [[nodiscard]] T value_or(T fallback) const& {
    return ok() ? *value_ : std::move(fallback);
  }

 private:
  Status status_;
  std::optional<T> value_;
};

}  // namespace lfdb
