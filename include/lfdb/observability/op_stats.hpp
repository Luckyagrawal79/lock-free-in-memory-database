#pragma once

#include <cstdint>

// Set LFDB_ENABLE_STATS=0 to compile out the counter updates.
#ifndef LFDB_ENABLE_STATS
#  define LFDB_ENABLE_STATS 1
#endif

namespace lfdb {

struct OpStats {
  std::uint64_t cas_failures = 0;
  std::uint64_t probe_steps = 0;      // Slots probed past the home slot.
  std::uint64_t seqlock_retries = 0;  // Snapshots discarded after a concurrent write.
  std::uint64_t seqlock_waits = 0;    // Backoff calls while a writer holds the record.
};

// Keep increments local so threads never contend on a shared counter.
inline thread_local OpStats tl_op_stats{};

}  // namespace lfdb

#if LFDB_ENABLE_STATS
#  define LFDB_STAT_ADD(field, n) (::lfdb::tl_op_stats.field += (n))
#else
#  define LFDB_STAT_ADD(field, n) ((void)0)
#endif
