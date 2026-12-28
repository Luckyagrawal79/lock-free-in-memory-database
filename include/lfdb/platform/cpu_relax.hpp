#pragma once

#include "lfdb/platform/arch.hpp"

#if LFDB_ARCH_X86_64
#  include <immintrin.h>
#endif

namespace lfdb::platform {

// The delay depends on the CPU. Callers count spins to decide when to yield.
LFDB_ALWAYS_INLINE void cpu_relax() noexcept {
#if LFDB_ARCH_X86_64
  _mm_pause();
#elif LFDB_ARCH_ARM64
  // Some ARM cores treat YIELD as a no-op. ISB gives the loop a short delay.
  __asm__ volatile("isb sy" ::: "memory");
#endif
}

}  // namespace lfdb::platform
