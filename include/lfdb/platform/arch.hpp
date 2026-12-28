#pragma once

#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#  define LFDB_ARCH_X86_64 1
#  define LFDB_ARCH_ARM64 0
#elif defined(__aarch64__) || defined(_M_ARM64)
#  define LFDB_ARCH_X86_64 0
#  define LFDB_ARCH_ARM64 1
#else
#  error "LFDB supports only x86-64 and ARM64."
#endif

#if defined(__APPLE__) && defined(__MACH__)
#  define LFDB_OS_MACOS 1
#  define LFDB_OS_LINUX 0
#elif defined(__linux__)
#  define LFDB_OS_MACOS 0
#  define LFDB_OS_LINUX 1
#else
#  error "LFDB supports only Linux and macOS."
#endif

#if !defined(__GNUC__) && !defined(__clang__)
#  error "LFDB requires GCC or Clang."
#endif

#define LFDB_ALWAYS_INLINE inline __attribute__((always_inline))

#define LFDB_NOINLINE __attribute__((noinline))
#define LFDB_COLD __attribute__((cold, noinline))

#define LFDB_LIKELY(x) __builtin_expect(!!(x), 1)
#define LFDB_UNLIKELY(x) __builtin_expect(!!(x), 0)

#define LFDB_PREFETCH_READ(addr) __builtin_prefetch((addr), 0, 3)

namespace lfdb::platform {

inline constexpr bool kIsX86_64 = LFDB_ARCH_X86_64 == 1;
inline constexpr bool kIsArm64 = LFDB_ARCH_ARM64 == 1;
inline constexpr bool kIsMacOS = LFDB_OS_MACOS == 1;
inline constexpr bool kIsLinux = LFDB_OS_LINUX == 1;

inline constexpr std::string_view kArchName = kIsX86_64 ? "x86-64" : "arm64";
inline constexpr std::string_view kOsName = kIsMacOS ? "macOS" : "Linux";

inline constexpr std::string_view kMemoryModel = kIsX86_64 ? "TSO (strong)" : "weak (ARMv8)";

}  // namespace lfdb::platform
