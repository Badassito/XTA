#ifndef XTA_CPU_SIMD_HPP
#define XTA_CPU_SIMD_HPP

#include <cstdint>

// Wide kernels use the x86-64 intrinsic interfaces. Other architectures and
// compilers use the baseline implementations throughout.
#if (defined(_M_X64) || defined(__x86_64__)) \
    && !defined(_M_ARM64EC) && !defined(__arm64ec__) \
    && (defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__))
#define XTA_SIMD_X86 1
#if defined(__GNUC__) || defined(__clang__)
#define XTA_SIMD_AVX2 __attribute__((target("avx2,fma,popcnt"), noinline))
#define XTA_SIMD_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,popcnt"), noinline))
#else
// MSVC emits explicit intrinsics without enabling /arch:AVX* for the TU.
#define XTA_SIMD_AVX2 __declspec(noinline)
#define XTA_SIMD_AVX512 __declspec(noinline)
#endif
#else
#define XTA_SIMD_X86 0
#endif

namespace xta::cpu::simd {

enum class Tier { baseline = 0, avx2 = 1, avx512 = 2 };

struct Features {
    bool avx = false;
    bool xsave = false;
    bool osxsave = false;
    bool avx2 = false;
    bool fma = false;
    bool popcnt = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512vl = false;
    std::uint64_t xcr0 = 0;
};

inline constexpr std::uint64_t avx_registers = 0x06;     // XMM and YMM
inline constexpr std::uint64_t avx512_registers = 0xe6;  // Also opmask and full ZMM

constexpr Tier best_tier(const Features& features) noexcept {
    if (!(features.avx && features.xsave && features.osxsave && features.avx2
          && features.fma && features.popcnt)
        || (features.xcr0 & avx_registers) != avx_registers) {
        return Tier::baseline;
    }
    if (features.avx512f && features.avx512bw && features.avx512dq && features.avx512vl
        && (features.xcr0 & avx512_registers) == avx512_registers) {
        return Tier::avx512;
    }
    return Tier::avx2;
}

Tier selected() noexcept;

} // namespace xta::cpu::simd

#endif
