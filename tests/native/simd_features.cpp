#include "cpu_simd.hpp"

#include <initializer_list>

using xta::cpu::simd::Features;
using xta::cpu::simd::Tier;
using xta::cpu::simd::best_tier;

namespace {

constexpr Features all_features() {
    Features features;
    features.avx = features.xsave = features.osxsave = true;
    features.avx2 = features.fma = features.popcnt = true;
    features.avx512f = features.avx512bw = features.avx512dq = features.avx512vl = true;
    features.xcr0 = 0xe7;
    return features;
}

constexpr bool requires_avx2_features() {
    bool Features::* const flags[] = {
        &Features::avx, &Features::xsave, &Features::osxsave,
        &Features::avx2, &Features::fma, &Features::popcnt,
    };
    for (auto flag : flags) {
        auto features = all_features();
        features.*flag = false;
        if (best_tier(features) != Tier::baseline) return false;
    }
    return true;
}

constexpr bool requires_avx512_features() {
    bool Features::* const flags[] = {
        &Features::avx512f, &Features::avx512bw, &Features::avx512dq, &Features::avx512vl,
    };
    for (auto flag : flags) {
        auto features = all_features();
        features.*flag = false;
        if (best_tier(features) != Tier::avx2) return false;
    }
    return true;
}

constexpr bool requires_os_register_state() {
    for (std::uint64_t missing : {0x02, 0x04, 0x20, 0x40, 0x80}) {
        auto features = all_features();
        features.xcr0 &= ~missing;
        const auto fallback = missing < 0x20 ? Tier::baseline : Tier::avx2;
        if (best_tier(features) != fallback) return false;
    }
    return true;
}

static_assert(best_tier({}) == Tier::baseline);
static_assert(best_tier(all_features()) == Tier::avx512);
static_assert(requires_avx2_features());
static_assert(requires_avx512_features());
static_assert(requires_os_register_state());

} // namespace
