#include "cpu_cvol_source.hpp"
#include "cpu_simd.hpp"

#if XTA_SIMD_X86
#include <immintrin.h>
#endif

namespace xta::cpu {
namespace {
using coverage::CvolSource;
using coverage::Geometry;
using coverage::Stats;
using coverage_geometry::Args;
using coverage_geometry::I;
using coverage_geometry::U;

PyObject *pull_tilted(PyObject *, PyObject *args) {
    return protect([&]() -> PyObject * {
        Args a(args, 7);
        Buffer source(a[0], "source", 3), out(a[1], "output", 1, true), ip(a[3], "integer geometry", 1),
            fp(a[4], "coefficients", 1), box(a[5], "bounds", 1);
        source.require<std::uint8_t>();
        out.require<std::uint8_t>();
        Geometry geometry(ip, fp, box);
        Stats stats;
        I first = a.integer(2);
        bool scalar_max = a.flag(6);
        {
            GilRelease release;
            dense_tilted(geometry, source, out.data(), out.stride(0), out.shape(0), first, scalar_max,
                         stats);
        }
        return Py_BuildValue("(LL)", (long long)stats.visited, (long long)stats.addresses);
    });
}

PyObject *pull_azimuthal(PyObject *, PyObject *args) {
    return protect([&]() -> PyObject * {
        Args a(args, 11);
        Buffer source(a[0], "source", 3), out(a[1], "output", 1, true), ip(a[3], "integer geometry", 1),
            fp(a[4], "coefficients", 1), box(a[5], "bounds", 1), keys(a[7], "keys", 1),
            rows(a[10], "rows", 1);
        source.require<std::uint8_t>();
        out.require<std::uint8_t>();
        Geometry geometry(ip, fp, box);
        Stats stats;
        I first = a.integer(2);
        U invalid = a.unsigned_integer(9);
        bool scalar_max = a.flag(6), cached = a.flag(8);
        {
            GilRelease release;
            dense_azimuthal(geometry, source, out.data(), out.stride(0), out.shape(0), first, scalar_max,
                            keys, 0, cached, invalid, rows, stats);
        }
        return Py_BuildValue("(LL)", (long long)stats.visited, (long long)stats.addresses);
    });
}

PyObject *pull_azimuthal_encoded(PyObject *, PyObject *args) {
    return protect([&]() -> PyObject * {
        Args a(args, 13);
        Buffer bytes(a[0], "encoded", 1), index(a[1], "records", 2), out(a[4], "output", 1, true),
            ip(a[6], "integer geometry", 1), fp(a[7], "coefficients", 1), box(a[8], "bounds", 1),
            keys(a[9], "keys", 1), rows(a[12], "rows", 1);
        out.require<std::uint8_t>();
        CvolSource source(bytes, index, a.flag(2));
        Geometry geometry(ip, fp, box);
        Stats stats;
        I width = a.integer(3), first = a.integer(5);
        U invalid = a.unsigned_integer(11);
        bool cached = a.flag(10);
        {
            GilRelease release;
            coverage::azimuthal(
                geometry, index.shape(0), width, [&](I f, I r, I c) { return source.read(f, r, c, stats); },
                out.data(), out.stride(0), out.shape(0), first, false, keys, 0, cached, invalid, rows,
                stats);
        }
        return Py_BuildValue("(LLLL)", (long long)stats.visited, (long long)stats.addresses,
                             (long long)stats.reads, (long long)stats.positive);
    });
}

PyObject *pull_tilted_encoded(PyObject *, PyObject *args) {
    return protect([&]() -> PyObject * {
        Args a(args, 9);
        Buffer bytes(a[0], "encoded", 1), index(a[1], "records", 2), shape(a[3], "source shape", 1),
            out(a[4], "output", 1, true), ip(a[6], "integer geometry", 1), fp(a[7], "coefficients", 1),
            box(a[8], "bounds", 1);
        out.require<std::uint8_t>();
        shape.require<I>();
        coverage_geometry::require_size(shape, 3);
        CvolSource source(bytes, index, a.flag(2));
        Geometry geometry(ip, fp, box);
        Stats stats;
        I first = a.integer(5), frames = shape.load<I>(0), height = shape.load<I>(1),
          width = shape.load<I>(2);
        coverage_geometry::require_size(index, frames);
        {
            GilRelease release;
            coverage::tilted(
                geometry, frames, height, width, [&](I f, I r, I c) { return source.read(f, r, c, stats); },
                out.data(), out.stride(0), out.shape(0), first, false, stats);
        }
        return Py_BuildValue("(LL)", (long long)stats.addresses, (long long)stats.reads);
    });
}

inline int popcount_byte(std::uint8_t byte) noexcept {
    unsigned value = byte;
    value -= (value >> 1) & 0x55;
    value = (value & 0x33) + ((value >> 2) & 0x33);
    return (value + (value >> 4)) & 0x0f;
}

U count_bits(const char* data, U count) noexcept {
    U result = 0;
    for (U i = 0; i < count; ++i) result += popcount_byte(static_cast<std::uint8_t>(data[i]));
    return result;
}

U count_nonzero(const char* data, U count) noexcept {
    U result = 0;
    for (U i = 0; i < count; ++i) result += data[i] != 0;
    return result;
}

using ByteCounter = U (*)(const char*, U) noexcept;

#if XTA_SIMD_X86
XTA_SIMD_AVX2
U count_bits_avx2(const char* data, U count) noexcept {
    const auto nibble_counts = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const auto nibble = _mm256_set1_epi8(15);
    const auto zero = _mm256_setzero_si256();
    auto sums = zero;
    for (; count >= 32; data += 32, count -= 32) {
        const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
        const auto low = _mm256_shuffle_epi8(nibble_counts, _mm256_and_si256(bytes, nibble));
        const auto high = _mm256_shuffle_epi8(
            nibble_counts, _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble));
        sums = _mm256_add_epi64(sums, _mm256_sad_epu8(_mm256_add_epi8(low, high), zero));
    }
    U lanes[4];
    std::memcpy(lanes, &sums, sizeof(lanes));
    return lanes[0] + lanes[1] + lanes[2] + lanes[3] + count_bits(data, count);
}

XTA_SIMD_AVX512
U count_bits_avx512(const char* data, U count) noexcept {
    const auto nibble_counts = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const auto nibble = _mm512_set1_epi8(15);
    const auto zero = _mm512_setzero_si512();
    auto sums = zero;
    for (; count >= 64; data += 64, count -= 64) {
        const auto bytes = _mm512_loadu_si512(data);
        const auto low = _mm512_shuffle_epi8(nibble_counts, _mm512_and_si512(bytes, nibble));
        const auto high = _mm512_shuffle_epi8(
            nibble_counts, _mm512_and_si512(_mm512_srli_epi16(bytes, 4), nibble));
        sums = _mm512_add_epi64(sums, _mm512_sad_epu8(_mm512_add_epi8(low, high), zero));
    }
    U lanes[8];
    std::memcpy(lanes, &sums, sizeof(lanes));
    U total = 0;
    for (const U lane : lanes) total += lane;
    return total + count_bits(data, count);
}

XTA_SIMD_AVX2
U count_nonzero_avx2(const char* data, U count) noexcept {
    U result = 0;
    for (; count >= 32; data += 32, count -= 32) {
        const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
        const auto zeros = _mm256_cmpeq_epi8(bytes, _mm256_setzero_si256());
        result += _mm_popcnt_u32(~static_cast<std::uint32_t>(_mm256_movemask_epi8(zeros)));
    }
    return result + count_nonzero(data, count);
}

XTA_SIMD_AVX512
U count_nonzero_avx512(const char* data, U count) noexcept {
    U result = 0;
    for (; count >= 64; data += 64, count -= 64) {
        const auto bytes = _mm512_loadu_si512(data);
        result += _mm_popcnt_u64(_mm512_cmpneq_epi8_mask(bytes, _mm512_setzero_si512()));
    }
    return result + count_nonzero(data, count);
}
#endif

ByteCounter byte_counter(bool packed, U count, [[maybe_unused]] simd::Tier tier) noexcept {
#if XTA_SIMD_X86
    if (tier == simd::Tier::avx512 && count >= 64)
        return packed ? count_bits_avx512 : count_nonzero_avx512;
    if (tier != simd::Tier::baseline && count >= 32)
        return packed ? count_bits_avx2 : count_nonzero_avx2;
#endif
    return packed ? count_bits : count_nonzero;
}

PyObject *encoded_input_totals(PyObject *, PyObject *args) {
    return protect([&]() -> PyObject * {
        Args a(args, 3);
        Buffer bytes(a[0], "encoded", 1), index(a[1], "records", 2);
        CvolSource source(bytes, index, a.flag(2));
        const bool contiguous = bytes.stride(0) == 1;
        const auto tier = simd::selected();
        I total = 0, foreground = 0;
        {
            GilRelease release;
            for (I i = 0; i < index.shape(0); ++i) {
                if (!source.has_payload(i))
                    continue;
                U offset = source.field<U>(i, 8), count = source.field<U>(i, 16),
                  length = U(bytes.shape(0));
                if (offset > length || count > length - offset)
                    throw std::invalid_argument("Invalid CVOL payload extent");
                total = checked_add(total, static_cast<I>(count));
                if (source.packed) {
                    U left = source.field<std::uint32_t>(i, 28), right = source.field<std::uint32_t>(i, 36);
                    if (right <= left)
                        throw std::invalid_argument("Invalid packed CVOL row width");
                    U width = right - left, stride = (width + 7) / 8;
                    if (count % stride)
                        throw std::invalid_argument("Truncated packed CVOL row");
                    if (count == 0) continue;
                    if (contiguous && width % 8 == 0) {
                        foreground += byte_counter(true, count, tier)(bytes.ptr(offset), count);
                        continue;
                    }
                    const unsigned mask = (1u << ((width - 1) % 8 + 1)) - 1;
                    const auto popcount = byte_counter(true, stride - 1, tier);
                    for (U row = offset; row < offset + count; row += stride) {
                        if (contiguous) {
                            foreground += popcount(bytes.ptr(row), stride - 1);
                        } else {
                            for (U j = 0; j + 1 < stride; ++j)
                                foreground += popcount_byte(bytes.load<std::uint8_t>(row + j));
                        }
                        foreground += popcount_byte(bytes.load<std::uint8_t>(row + stride - 1) & mask);
                    }
                } else if (contiguous && count) {
                    foreground += byte_counter(false, count, tier)(bytes.ptr(offset), count);
                } else {
                    for (U j = offset; j < offset + count; ++j)
                        foreground += bytes.load<std::uint8_t>(j) != 0;
                }
            }
        }
        return Py_BuildValue("(LL)", (long long)total, (long long)foreground);
    });
}

PyMethodDef methods[] = {
    {"_angular_coordinates", coverage_geometry::angular_coordinates, METH_VARARGS, nullptr},
    {"_angular_keys_kernel", coverage_geometry::angular_keys, METH_VARARGS, nullptr},
    {"_ambiguous_offsets", coverage_geometry::ambiguous_offsets, METH_VARARGS, nullptr},
    {"_ambiguous_keys", coverage_geometry::ambiguous_keys, METH_VARARGS, nullptr},
    {"_pull_tilted", pull_tilted, METH_VARARGS, nullptr},
    {"_pull_azimuthal", pull_azimuthal, METH_VARARGS, nullptr},
    {"_pull_azimuthal_encoded", pull_azimuthal_encoded, METH_VARARGS, nullptr},
    {"_pull_tilted_encoded", pull_tilted_encoded, METH_VARARGS, nullptr},
    {"_encoded_input_totals", encoded_input_totals, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};
} // namespace
int register_coverage(PyObject *module) { return PyModule_AddFunctions(module, methods); }
} // namespace xta::cpu
