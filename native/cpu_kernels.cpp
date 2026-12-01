#include "cpu_kernels.hpp"
#include "cpu_simd.hpp"

#include <atomic>
#include <string_view>

#if XTA_SIMD_X86
#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "XTA native CPU kernels require strict floating-point compilation"
#endif

#define XTA_STRINGIFY_IMPL(token) #token
#define XTA_STRINGIFY(token) XTA_STRINGIFY_IMPL(token)
#if defined(__clang__)
#define XTA_CPU_COMPILER "Clang " __clang_version__
#elif defined(_MSC_VER)
#define XTA_CPU_COMPILER "MSVC " XTA_STRINGIFY(_MSC_FULL_VER)
#elif defined(__GNUC__)
#define XTA_CPU_COMPILER "GCC " __VERSION__
#else
#define XTA_CPU_COMPILER "unidentified C++17 compiler"
#endif

namespace xta::cpu::simd {

namespace {

#if XTA_SIMD_X86
constexpr Tier compiled_tier = Tier::avx512;

struct CpuidRegisters {
    std::uint32_t eax;
    std::uint32_t ebx;
    std::uint32_t ecx;
};

CpuidRegisters cpuid(unsigned int leaf) noexcept {
#if defined(_MSC_VER)
    int registers[4];
    __cpuidex(registers, static_cast<int>(leaf), 0);
    return {static_cast<std::uint32_t>(registers[0]),
            static_cast<std::uint32_t>(registers[1]),
            static_cast<std::uint32_t>(registers[2])};
#else
    CpuidRegisters registers;
    unsigned int edx;
    __cpuid_count(leaf, 0, registers.eax, registers.ebx, registers.ecx, edx);
    return registers;
#endif
}

bool bit(std::uint32_t value, unsigned int index) noexcept {
    return (value & (std::uint32_t{1} << index)) != 0;
}

#if defined(_MSC_VER)
__declspec(noinline) std::uint64_t read_xcr0() noexcept { return _xgetbv(0); }
#else
std::uint64_t read_xcr0() noexcept {
    std::uint32_t low, high;
    // The baseline function does not need the compiler's XSAVE target flag.
    asm volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (static_cast<std::uint64_t>(high) << 32) | low;
}
#endif

Features probe_features() noexcept {
    Features features;
    const auto max_leaf = cpuid(0).eax;
    if (max_leaf >= 1) {
        const auto ecx = cpuid(1).ecx;
        features.fma = bit(ecx, 12);
        features.popcnt = bit(ecx, 23);
        features.xsave = bit(ecx, 26);
        features.osxsave = bit(ecx, 27);
        features.avx = bit(ecx, 28);
        if (features.avx && features.xsave && features.osxsave) {
            features.xcr0 = read_xcr0();
        }
    }
    if (max_leaf >= 7) {
        const auto ebx = cpuid(7).ebx;
        features.avx2 = bit(ebx, 5);
        features.avx512f = bit(ebx, 16);
        features.avx512dq = bit(ebx, 17);
        features.avx512bw = bit(ebx, 30);
        features.avx512vl = bit(ebx, 31);
    }
    return features;
}
#else
constexpr Tier compiled_tier = Tier::baseline;
constexpr Features probe_features() noexcept { return {}; }
#endif

struct Capabilities {
    Features features;
    Tier available_tier;
};

const Capabilities& capabilities() noexcept {
    static const Capabilities detected = []() noexcept {
        const auto features = probe_features();
        return Capabilities{features, best_tier(features)};
    }();
    return detected;
}

constexpr int automatic = -1;
std::atomic<int> test_override{automatic};

Tier effective_tier(int override) noexcept {
    return override == automatic ? capabilities().available_tier : static_cast<Tier>(override);
}

} // namespace

Tier selected() noexcept {
    return effective_tier(test_override.load(std::memory_order_relaxed));
}

} // namespace xta::cpu::simd

namespace xta::cpu {

namespace {

Object allocate(const char* operation, std::initializer_list<Py_ssize_t> shape, const char* dtype) {
    // Use an already initialized NumPy module without entering Python's
    // import machinery for every output allocation. Resolve the allocator
    // per call so temporary test hooks and embedded runtimes keep working.
    Object name(PyUnicode_FromString("numpy"));
    PyObject* existing = PyImport_GetModule(name.get());
    if (existing == Py_None) { Py_DECREF(existing); existing = nullptr; }
    if (existing == nullptr && !PyErr_Occurred()) existing = PyImport_Import(name.get());
    Object numpy(existing);
    Object function(PyObject_GetAttrString(numpy.get(), operation));
    Object dimensions(PyTuple_New(static_cast<Py_ssize_t>(shape.size())));
    Py_ssize_t axis = 0;
    for (auto dimension : shape) {
        Object length(PyLong_FromSsize_t(dimension));
        PyTuple_SET_ITEM(dimensions.get(), axis++, length.release());
    }
    return Object(PyObject_CallFunction(function.get(), "Os", dimensions.get(), dtype));
}

constexpr const char* tier_names[] = {"baseline", "avx2", "avx512"};

const char* override_name(int override) noexcept {
    return override == simd::automatic ? "auto" : tier_names[override];
}

Object tier_names_through(simd::Tier highest) {
    const auto count = static_cast<int>(highest) + 1;
    Object names(PyTuple_New(count));
    for (int tier = 0; tier < count; ++tier) {
        Object name(PyUnicode_FromString(tier_names[tier]));
        PyTuple_SET_ITEM(names.get(), tier, name.release());
    }
    return names;
}

PyObject* simd_info(PyObject*, PyObject*) {
    return protect([]() -> PyObject* {
        const auto& capabilities = simd::capabilities();
        const auto available = tier_names_through(capabilities.available_tier);
        const auto compiled = tier_names_through(simd::compiled_tier);
        const auto override = simd::test_override.load(std::memory_order_relaxed);

        const std::pair<const char*, bool simd::Features::*> flags[] = {
            {"avx", &simd::Features::avx}, {"xsave", &simd::Features::xsave},
            {"osxsave", &simd::Features::osxsave}, {"avx2", &simd::Features::avx2},
            {"fma", &simd::Features::fma}, {"popcnt", &simd::Features::popcnt},
            {"avx512f", &simd::Features::avx512f}, {"avx512bw", &simd::Features::avx512bw},
            {"avx512dq", &simd::Features::avx512dq}, {"avx512vl", &simd::Features::avx512vl},
        };
        Object features(PyDict_New());
        for (const auto& [name, flag] : flags) {
            if (PyDict_SetItemString(features.get(), name, capabilities.features.*flag ? Py_True : Py_False) < 0) {
                return nullptr;
            }
        }
        const Object xcr0(PyLong_FromUnsignedLongLong(capabilities.features.xcr0));
        if (PyDict_SetItemString(features.get(), "xcr0", xcr0.get()) < 0) {
            return nullptr;
        }
        return Py_BuildValue("{s:s,s:O,s:O,s:s,s:O}",
                             "selected", tier_names[static_cast<int>(simd::effective_tier(override))],
                             "available", available.get(), "compiled", compiled.get(),
                             "override", override_name(override), "features", features.get());
    });
}

PyObject* set_simd_test_tier(PyObject*, PyObject* argument) {
    return protect([&]() -> PyObject* {
        Py_ssize_t length;
        const char* value = PyUnicode_AsUTF8AndSize(argument, &length);
        if (!value) {
            return nullptr;
        }
        const std::string_view name(value, static_cast<std::size_t>(length));
        int tier = simd::automatic;
        if (name != "auto") {
            constexpr int tier_count = sizeof(tier_names) / sizeof(tier_names[0]);
            for (tier = 0; tier < tier_count && name != tier_names[tier]; ++tier) {}
            if (tier == tier_count) {
                value_error("Unknown native CPU SIMD tier. Use baseline, avx2, avx512, or auto.");
            }
            if (tier > static_cast<int>(simd::capabilities().available_tier)) {
                value_error("Native CPU SIMD tier is unavailable on this build and host.");
            }
        }

        // The setter holds the GIL. Native loops can read the override while
        // they run with the GIL released.
        const auto previous = simd::test_override.load(std::memory_order_relaxed);
        Object result(PyUnicode_FromString(override_name(previous)));
        simd::test_override.store(tier, std::memory_order_relaxed);
        return result.release();
    });
}

PyMethodDef methods[] = {
    {"simd_info", simd_info, METH_NOARGS, "Report build and host SIMD tiers and the current selection."},
    {"_set_simd_test_tier", set_simd_test_tier, METH_O, "Set a supported SIMD tier for tests and return the previous override."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT, "_xta_cpu_kernels", "Ahead-of-time native XTA CPU kernels.",
    -1, methods, nullptr, nullptr, nullptr, nullptr
};

} // namespace

Object empty(std::initializer_list<Py_ssize_t> shape, const char* dtype) {
    return allocate("empty", shape, dtype);
}

Object zeros(std::initializer_list<Py_ssize_t> shape, const char* dtype) {
    return allocate("zeros", shape, dtype);
}

} // namespace xta::cpu

PyMODINIT_FUNC PyInit__xta_cpu_kernels() {
    using namespace xta::cpu;
    return protect([]() -> PyObject* {
        // Cache CPUID and XCR0 during import before workers may fork or enter a kernel.
        simd::capabilities();
        Object module(PyModule_Create(&module_def));
        if (PyModule_AddIntConstant(module.get(), "ABI_VERSION", 1) < 0
            || PyModule_AddStringConstant(module.get(), "SOURCE_SHA256", XTA_CPU_SOURCE_SHA256) < 0
            || PyModule_AddStringConstant(module.get(), "COMPILER", XTA_CPU_COMPILER) < 0
            || PyModule_AddStringConstant(module.get(), "FP_CONTRACT", "explicit_fma_only") < 0) {
            return nullptr;
        }
#define XTA_CPU_DOMAIN(domain) \
        if (register_##domain(module.get()) < 0 \
            || PyModule_AddStringConstant(module.get(), #domain "_SOURCE_SHA256", XTA_CPU_DIGEST_##domain) < 0) { \
            return nullptr; \
        }
#include "cpu_domains.inc"
#undef XTA_CPU_DOMAIN
        return module.release();
    });
}
