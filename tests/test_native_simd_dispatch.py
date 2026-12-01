"""SIMD dispatch rejects incomplete CPU capabilities and OS register state."""

from pathlib import Path
import shutil

import pytest
from setuptools._distutils.ccompiler import new_compiler
from setuptools._distutils.sysconfig import customize_compiler

from XTA.native_cpu import load_native_cpu


def test_simd_feature_masks(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    source = root / 'tests' / 'native' / 'simd_features.cpp'
    monkeypatch.chdir(tmp_path)
    shutil.copyfile(source, source.name)
    compiler = new_compiler()
    customize_compiler(compiler)
    flags = ['/std:c++17', '/EHsc'] if compiler.compiler_type == 'msvc' else ['-std=c++17']
    # The constexpr assertions exercise masked feature sets without executing AVX.
    compiler.compile([source.name], include_dirs=[str(root / 'native')], extra_postargs=flags)


def test_native_simd_tier_selection_and_restoration():
    native = load_native_cpu()
    tiers = ('baseline', 'avx2', 'avx512')
    set_tier = native._set_simd_test_tier
    previous = set_tier('auto')
    try:
        info = native.simd_info()
        assert info['override'] == 'auto'
        assert info['compiled'] in (tiers[:1], tiers)
        features = info['features']
        detected = tiers[:1]
        if (all(features[flag] for flag in ('avx', 'xsave', 'osxsave', 'avx2', 'fma', 'popcnt'))
                and features['xcr0'] & 0x06 == 0x06):
            detected = tiers[:2]
            if (all(features[flag] for flag in ('avx512f', 'avx512bw', 'avx512dq', 'avx512vl'))
                    and features['xcr0'] & 0xE6 == 0xE6):
                detected = tiers
        available = tuple(tier for tier in detected if tier in info['compiled'])
        assert info['available'] == available
        assert info['selected'] == available[-1]

        override = 'auto'
        for tier in available:
            assert set_tier(tier) == override
            override = tier
            assert native.simd_info() == dict(info, selected=tier, override=tier)
        for tier in tiers[len(available):]:
            with pytest.raises(ValueError, match='unavailable'):
                set_tier(tier)
        for invalid in ('AVX2', 'auto\x00', ''):
            with pytest.raises(ValueError, match='Unknown'):
                set_tier(invalid)
        with pytest.raises(TypeError):
            set_tier(None)
        assert set_tier('auto') == override
        assert native.simd_info() == info
    finally:
        set_tier(previous)
