"""SIMD metadata is observable without adding implicit loads or repeated logs."""
from types import SimpleNamespace
from unittest.mock import Mock

from XTA import native_cpu


def test_dispatch_observation_never_loads_native_runtime(monkeypatch, capsys):
    monkeypatch.setattr(native_cpu, '_native_cpu_module', None)
    loader = Mock(side_effect=AssertionError('diagnostic must not load a runtime'))
    monkeypatch.setattr(native_cpu, 'load_native_cpu', loader)
    assert native_cpu.native_cpu_dispatch_info() is None
    native_cpu.report_native_cpu_dispatch()
    loader.assert_not_called()
    assert capsys.readouterr().out == ''


def test_dispatch_report_is_once_per_process_and_preserves_query(monkeypatch, capsys):
    info = dict(selected='avx512', available=('baseline','avx2','avx512'),
                compiled=('baseline','avx2','avx512'), override='auto', features={'xcr0':231})
    monkeypatch.setattr(native_cpu, '_native_cpu_module', SimpleNamespace(simd_info=lambda: info.copy()))
    monkeypatch.setattr(native_cpu, '_native_cpu_dispatch_reported_pid', None)
    monkeypatch.setattr(native_cpu.os, 'getpid', lambda: 101)
    native_cpu.report_native_cpu_dispatch()
    native_cpu.report_native_cpu_dispatch()
    assert capsys.readouterr().out.count('Native CPU SIMD dispatch: avx512') == 1
    assert native_cpu.native_cpu_dispatch_info() == info
    monkeypatch.setattr(native_cpu.os, 'getpid', lambda: 202)
    native_cpu.report_native_cpu_dispatch()
    assert capsys.readouterr().out.count('Native CPU SIMD dispatch: avx512') == 1
