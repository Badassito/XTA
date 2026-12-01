"""Exercise the distribution boundaries using real sdist and wheel artifacts."""
from __future__ import annotations

import os
import hashlib
import json
import shutil
from pathlib import Path
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import zipfile

import pytest

from tools.verify_package_inventory import read_source_files


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def distributions():
    # Retain artifacts and build logs outside the checkout for failure diagnosis.
    destination = Path(os.environ.get(
        'XTA_PACKAGING_TEST_ROOT', str(ROOT.parent / 'Scratch' / 'Temp' / 'packaging-tests')))
    destination.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix='distributions-', dir=destination))
    source = workspace / 'source'
    payloads = read_source_files(ROOT)
    for name, data in payloads.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    artifacts = workspace / 'dist'
    artifacts.mkdir()
    temporary = workspace / 'temp'
    temporary.mkdir()
    environment = dict(os.environ, XTA_BUILD_INTEL='none', PYTHONDONTWRITEBYTECODE='1',
                       TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary))
    environment.pop('PYTHONPATH', None)

    def run(command, *, cwd, log):
        result = subprocess.run(command, cwd=cwd, env=environment,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace')
        (workspace / log).write_text(result.stdout, encoding='utf-8')
        assert result.returncode == 0, f'{log}: {result.stdout}'
        return result

    run([sys.executable, '-B', '-c',
         'from setuptools.build_meta import build_sdist; '
         f'build_sdist({str(artifacts)!r})'], cwd=source, log='sdist-build.log')
    archive = next(artifacts.glob('*.tar.gz'))
    with tarfile.open(archive) as bundle:
        members = {'/'.join(member.name.split('/')[1:]): bundle.extractfile(member).read()
                   for member in bundle.getmembers() if member.isfile()}
    # Build the wheel from the sdist to exercise its actual source completeness.
    extracted = workspace / 'sdist-source'
    for name, data in members.items():
        path = extracted / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    run([sys.executable, '-B', '-c',
         'from setuptools.build_meta import build_wheel; '
         f'build_wheel({str(artifacts)!r})'], cwd=extracted, log='wheel-build.log')
    wheel = next(artifacts.glob('*.whl'))
    installed = workspace / 'installed'
    run([sys.executable, '-B', '-m', 'pip', 'install', '--no-deps', '--no-index',
         '--no-compile', '--target', str(installed), str(wheel)],
        cwd=workspace, log='wheel-install.log')
    return payloads, members, wheel, installed, workspace, run


def test_sdist_contains_maintained_test_helpers_fixtures_and_root_rules(distributions):
    payloads, members, *_ = distributions
    expected = {name for name in payloads
                if name.startswith('tests/') and name.endswith(('.py', '.json'))}
    expected.update((
        '.gitattributes', '.gitignore', 'AGENTS.md', 'README.md',
        'native/prepared_scheduler.cpp', 'native/prepared_scheduler.hpp', 'native/device_stage.hpp',
        'tools/build_native_scheduler.py',
        'native/cpu_kernels.cpp', 'native/cpu_kernels.hpp', 'native/cpu_domains.inc',
        'XTA/native_cpu.py', 'XTA/native_cpu_build.py', 'tools/build_native_cpu.py',
    ))
    assert expected <= members.keys(), sorted(expected - members.keys())
    for name in expected:
        assert members[name] == payloads[name], name
    assert not any('__pycache__' in name or name.endswith('.pyc') for name in members)


def test_wheel_keeps_documentation_and_all_tool_siblings_without_test_packages(distributions):
    payloads, _, wheel, *_ = distributions
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        data_prefix = next(name.split('/share/xta/')[0] + '/share/xta/'
                           for name in names if '/share/xta/' in name)
        expected = {name for name in payloads
                    if ((name.startswith('docs/') and name.endswith('.md'))
                        or (name.startswith('tools/') and name.endswith(('.py', '.md'))))}
        expected.update(('README.md', 'ARCHITECTURE.md'))
        for name in expected:
            assert archive.read(data_prefix + name) == payloads[name], name
        assert not any(name.startswith(('tests/', 'tools/')) for name in names)
        assert not any('/tests/' in name for name in names)


def test_installed_native_filter_loads_its_sparse_helper_outside_checkout(distributions):
    *_, installed, workspace, run = distributions
    tool_dir = installed / 'share' / 'xta' / 'tools'
    # Script execution uses its installed directory, with no checkout PYTHONPATH.
    probe = tool_dir / '_installed_helper_probe.py'
    probe.write_text(
        'from pathlib import Path\n'
        'import sys\n'
        'import xta_native_filter, xta_native_sparse, benchmark_cpu_backends\n'
        'from tools.cpu_backend_benchmarks import contracts\n'
        'assert Path(xta_native_sparse.__file__).parent == Path(__file__).parent\n'
        f'assert {str(ROOT)!r}.casefold() not in [str(Path(p).resolve()).casefold() for p in sys.path]\n'
        'assert callable(xta_native_sparse.sparse_label_stream)\n'
        'assert xta_native_filter.parser().prog\n'
        'assert "torch" not in sys.modules and "cupy" not in sys.modules\n'
        'print("installed native filter and sparse helper imported")\n', encoding='utf-8')
    run([sys.executable, '-B', str(probe)], cwd=workspace, log='installed-helper.log')
    run([sys.executable, '-B', str(tool_dir / 'xta_native_filter.py'), '--help'],
        cwd=workspace, log='installed-native-filter-help.log')
    run([sys.executable, '-B', str(tool_dir / 'benchmark_cpu_backends.py'), '--help'],
        cwd=workspace, log='installed-cpu-benchmark-help.log')


def test_installed_wheel_imports_required_native_scheduler(distributions):
    *_, wheel, installed, workspace, run = distributions
    extension = '_prepared_scheduler' + sysconfig.get_config_var('EXT_SUFFIX')
    with zipfile.ZipFile(wheel) as archive:
        assert f'XTA/{extension}' in archive.namelist()
    run([sys.executable, '-X', 'utf8', '-B', '-I', '-c',
         'from pathlib import Path; import sys; '
         f'root = Path({str(installed)!r}); sys.path.insert(0, str(root)); '
         'from XTA.native_scheduler import require_native_scheduler; require_native_scheduler(); '
         'from XTA import _prepared_scheduler as native; '
         f'assert Path(native.__file__).resolve() == root / "XTA" / {extension!r}; '
         'assert "torch" not in sys.modules and "cupy" not in sys.modules'],
        cwd=workspace, log='installed-native-scheduler.log')


def test_installed_wheel_loads_cpu_kernels_without_scheduler(distributions):
    *_, wheel, installed, workspace, run = distributions
    filename = '_xta_cpu_kernels' + sysconfig.get_config_var('EXT_SUFFIX')
    with zipfile.ZipFile(wheel) as archive:
        assert filename in archive.namelist()
    # A previous wheel can leave a same-ABI module visible elsewhere on sys.path.
    decoy = workspace / 'other-cpu-installation'
    decoy.mkdir()
    shutil.copyfile(installed / filename, decoy / filename)
    run([sys.executable, '-B', '-I', '-c',
         'from pathlib import Path; import sys; '
         f'root = Path({str(installed)!r}); sys.path.insert(0, str(root)); '
         f'sys.path.insert(0, {str(decoy)!r}); '
         'from XTA.native_cpu import kernels, load_native_cpu; '
         'assert "_xta_cpu_kernels" not in sys.modules; '
         'native = load_native_cpu(); '
         f'assert Path(native.__file__).resolve() == root / {filename!r}; '
         'assert kernels.ABI_VERSION == 1 and len(native.SOURCE_SHA256) == 64; '
         'assert not {"torch", "cupy", "numba", "XTA._prepared_scheduler"}.intersection(sys.modules)'],
        cwd=workspace, log='installed-native-cpu.log')


def test_source_loads_prebuilt_cpu_kernels_from_foreign_workdir(distributions):
    *_, workspace, run = distributions
    source, artifacts = workspace / 'sdist-source', workspace / 'cpu-artifacts'
    build = run([sys.executable, '-B', str(source / 'tools' / 'build_native_cpu.py'),
                 '--artifacts-dir', str(artifacts)],
                cwd=workspace, log='source-native-cpu-build.log')
    binary = Path(build.stdout.strip().splitlines()[-1])
    assert binary.is_file() and binary.is_relative_to(artifacts)
    run([sys.executable, '-B', '-I', '-c',
         'import os, subprocess, sys; from pathlib import Path; '
         f'sys.path.insert(0, {str(source)!r}); '
         f'os.environ["XTA_NATIVE_CPU_ARTIFACTS"] = {str(artifacts)!r}; '
         'os.environ.pop("XTA_NATIVE_CPU_BINARY", None)\n'
         'def refuse_build(*args, **kwargs): raise AssertionError("unexpected compiler process")\n'
         'subprocess.Popen = refuse_build\n'
         'from XTA.native_cpu import load_native_cpu\n'
         f'assert Path(load_native_cpu().__file__).resolve() == Path({str(binary)!r})\n'
         'assert not {"torch", "cupy", "numba", "XTA._prepared_scheduler"}.intersection(sys.modules)'],
        cwd=workspace, log='source-native-cpu-no-build.log')


def test_source_copy_loads_both_bundled_native_extensions_without_compiling(distributions):
    from XTA import native_cpu_build as cpu, native_scheduler_build as scheduler

    _, members, _, installed, workspace, run = distributions
    source = workspace / 'source-with-cache'
    for name, data in members.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    relative_binaries = {}
    for kind, build, identity in (('cpu', cpu, cpu._identity()),
                                  ('scheduler', scheduler, scheduler._build_identity())):
        destination = build._destination(source / 'build' / 'native' / f'native-{kind}', identity)
        installed_binary = Path(identity['filename'])
        if kind == 'scheduler':
            installed_binary = Path('XTA') / installed_binary
        binary = destination / installed_binary
        binary.parent.mkdir(parents=True)
        shutil.copyfile(installed / installed_binary, binary)
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        (destination / build._RECEIPT).write_text(
            json.dumps({**identity, 'binary_sha256': digest}), encoding='utf-8')
        relative_binaries[kind] = binary.relative_to(source).as_posix()

    # An in-tree module should never shadow the source-checked cache.
    (source / 'XTA' / '_prepared_scheduler.py').write_text(
        'raise AssertionError("unexpected in-tree scheduler import")\n', encoding='utf-8')
    relocated = workspace / 'relocated-with-cache'
    shutil.copytree(source, relocated)
    run([sys.executable, '-B', '-I', '-c', f'''
import os, subprocess, sys
from pathlib import Path
root = Path({str(relocated)!r})
sys.path.insert(0, str(root))
for key in ('XTA_NATIVE_CPU_ARTIFACTS', 'XTA_NATIVE_CPU_BINARY',
            'XTA_NATIVE_SCHEDULER_CACHE', 'XTA_NATIVE_SCHEDULER_BINARY'):
    os.environ.pop(key, None)
def reject_compiler(*args, **kwargs):
    raise AssertionError('unexpected compiler process')
subprocess.Popen = reject_compiler
from XTA.native_cpu import load_native_cpu
from XTA.native_scheduler import require_native_scheduler
require_native_scheduler()
assert Path(load_native_cpu().__file__).resolve() == root / {relative_binaries['cpu']!r}
assert Path(sys.modules['XTA._prepared_scheduler'].__file__).resolve() == root / {relative_binaries['scheduler']!r}
'''], cwd=workspace, log='relocated-bundled-native-no-build.log')


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX render workers use fork")
def test_forked_native_cpu_loader_recovers_inherited_lock(distributions):
    *_, installed, workspace, run = distributions
    code = f"""
import os
import signal
import sys
import threading
import warnings
sys.path.insert(0, {str(installed)!r})
from XTA import native_cpu

acquired = threading.Event()
release = threading.Event()

def hold_load_lock():
    with native_cpu._native_cpu_load_lock:
        acquired.set()
        release.wait()

worker = threading.Thread(target=hold_load_lock, daemon=True)
worker.start()
assert acquired.wait(5)
with warnings.catch_warnings():
    warnings.simplefilter('ignore', DeprecationWarning)
    pid = os.fork()
if pid == 0:
    signal.alarm(5)
    try:
        assert native_cpu.load_native_cpu().ABI_VERSION == 1
    except BaseException:
        os._exit(1)
    os._exit(0)
release.set()
worker.join(timeout=5)
assert os.waitpid(pid, 0) == (pid, 0)
"""
    run([sys.executable, '-B', '-I', '-c', code], cwd=workspace, log='fork-native-cpu.log')
