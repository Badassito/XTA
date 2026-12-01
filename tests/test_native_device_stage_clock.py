"""The native admission and sleep boundaries use a deterministic monotonic clock."""
from pathlib import Path
import shutil
import subprocess

from setuptools._distutils.ccompiler import new_compiler
from setuptools._distutils.sysconfig import customize_compiler


def test_device_stage_clock_boundaries(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    source = root / "tests" / "native" / "device_stage_clock.cpp"
    monkeypatch.chdir(tmp_path)
    shutil.copyfile(source, source.name)
    compiler = new_compiler()
    customize_compiler(compiler)
    flags = ["/std:c++17", "/EHsc"] if compiler.compiler_type == "msvc" else ["-std=c++17"]
    objects = compiler.compile([source.name], include_dirs=[str(root / "native")], extra_postargs=flags)
    compiler.link_executable(objects, "device_stage_clock", target_lang="c++")
    subprocess.run([str(tmp_path / compiler.executable_filename("device_stage_clock"))], check=True, timeout=10)
