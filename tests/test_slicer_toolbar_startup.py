"""Load the real Slicer support helper without starting the Slicer GUI."""
from pathlib import Path
import subprocess
import sys

from tools.build_slicer_review_bundle import build


ROOT = Path(__file__).resolve().parents[1]
TOOLBAR_DIRECTORY = ROOT / "tools" / "slicer"
STARTUP_PROBE = """
import ast
from pathlib import Path
import sys


def compile_support_helper(source, filename, mode):
    tree = ast.parse(source, filename=filename)
    tree.body = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_xta_native_review_support"
    ]
    return compile(tree, filename, mode)


location = Path(sys.argv[1])
if sys.argv[2] == "console":
    toolbar = location / "xta_slicerrc.py"
    exec(compile_support_helper(toolbar.read_bytes(), "<string>", "exec"))
    try:
        _xta_native_review_support()
    except RuntimeError as error:
        assert isinstance(error.__cause__, ModuleNotFoundError)
        print(error)
    else:
        raise AssertionError("The console script found XTA in the working directory")
else:
    sys.path.insert(0, str(location))
    import xta_toolbar_startup

    # Keep the installer's path handling and skip only the Slicer widgets and reader.
    xta_toolbar_startup.compile = compile_support_helper
    xta_toolbar_startup._register_file_reader = lambda namespace: None
    xta_toolbar_startup.install()
    print(_xta_native_review_support().__file__)
"""


def _probe_support(cwd, location, *, console=False):
    args = [sys.executable, "-I", "-B"]
    if console:
        # No installed packages are needed to verify the missing-support error.
        args.append("-S")
    result = subprocess.run(
        [*args, "-c", STARTUP_PROBE, str(location), "console" if console else "install"],
        cwd=cwd, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_checkout_installer_finds_adjacent_support_package(tmp_path):
    origin = _probe_support(tmp_path, TOOLBAR_DIRECTORY)
    assert Path(origin).resolve() == ROOT / "XTA" / "slicer_native_window.py"


def test_console_script_reports_how_to_install_support(tmp_path):
    # A checkout-shaped working directory should not silently supply code.
    package = tmp_path / "XTA"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "slicer_native_window.py").touch()
    message = _probe_support(tmp_path, TOOLBAR_DIRECTORY, console=True)
    assert "XTA.slicer_native_window" in message
    assert "xta_toolbar_startup" in message
    assert "install()" in message
    assert ".slicerrc.py" in message


def test_portable_installer_finds_support_inside_zip(tmp_path):
    bundle = build(tmp_path / "slicer-review.zip")
    origin = _probe_support(tmp_path, bundle)
    assert Path(origin) == bundle / "XTA" / "slicer_native_window.py"
