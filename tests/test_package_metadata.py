from __future__ import annotations

import ast
import hashlib
import json
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import XTA
from XTA import cli, config


ROOT = Path(__file__).resolve().parents[1]
CURRENT_VERSION = XTA.__version__
CURRENT_LAUNCHER = f"GPT-6-Astra-Ultra_v{CURRENT_VERSION}_SLURM.py"
RENAMED_LAUNCHER = "GPT-6-Astra-Ultra_v25.0.2_SLURM.py"
PREVIOUS_LAUNCHER = "GPT-6-Astra-Ultra_v24.1.1_SLURM.py"
SCRATCH_REPORTS = (
    "TTA_EXTERNAL_AUGMENTATION.md",
    "TTA_TEST_CLI_AUDIT.md",
    "PROJECTION_SAMPLING.md",
)


def _toml_section(source: str, name: str) -> str:
    marker = f"[{name}]"
    start = source.index(marker) + len(marker)
    remainder = source[start:]
    next_section = remainder.find("\n[")
    return remainder if next_section < 0 else remainder[:next_section]


class PackageMetadataTests(unittest.TestCase):
    def test_installed_user_tools_are_independent_of_test_oracles(self) -> None:
        installed_tools = ("tools/xta_native_filter.py", "tools/xta_auto.py", "tools/run_transport.py")
        dependent = []
        for relative in installed_tools:
            tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
            if any(
                isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "tests"
                or isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "tests" for alias in node.names)
                for node in ast.walk(tree)
            ):
                dependent.append(relative)
        self.assertEqual(dependent, [])

    def test_runtime_version_constants_are_aligned(self) -> None:
        self.assertEqual(config.SCRIPT_VERSION, CURRENT_VERSION)
        self.assertEqual(config.SCRIPT_VERSION_COMPACT, CURRENT_VERSION.replace(".", ""))
        self.assertEqual(config.SCRIPT_BASENAME, CURRENT_LAUNCHER)
        self.assertEqual(cli.SCRIPT_VERSION, CURRENT_VERSION)
        self.assertEqual(cli.SCRIPT_BASENAME, CURRENT_LAUNCHER)

    def test_project_metadata_uses_mode_dispatcher(self) -> None:
        source = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        project = _toml_section(source, "project")
        scripts = _toml_section(source, "project.scripts")
        package_data = _toml_section(source, "tool.setuptools.package-data")
        data_files = _toml_section(source, "tool.setuptools.data-files")
        dynamic = _toml_section(source, "tool.setuptools.dynamic")

        self.assertIn('name = "xta"', project)
        self.assertIn('dynamic = ["version"]', project)
        self.assertIn('version = {attr = "XTA.__version__"}', dynamic)
        self.assertIn('"ultralytics>=8.4.128,<8.5"', project)
        optional = _toml_section(source, "project.optional-dependencies")
        for runtime_compiler in ("numba", "llvmlite"):
            self.assertNotIn(runtime_compiler, project)
            self.assertNotIn(runtime_compiler, optional)
        self.assertIn('"deflate>=0.9.0"', optional)
        self.assertIn('xta = "XTA.cli:run"', scripts)
        self.assertIn(
            '"XTA.examples.external_augmentations" = ["README.md"]',
            package_data,
        )
        self.assertIn('"XTA.examples.external_reconciliation" = ["README.md"]', package_data)
        self.assertIn(f'"{CURRENT_LAUNCHER}"', data_files)
        self.assertIn('"ARCHITECTURE.md"', data_files)
        self.assertIn('"share/xta/docs" = ["docs/*.md"]', data_files)
        self.assertIn('"share/xta/tools" = ["tools/*.py", "tools/*.md"]', data_files)
        self.assertIn('"share/xta/tools/slicer" = ["tools/slicer/*.py"]', data_files)
        for report in SCRATCH_REPORTS:
            self.assertNotIn(report, data_files)
        self.assertNotIn('GPT-5.6-Sol-Ultra_v18.0.3_SLURM.py', data_files)
        self.assertNotIn('GPT-5.6-Sol-Ultra_v18.0.0_SLURM.py', data_files)
        self.assertNotIn(PREVIOUS_LAUNCHER, data_files)
        self.assertNotIn(RENAMED_LAUNCHER, data_files)

    def test_native_cpu_optimization_uses_strict_fp_and_portable_flags(self) -> None:
        # Inspect Extension recipes without running a compiler or hardware probe.
        with (patch.dict("os.environ", {"XTA_BUILD_EXTENSION": "cpu"}),
              patch.object(sys, "argv", ["setup.py", "build_ext"]),
              patch("setuptools.setup")):
            recipe = runpy.run_path(str(ROOT / "setup.py"))

        namespace = recipe["_cpu_kernels"].__globals__
        isa_prefixes = ("-march=", "-mavx", "-mfma", "-mbmi", "-mpopcnt", "/arch:")
        hygiene_flags = {"-g0", "-fvisibility=hidden"}
        strip_debug = "-Wl,--strip-debug"
        for platform in ("linux", "win32", "darwin"):
            with self.subTest(platform=platform), patch.dict(namespace, sys=SimpleNamespace(platform=platform)):
                cpu = recipe["_cpu_kernels"]()
                scheduler = recipe["_prepared_scheduler"]()
                cpu_flags, scheduler_flags = cpu.extra_compile_args, scheduler.extra_compile_args
                for extension in (cpu, scheduler):
                    if platform == "linux":
                        self.assertTrue(hygiene_flags <= set(extension.extra_compile_args))
                        self.assertIn(strip_debug, extension.extra_link_args)
                    else:
                        self.assertTrue(hygiene_flags.isdisjoint(extension.extra_compile_args))
                        self.assertNotIn(strip_debug, extension.extra_link_args)
                self.assertFalse(any(flag.startswith(isa_prefixes) for flag in (*cpu_flags, *scheduler_flags)))
                self.assertNotIn("-O3", scheduler_flags)
                if platform != "win32":
                    self.assertTrue({"-O3", "-fno-fast-math", "-ffp-contract=off"} <= set(cpu_flags))
                else:
                    self.assertIn("/fp:strict", cpu_flags)
                    self.assertNotIn("-O3", cpu_flags)

    def test_source_distribution_has_one_versioned_launcher(self) -> None:
        manifest_lines = {
            line.strip()
            for line in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
        }
        self.assertIn(f"include {CURRENT_LAUNCHER}", manifest_lines)
        self.assertNotIn("include GPT-5.6-Sol-Ultra_v18.0.3_SLURM.py", manifest_lines)
        self.assertNotIn("include GPT-5.6-Sol-Ultra_v18.0.0_SLURM.py", manifest_lines)
        self.assertNotIn(f"include {PREVIOUS_LAUNCHER}", manifest_lines)
        self.assertNotIn(f"include {RENAMED_LAUNCHER}", manifest_lines)
        self.assertIn("include release/_package_inventory.json", manifest_lines)
        self.assertNotIn("include release/README.md", manifest_lines)
        self.assertNotIn("include release/version_migrations.json", manifest_lines)
        self.assertIn("include ARCHITECTURE.md", manifest_lines)
        for report in SCRATCH_REPORTS:
            self.assertNotIn(f"include {report}", manifest_lines)
            self.assertFalse((ROOT / report).exists())
        self.assertIn("recursive-include XTA/examples *.py *.md", manifest_lines)
        self.assertIn("recursive-include tools *.py *.md", manifest_lines)
        self.assertIn("recursive-include docs *.md", manifest_lines)
        self.assertIn("recursive-include tests *.py *.json", manifest_lines)
        for name in (".gitattributes", ".gitignore", "AGENTS.md", "README.md"):
            self.assertIn(f"include {name}", manifest_lines)
        self.assertTrue((ROOT / "tools" / "hgx_selftest.py").is_file())
        self.assertTrue((ROOT / "tools" / "compare_reconciliation.py").is_file())
        self.assertTrue((ROOT / "tools" / "export_semantic_logits.py").is_file())
        self.assertTrue((ROOT / "tools" / "qualify_semantic_trt.py").is_file())
        self.assertTrue((ROOT / "tools" / "qualify_pta_classification.py").is_file())
        self.assertTrue((ROOT / "tools" / "qualify_pta_gpu_masks.py").is_file())
        self.assertTrue((ROOT / "tools" / "qualify_pta_gpu_render.py").is_file())
        self.assertTrue((ROOT / "tools" / "qualify_tta_reconciliation.py").is_file())
        self.assertTrue((ROOT / "tools" / "replay_component_projection.py").is_file())
        self.assertTrue((ROOT / "tools" / "certify_qsc_lipschitz.py").is_file())
        self.assertTrue((ROOT / "tools" / "plan_projection_sampling.py").is_file())
        self.assertTrue((ROOT / "tools" / "d1_ipc_selftest.py").is_file())
        self.assertTrue((ROOT / "tools" / "tta_augmentation_smoke.py").is_file())
        self.assertTrue((ROOT / "tools" / "check_tta_augmentation_run.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_gpu_smoke.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_point_smoke.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_tile_smoke.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_mask_seed_smoke.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_full_volume.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_tracklet_pair.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_production_smoke.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_worker_profile.py").is_file())
        self.assertTrue((ROOT / "tools" / "lta_tracker_feature_smoke.py").is_file())
        for tool in ("lta_trace_summary", "lta_host_io_profile", "lta_host_pipeline_smoke", "lta_window_gpu_smoke"):
            self.assertTrue((ROOT / "tools" / f"{tool}.py").is_file())
        self.assertTrue((ROOT / CURRENT_LAUNCHER).is_file())
        self.assertEqual(
            sorted(path.name for path in ROOT.glob('*_SLURM.py')),
            [CURRENT_LAUNCHER],
        )
        self.assertFalse((ROOT / PREVIOUS_LAUNCHER).exists())
        self.assertFalse((ROOT / RENAMED_LAUNCHER).exists())
        self.assertFalse((ROOT / "GPT-5.6-Sol-Ultra_v18.0.3_SLURM.py").exists())
        self.assertFalse((ROOT / "GPT-5.6-Sol-Ultra_v18.0.0_SLURM.py").exists())
        self.assertFalse((ROOT / "GPT-5.6-Sol-Ultra_v18.0.1_SLURM.py").exists())
        self.assertFalse((ROOT / "GPT-5.6-Sol-Ultra_v18.0.2_SLURM.py").exists())

    def test_complete_source_bundle_keeps_architecture_and_excludes_scratch_reports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="xta-release-metadata-") as directory:
            completed = subprocess.run(
                [sys.executable, "-X", "utf8", str(ROOT / "tools" / "build_source_release.py"),
                 "--output-dir", directory, "--snapshot"],
                cwd=ROOT,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout)
            archive = Path(directory) / f"XTA_v{CURRENT_VERSION}_complete_source.zip"
            prefix = f"XTA_v{CURRENT_VERSION}/"
            with zipfile.ZipFile(archive) as source:
                manifest = json.loads(source.read(prefix + "RELEASE_MANIFEST.json"))
                self.assertEqual(manifest["version"], CURRENT_VERSION)
                self.assertEqual(manifest["launcher"], CURRENT_LAUNCHER)
                self.assertEqual(manifest["source"], "working-tree-snapshot")
                self.assertIn("release/_package_inventory.json", manifest["files"])
                self.assertNotIn("release/README.md", manifest["files"])
                self.assertNotIn("release/version_migrations.json", manifest["files"])
                for name in (CURRENT_LAUNCHER, "ARCHITECTURE.md", "docs/PRODUCTION_BACKENDS.md", "docs/sam_interpolation.md", "docs/lta_dynamic_crops.md", ".gitattributes",
                             "tests/__init__.py", "tests/reference_backends/__init__.py",
                             "tests/reference_backends/spherical.py", "tests/reference_backends/interpolation.py",
                             "tests/reference_backends/radial.py", "tests/reference_backends/topology.py",
                             "native/README.md", "native/README_QAT.md", "native/README_QPL.md",
                             "XTA/examples/external_augmentations/README.md",
                             "XTA/examples/external_reconciliation/README.md",
                             "tools/compare_reconciliation.py", "tools/export_semantic_logits.py",
                             "tools/qualify_semantic_trt.py",
                             "tools/qualify_pta_classification.py",
                             "tools/qualify_pta_gpu_masks.py",
                             "tools/qualify_pta_gpu_render.py",
                             "tools/qualify_tta_reconciliation.py",
                             "tools/export_reconciliation_evidence.py", "tools/qualify_d1_confidence_bounds.py",
                             "tools/diagnose_sam_interpolation.py", "tools/lta_dynamic_crop_diagnostic.py"):
                    with self.subTest(member=name):
                        expected = (ROOT / name).read_bytes()
                        self.assertEqual(source.read(prefix + name), expected)
                        self.assertEqual(manifest["files"][name], hashlib.sha256(expected).hexdigest())
                for report in SCRATCH_REPORTS:
                    self.assertNotIn(prefix + report, source.namelist())
                    self.assertNotIn(report, manifest["files"])
                self.assertEqual(
                    [name for name in source.namelist() if name.endswith("_SLURM.py")],
                    [prefix + CURRENT_LAUNCHER],
                )

    def test_tools_and_tests_do_not_use_release_or_sample_filenames(self) -> None:
        import re

        forbidden = re.compile(r"(?:^|[_-])(?:v\d+|m1)(?:[_-]|$)", re.IGNORECASE)
        offenders = [
            str(path.relative_to(ROOT))
            for folder in (ROOT / "tools", ROOT / "tests")
            for path in folder.glob("*.py")
            if forbidden.search(path.stem)
        ]
        self.assertEqual(offenders, [])

    def test_lta_and_experimental_sources_have_no_retired_identifiers(self) -> None:
        paths = (
            *sorted((ROOT / "tools").glob("*.py")),
            *sorted((ROOT / "tests").glob("test_lta*.py")),
            *sorted((ROOT / "XTA").glob("lta*.py")),
            ROOT / "XTA" / "experimental_features.py",
        )
        forbidden = ("v19_lta_", "v1803", "YOLO_TTA_V1803", "M1_", '"m1"', "'m1'")
        offenders = []
        for path in paths:
            source = path.read_text(encoding="utf-8")
            for token in forbidden:
                if token in source:
                    offenders.append((str(path.relative_to(ROOT)), token))
        self.assertEqual(offenders, [])

    def test_sample_moniker_is_absent_from_package_and_tool_sources(self) -> None:
        import re

        sample_name = re.compile(r"(?<![A-Za-z0-9])M1(?:_|\b)")
        offenders = [
            str(path.relative_to(ROOT))
            for folder in (ROOT / "XTA", ROOT / "tools")
            for path in folder.glob("*.py")
            if sample_name.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual(offenders, [])

    def test_legacy_distribution_identity_is_absent_from_text_sources(self) -> None:
        forbidden = (
            "volume" + "-tta",
            "volume" + "_tta",
            "VOLUME" + "_TTA",
            "Volume" + " TTA",
        )
        text_suffixes = {".c", ".h", ".in", ".json", ".md", ".py", ".toml"}
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in text_suffixes:
                continue
            if ".git" in path.parts or "__pycache__" in path.parts:
                continue
            source = path.read_text(encoding="utf-8")
            for token in forbidden:
                with self.subTest(path=path.relative_to(ROOT), token=token):
                    self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
