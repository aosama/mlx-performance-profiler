"""Unit and component tests for the optional Python `mlx_perf` wrapper (#97)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

import mlx_perf  # noqa: E402


class FakeMlxCore:
    """Minimal stand-in for `mlx.core` verifying export_function and save_safetensors."""

    def __init__(self) -> None:
        self.exported_calls: list[tuple[str, tuple, dict]] = []
        self.saved_bundles: list[tuple[str, dict]] = []

    def export_function(self, path: str, fn, *args, **kwargs) -> None:
        self.exported_calls.append((path, args, kwargs))
        Path(path).write_bytes(b"fake-mlxfn")

    def save_safetensors(self, path: str, tensors: dict) -> None:
        self.saved_bundles.append((path, dict(tensors)))
        Path(path).write_bytes(b"fake-safetensors")


class TestMlxPerfPython(unittest.TestCase):
    # --- positive ---

    def test_should_export_function_invoke_cli_and_parse_measurement_json(self) -> None:
        fake_mx = FakeMlxCore()
        recorded_commands: list[list[str]] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            fake_binary = temp_root / "mlx_perf_profile_fn"
            fake_binary.write_text("#!/bin/sh\n", encoding="utf-8")
            output_dir = temp_root / "reports"

            def fake_subprocess_run(command, **kwargs):
                recorded_commands.append(list(command))
                out_idx = command.index("--out-dir") + 1
                base_idx = command.index("--base") + 1
                out_path = Path(command[out_idx])
                base_name = command[base_idx]
                (out_path / f"{base_name}.html").write_text("<html>report</html>", encoding="utf-8")
                (out_path / f"{base_name}.dot").write_text("digraph {}", encoding="utf-8")
                (out_path / f"{base_name}.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 2,
                            "variant_name": "py_variant",
                            "job": {"job_wall_us": {"median": 42.5}},
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

            with mock.patch("mlx_perf.runner.subprocess.run", side_effect=fake_subprocess_run):
                result = mlx_perf.profile_function(
                    lambda x, bias=None: x,
                    "tensor_a",
                    keyword_args={"bias": "tensor_bias"},
                    output_dir=output_dir,
                    file_base="demo",
                    variant_name="py_variant",
                    title="Demo Profile",
                    compact_report=True,
                    profiler_binary=fake_binary,
                    mlx_module=fake_mx,
                )

            self.assertEqual(result.html_path, output_dir / "demo.html")
            self.assertEqual(result.json_path, output_dir / "demo.json")
            self.assertEqual(result.measurements["job"]["job_wall_us"]["median"], 42.5)
            self.assertEqual(len(fake_mx.saved_bundles), 1)
            saved_keys = set(fake_mx.saved_bundles[0][1].keys())
            self.assertEqual(saved_keys, {"arg_0", "kw_bias"})
            self.assertIn("--compact", recorded_commands[0])
            self.assertIn("--inputs", recorded_commands[0])
            # Staging directory cleaned up when keep_exported_files=False.
            self.assertFalse(Path(fake_mx.exported_calls[0][0]).exists())

    def test_should_compare_two_functions_and_parse_comparison_record(self) -> None:
        fake_mx = FakeMlxCore()
        recorded_commands: list[list[str]] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            fake_binary = temp_root / "mlx_perf_profile_fn"
            fake_binary.write_text("#!/bin/sh\n", encoding="utf-8")
            output_dir = temp_root / "cmp_reports"

            def fake_subprocess_run(command, **kwargs):
                recorded_commands.append(list(command))
                out_path = Path(command[command.index("--out-dir") + 1])
                base_name = command[command.index("--base") + 1]
                (out_path / f"{base_name}.html").write_text("<html>cmp</html>", encoding="utf-8")
                (out_path / f"{base_name}_slow.html").write_text("<html>slow</html>", encoding="utf-8")
                (out_path / f"{base_name}_fast.html").write_text("<html>fast</html>", encoding="utf-8")
                (out_path / f"{base_name}.json").write_text(
                    json.dumps({"kind": "comparison", "comparison_kind": "different_work"}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

            with mock.patch("mlx_perf.runner.subprocess.run", side_effect=fake_subprocess_run):
                result = mlx_perf.compare_functions(
                    lambda x: x,
                    lambda x: x,
                    "tensor_x",
                    baseline_name="slow",
                    candidate_name="fast",
                    output_dir=output_dir,
                    file_base="pair",
                    allow_different_outputs=True,
                    keep_exported_files=True,
                    profiler_binary=fake_binary,
                    mlx_module=fake_mx,
                )

            self.assertEqual(result.comparison["comparison_kind"], "different_work")
            self.assertEqual(result.baseline_html_path, output_dir / "pair_slow.html")
            self.assertEqual(result.candidate_html_path, output_dir / "pair_fast.html")
            self.assertIn("--allow-different-outputs", recorded_commands[0])
            self.assertTrue((output_dir / "pair_slow.mlxfn").is_file())
            self.assertTrue((output_dir / "pair_fast.mlxfn").is_file())

    # --- edge / boundary ---

    def test_should_omit_inputs_flag_for_zero_argument_function(self) -> None:
        fake_mx = FakeMlxCore()
        recorded_commands: list[list[str]] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            fake_binary = temp_root / "mlx_perf_profile_fn"
            fake_binary.write_text("#!/bin/sh\n", encoding="utf-8")

            def fake_subprocess_run(command, **kwargs):
                recorded_commands.append(list(command))
                out_path = Path(command[command.index("--out-dir") + 1])
                base_name = command[command.index("--base") + 1]
                (out_path / f"{base_name}.json").write_text("{}", encoding="utf-8")
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

            with mock.patch("mlx_perf.runner.subprocess.run", side_effect=fake_subprocess_run):
                mlx_perf.profile_function(
                    lambda: None,
                    output_dir=temp_root,
                    file_base="zero",
                    profiler_binary=fake_binary,
                    mlx_module=fake_mx,
                )

            self.assertEqual(fake_mx.saved_bundles, [])
            self.assertNotIn("--inputs", recorded_commands[0])

    # --- negative ---

    def test_should_raise_clear_errors_for_missing_binary_and_cli_failure(self) -> None:
        with self.assertRaises(FileNotFoundError):
            mlx_perf.find_profiler_binary("/no/such/mlx_perf_profile_fn")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            fake_binary = temp_root / "mlx_perf_profile_fn"
            fake_binary.write_text("#!/bin/sh\n", encoding="utf-8")
            with mock.patch(
                "mlx_perf.runner.subprocess.run",
                return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="bad mlxfn"),
            ):
                with self.assertRaisesRegex(RuntimeError, "bad mlxfn"):
                    mlx_perf.profile_exported_file(
                        temp_root / "bad.mlxfn",
                        output_dir=temp_root,
                        profiler_binary=fake_binary,
                    )

    def test_should_verify_real_cli_help_when_built(self) -> None:
        built_binary = REPO_ROOT / "build" / "mlx_perf_profile_fn"
        if not built_binary.is_file():
            self.skipTest("mlx_perf_profile_fn not built in default build directory")
        completed = subprocess.run(
            [str(built_binary), "--help"], check=False, capture_output=True, text=True
        )
        self.assertEqual(completed.returncode, 0)
        self.assertIn("mlx_perf_profile_fn profile", completed.stderr)
        self.assertIn("mlx_perf_profile_fn compare", completed.stderr)


if __name__ == "__main__":
    unittest.main()
