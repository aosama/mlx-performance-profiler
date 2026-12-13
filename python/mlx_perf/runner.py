"""Out-of-process runner for profiling MLX Python functions via `.mlxfn` export."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, Mapping, Optional, Sequence


@dataclass(frozen=True)
class ProfileResult:
    """Artifacts and parsed measurement document from one profiling run."""

    html_path: Path
    json_path: Path
    dot_path: Path
    measurements: Dict[str, Any]


@dataclass(frozen=True)
class ComparisonResult:
    """Artifacts and parsed comparison record from a paired comparison run."""

    html_path: Path
    json_path: Path
    baseline_html_path: Path
    candidate_html_path: Path
    comparison: Dict[str, Any]


def find_profiler_binary(profiler_binary: Optional[str | Path] = None) -> Path:
    """Locates `mlx_perf_profile_fn` from an explicit path, repo build dir, or PATH."""
    if profiler_binary is not None:
        explicit_path = Path(profiler_binary)
        if explicit_path.is_file():
            return explicit_path
        raise FileNotFoundError(
            f"mlx_perf_profile_fn binary not found at explicit path: {explicit_path}"
        )

    repo_root = Path(__file__).resolve().parents[2]
    for candidate_path in (
        repo_root / "build" / "mlx_perf_profile_fn",
        repo_root / "build" / "Release" / "mlx_perf_profile_fn",
    ):
        if candidate_path.is_file():
            return candidate_path

    on_path = shutil.which("mlx_perf_profile_fn")
    if on_path is not None:
        return Path(on_path)

    raise FileNotFoundError(
        "Could not locate `mlx_perf_profile_fn`. Build the CMake tools target "
        "(`cmake --build build --target mlx_perf_profile_fn`) or pass `profiler_binary=...`."
    )


def _import_mlx_core(mlx_module: Any = None) -> Any:
    if mlx_module is not None:
        return mlx_module
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except ImportError as import_error:
        raise ImportError(
            "Profiling Python callables requires `mlx` (`pip install mlx`). "
            "To profile an already-exported `.mlxfn` file without `mlx`, call "
            "`profile_exported_file()` or `compare_exported_files()`."
        ) from import_error
    return mx


def _export_callable_and_inputs(
    mlx_module: Any,
    target_function: Callable[..., Any],
    positional_args: Sequence[Any],
    keyword_args: Mapping[str, Any],
    export_directory: Path,
    stem: str,
) -> tuple[Path, Optional[Path]]:
    mlxfn_path = export_directory / f"{stem}.mlxfn"
    mlx_module.export_function(str(mlxfn_path), target_function, *positional_args, **keyword_args)

    tensor_bundle: Dict[str, Any] = {}
    for arg_index, arg_value in enumerate(positional_args):
        tensor_bundle[f"arg_{arg_index}"] = arg_value
    for keyword_name, keyword_value in keyword_args.items():
        tensor_bundle[f"kw_{keyword_name}"] = keyword_value

    if not tensor_bundle:
        return mlxfn_path, None

    inputs_path = export_directory / f"{stem}_inputs.safetensors"
    mlx_module.save_safetensors(str(inputs_path), tensor_bundle)
    return mlxfn_path, inputs_path


def _run_cli(command_args: Sequence[str]) -> None:
    completed = subprocess.run(
        list(command_args),
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        error_detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            f"mlx_perf_profile_fn failed (exit {completed.returncode}): {error_detail}"
        )


def profile_exported_file(
    mlxfn_path: str | Path,
    inputs_safetensors_path: Optional[str | Path] = None,
    *,
    output_dir: str | Path = ".",
    file_base: str = "profile",
    variant_name: str = "python",
    title: str = "MLX Python profile",
    compact_report: bool = False,
    quiet: bool = True,
    profiler_binary: Optional[str | Path] = None,
) -> ProfileResult:
    """Profiles an already-exported `.mlxfn` file out of process."""
    binary_path = find_profiler_binary(profiler_binary)
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    command = [
        str(binary_path),
        "profile",
        "--fn",
        str(mlxfn_path),
        "--out-dir",
        str(output_directory),
        "--base",
        file_base,
        "--variant",
        variant_name,
        "--title",
        title,
    ]
    if inputs_safetensors_path is not None:
        command.extend(["--inputs", str(inputs_safetensors_path)])
    if compact_report:
        command.append("--compact")
    if quiet:
        command.append("--quiet")

    _run_cli(command)
    json_path = output_directory / f"{file_base}.json"
    html_path = output_directory / f"{file_base}.html"
    dot_path = output_directory / f"{file_base}.dot"
    measurements = json.loads(json_path.read_text(encoding="utf-8"))
    return ProfileResult(
        html_path=html_path,
        json_path=json_path,
        dot_path=dot_path,
        measurements=measurements,
    )


def compare_exported_files(
    baseline_mlxfn_path: str | Path,
    candidate_mlxfn_path: str | Path,
    *,
    baseline_inputs_path: Optional[str | Path] = None,
    candidate_inputs_path: Optional[str | Path] = None,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
    output_dir: str | Path = ".",
    file_base: str = "compare",
    title: str = "MLX Python comparison",
    allow_different_outputs: bool = False,
    compact_report: bool = False,
    quiet: bool = True,
    profiler_binary: Optional[str | Path] = None,
) -> ComparisonResult:
    """Compares two already-exported `.mlxfn` files in paired interleaved rounds."""
    binary_path = find_profiler_binary(profiler_binary)
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    command = [
        str(binary_path),
        "compare",
        "--baseline-fn",
        str(baseline_mlxfn_path),
        "--baseline-name",
        baseline_name,
        "--candidate-fn",
        str(candidate_mlxfn_path),
        "--candidate-name",
        candidate_name,
        "--out-dir",
        str(output_directory),
        "--base",
        file_base,
        "--title",
        title,
    ]
    if baseline_inputs_path is not None:
        command.extend(["--baseline-inputs", str(baseline_inputs_path)])
    if candidate_inputs_path is not None:
        command.extend(["--candidate-inputs", str(candidate_inputs_path)])
    if allow_different_outputs:
        command.append("--allow-different-outputs")
    if compact_report:
        command.append("--compact")
    if quiet:
        command.append("--quiet")

    _run_cli(command)
    json_path = output_directory / f"{file_base}.json"
    html_path = output_directory / f"{file_base}.html"
    comparison = json.loads(json_path.read_text(encoding="utf-8"))
    return ComparisonResult(
        html_path=html_path,
        json_path=json_path,
        baseline_html_path=output_directory / f"{file_base}_{baseline_name}.html",
        candidate_html_path=output_directory / f"{file_base}_{candidate_name}.html",
        comparison=comparison,
    )


def profile_function(
    target_function: Callable[..., Any],
    *positional_args: Any,
    keyword_args: Optional[Mapping[str, Any]] = None,
    output_dir: str | Path = ".",
    file_base: str = "profile",
    variant_name: str = "python",
    title: str = "MLX Python profile",
    compact_report: bool = False,
    quiet: bool = True,
    profiler_binary: Optional[str | Path] = None,
    keep_exported_files: bool = False,
    mlx_module: Any = None,
) -> ProfileResult:
    """Exports an `mlx.core` Python function and profiles it out of process."""
    mx = _import_mlx_core(mlx_module)
    kwargs_dict = dict(keyword_args or {})
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    if keep_exported_files:
        mlxfn_path, inputs_path = _export_callable_and_inputs(
            mx, target_function, positional_args, kwargs_dict, output_directory, file_base
        )
        return profile_exported_file(
            mlxfn_path,
            inputs_path,
            output_dir=output_directory,
            file_base=file_base,
            variant_name=variant_name,
            title=title,
            compact_report=compact_report,
            quiet=quiet,
            profiler_binary=profiler_binary,
        )

    with tempfile.TemporaryDirectory(prefix="mlx_perf_export_") as staging_dir:
        mlxfn_path, inputs_path = _export_callable_and_inputs(
            mx, target_function, positional_args, kwargs_dict, Path(staging_dir), file_base
        )
        return profile_exported_file(
            mlxfn_path,
            inputs_path,
            output_dir=output_directory,
            file_base=file_base,
            variant_name=variant_name,
            title=title,
            compact_report=compact_report,
            quiet=quiet,
            profiler_binary=profiler_binary,
        )


def compare_functions(
    baseline_function: Callable[..., Any],
    candidate_function: Callable[..., Any],
    *positional_args: Any,
    keyword_args: Optional[Mapping[str, Any]] = None,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
    output_dir: str | Path = ".",
    file_base: str = "compare",
    title: str = "MLX Python comparison",
    allow_different_outputs: bool = False,
    compact_report: bool = False,
    quiet: bool = True,
    profiler_binary: Optional[str | Path] = None,
    keep_exported_files: bool = False,
    mlx_module: Any = None,
) -> ComparisonResult:
    """Exports two `mlx.core` Python functions and compares them in paired rounds."""
    mx = _import_mlx_core(mlx_module)
    kwargs_dict = dict(keyword_args or {})
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    def _run_in(export_directory: Path) -> ComparisonResult:
        baseline_fn, baseline_inputs = _export_callable_and_inputs(
            mx, baseline_function, positional_args, kwargs_dict, export_directory,
            f"{file_base}_{baseline_name}",
        )
        candidate_fn, candidate_inputs = _export_callable_and_inputs(
            mx, candidate_function, positional_args, kwargs_dict, export_directory,
            f"{file_base}_{candidate_name}",
        )
        return compare_exported_files(
            baseline_fn,
            candidate_fn,
            baseline_inputs_path=baseline_inputs,
            candidate_inputs_path=candidate_inputs,
            baseline_name=baseline_name,
            candidate_name=candidate_name,
            output_dir=output_directory,
            file_base=file_base,
            title=title,
            allow_different_outputs=allow_different_outputs,
            compact_report=compact_report,
            quiet=quiet,
            profiler_binary=profiler_binary,
        )

    if keep_exported_files:
        return _run_in(output_directory)

    with tempfile.TemporaryDirectory(prefix="mlx_perf_compare_") as staging_dir:
        return _run_in(Path(staging_dir))
