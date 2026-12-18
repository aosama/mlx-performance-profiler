# Using it from Python

Profile and compare Python `mlx.core` functions without loading a second copy of MLX into the Python process.

Python's `mlx` wheel bundles its own `libmlx`. Loading `libmlx_perf` directly into the same Python process would link a second copy of MLX alongside the wheel's copy, which corrupts MLX's Metal device state. Instead, the optional `mlx_perf` Python package exports your function with `mlx.core.export_function` (`.mlxfn`) and its sample inputs (`.safetensors`), then runs the native `mlx_perf_profile_fn` binary out of process.

## Setup

1. Build the native `mlx_perf_profile_fn` binary against a tested MLX prefix (0.32.4, 0.32.5, or 0.33.0). If you are unsure which local prefixes match, run `mlx_perf_doctor`:

```sh
cmake -S . -B build -DMLX_PREFIX=/path/to/mlx/prefix
cmake --build build --target mlx_perf_profile_fn mlx_perf_doctor
./build/mlx_perf_doctor
```

2. Install the optional pure-Python wrapper from `python/`:

```sh
pip install -e ./python
```

The wrapper finds `mlx_perf_profile_fn` automatically in `build/`, `build/Release/`, or on `PATH`, or you can pass `profiler_binary="/path/to/mlx_perf_profile_fn"`.

## Profile a Python function

```python
import mlx.core as mx
import mlx_perf

x = mx.random.normal((1024, 1024))
w = mx.random.normal((1024, 1024))
mx.eval(x, w)

def matmul_relu(a, b):
    return mx.maximum(a @ b, 0)

result = mlx_perf.profile_function(
    matmul_relu,
    x,
    w,
    output_dir="profiles",
    file_base="matmul_relu",
    title="Matmul + ReLU",
)

print("HTML report:", result.html_path)
print("Median duration (us):", result.measurements["job"]["job_wall_us"]["median"])
```

Pass `compact_report=True` for multi-thousand-node models when you want a smaller single-file HTML report (the `.json` file still holds every node). Pass `keep_exported_files=True` to keep the `.mlxfn` and `.safetensors` files in `output_dir` for later CLI runs.

## Compare two Python implementations

```python
import mlx.core as mx
import mlx_perf

x = mx.random.normal((1024, 1024))
w = mx.random.normal((1024, 1024))
mx.eval(x, w)

def eager(a, b):
    return mx.maximum(a @ b, 0)

compiled = mx.compile(eager)

comparison = mlx_perf.compare_functions(
    eager,
    compiled,
    x,
    w,
    baseline_name="eager",
    candidate_name="compiled",
    output_dir="profiles",
    file_base="matmul_compare",
    title="Eager vs compiled",
)

print("HTML report:", comparison.html_path)
print("Verdict:", comparison.comparison["metrics"]["job_wall_us"]["verdict"])
```

`compare_functions` runs both exported graphs in paired, interleaved rounds and returns `ComparisonResult` with `html_path`, `json_path`, `baseline_html_path`, `candidate_html_path`, and the parsed `comparison` dictionary.

## Profile pre-exported `.mlxfn` files without Python `mlx`

If another process or language already exported `.mlxfn` and `.safetensors` files, call `profile_exported_file` or `compare_exported_files` (neither imports `mlx`), or run `mlx_perf_profile_fn` directly:

```sh
./build/mlx_perf_profile_fn profile \
  --fn model_step.mlxfn \
  --inputs model_step_inputs.safetensors \
  --out-dir profiles \
  --base model_step \
  --compact
```

```sh
./build/mlx_perf_profile_fn compare \
  --baseline-fn baseline.mlxfn --baseline-inputs inputs.safetensors --baseline-name baseline \
  --candidate-fn candidate.mlxfn --candidate-inputs inputs.safetensors --candidate-name candidate \
  --out-dir profiles \
  --base compare
```

The C API exposes the same entry points directly as `mlx_perf_profile_exported_function_to_report` and `mlx_perf_compare_exported_functions_to_report`; see the [C API reference](reference/c-api.md).
