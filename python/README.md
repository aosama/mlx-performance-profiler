# `mlx-perf` Python interface (optional)

Profile and compare `mlx.core` Python functions using `mlx-performance-profiler` without loading a second copy of MLX into the Python process.

## How it works

1. Build `mlx_perf_profile_fn` from the repository root (`cmake --build build --target mlx_perf_profile_fn`).
2. Install the optional Python wrapper (`pip install ./python`).
3. Call `mlx_perf.profile_function(...)` or `mlx_perf.compare_functions(...)`: your Python function is exported with `mlx.core.export_function`, profiled out of process by `mlx_perf_profile_fn`, and the HTML report plus parsed measurement JSON (including Plan Advisor and `EXPLAIN ANALYZE` logical plan) are returned directly to Python.

```python
import mlx.core as mx
import mlx_perf

def block(x, w):
    return mx.silu(x @ w)

x = mx.random.normal((16, 512))
w = mx.random.normal((512, 512))
mx.eval(x, w)

result = mlx_perf.profile_function(
    block,
    x,
    w,
    output_dir="reports",
    file_base="silu_block",
)
print("HTML report:", result.html_path)
print("Job wall (us):", result.measurements["job"]["job_wall_us"]["median"])
print(result.measurements["logical_plan"]["explain_text"])
```
