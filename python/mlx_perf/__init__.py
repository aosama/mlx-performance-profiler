"""Optional Python interface for mlx-performance-profiler (#97).

Profiles and compares ``mlx.core`` functions out of process by exporting them
with ``mlx.core.export_function`` and invoking ``mlx_perf_profile_fn`` so the
Python process never loads a second copy of MLX.
"""

from .runner import (
    ComparisonResult,
    ProfileResult,
    compare_exported_files,
    compare_functions,
    find_profiler_binary,
    profile_exported_file,
    profile_function,
)

__all__ = [
    "ComparisonResult",
    "ProfileResult",
    "compare_exported_files",
    "compare_functions",
    "find_profiler_binary",
    "profile_exported_file",
    "profile_function",
]
