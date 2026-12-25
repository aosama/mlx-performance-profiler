#pragma once

// Wait call-site symbolizer: one concern only — capture and symbolize the
// first caller frame outside the profiler, GPU driver hooks, and MLX's
// evaluation internals when a blocking wait occurs during an observed run
// (#125). Never called on judged timing rounds.

#include <string>
#include <vector>

namespace mlx_perf {

struct ResolvedStackFrame {
  std::string symbol_name;
  std::string module_basename;
  unsigned long symbol_offset_bytes = 0;
};

// Pure frame selector: returns a portable, path-free display label for the
// first caller frame outside mlx_perf, Metal/CUDA driver layers, and MLX's
// internal eval dispatchers, or falls back to the outermost MLX entry frame
// when all higher frames are stripped.
std::string select_caller_symbol_from_frames(const std::vector<ResolvedStackFrame>& frames);

// Strips any leading directory prefix from a dynamic linker path so workstation
// paths never appear in reports or JSON records.
std::string extract_module_basename(const std::string& raw_module_path);

// Demangles a C++ Itanium ABI symbol when possible and truncates excessively
// long template expansions so call-site tables stay readable.
std::string normalize_demangled_symbol(const std::string& raw_symbol_name);

// Captures the calling thread's stack and resolves the blocking wait's caller
// symbol, memoizing `dladdr` + demangling by program counter.
std::string capture_wait_caller_symbol();

} // namespace mlx_perf
