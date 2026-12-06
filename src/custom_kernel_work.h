#pragma once

// Custom kernel work: one concern only — let callers declare bytes read,
// bytes written and arithmetic operations for CustomKernel nodes (whose
// active sparse/indexed reads and floating-point work cannot be inferred
// from full input tensor sizes alone), and apply those declarations to a
// captured graph before roofline judgement.

#include "graph_model.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mlx_perf {

struct KernelWorkDeclaration {
  // Matches either the exact captured GraphNode::kernel_name (e.g.
  // "custom_kernel_my_gemm_float_float") or the bare author name after
  // "custom_kernel_" (e.g. "my_gemm").
  std::string kernel_name;
  bool has_bytes_read = false;
  std::uint64_t bytes_read = 0;
  bool has_bytes_written = false;
  std::uint64_t bytes_written = 0;
  bool has_arithmetic_operations = false;
  double arithmetic_operations = 0.0;
};

// Optional callback for callers whose custom kernel runs at several shapes in
// one graph. Returns true when it populated `declaration_out`; false falls
// back to static declarations or profiler-inferred work.
using KernelWorkLookupFn = bool (*)(const GraphNode& graph_node,
                                    KernelWorkDeclaration& declaration_out,
                                    void* callback_payload);

struct CustomKernelWorkTable {
  std::vector<KernelWorkDeclaration> declarations;
  KernelWorkLookupFn lookup_callback = nullptr;
  void* callback_payload = nullptr;

  bool is_empty() const { return declarations.empty() && lookup_callback == nullptr; }
};

// True when `declared_kernel_name` names the captured `CustomKernel`'s
// `captured_kernel_name` (exact match, or bare author name following MLX's
// "custom_kernel_" prefix).
bool matches_custom_kernel_name(std::string_view captured_kernel_name,
                                std::string_view declared_kernel_name);

// Throws std::invalid_argument when `has_arithmetic_operations` carries a
// negative or non-finite count.
void validate_kernel_work_declaration(const KernelWorkDeclaration& declaration);

// Overrides `work` on matching CustomKernel nodes in `captured_graph`,
// marking each overridden node's `work_source` as `caller_declared`.
void apply_custom_kernel_work(CapturedGraph& captured_graph,
                              const CustomKernelWorkTable& work_table);

} // namespace mlx_perf
