#include "custom_kernel_work.h"

#include <cmath>
#include <stdexcept>

namespace mlx_perf {
namespace {

constexpr std::string_view MLX_CUSTOM_KERNEL_PREFIX = "custom_kernel_";

bool has_any_override(const KernelWorkDeclaration& declaration) {
  return declaration.has_bytes_read || declaration.has_bytes_written ||
         declaration.has_arithmetic_operations;
}

const KernelWorkDeclaration* find_matching_declaration(
    const std::string& captured_kernel_name,
    const std::vector<KernelWorkDeclaration>& declarations) {
  const KernelWorkDeclaration* prefix_match = nullptr;
  for (const KernelWorkDeclaration& declaration : declarations) {
    if (declaration.kernel_name == captured_kernel_name) {
      return &declaration;
    }
    if (prefix_match == nullptr &&
        matches_custom_kernel_name(captured_kernel_name, declaration.kernel_name)) {
      prefix_match = &declaration;
    }
  }
  return prefix_match;
}

bool resolve_declaration_for_node(const GraphNode& graph_node,
                                  const CustomKernelWorkTable& work_table,
                                  KernelWorkDeclaration& resolved_declaration) {
  if (work_table.lookup_callback != nullptr &&
      work_table.lookup_callback(graph_node, resolved_declaration, work_table.callback_payload)) {
    return true;
  }
  const KernelWorkDeclaration* table_match =
      find_matching_declaration(graph_node.kernel_name, work_table.declarations);
  if (table_match == nullptr) {
    return false;
  }
  resolved_declaration = *table_match;
  return true;
}

void apply_declaration_to_work(const KernelWorkDeclaration& declaration, NodeWork& node_work) {
  if (!has_any_override(declaration)) {
    return;
  }
  validate_kernel_work_declaration(declaration);
  if (declaration.has_bytes_read) {
    node_work.bytes_read = declaration.bytes_read;
    node_work.is_gathered = false;
    node_work.gathered_experts_total = 0;
    node_work.gathered_experts_used = 0;
    node_work.gathered_weight_bytes_all_experts = 0;
    node_work.gathered_index_array_id = 0;
  }
  if (declaration.has_bytes_written) {
    node_work.bytes_written = declaration.bytes_written;
  }
  if (declaration.has_arithmetic_operations) {
    node_work.is_arithmetic_counted = true;
    node_work.arithmetic_operations = declaration.arithmetic_operations;
  }
  node_work.work_source = WorkSource::caller_declared;
}

} // namespace

bool matches_custom_kernel_name(std::string_view captured_kernel_name,
                                std::string_view declared_kernel_name) {
  if (captured_kernel_name.empty() || declared_kernel_name.empty()) {
    return false;
  }
  if (captured_kernel_name == declared_kernel_name) {
    return true;
  }
  if (!captured_kernel_name.starts_with(MLX_CUSTOM_KERNEL_PREFIX)) {
    return false;
  }
  const std::string_view bare_suffix =
      captured_kernel_name.substr(MLX_CUSTOM_KERNEL_PREFIX.size());
  if (bare_suffix == declared_kernel_name) {
    return true;
  }
  // MLX appends template/type tokens separated by '_' after the author name.
  return bare_suffix.size() > declared_kernel_name.size() &&
         bare_suffix.starts_with(declared_kernel_name) &&
         bare_suffix[declared_kernel_name.size()] == '_';
}

void validate_kernel_work_declaration(const KernelWorkDeclaration& declaration) {
  if (declaration.has_arithmetic_operations &&
      (!std::isfinite(declaration.arithmetic_operations) ||
       declaration.arithmetic_operations < 0.0)) {
    throw std::invalid_argument(
        "custom kernel work declaration: arithmetic_operations must be finite and non-negative");
  }
}

void apply_custom_kernel_work(CapturedGraph& captured_graph,
                              const CustomKernelWorkTable& work_table) {
  if (work_table.is_empty()) {
    return;
  }
  for (GraphNode& graph_node : captured_graph.nodes) {
    if (!graph_node.has_primitive || graph_node.kernel_name.empty()) {
      continue;
    }
    KernelWorkDeclaration resolved_declaration;
    if (resolve_declaration_for_node(graph_node, work_table, resolved_declaration)) {
      apply_declaration_to_work(resolved_declaration, graph_node.work);
    }
  }
}

} // namespace mlx_perf
