#include "c_api_graph_bridge.h"

#include "graph_model.h"
#include "mlx_c_interop.h"

#include <stdexcept>
#include <string>

namespace mlx_perf {
namespace {

KernelWorkDeclaration convert_c_work_declaration(
    const mlx_perf_kernel_work_declaration& c_declaration,
    bool requires_name,
    const char* entry_point_name) {
  KernelWorkDeclaration declaration;
  if (c_declaration.kernel_name != nullptr) {
    declaration.kernel_name = c_declaration.kernel_name;
  }
  if (requires_name && declaration.kernel_name.empty()) {
    throw std::invalid_argument(std::string(entry_point_name) +
                                ": empty kernel_name in work declaration");
  }
  declaration.has_bytes_read = c_declaration.has_bytes_read != 0;
  declaration.bytes_read = c_declaration.bytes_read;
  declaration.has_bytes_written = c_declaration.has_bytes_written != 0;
  declaration.bytes_written = c_declaration.bytes_written;
  declaration.has_arithmetic_operations = c_declaration.has_arithmetic_operations != 0;
  declaration.arithmetic_operations = c_declaration.arithmetic_operations;
  validate_kernel_work_declaration(declaration);
  return declaration;
}

bool invoke_c_kernel_work_callback(const GraphNode& graph_node,
                                   KernelWorkDeclaration& declaration_out,
                                   void* bridge_payload) {
  const auto* bridge = static_cast<const CKernelWorkCallbackBridge*>(bridge_payload);
  mlx_perf_kernel_work_declaration c_declaration{};
  const int* shape_dimensions_ptr =
      graph_node.shape_dimensions.empty() ? nullptr : graph_node.shape_dimensions.data();
  const int is_provided = bridge->callback(graph_node.kernel_name.c_str(), shape_dimensions_ptr,
                                           graph_node.shape_dimensions.size(),
                                           &c_declaration, bridge->payload);
  if (is_provided == 0) {
    return false;
  }
  declaration_out = convert_c_work_declaration(c_declaration, false, "kernel_work_callback");
  return true;
}

} // namespace

void require_graph_builder(mlx_perf_build_graph_fn build_graph,
                           mlx_perf_build_graph_for_round_fn build_graph_for_round,
                           const char* entry_point_name) {
  if (build_graph == nullptr && build_graph_for_round == nullptr) {
    throw std::invalid_argument(std::string(entry_point_name) + ": null argument");
  }
}

CallbackGraphFactory::CallbackGraphFactory(
    mlx_perf_build_graph_fn build_graph,
    void* builder_payload,
    mlx_perf_build_graph_for_round_fn build_graph_for_round)
    : build_graph_(build_graph),
      build_graph_for_round_(build_graph_for_round),
      builder_payload_(builder_payload) {}

std::vector<mlx::core::array> CallbackGraphFactory::build_fresh_graph() const {
  return build_with_round_index(-1);
}

std::vector<mlx::core::array> CallbackGraphFactory::build_fresh_graph_for_round(
    int round_index) const {
  return build_with_round_index(round_index);
}

std::vector<mlx::core::array> CallbackGraphFactory::build_with_round_index(int round_index) const {
  if (build_graph_for_round_ == nullptr && build_graph_ == nullptr) {
    throw std::invalid_argument("build_graph callback is null");
  }
  mlx_vector_array fresh_outputs = mlx_vector_array_new();
  const int callback_status = build_graph_for_round_ != nullptr
      ? build_graph_for_round_(fresh_outputs, round_index, builder_payload_)
      : build_graph_(fresh_outputs, builder_payload_);
  if (callback_status != 0) {
    mlx_vector_array_free(fresh_outputs);
    throw std::runtime_error("build_graph callback returned " + std::to_string(callback_status));
  }
  std::vector<mlx::core::array> output_nodes;
  try {
    output_nodes = read_mlx_c_vector(fresh_outputs);
  } catch (...) {
    mlx_vector_array_free(fresh_outputs);
    throw;
  }
  mlx_vector_array_free(fresh_outputs);
  if (output_nodes.empty()) {
    throw std::runtime_error("build_graph callback produced no outputs");
  }
  return output_nodes;
}

CustomKernelWorkTable build_custom_kernel_work_table(
    const mlx_perf_kernel_work_declaration* declarations,
    std::size_t declaration_count,
    mlx_perf_kernel_work_fn callback,
    void* callback_payload,
    CKernelWorkCallbackBridge& callback_bridge,
    const char* entry_point_name) {
  CustomKernelWorkTable work_table;
  if (declaration_count > 0 && declarations == nullptr) {
    throw std::invalid_argument(std::string(entry_point_name) +
                                ": null kernel_work_declarations");
  }
  for (std::size_t declaration_index = 0; declaration_index < declaration_count;
       ++declaration_index) {
    work_table.declarations.push_back(
        convert_c_work_declaration(declarations[declaration_index], true, entry_point_name));
  }
  if (callback != nullptr) {
    callback_bridge = {callback, callback_payload};
    work_table.lookup_callback = invoke_c_kernel_work_callback;
    work_table.callback_payload = &callback_bridge;
  }
  return work_table;
}

} // namespace mlx_perf
