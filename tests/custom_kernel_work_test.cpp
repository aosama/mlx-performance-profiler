// Unit and GPU integration tests for custom_kernel_work (#65): matching
// custom kernel names, applying caller-declared bytes and arithmetic via table
// or callback, verifying JSON and HTML roofline attribution, and rejecting
// invalid declarations.

#include "custom_kernel_fixture.h"
#include "custom_kernel_work.h"
#include "json_value.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "measurement_session.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "report_work_limits_section.h"
#include "report_writer.h"
#include "test_harness.h"

#include "mlx/mlx.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;
using mlx::core::array;
using mlx::core::Stream;

CapturedGraph synthetic_custom_kernel_graph(const std::string& kernel_name,
                                            std::vector<int> shape_dimensions,
                                            std::uint64_t inferred_read,
                                            std::uint64_t inferred_written) {
  CapturedGraph captured_graph;
  GraphNode custom_node{.handle = mlx::core::array(0.0f)};
  custom_node.label = "A";
  custom_node.op_name = "CustomKernel";
  custom_node.kernel_name = kernel_name;
  custom_node.has_primitive = true;
  custom_node.shape_dimensions = std::move(shape_dimensions);
  custom_node.work.bytes_read = inferred_read;
  custom_node.work.bytes_written = inferred_written;
  captured_graph.nodes.push_back(std::move(custom_node));
  captured_graph.topological.push_back(0);
  return captured_graph;
}

class CustomDoublingJob final : public GraphFactory {
 public:
  CustomDoublingJob(const Stream& job_stream, array input_values)
      : job_stream_(job_stream),
        input_values_(std::move(input_values)),
        doubling_kernel_(custom_kernel_fixture::make_doubling_kernel("roofline_double")) {}

  std::vector<array> build_fresh_graph() const override {
    const int element_count = static_cast<int>(input_values_.size());
    return doubling_kernel_(
        {input_values_}, {{element_count}}, {mlx::core::float32},
        {element_count, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, job_stream_);
  }

 private:
  Stream job_stream_;
  array input_values_;
  mlx::core::fast::CustomKernelFunction doubling_kernel_;
};

// --- positive ---

void should_match_exact_and_bare_custom_kernel_names() {
  EXPECT_TRUE(matches_custom_kernel_name("custom_kernel_my_gemm_float_float",
                                         "custom_kernel_my_gemm_float_float"));
  EXPECT_TRUE(matches_custom_kernel_name("custom_kernel_my_gemm_float_float", "my_gemm"));
  EXPECT_TRUE(matches_custom_kernel_name("custom_kernel_my_gemm", "my_gemm"));
}

void should_apply_table_overrides_and_mark_work_source_caller_declared() {
  CapturedGraph captured_graph =
      synthetic_custom_kernel_graph("custom_kernel_sparse_gemm_bfloat16", {1, 128}, 10'000'000, 256);
  CustomKernelWorkTable work_table;
  work_table.declarations.push_back(
      {"sparse_gemm", true, 500'000, false, 0, true, 2.5e9});
  apply_custom_kernel_work(captured_graph, work_table);
  const NodeWork& node_work = captured_graph.nodes[0].work;
  EXPECT_TRUE(node_work.bytes_read == 500'000);
  EXPECT_TRUE(node_work.bytes_written == 256);  // omitted -> kept inferred
  EXPECT_TRUE(node_work.is_arithmetic_counted);
  EXPECT_TRUE(node_work.arithmetic_operations == 2.5e9);
  EXPECT_TRUE(node_work.work_source == WorkSource::caller_declared);
}

void should_invoke_callback_per_node_shape_for_repeated_custom_kernels() {
  CapturedGraph captured_graph;
  for (const int rows : {4, 16}) {
    GraphNode node{.handle = mlx::core::array(0.0f)};
    node.op_name = "CustomKernel";
    node.kernel_name = "custom_kernel_tiled_qmm_float";
    node.has_primitive = true;
    node.shape_dimensions = {rows, 128};
    node.work.bytes_read = 1'000;
    node.work.bytes_written = 500;
    captured_graph.nodes.push_back(std::move(node));
  }
  auto lookup_by_rows = [](const GraphNode& graph_node, KernelWorkDeclaration& declaration_out,
                           void*) -> bool {
    if (!matches_custom_kernel_name(graph_node.kernel_name, "tiled_qmm") ||
        graph_node.shape_dimensions.empty()) {
      return false;
    }
    const double rows = static_cast<double>(graph_node.shape_dimensions[0]);
    declaration_out.has_arithmetic_operations = true;
    declaration_out.arithmetic_operations = rows * 1e6;
    return true;
  };
  CustomKernelWorkTable work_table;
  work_table.lookup_callback = lookup_by_rows;
  apply_custom_kernel_work(captured_graph, work_table);
  EXPECT_TRUE(captured_graph.nodes[0].work.arithmetic_operations == 4e6);
  EXPECT_TRUE(captured_graph.nodes[1].work.arithmetic_operations == 16e6);
  EXPECT_TRUE(captured_graph.nodes[0].work.work_source == WorkSource::caller_declared);
  EXPECT_TRUE(captured_graph.nodes[1].work.work_source == WorkSource::caller_declared);
}

void should_attribute_a_real_custom_kernel_in_json_and_html_reports() {
  const Stream job_stream = mlx::core::new_stream(mlx::core::Device::gpu);
  array input_values = mlx::core::ones({262144}, mlx::core::float32, job_stream);
  input_values.eval();
  const CustomDoublingJob job_factory(job_stream, input_values);
  TimelineOptions timeline_options;
  timeline_options.custom_kernel_work.declarations.push_back(
      {"roofline_double", true, 65'536, false, 0, true, 5e11});
  const VariantMeasurement measurement = measure_variant(
      "declared_custom", job_factory, {{job_stream.index, job_stream}}, nullptr, timeline_options);
  const JsonValue document = parse_json(write_json(build_measurement_document(measurement)));
  bool found_declared_node = false;
  for (const JsonValue& node_record : document.at("nodes").as_array()) {
    if (node_record.at("op_name").as_string() == "CustomKernel") {
      found_declared_node = true;
      const JsonValue& work_json = node_record.at("data_and_arithmetic");
      EXPECT_TRUE(!work_json.is_null());
      EXPECT_TRUE(work_json.at("work_source").as_string() == "caller_declared");
      EXPECT_TRUE(work_json.at("bytes_read").as_number() == 65'536);
      EXPECT_TRUE(work_json.at("arithmetic_operations").as_number() == 5e11);
      EXPECT_TRUE(!work_json.at("arithmetic_at_ceiling_us").is_null());
      EXPECT_TRUE(!work_json.at("arithmetic_share").is_null());
      EXPECT_TRUE(!work_json.at("limited_by").is_null());
    }
  }
  EXPECT_TRUE(found_declared_node);
  const ReportInputs report_inputs{"Custom roofline", measurement.timeline_graph,
                                   measurement.gpu_timeline, measurement.serial_telemetry,
                                   measurement.job_totals, measurement.machine_ceilings};
  const std::string work_html = render_work_limits_section(report_inputs);
  EXPECT_TRUE(work_html.find("(declared)") != std::string::npos);
  EXPECT_TRUE(work_html.find("limit-arithmetic") != std::string::npos);
}

// --- edge / boundary ---

void should_not_match_another_kernel_that_only_shares_a_prefix() {
  EXPECT_TRUE(!matches_custom_kernel_name("custom_kernel_gemm2_float", "gemm"));
  EXPECT_TRUE(!matches_custom_kernel_name("", "gemm"));
  EXPECT_TRUE(!matches_custom_kernel_name("custom_kernel_gemm", ""));
}

void should_leave_inferred_work_untouched_when_declaration_has_no_override_flags() {
  CapturedGraph captured_graph =
      synthetic_custom_kernel_graph("custom_kernel_noop_float", {64}, 256, 256);
  CustomKernelWorkTable work_table;
  work_table.declarations.push_back({"noop", false, 0, false, 0, false, 0.0});
  apply_custom_kernel_work(captured_graph, work_table);
  EXPECT_TRUE(captured_graph.nodes[0].work.work_source == WorkSource::inferred);
  EXPECT_TRUE(captured_graph.nodes[0].work.bytes_read == 256);
}

// --- negative ---

void should_never_override_builtin_primitives_with_empty_kernel_name() {
  CapturedGraph captured_graph = synthetic_custom_kernel_graph("", {64}, 256, 256);
  captured_graph.nodes[0].op_name = "Matmul";
  CustomKernelWorkTable work_table;
  work_table.declarations.push_back({"Matmul", true, 1, true, 1, true, 1.0});
  apply_custom_kernel_work(captured_graph, work_table);
  EXPECT_TRUE(captured_graph.nodes[0].work.work_source == WorkSource::inferred);
  EXPECT_TRUE(captured_graph.nodes[0].work.bytes_read == 256);
}

void should_reject_negative_or_non_finite_arithmetic_operations() {
  for (const double bad_ops : {-1.0, std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity()}) {
    bool has_thrown = false;
    try {
      validate_kernel_work_declaration({"bad", false, 0, false, 0, true, bad_ops});
    } catch (const std::invalid_argument&) {
      has_thrown = true;
    }
    EXPECT_TRUE(has_thrown);
  }
}

int build_dummy_graph(mlx_vector_array, void*) { return 0; }

void should_reject_invalid_c_api_profile_options() {
  mlx_perf_profile_options null_decls{};
  null_decls.struct_size = sizeof(mlx_perf_profile_options);
  null_decls.kernel_work_declarations = nullptr;
  null_decls.kernel_work_declaration_count = 1;
  EXPECT_TRUE(mlx_perf_profile_to_measurements_with_options(
                  build_dummy_graph, nullptr, "v", ".", "x", &null_decls, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("null kernel_work_declarations") !=
              std::string::npos);

  mlx_perf_kernel_work_declaration empty_name{"", 1, 64, 0, 0, 0, 0.0};
  mlx_perf_profile_options bad_name{};
  bad_name.struct_size = sizeof(mlx_perf_profile_options);
  bad_name.kernel_work_declarations = &empty_name;
  bad_name.kernel_work_declaration_count = 1;
  EXPECT_TRUE(mlx_perf_profile_to_measurements_with_options(
                  build_dummy_graph, nullptr, "v", ".", "x", &bad_name, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("empty kernel_name in work declaration") !=
              std::string::npos);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_match_exact_and_bare_custom_kernel_names),
      TEST_CASE(should_apply_table_overrides_and_mark_work_source_caller_declared),
      TEST_CASE(should_invoke_callback_per_node_shape_for_repeated_custom_kernels),
      TEST_CASE(should_attribute_a_real_custom_kernel_in_json_and_html_reports),
      TEST_CASE(should_not_match_another_kernel_that_only_shares_a_prefix),
      TEST_CASE(should_leave_inferred_work_untouched_when_declaration_has_no_override_flags),
      TEST_CASE(should_never_override_builtin_primitives_with_empty_kernel_name),
      TEST_CASE(should_reject_negative_or_non_finite_arithmetic_operations),
      TEST_CASE(should_reject_invalid_c_api_profile_options),
  });
}
