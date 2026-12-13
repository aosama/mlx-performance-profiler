// Unit and component tests for embedded_graph_document: string interning,
// lazy node details store, compact archival mode (dropping per-node hover
// payloads), and safe script-tag escaping. No GPU.

#include "embedded_graph_document.h"
#include "graph_view_section.h"
#include "json_value.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "report_fixture.h"
#include "test_harness.h"

#include <string>

namespace {

using namespace mlx_perf;

void populate_two_stream_variant_with_dispatches(VariantMeasurement& variant_measurement) {
  report_fixture::populate_two_stream_run(variant_measurement);
  variant_measurement.variant_name = "candidate";
  KernelDispatch underfilling_launch;
  underfilling_launch.kernel_function_name = "matmul_q4_f16_kernel";
  underfilling_launch.grid_unit = DispatchGridUnit::threads;
  underfilling_launch.grid = {128, 1, 1};
  underfilling_launch.threads_per_threadgroup = {32, 1, 1};
  variant_measurement.serial_telemetry.gpu_device_facts = {"Apple GPU", 16};
  variant_measurement.serial_telemetry.attributed_nodes = {
      {&variant_measurement.timeline_graph.nodes[0], 38.0, 0, 128, {underfilling_launch}},
      {&variant_measurement.timeline_graph.nodes[1], 12.0, 0, 64, {underfilling_launch}},
  };
}

// --- positive ---

void should_package_skeleton_and_lazy_details_with_string_interning() {
  VariantMeasurement variant_measurement;
  populate_two_stream_variant_with_dispatches(variant_measurement);
  const JsonValue full_document = build_measurement_document(variant_measurement);
  const JsonValue packaged = package_embedded_graph_document(full_document);

  EXPECT_TRUE(packaged.at("format").as_string() == "embedded_v1");
  EXPECT_TRUE(packaged.at("variant_name").as_string() == "candidate");
  EXPECT_TRUE(packaged.at("granularity").as_string() == "per_node");
  EXPECT_TRUE(packaged.at("gpu_core_count").as_number() == 16);
  EXPECT_TRUE(packaged.at("nodes").as_array().size() == 2);
  EXPECT_TRUE(packaged.at("node_details").as_array().size() == 2);

  // Repeated kernel function name should appear only once in the string table.
  int kernel_name_occurrences = 0;
  for (const JsonValue& interned : packaged.at("strings").as_array()) {
    if (interned.as_string() == "matmul_q4_f16_kernel") {
      ++kernel_name_occurrences;
    }
  }
  EXPECT_TRUE(kernel_name_occurrences == 1);

  // Skeleton node launch summary captures launch count, fewest threadgroups,
  // and underfilling count without expanding node_details.
  const JsonValue& first_skeleton = packaged.at("nodes").as_array().at(0);
  const JsonValue& launch_summary = first_skeleton.as_array().at(12);
  EXPECT_TRUE(launch_summary.as_array().at(0).as_number() == 1);
  EXPECT_TRUE(launch_summary.as_array().at(1).as_number() == 4);
  EXPECT_TRUE(launch_summary.as_array().at(2).as_number() == 1);

  // Detail tuple carries shape, interned dtype, 7-value slices, and launches.
  const JsonValue& first_detail = packaged.at("node_details").as_array().at(0);
  EXPECT_TRUE(first_detail.as_array().at(2).as_array().size() == 7);
  EXPECT_TRUE(first_detail.as_array().at(3).as_array().size() == 1);

  const std::string full_pretty_json = write_json(full_document);
  const std::string embedded_json = write_embedded_graph_document(full_document);
  EXPECT_TRUE(embedded_json.find('\n') == std::string::npos);
  EXPECT_TRUE(embedded_json.size() < full_pretty_json.size());
}

void should_drop_node_hover_payloads_in_compact_mode_while_keeping_skeleton() {
  VariantMeasurement variant_measurement;
  populate_two_stream_variant_with_dispatches(variant_measurement);
  const JsonValue full_document = build_measurement_document(variant_measurement);
  const JsonValue full_embedded = package_embedded_graph_document(full_document, {false});
  const JsonValue compact_embedded = package_embedded_graph_document(full_document, {true});

  EXPECT_TRUE(compact_embedded.at("hover_payloads_omitted").as_bool());
  EXPECT_TRUE(compact_embedded.as_object().find("node_details") ==
              compact_embedded.as_object().end());
  EXPECT_TRUE(compact_embedded.at("nodes").as_array().size() == 2);
  const JsonValue& launch_summary =
      compact_embedded.at("nodes").as_array().at(0).as_array().at(12);
  EXPECT_TRUE(launch_summary.as_array().at(0).as_number() == 1);
  EXPECT_TRUE(launch_summary.as_array().at(2).as_number() == 1);
  EXPECT_TRUE(write_compact_json(compact_embedded).size() <
              write_compact_json(full_embedded).size());
}

// --- edge / boundary ---

void should_package_stage_timed_document_with_null_node_slices_and_intact_stages() {
  VariantMeasurement variant_measurement;
  report_fixture::populate_two_stage_run(variant_measurement);
  variant_measurement.variant_name = "staged";

  const JsonValue full_document = build_measurement_document(variant_measurement);
  const JsonValue packaged = package_embedded_graph_document(full_document);
  EXPECT_TRUE(packaged.at("granularity").as_string() == "per_stage");
  EXPECT_TRUE(packaged.at("stages").as_array().size() == 2);
  EXPECT_TRUE(packaged.at("node_details").as_array().at(0).as_array().at(2).is_null());
}

void should_handle_empty_measurement_document() {
  const JsonValue empty_document(JsonValue::Object{
      {"variant_name", json_text("empty")},
      {"granularity", json_text("per_node")},
      {"nodes", JsonValue(JsonValue::Array{})},
      {"stages", JsonValue(JsonValue::Array{})},
  });
  const JsonValue packaged = package_embedded_graph_document(empty_document);
  EXPECT_TRUE(packaged.at("nodes").as_array().empty());
  EXPECT_TRUE(packaged.at("stages").as_array().empty());
  EXPECT_TRUE(packaged.at("gpu_core_count").as_number() == 0);
}

// --- negative ---

void should_handle_non_object_document_and_escape_hostile_strings() {
  const JsonValue packaged_invalid = package_embedded_graph_document(JsonValue());
  EXPECT_TRUE(packaged_invalid.at("format").as_string() == "embedded_v1");
  EXPECT_TRUE(packaged_invalid.at("nodes").as_array().empty());

  const JsonValue hostile_document(JsonValue::Object{
      {"variant_name", json_text("</script><script>alert(1)</script>")},
      {"granularity", json_text("per_node")},
      {"nodes", JsonValue(JsonValue::Array{JsonValue(JsonValue::Object{
                    {"position", json_number(0)},
                    {"label", json_text("<!--<script>")},
                    {"op_name", json_text("</script>")},
                })})},
  });
  const std::string embedded_json = write_embedded_graph_document(hostile_document);
  const std::string view_html = render_graph_view("hostile", embedded_json);
  EXPECT_TRUE(view_html.find("<script>alert(1)") == std::string::npos);
  EXPECT_TRUE(view_html.find("<!--") == std::string::npos);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_package_skeleton_and_lazy_details_with_string_interning),
      TEST_CASE(should_drop_node_hover_payloads_in_compact_mode_while_keeping_skeleton),
      TEST_CASE(should_package_stage_timed_document_with_null_node_slices_and_intact_stages),
      TEST_CASE(should_handle_empty_measurement_document),
      TEST_CASE(should_handle_non_object_document_and_escape_hostile_strings),
  });
}
