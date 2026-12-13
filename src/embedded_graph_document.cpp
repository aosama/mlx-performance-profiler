#include "embedded_graph_document.h"

#include "json_writer.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;

// Deduplicates repeated strings (op names, kernel function names, dtypes,
// classifications) across hundreds or thousands of transformer/MoE nodes.
class StringInternTable {
 public:
  int intern(const std::string& text) {
    const auto existing = text_to_index_.find(text);
    if (existing != text_to_index_.end()) {
      return existing->second;
    }
    const int assigned_index = static_cast<int>(strings_.size());
    strings_.push_back(json_text(text));
    text_to_index_.emplace(text, assigned_index);
    return assigned_index;
  }

  int intern_optional(const JsonValue* field_value) {
    if (field_value == nullptr || !field_value->is_string() ||
        field_value->as_string().empty()) {
      return -1;
    }
    return intern(field_value->as_string());
  }

  JsonValue to_json_array() const { return JsonValue(strings_); }

 private:
  Array strings_;
  std::unordered_map<std::string, int> text_to_index_;
};

const JsonValue* find_member(const JsonValue& object_value, const std::string& member_name) {
  if (!object_value.is_object()) {
    return nullptr;
  }
  const Object& members = object_value.as_object();
  const auto found = members.find(member_name);
  return found == members.end() ? nullptr : &found->second;
}

double read_number_or_default(const JsonValue& object_value, const std::string& member_name,
                              double fallback_value) {
  const JsonValue* field_value = find_member(object_value, member_name);
  return (field_value != nullptr && field_value->is_number()) ? field_value->as_number()
                                                              : fallback_value;
}

JsonValue copy_number_or_null(const JsonValue& object_value, const std::string& member_name) {
  const JsonValue* field_value = find_member(object_value, member_name);
  return (field_value != nullptr && field_value->is_number()) ? *field_value : JsonValue();
}

JsonValue copy_array_or_empty(const JsonValue& object_value, const std::string& member_name) {
  const JsonValue* field_value = find_member(object_value, member_name);
  return (field_value != nullptr && field_value->is_array()) ? *field_value : JsonValue(Array{});
}

int read_gpu_core_count(const JsonValue& measurement_document) {
  const JsonValue* job_value = find_member(measurement_document, "job");
  if (job_value == nullptr) {
    return 0;
  }
  const JsonValue* gpu_value = find_member(*job_value, "gpu");
  if (gpu_value == nullptr) {
    return 0;
  }
  const double raw_cores = read_number_or_default(*gpu_value, "core_count", 0.0);
  return raw_cores > 0.0 ? static_cast<int>(raw_cores) : 0;
}

// Summarizes a node's kernel launches for the graph skeleton so canvas badges
// and GPU-coverage colouring never need to expand per-node hover payloads.
JsonValue build_launch_summary(const JsonValue* dispatches_value, int gpu_core_count,
                               bool include_kernel_name_ids, StringInternTable& string_table) {
  if (dispatches_value == nullptr || !dispatches_value->is_array() ||
      dispatches_value->as_array().empty()) {
    return JsonValue();
  }
  const Array& dispatches = dispatches_value->as_array();
  double fewest_threadgroups = std::numeric_limits<double>::infinity();
  int underfilling_count = 0;
  std::set<int> unique_kernel_name_ids;
  for (const JsonValue& dispatch_record : dispatches) {
    const double threadgroup_count = read_number_or_default(dispatch_record, "threadgroup_count", 0.0);
    fewest_threadgroups = std::min(fewest_threadgroups, threadgroup_count);
    if (gpu_core_count > 0 && threadgroup_count < static_cast<double>(gpu_core_count)) {
      ++underfilling_count;
    }
    if (include_kernel_name_ids) {
      const int kernel_name_id =
          string_table.intern_optional(find_member(dispatch_record, "kernel_function_name"));
      if (kernel_name_id >= 0) {
        unique_kernel_name_ids.insert(kernel_name_id);
      }
    }
  }
  Array name_id_values;
  for (const int kernel_name_id : unique_kernel_name_ids) {
    name_id_values.push_back(json_number(kernel_name_id));
  }
  return JsonValue(Array{json_number(static_cast<double>(dispatches.size())),
                         json_number(fewest_threadgroups), json_number(underfilling_count),
                         JsonValue(std::move(name_id_values))});
}

// Per-node hover/click payload: shape, interned dtype, six-slice breakdown
// tuple (null on stage-timed nodes), and compact kernel launch tuples.
JsonValue build_node_detail_tuple(const JsonValue& node_record, StringInternTable& string_table) {
  const JsonValue shape_array = copy_array_or_empty(node_record, "shape");
  const int dtype_id = string_table.intern_optional(find_member(node_record, "dtype"));

  JsonValue slices_value;
  const JsonValue* wall_field = find_member(node_record, "wall_us");
  if (wall_field != nullptr && wall_field->is_number()) {
    slices_value = JsonValue(Array{
        *wall_field,
        json_number(read_number_or_default(node_record, "wait_on_host_us", 0.0)),
        json_number(read_number_or_default(node_record, "wait_on_own_stream_us", 0.0)),
        json_number(read_number_or_default(node_record, "wait_on_other_stream_us", 0.0)),
        json_number(read_number_or_default(node_record, "gpu_scheduling_us", 0.0)),
        json_number(read_number_or_default(node_record, "compute_us", 0.0)),
        json_number(read_number_or_default(node_record, "result_latency_us", 0.0)),
    });
  }

  JsonValue launches_value;
  const JsonValue* dispatches_value = find_member(node_record, "kernel_dispatches");
  if (dispatches_value != nullptr && dispatches_value->is_array() &&
      !dispatches_value->as_array().empty()) {
    Array compact_launches;
    for (const JsonValue& dispatch_record : dispatches_value->as_array()) {
      const int kernel_fn_id =
          string_table.intern_optional(find_member(dispatch_record, "kernel_function_name"));
      compact_launches.push_back(JsonValue(Array{
          json_number(kernel_fn_id),
          json_number(read_number_or_default(dispatch_record, "threadgroup_count", 0.0)),
          json_number(read_number_or_default(dispatch_record, "threadgroup_thread_count", 0.0)),
      }));
    }
    launches_value = JsonValue(std::move(compact_launches));
  }

  return JsonValue(Array{shape_array, json_number(dtype_id), std::move(slices_value),
                         std::move(launches_value)});
}

// Compact stage record containing only the fields the graph view reads.
JsonValue package_stage_records(const JsonValue& measurement_document) {
  Array packaged_stages;
  const JsonValue* stages_value = find_member(measurement_document, "stages");
  if (stages_value == nullptr || !stages_value->is_array()) {
    return JsonValue(std::move(packaged_stages));
  }
  static const char* const STAGE_KEYS[] = {
      "stage_position",          "stage_name",         "stream_index",
      "node_positions",          "classification",     "wall_us",
      "wait_on_host_us",         "wait_on_own_stream_us", "wait_on_other_stream_us",
      "gpu_scheduling_us",       "compute_us",         "result_latency_us",
      "is_compute_gpu_measured",
  };
  for (const JsonValue& stage_record : stages_value->as_array()) {
    if (!stage_record.is_object()) {
      continue;
    }
    Object compact_stage;
    for (const char* key_name : STAGE_KEYS) {
      if (const JsonValue* member_value = find_member(stage_record, key_name)) {
        compact_stage[key_name] = *member_value;
      }
    }
    packaged_stages.push_back(JsonValue(std::move(compact_stage)));
  }
  return JsonValue(std::move(packaged_stages));
}

JsonValue build_node_skeleton_tuple(const JsonValue& node_record, int gpu_core_count,
                                    bool include_kernel_name_ids,
                                    StringInternTable& string_table) {
  const JsonValue* label_field = find_member(node_record, "label");
  const std::string label_text =
      (label_field != nullptr && label_field->is_string()) ? label_field->as_string() : "";
  const JsonValue* measured_field = find_member(node_record, "is_compute_gpu_measured");
  const JsonValue measured_flag =
      (measured_field != nullptr && measured_field->is_bool())
          ? json_number(measured_field->as_bool() ? 1 : 0)
          : JsonValue();
  return JsonValue(Array{
      json_number(read_number_or_default(node_record, "position", 0.0)),
      json_text(label_text),
      json_number(string_table.intern_optional(find_member(node_record, "op_name"))),
      json_number(string_table.intern_optional(find_member(node_record, "kernel_name"))),
      json_number(read_number_or_default(node_record, "stream_index", 0.0)),
      json_number(read_number_or_default(node_record, "output_bytes", 0.0)),
      copy_array_or_empty(node_record, "input_positions"),
      copy_array_or_empty(node_record, "cross_stream_input_positions"),
      json_number(string_table.intern_optional(find_member(node_record, "classification"))),
      copy_number_or_null(node_record, "compute_us"),
      measured_flag,
      copy_number_or_null(node_record, "serial_duration_us"),
      build_launch_summary(find_member(node_record, "kernel_dispatches"), gpu_core_count,
                           include_kernel_name_ids, string_table),
  });
}

JsonValue make_empty_embedded_document(bool drop_node_hover_payloads) {
  Object packaged{
      {"format", json_text("embedded_v1")},
      {"variant_name", json_text("variant")},
      {"granularity", json_text("per_node")},
      {"gpu_core_count", json_number(0)},
      {"strings", JsonValue(Array{})},
      {"stages", JsonValue(Array{})},
      {"nodes", JsonValue(Array{})},
  };
  if (drop_node_hover_payloads) {
    packaged["hover_payloads_omitted"] = JsonValue(true);
  } else {
    packaged["node_details"] = JsonValue(Array{});
  }
  return JsonValue(std::move(packaged));
}

} // namespace

JsonValue package_embedded_graph_document(const JsonValue& measurement_document,
                                          const EmbeddedGraphOptions& options) {
  if (!measurement_document.is_object()) {
    return make_empty_embedded_document(options.drop_node_hover_payloads);
  }
  const int gpu_core_count = read_gpu_core_count(measurement_document);
  StringInternTable string_table;
  Array skeleton_nodes;
  Array node_details;
  if (const JsonValue* nodes_value = find_member(measurement_document, "nodes");
      nodes_value != nullptr && nodes_value->is_array()) {
    for (const JsonValue& node_record : nodes_value->as_array()) {
      if (!node_record.is_object()) {
        continue;
      }
      skeleton_nodes.push_back(build_node_skeleton_tuple(
          node_record, gpu_core_count, !options.drop_node_hover_payloads, string_table));
      if (!options.drop_node_hover_payloads) {
        node_details.push_back(build_node_detail_tuple(node_record, string_table));
      }
    }
  }
  const JsonValue* variant_field = find_member(measurement_document, "variant_name");
  const JsonValue* granularity_field = find_member(measurement_document, "granularity");
  Object packaged{
      {"format", json_text("embedded_v1")},
      {"variant_name", (variant_field != nullptr && variant_field->is_string())
                           ? *variant_field
                           : json_text("variant")},
      {"granularity", (granularity_field != nullptr && granularity_field->is_string())
                          ? *granularity_field
                          : json_text("per_node")},
      {"gpu_core_count", json_number(gpu_core_count)},
      {"strings", string_table.to_json_array()},
      {"stages", package_stage_records(measurement_document)},
      {"nodes", JsonValue(std::move(skeleton_nodes))},
  };
  if (options.drop_node_hover_payloads) {
    packaged["hover_payloads_omitted"] = JsonValue(true);
  } else {
    packaged["node_details"] = JsonValue(std::move(node_details));
  }
  return JsonValue(std::move(packaged));
}

std::string write_embedded_graph_document(const JsonValue& measurement_document,
                                          const EmbeddedGraphOptions& options) {
  return write_compact_json(package_embedded_graph_document(measurement_document, options));
}

} // namespace mlx_perf
