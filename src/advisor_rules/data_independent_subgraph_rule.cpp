#include "advisor_rules/data_independent_subgraph_rule.h"

#include "text_format.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mlx_perf {
namespace {

constexpr std::uint64_t MAX_TINY_SUBGRAPH_OUTPUT_BYTES = 16ULL * 1024ULL;
constexpr std::uint64_t HOST_COMPUTABLE_ELEMENT_THRESHOLD = 64ULL;
constexpr std::uint64_t MAX_SCALAR_LEAF_BYTES = 8ULL;

const std::set<std::string_view> ZERO_INPUT_GENERATOR_OPS = {
    "Arange", "Full", "Eye"};

const std::set<std::string_view> DATA_INDEPENDENT_PROPAGATION_OPS = {
    "Arange",       "Full",        "Eye",          "Add",          "Subtract",
    "Multiply",     "Divide",      "FloorDivide",  "Remainder",    "Negative",
    "Abs",          "Minimum",     "Maximum",      "AsType",       "Broadcast",
    "BroadcastAxes","Reshape",     "ExpandDims",   "Squeeze",      "Transpose",
    "Flatten",      "Unflatten",   "Slice",        "Concatenate",  "Equal",
    "NotEqual",     "Less",        "LessEqual",    "Greater",      "GreaterEqual",
    "LogicalAnd",   "LogicalOr",   "LogicalNot",   "Where",        "BitwiseAnd",
    "BitwiseOr",    "BitwiseXor",  "BitwiseInvert","LeftShift",    "RightShift"};

const std::set<std::string_view> ZERO_LAUNCH_VIEW_OPS = {
    "Broadcast", "BroadcastAxes", "Reshape", "ExpandDims",
    "Squeeze",   "Transpose",     "Flatten", "Unflatten"};

std::uint64_t count_elements(const GraphNode& node) {
  if (node.shape_dimensions.empty()) {
    return node.output_bytes > 0 ? 1ULL : 0ULL;
  }
  std::uint64_t product = 1ULL;
  for (const int dim : node.shape_dimensions) {
    if (dim <= 0) {
      return 0ULL;
    }
    product *= static_cast<std::uint64_t>(dim);
  }
  return product;
}

std::uint64_t node_traffic_bytes(const GraphNode& node) {
  const std::uint64_t recorded = node.work.bytes_read + node.work.bytes_written;
  return recorded > 0 ? recorded : static_cast<std::uint64_t>(node.output_bytes);
}

int count_effective_gpu_launches(const PlanAdvisorContext& advisor_context, int pos) {
  const int recorded_launches = advisor_context.node_position_to_launch_count[pos];
  if (recorded_launches >= 0) {
    return recorded_launches;
  }
  const GraphNode* node = advisor_context.gpu_timeline.nodes[pos].node;
  if (node == nullptr || ZERO_LAUNCH_VIEW_OPS.contains(node->op_name)) {
    return 0;
  }
  return 1;
}

std::set<int> collect_gpu_stream_indices(const GpuTimeline& gpu_timeline) {
  std::set<int> gpu_streams;
  if (gpu_timeline.streams.empty()) {
    gpu_streams.insert(0);
    return gpu_streams;
  }
  for (const StreamTimeline& stream : gpu_timeline.streams) {
    if (stream.is_gpu) {
      gpu_streams.insert(stream.stream_index);
    }
  }
  return gpu_streams;
}

std::string format_scalar_leaf_token(const GraphNode& leaf_node) {
  std::ostringstream token;
  token << "scalar:" << leaf_node.dtype_string << ":" << leaf_node.shape_string << ":";
  if (leaf_node.handle.is_available() && leaf_node.handle.nbytes() == leaf_node.output_bytes &&
      leaf_node.output_bytes > 0 && leaf_node.output_bytes <= MAX_SCALAR_LEAF_BYTES) {
    const auto* raw_bytes = leaf_node.handle.data<unsigned char>();
    for (std::size_t idx = 0; idx < leaf_node.output_bytes; ++idx) {
      char hex_pair[4];
      std::snprintf(hex_pair, sizeof(hex_pair), "%02x", raw_bytes[idx]);
      token << hex_pair;
    }
  } else {
    token << "id" << leaf_node.array_id;
  }
  return token.str();
}

std::string format_slice_bounds_token(const GraphNode& node) {
  if (node.slice_start_indices.empty()) {
    return "";
  }
  std::ostringstream bounds;
  for (std::size_t idx = 0; idx < node.slice_start_indices.size(); ++idx) {
    if (idx > 0) {
      bounds << ",";
    }
    bounds << node.slice_start_indices[idx] << ":"
           << (idx < node.slice_end_indices.size() ? node.slice_end_indices[idx] : 0) << ":"
           << (idx < node.slice_strides.size() ? node.slice_strides[idx] : 1);
  }
  return bounds.str();
}

struct DataIndependenceAnalysis {
  std::vector<bool> is_independent;
  std::vector<std::string> signatures;
};

DataIndependenceAnalysis analyze_data_independence(const PlanAdvisorContext& advisor_context) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const std::size_t node_count = timeline_nodes.size();
  DataIndependenceAnalysis analysis;
  analysis.is_independent.assign(node_count, false);
  analysis.signatures.resize(node_count);

  const std::set<int> gpu_streams = collect_gpu_stream_indices(advisor_context.gpu_timeline);
  const bool has_captured_edges = !advisor_context.timeline_graph.edges.empty();
  std::unordered_map<std::string, const GraphNode*> label_to_graph_node;
  std::unordered_map<std::string, int> label_to_position;
  std::unordered_map<std::string, std::vector<std::string>> label_to_ordered_inputs;
  if (has_captured_edges) {
    for (const GraphNode& node : advisor_context.timeline_graph.nodes) {
      label_to_graph_node[node.label] = &node;
    }
    for (std::size_t pos = 0; pos < node_count; ++pos) {
      if (timeline_nodes[pos].node != nullptr) {
        label_to_position[timeline_nodes[pos].node->label] = static_cast<int>(pos);
      }
    }
    for (const GraphEdge& edge : advisor_context.timeline_graph.edges) {
      label_to_ordered_inputs[edge.to_label].push_back(edge.from_label);
    }
  }

  for (std::size_t pos = 0; pos < node_count; ++pos) {
    const GraphNode* node = timeline_nodes[pos].node;
    if (node == nullptr || !gpu_streams.contains(node->stream_index) ||
        !DATA_INDEPENDENT_PROPAGATION_OPS.contains(node->op_name)) {
      continue;
    }
    const bool is_generator = ZERO_INPUT_GENERATOR_OPS.contains(node->op_name);
    std::vector<std::string> child_tokens;
    bool inputs_qualify = true;

    if (has_captured_edges) {
      const auto edge_it = label_to_ordered_inputs.find(node->label);
      if (edge_it == label_to_ordered_inputs.end()) {
        inputs_qualify = is_generator;
      } else {
        for (const std::string& input_label : edge_it->second) {
          const auto prim_pos_it = label_to_position.find(input_label);
          if (prim_pos_it != label_to_position.end()) {
            const int in_pos = prim_pos_it->second;
            if (in_pos < 0 || static_cast<std::size_t>(in_pos) >= pos ||
                !analysis.is_independent[in_pos]) {
              inputs_qualify = false;
              break;
            }
            child_tokens.push_back(analysis.signatures[in_pos]);
            continue;
          }
          const auto leaf_it = label_to_graph_node.find(input_label);
          if (leaf_it == label_to_graph_node.end() || leaf_it->second->has_primitive ||
              count_elements(*leaf_it->second) > 1ULL ||
              leaf_it->second->output_bytes > MAX_SCALAR_LEAF_BYTES) {
            inputs_qualify = false;
            break;
          }
          child_tokens.push_back(format_scalar_leaf_token(*leaf_it->second));
        }
      }
    } else {
      const auto& input_positions = timeline_nodes[pos].input_positions;
      if (input_positions.empty()) {
        inputs_qualify = is_generator;
      } else {
        for (const int in_pos : input_positions) {
          if (in_pos < 0 || static_cast<std::size_t>(in_pos) >= pos ||
              !analysis.is_independent[in_pos]) {
            inputs_qualify = false;
            break;
          }
          child_tokens.push_back(analysis.signatures[in_pos]);
        }
      }
    }
    if (!inputs_qualify) {
      continue;
    }
    analysis.is_independent[pos] = true;
    std::ostringstream sig;
    sig << node->op_name << "|" << node->dtype_string << "|" << node->shape_string << "|"
        << node->primitive_state_signature << "|" << format_slice_bounds_token(*node) << "(";
    for (std::size_t idx = 0; idx < child_tokens.size(); ++idx) {
      if (idx > 0) {
        sig << ";";
      }
      sig << child_tokens[idx];
    }
    sig << ")";
    analysis.signatures[pos] = sig.str();
  }
  return analysis;
}

std::vector<int> collect_ancestor_cone(const GpuTimeline& gpu_timeline,
                                       const std::vector<bool>& is_independent,
                                       int root_pos) {
  std::set<int> visited;
  std::vector<int> stack{root_pos};
  while (!stack.empty()) {
    const int cur = stack.back();
    stack.pop_back();
    if (!visited.insert(cur).second) {
      continue;
    }
    for (const int in_pos : gpu_timeline.nodes[cur].input_positions) {
      if (in_pos >= 0 && static_cast<std::size_t>(in_pos) < is_independent.size() &&
          is_independent[in_pos]) {
        stack.push_back(in_pos);
      }
    }
  }
  return std::vector<int>(visited.begin(), visited.end());
}

void evaluate_duplicated_subgraphs(const PlanAdvisorContext& advisor_context,
                                   const DataIndependenceAnalysis& analysis,
                                   std::vector<bool>& is_claimed_by_duplicate,
                                   std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  std::map<std::string, std::vector<int>> signature_to_roots;
  for (int pos = 0; pos < static_cast<int>(timeline_nodes.size()); ++pos) {
    if (!analysis.is_independent[pos]) {
      continue;
    }
    const auto& consumers = advisor_context.node_position_to_consumers[pos];
    const bool is_root = consumers.empty() ||
        std::any_of(consumers.begin(), consumers.end(), [&](int consumer_pos) {
          return !analysis.is_independent[consumer_pos];
        });
    if (is_root) {
      signature_to_roots[analysis.signatures[pos]].push_back(pos);
    }
  }

  for (const auto& [signature, roots] : signature_to_roots) {
    (void)signature;
    if (roots.size() < 2) {
      continue;
    }
    std::vector<std::vector<int>> instance_cones;
    std::set<int> union_positions;
    double cheapest_instance_cost_us = std::numeric_limits<double>::infinity();
    std::uint64_t cheapest_instance_bytes = std::numeric_limits<std::uint64_t>::max();
    for (const int root_pos : roots) {
      std::vector<int> cone =
          collect_ancestor_cone(advisor_context.gpu_timeline, analysis.is_independent, root_pos);
      double cone_cost = 0.0;
      std::uint64_t cone_bytes = 0;
      for (const int member : cone) {
        union_positions.insert(member);
        cone_cost += advisor_context.node_position_to_cost_microseconds[member];
        cone_bytes += node_traffic_bytes(*timeline_nodes[member].node);
      }
      cheapest_instance_cost_us = std::min(cheapest_instance_cost_us, cone_cost);
      cheapest_instance_bytes = std::min(cheapest_instance_bytes, cone_bytes);
      instance_cones.push_back(std::move(cone));
    }

    const GraphNode& root_node = *timeline_nodes[roots.front()].node;
    const std::size_t ops_per_instance = instance_cones.front().size();
    const std::uint64_t root_elements = count_elements(root_node);
    // Avoid flagging two standalone Full dummy matrices in synthetic 2-input
    // microbenchmarks while still flagging N >= 2 scalar Fulls, N >= 3 small
    // per-layer Full/Arange launches, and all N >= 2 multi-op mask/index trees.
    if (ops_per_instance == 1 && root_elements > 1ULL &&
        (roots.size() < 3 || root_node.output_bytes > MAX_TINY_SUBGRAPH_OUTPUT_BYTES)) {
      continue;
    }
    // Require distinct physical evaluations across the N roots (not one shared node).
    if (union_positions.size() <= ops_per_instance) {
      continue;
    }

    double total_cost_us = 0.0;
    std::uint64_t total_traffic_bytes = 0;
    int total_launches = 0;
    for (const int member : union_positions) {
      total_cost_us += advisor_context.node_position_to_cost_microseconds[member];
      total_traffic_bytes += node_traffic_bytes(*timeline_nodes[member].node);
      total_launches += count_effective_gpu_launches(advisor_context, member);
    }
    if (total_launches < 2) {
      continue;
    }
    for (const int member : union_positions) {
      is_claimed_by_duplicate[member] = true;
    }

    const double saved_us = std::max(0.0, total_cost_us - cheapest_instance_cost_us);
    const std::uint64_t saved_bytes =
        total_traffic_bytes > cheapest_instance_bytes
            ? total_traffic_bytes - cheapest_instance_bytes
            : 0;
    const std::size_t redundant_count = roots.size() - 1;

    AdvisorFinding finding;
    finding.rule_id = "duplicated_mask_or_index_subgraph";
    finding.category = "redundant_work";
    finding.kernel_family = root_node.op_name;
    finding.severity = std::max(
        roots.size() >= 8 ? AdvisorSeverity::high_impact : AdvisorSeverity::warning,
        classify_savings_severity(saved_us, advisor_context.total_reference_microseconds,
                                  saved_bytes));
    finding.title = std::to_string(roots.size()) +
                    " identical zero-activation " + root_node.op_name + " " +
                    root_node.shape_string + " subgraphs recomputed in one forward pass";
    finding.summary =
        "The exact same " + std::to_string(ops_per_instance) + "-op data-independent subgraph "
        "materializing " + root_node.shape_string + " (" +
        format_bytes(root_node.output_bytes) + ") executes " + std::to_string(roots.size()) +
        " times across the graph (" + std::to_string(total_launches) +
        " total GPU kernel launches, " + format_microseconds(total_cost_us) + "), making " +
        std::to_string(redundant_count) + " of the " + std::to_string(roots.size()) +
        " subgraph evaluations redundant.";
    finding.recommendation =
        "Construct this zero-activation mask/index tensor once before the layer loop and pass "
        "the shared array handle to all " +
        std::to_string(roots.size()) +
        " layers (or memoize it across decode steps when the shape/offset is unchanged).";
    finding.node_positions.assign(union_positions.begin(), union_positions.end());
    finding.estimated_savings_microseconds = saved_us;
    finding.estimated_savings_bytes = saved_bytes;
    finding.evidence = {
        {"instance_count", std::to_string(roots.size())},
        {"ops_per_instance", std::to_string(ops_per_instance)},
        {"output_bytes", std::to_string(root_node.output_bytes)},
        {"output_shape", root_node.shape_string},
        {"redundant_instance_count", std::to_string(redundant_count)},
        {"root_op", root_node.op_name},
        {"total_gpu_launches", std::to_string(total_launches)},
    };
    findings.push_back(std::move(finding));
  }
}

void evaluate_tiny_single_subgraphs(const PlanAdvisorContext& advisor_context,
                                    const DataIndependenceAnalysis& analysis,
                                    const std::vector<bool>& is_claimed_by_duplicate,
                                    std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const int node_count = static_cast<int>(timeline_nodes.size());
  std::vector<bool> visited(timeline_nodes.size(), false);

  for (int start_pos = 0; start_pos < node_count; ++start_pos) {
    if (!analysis.is_independent[start_pos] || is_claimed_by_duplicate[start_pos] ||
        visited[start_pos]) {
      continue;
    }
    std::vector<int> component;
    std::vector<int> queue{start_pos};
    visited[start_pos] = true;
    while (!queue.empty()) {
      const int cur = queue.back();
      queue.pop_back();
      component.push_back(cur);
      for (const int in_pos : timeline_nodes[cur].input_positions) {
        if (in_pos >= 0 && in_pos < node_count && analysis.is_independent[in_pos] &&
            !is_claimed_by_duplicate[in_pos] && !visited[in_pos]) {
          visited[in_pos] = true;
          queue.push_back(in_pos);
        }
      }
      for (const int out_pos : advisor_context.node_position_to_consumers[cur]) {
        if (out_pos >= 0 && out_pos < node_count && analysis.is_independent[out_pos] &&
            !is_claimed_by_duplicate[out_pos] && !visited[out_pos]) {
          visited[out_pos] = true;
          queue.push_back(out_pos);
        }
      }
    }
    std::sort(component.begin(), component.end());

    int total_launches = 0;
    double total_cost_us = 0.0;
    std::uint64_t total_traffic_bytes = 0;
    std::uint64_t max_sink_bytes = 0;
    std::uint64_t max_sink_elements = 0;
    int primary_sink_pos = component.back();
    const std::set<int> component_set(component.begin(), component.end());

    for (const int pos : component) {
      const GraphNode& node = *timeline_nodes[pos].node;
      total_launches += count_effective_gpu_launches(advisor_context, pos);
      total_cost_us += advisor_context.node_position_to_cost_microseconds[pos];
      total_traffic_bytes += node_traffic_bytes(node);
      const auto& consumers = advisor_context.node_position_to_consumers[pos];
      const bool is_sink = consumers.empty() ||
          std::any_of(consumers.begin(), consumers.end(), [&](int c) {
            return !component_set.contains(c);
          });
      if (is_sink && node.output_bytes >= max_sink_bytes) {
        max_sink_bytes = static_cast<std::uint64_t>(node.output_bytes);
        max_sink_elements = std::max(max_sink_elements, count_elements(node));
        primary_sink_pos = pos;
      }
    }

    const GraphNode& sink_node = *timeline_nodes[primary_sink_pos].node;
    const bool is_scalar_full =
        component.size() == 1 && sink_node.op_name == "Full" && max_sink_elements <= 1ULL &&
        total_launches >= 1;
    if (max_sink_bytes == 0 || max_sink_bytes > MAX_TINY_SUBGRAPH_OUTPUT_BYTES ||
        (!is_scalar_full && total_launches < 2)) {
      continue;
    }

    const bool fits_host_scalars = max_sink_elements <= HOST_COMPUTABLE_ELEMENT_THRESHOLD;
    const double saved_us = fits_host_scalars ? total_cost_us : total_cost_us * 0.85;
    const std::uint64_t saved_bytes =
        total_traffic_bytes > max_sink_bytes ? total_traffic_bytes - max_sink_bytes : 0;

    AdvisorFinding finding;
    finding.rule_id = "tiny_data_independent_gpu_subgraph";
    finding.category = "dispatch_overhead";
    finding.kernel_family = sink_node.op_name;
    finding.severity = classify_savings_severity(
        saved_us, advisor_context.total_reference_microseconds, saved_bytes);
    finding.title = is_scalar_full
        ? "Scalar Full constant " + sink_node.label + " dispatches a GPU fill kernel (" +
              format_bytes(max_sink_bytes) + ")"
        : "Tiny zero-activation GPU subgraph (" + std::to_string(component.size()) + " ops, " +
              std::to_string(total_launches) + " GPU launches) materializes " +
              format_bytes(max_sink_bytes);
    finding.summary =
        std::to_string(component.size()) + " data-independent primitive(s) ending at " +
        sink_node.label + " (" + sink_node.op_name + " " + sink_node.shape_string +
        ") execute " + std::to_string(total_launches) +
        " GPU kernel launch(es) totaling " + format_microseconds(total_cost_us) +
        " with zero dependency on model activations or weights to produce only " +
        format_bytes(max_sink_bytes) + " (" + std::to_string(max_sink_elements) + " element(s)).";
    finding.recommendation = fits_host_scalars
        ? "Compute these tiny data-independent scalars/indices (<= 64 elements) directly on the "
          "host and pass a pre-built constant/index array instead of launching GPU kernels."
        : "Precompute or memoize this small zero-activation mask/index tensor across steps "
          "instead of rebuilding it through multiple GPU kernel dispatches.";
    finding.node_positions = std::move(component);
    finding.estimated_savings_microseconds = saved_us;
    finding.estimated_savings_bytes = saved_bytes;
    finding.evidence = {
        {"gpu_launches", std::to_string(total_launches)},
        {"output_bytes", std::to_string(max_sink_bytes)},
        {"output_elements", std::to_string(max_sink_elements)},
        {"sink_node", sink_node.label},
        {"sink_op", sink_node.op_name},
        {"subgraph_op_count", std::to_string(finding.node_positions.size())},
    };
    findings.push_back(std::move(finding));
  }
}

} // namespace

void evaluate_data_independent_subgraph_rule(const PlanAdvisorContext& advisor_context,
                                             std::vector<AdvisorFinding>& findings) {
  const DataIndependenceAnalysis analysis = analyze_data_independence(advisor_context);
  std::vector<bool> is_claimed_by_duplicate(advisor_context.gpu_timeline.nodes.size(), false);
  evaluate_duplicated_subgraphs(advisor_context, analysis, is_claimed_by_duplicate, findings);
  evaluate_tiny_single_subgraphs(advisor_context, analysis, is_claimed_by_duplicate, findings);
}

} // namespace mlx_perf
