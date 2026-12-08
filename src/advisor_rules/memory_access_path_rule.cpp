#include "advisor_rules/memory_access_path_rule.h"

#include "text_format.h"
#include "wired_memory_sample.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>

namespace mlx_perf {
namespace {

constexpr double BANDWIDTH_SATURATED_SHARE_THRESHOLD = 0.70;
constexpr double DOMINANT_GROUP_GPU_SHARE_THRESHOLD = 0.15;
constexpr double DOMINANT_GROUP_MIN_COMPUTE_MICROSECONDS = 250.0;

constexpr int SPARSE_SCAN_MIN_KEY_LENGTH = 4096;
constexpr int SPARSE_SCAN_MIN_RATIO = 4;

constexpr double WALL_GAP_MIN_MICROSECONDS = 2000.0;
constexpr double WALL_TO_GPU_GAP_RATIO = 1.5;
constexpr std::int64_t LOW_WIRE_HEADROOM_THRESHOLD_BYTES = 512LL * 1024LL * 1024LL;

std::string format_percent_share(double fraction) {
  char formatted_percent[24];
  std::snprintf(formatted_percent, sizeof(formatted_percent), "%.1f%%", fraction * 100.0);
  return formatted_percent;
}

std::vector<int> collect_group_node_positions(const PlanAdvisorContext& advisor_context,
                                              const OperationGroupKey& target_key) {
  std::vector<int> positions;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const GraphNode* graph_node = timeline_nodes[node_position].node;
    if (graph_node != nullptr && graph_node->op_name == target_key.op_name &&
        graph_node->kernel_name == target_key.kernel_name &&
        graph_node->shape_dimensions == target_key.output_shape &&
        graph_node->dtype_string == target_key.output_dtype) {
      positions.push_back(node_position);
    }
  }
  return positions;
}

// Classifies dominant bandwidth-saturated operator groups so engineers avoid
// wasting time on launch micro-tuning when only algorithmic byte reduction helps.
void evaluate_roofline_saturation(const PlanAdvisorContext& advisor_context,
                                  std::vector<AdvisorFinding>& findings) {
  for (const OperationTotal& group_total : advisor_context.operation_totals) {
    if (!group_total.is_per_node_timed ||
        group_total.total_compute_microseconds < DOMINANT_GROUP_MIN_COMPUTE_MICROSECONDS ||
        !group_total.has_share_of_gpu_execution ||
        group_total.share_of_gpu_execution < DOMINANT_GROUP_GPU_SHARE_THRESHOLD) {
      continue;
    }
    const WorkJudgement& judgement = group_total.work_judgement;
    if (judgement.limited_by != WorkLimit::data_movement || !judgement.has_shares ||
        judgement.data_movement_share < BANDWIDTH_SATURATED_SHARE_THRESHOLD) {
      continue;
    }
    const std::string op_label =
        group_total.key.kernel_name.empty() ? group_total.key.op_name : group_total.key.kernel_name;

    AdvisorFinding finding;
    finding.rule_id = "roofline_opportunity_classification";
    finding.category = "memory_traffic";
    finding.severity = AdvisorSeverity::info;
    finding.title = op_label + " " + group_total.shape_string + " is bandwidth-saturated (" +
                    format_percent_share(judgement.data_movement_share) + " of reading ceiling)";
    finding.summary = std::to_string(group_total.node_count) + " node(s) of " + op_label +
                      " consume " + format_percent_share(group_total.share_of_gpu_execution) +
                      " of measured GPU time (" +
                      format_microseconds(group_total.total_compute_microseconds) +
                      ") and already reach " +
                      format_percent_share(judgement.data_movement_share) +
                      " of the unified-memory reading ceiling.";
    finding.recommendation = "Treat " + op_label +
                             " as an algorithmic byte-reduction target (lower-bit quantization, "
                             "narrower vocabulary/subset, or fewer active rows) rather than a "
                             "kernel launch-tuning target.";
    finding.node_positions = collect_group_node_positions(advisor_context, group_total.key);
    finding.estimated_savings_microseconds = 0.0;
    finding.estimated_savings_bytes = 0;
    finding.evidence = {
        {"data_movement_share", format_percent_share(judgement.data_movement_share)},
        {"node_count", std::to_string(group_total.node_count)},
        {"op_label", op_label},
        {"share_of_gpu_execution", format_percent_share(group_total.share_of_gpu_execution)},
    };
    findings.push_back(std::move(finding));
  }
}

// Walks upstream from a mask input (up to 6 hops) looking for a sparse Top-K /
// ArgPartition selection whose output bounds active keys B << K.
int find_sparse_selection_budget(const PlanAdvisorContext& advisor_context, int start_position) {
  std::vector<int> frontier{start_position};
  std::set<int> visited;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int hop_index = 0; hop_index < 6 && !frontier.empty(); ++hop_index) {
    std::vector<int> next_frontier;
    for (const int position : frontier) {
      if (position < 0 || static_cast<std::size_t>(position) >= timeline_nodes.size() ||
          !visited.insert(position).second) {
        continue;
      }
      const GraphNode* node = timeline_nodes[position].node;
      if (node == nullptr) {
        continue;
      }
      if ((node->op_name == "ArgPartition" || node->op_name == "ArgSort" ||
           node->op_name == "TopK") &&
          !node->shape_dimensions.empty()) {
        // Check if immediately sliced to budget B.
        const auto& consumers = advisor_context.node_position_to_consumers[position];
        if (consumers.size() == 1 && timeline_nodes[consumers.front()].node != nullptr &&
            timeline_nodes[consumers.front()].node->op_name == "Slice" &&
            !timeline_nodes[consumers.front()].node->shape_dimensions.empty()) {
          return timeline_nodes[consumers.front()].node->shape_dimensions.back();
        }
        return node->shape_dimensions.back();
      }
      for (const int input_position : timeline_nodes[position].input_positions) {
        next_frontier.push_back(input_position);
      }
    }
    frontier = std::move(next_frontier);
  }
  return 0;
}

void evaluate_sparse_full_scan_sdpa(const PlanAdvisorContext& advisor_context,
                                    std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int sdpa_position = 0; sdpa_position < static_cast<int>(timeline_nodes.size());
       ++sdpa_position) {
    const NodeTimeline& sdpa_timeline = timeline_nodes[sdpa_position];
    const GraphNode* sdpa_node = sdpa_timeline.node;
    if (sdpa_node == nullptr || sdpa_node->op_name != "ScaledDotProductAttention" ||
        sdpa_timeline.input_positions.size() < 4) {
      continue;
    }
    const int keys_position = sdpa_timeline.input_positions[1];
    const int mask_position = sdpa_timeline.input_positions[3];
    if (keys_position < 0 || static_cast<std::size_t>(keys_position) >= timeline_nodes.size() ||
        timeline_nodes[keys_position].node == nullptr) {
      continue;
    }
    const GraphNode* keys_node = timeline_nodes[keys_position].node;
    if (keys_node->shape_dimensions.size() < 3) {
      continue;
    }
    const int key_length = keys_node->shape_dimensions[keys_node->shape_dimensions.size() - 2];
    const int active_budget = find_sparse_selection_budget(advisor_context, mask_position);
    if (key_length < SPARSE_SCAN_MIN_KEY_LENGTH || active_budget <= 0 ||
        key_length / SPARSE_SCAN_MIN_RATIO < active_budget) {
      continue;
    }
    const double scan_ratio = static_cast<double>(key_length) / static_cast<double>(active_budget);
    const double excess_fraction = 1.0 - (1.0 / scan_ratio);
    const std::uint64_t kv_bytes = 2ULL * static_cast<std::uint64_t>(keys_node->output_bytes);
    const std::uint64_t saved_bytes =
        static_cast<std::uint64_t>(static_cast<double>(kv_bytes) * excess_fraction);
    const double saved_us =
        advisor_context.node_position_to_cost_microseconds[sdpa_position] * excess_fraction;

    AdvisorFinding finding;
    finding.rule_id = "sparse_full_scan_sdpa";
    finding.category = "memory_traffic";
    finding.severity = classify_savings_severity(
        saved_us, advisor_context.total_reference_microseconds, saved_bytes);
    finding.title = "Masked full-scan SDPA (" + sdpa_node->label + ") scans " +
                    std::to_string(key_length) + " keys for a " +
                    std::to_string(active_budget) + "-key sparse budget";
    finding.summary = "ScaledDotProductAttention " + sdpa_node->label +
                      " scans all " + std::to_string(key_length) +
                      " historical keys despite an upstream sparse selection bounding active keys "
                      "to " + std::to_string(active_budget) + " (" +
                      std::to_string(static_cast<int>(scan_ratio)) + "x scan amplification).";
    finding.recommendation = "Switch from dense masked SDPA to an indexed or block-sparse SDPA "
                             "kernel past the crossover context length so inactive key/value "
                             "blocks are skipped.";
    finding.node_positions = {keys_position, mask_position, sdpa_position};
    finding.estimated_savings_microseconds = saved_us;
    finding.estimated_savings_bytes = saved_bytes;
    finding.evidence = {
        {"active_budget", std::to_string(active_budget)},
        {"key_length", std::to_string(key_length)},
        {"scan_ratio", std::to_string(static_cast<int>(scan_ratio)) + "x"},
        {"sdpa_node", sdpa_node->label},
    };
    findings.push_back(std::move(finding));
  }
}

void evaluate_memory_ceiling_stall(const PlanAdvisorContext& advisor_context,
                                   std::vector<AdvisorFinding>& findings) {
  const double job_wall_us = advisor_context.job_totals.job_wall_microseconds;
  const double gpu_compute_us = advisor_context.gpu_timeline.measured_gpu_compute_microseconds;
  if (job_wall_us <= 0.0 || gpu_compute_us <= 0.0 ||
      job_wall_us < WALL_TO_GPU_GAP_RATIO * gpu_compute_us) {
    return;
  }
  const double unexplained_gap_us = job_wall_us - gpu_compute_us;
  if (unexplained_gap_us < WALL_GAP_MIN_MICROSECONDS) {
    return;
  }
  bool has_limit = false;
  std::int64_t lowest_headroom_bytes = 0;
  for (const WiredMemorySample& sample : advisor_context.serial_telemetry.wired_memory_samples) {
    if (sample.wire_limit_bytes == 0) {
      continue;
    }
    const std::int64_t headroom = wire_headroom_bytes(sample);
    if (!has_limit || headroom < lowest_headroom_bytes) {
      has_limit = true;
      lowest_headroom_bytes = headroom;
    }
  }
  if (!has_limit || lowest_headroom_bytes >= LOW_WIRE_HEADROOM_THRESHOLD_BYTES) {
    return;
  }

  AdvisorFinding finding;
  finding.rule_id = "memory_ceiling_stall";
  finding.category = "memory_traffic";
  finding.severity = AdvisorSeverity::high_impact;
  finding.title = "Unexplained wall-time gap (" + format_microseconds(unexplained_gap_us) +
                  ") under tight wired-memory headroom";
  finding.summary = "Uninstrumented job wall (" + format_microseconds(job_wall_us) +
                    ") exceeds measured GPU execution (" + format_microseconds(gpu_compute_us) +
                    ") by " + format_microseconds(unexplained_gap_us) +
                    " while system wired memory reached within " +
                    (lowest_headroom_bytes < 0
                         ? "0 B (crossed wire limit)"
                         : format_bytes(static_cast<std::size_t>(lowest_headroom_bytes))) +
                    " of the wire limit.";
  finding.recommendation = "Reduce peak working-set allocation (smaller prefill chunk size, "
                           "in-place state updates, or lower active-memory ceiling pressure) to "
                           "eliminate allocator reclamation and OS paging stalls.";
  finding.estimated_savings_microseconds = unexplained_gap_us * 0.5;
  finding.evidence = {
      {"job_wall_us", format_microseconds(job_wall_us)},
      {"lowest_wire_headroom_bytes", std::to_string(lowest_headroom_bytes)},
      {"measured_gpu_compute_us", format_microseconds(gpu_compute_us)},
      {"unexplained_gap_us", format_microseconds(unexplained_gap_us)},
  };
  findings.push_back(std::move(finding));
}

} // namespace

void evaluate_memory_access_path_rule(const PlanAdvisorContext& advisor_context,
                                      std::vector<AdvisorFinding>& findings) {
  evaluate_roofline_saturation(advisor_context, findings);
  evaluate_sparse_full_scan_sdpa(advisor_context, findings);
  evaluate_memory_ceiling_stall(advisor_context, findings);
}

} // namespace mlx_perf
