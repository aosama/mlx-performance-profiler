#include "advisor_rules/gemm_fusion_readiness_rule.h"

#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace mlx_perf {
namespace {

constexpr double NATIVE_GEMM_CEILING_SHARE_THRESHOLD = 0.60;
constexpr double LIGHTWEIGHT_EPILOGUE_MAX_SHARE = 0.15;
constexpr double MIN_GEMM_COMPUTE_MICROSECONDS = 80.0;

bool is_native_gemm_op(const std::string& op_name) {
  return op_name == "Matmul" || op_name == "QuantizedMatmul" || op_name == "AddMM";
}

bool is_lightweight_epilogue_op(const std::string& op_name) {
  return op_name == "Maximum" || op_name == "ReLU" || op_name == "Sum" || op_name == "Mean" ||
         op_name == "Multiply" || op_name == "Add" || op_name == "Divide" || op_name == "Select" ||
         op_name == "Where" || op_name == "Sigmoid" || op_name == "Silu" || op_name == "Softmax";
}

std::string format_percent_value(double share) {
  char formatted[24];
  std::snprintf(formatted, sizeof(formatted), "%.1f%%", share * 100.0);
  return formatted;
}

double collect_epilogue_chain(const PlanAdvisorContext& advisor_context,
                              int gemm_position,
                              std::vector<int>& chain_positions) {
  double epilogue_us = 0.0;
  int current = gemm_position;
  for (int hop = 0; hop < 4; ++hop) {
    const std::vector<int>& consumers = advisor_context.node_position_to_consumers[current];
    if (consumers.size() != 1) {
      break;
    }
    const int next_pos = consumers.front();
    const GraphNode* next_node = advisor_context.gpu_timeline.nodes[next_pos].node;
    if (next_node == nullptr || !is_lightweight_epilogue_op(next_node->op_name)) {
      break;
    }
    chain_positions.push_back(next_pos);
    epilogue_us += advisor_context.node_position_to_cost_microseconds[next_pos];
    current = next_pos;
  }
  return epilogue_us;
}

} // namespace

void evaluate_gemm_fusion_readiness_rule(const PlanAdvisorContext& advisor_context,
                                         std::vector<AdvisorFinding>& findings) {
  const int node_count = static_cast<int>(advisor_context.gpu_timeline.nodes.size());
  for (int node_position = 0; node_position < node_count; ++node_position) {
    const GraphNode* gemm_node = advisor_context.gpu_timeline.nodes[node_position].node;
    if (gemm_node == nullptr || !is_native_gemm_op(gemm_node->op_name)) {
      continue;
    }
    const double gemm_us = advisor_context.node_position_to_cost_microseconds[node_position];
    if (gemm_us < MIN_GEMM_COMPUTE_MICROSECONDS) {
      continue;
    }
    const WorkJudgement& judgement = advisor_context.node_position_to_work_judgement[node_position];
    if (!judgement.has_shares) {
      continue;
    }
    const double achieved_ceiling_share = std::max(
        judgement.data_movement_share,
        judgement.has_arithmetic_time ? judgement.arithmetic_share : 0.0);
    if (achieved_ceiling_share < NATIVE_GEMM_CEILING_SHARE_THRESHOLD) {
      continue;
    }

    std::vector<int> chain_positions = {node_position};
    const double epilogue_us = collect_epilogue_chain(advisor_context, node_position, chain_positions);
    if (chain_positions.size() <= 1 || epilogue_us <= 0.0) {
      continue;
    }
    const double chain_total_us = gemm_us + epilogue_us;
    const double epilogue_share = epilogue_us / chain_total_us;
    if (epilogue_share >= LIGHTWEIGHT_EPILOGUE_MAX_SHARE) {
      continue;
    }

    AdvisorFinding finding;
    finding.rule_id = "gemm_fusion_readiness";
    finding.category = "fusion_readiness";
    finding.severity = AdvisorSeverity::info;
    finding.title = "Keep native " + gemm_node->op_name + " (" +
                    format_percent_value(achieved_ceiling_share) + " ceiling); fuse epilogue only";
    finding.summary = gemm_node->op_name + " (" + format_microseconds(gemm_us) +
                      ") already reaches " + format_percent_value(achieved_ceiling_share) +
                      " of hardware ceiling while its " +
                      std::to_string(chain_positions.size() - 1) + "-op epilogue is only " +
                      format_percent_value(epilogue_share) + " (" +
                      format_microseconds(epilogue_us) + ") of chain GPU time.";
    finding.recommendation = "Keep MLX's native steel GEMM instead of writing a custom "
                             "simdgroup_matrix shader; fuse only the post-GEMM epilogue chain.";
    finding.node_positions = std::move(chain_positions);
    finding.estimated_savings_microseconds = epilogue_us * 0.5;
    finding.evidence = {
        {"gemm_op", gemm_node->op_name},
        {"achieved_ceiling_share", format_percent_value(achieved_ceiling_share)},
        {"epilogue_share", format_percent_value(epilogue_share)},
        {"gemm_compute_us", format_microseconds(gemm_us)},
        {"epilogue_compute_us", format_microseconds(epilogue_us)},
    };
    findings.push_back(std::move(finding));
  }
}

} // namespace mlx_perf
