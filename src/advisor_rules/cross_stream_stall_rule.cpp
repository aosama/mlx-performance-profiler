#include "advisor_rules/cross_stream_stall_rule.h"

#include "mixed_stream_overlap.h"
#include "storage_io_attribution.h"
#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <utility>

namespace mlx_perf {
namespace {

constexpr double MIN_CROSS_STREAM_STALL_MICROSECONDS = 250.0;
constexpr double MIN_CROSS_STREAM_STALL_SHARE = 0.05;
constexpr double MIN_REPORTED_PRODUCER_STALL_MICROSECONDS = 10.0;
constexpr double MIN_REPORTED_PRODUCER_STALL_SHARE = 0.01;
constexpr double MIN_STORAGE_IO_STALL_MICROSECONDS = 250.0;
constexpr double SMALL_IO_MAX_MEAN_BYTES_PER_OP = 256.0 * 1024.0;
constexpr double LOW_STORAGE_BANDWIDTH_GIB_PER_S = 1.0;

std::string format_gib_per_second(double gib_per_s) {
  char formatted[32];
  std::snprintf(formatted, sizeof(formatted), "%.2f GiB/s", gib_per_s);
  return formatted;
}

std::string format_percent_share(double fraction) {
  char formatted[24];
  std::snprintf(formatted, sizeof(formatted), "%.1f%%", fraction * 100.0);
  return formatted;
}

struct BlockingCpuSummary {
  double total_gpu_stall_microseconds = 0.0;
  std::vector<int> participating_positions;
  std::vector<std::pair<std::string, double>> top_cpu_producers;
};

void collect_stalled_cpu_gpu_edges(const PlanAdvisorContext& advisor_context,
                                   std::set<int>& blocking_cpu_positions,
                                   std::set<int>& stalled_gpu_positions,
                                   double& summed_gpu_stall_microseconds) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const NodeTimeline& node_timeline = timeline_nodes[node_position];
    const GraphNode* graph_node = node_timeline.node;
    if (graph_node == nullptr || !is_gpu_stream(advisor_context.gpu_timeline, graph_node->stream_index)) {
      continue;
    }
    const double stall_us = node_timeline.breakdown.wait_on_dependency_microseconds;
    if (stall_us <= 0.0) {
      continue;
    }
    bool waited_on_cpu_producer = false;
    for (const int producer_position : node_timeline.cross_stream_producer_positions) {
      if (producer_position < 0 ||
          static_cast<std::size_t>(producer_position) >= timeline_nodes.size()) {
        continue;
      }
      const GraphNode* producer_node = timeline_nodes[producer_position].node;
      if (producer_node != nullptr &&
          !is_gpu_stream(advisor_context.gpu_timeline, producer_node->stream_index)) {
        blocking_cpu_positions.insert(producer_position);
        waited_on_cpu_producer = true;
      }
    }
    if (waited_on_cpu_producer) {
      summed_gpu_stall_microseconds += stall_us;
      stalled_gpu_positions.insert(node_position);
    }
  }
}

BlockingCpuSummary collect_blocking_cpu_producers(const PlanAdvisorContext& advisor_context) {
  BlockingCpuSummary summary;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(advisor_context.gpu_timeline);
  std::set<int> blocking_cpu_positions;
  std::set<int> stalled_gpu_positions;
  collect_stalled_cpu_gpu_edges(advisor_context, blocking_cpu_positions, stalled_gpu_positions,
                                summary.total_gpu_stall_microseconds);
  // Cap summed per-node waits by the interval-union mixed-stream stall so
  // concurrent GPU streams never double-count the same CPU wait interval.
  if (overlap.is_mixed() && overlap.gpu_stalled_on_cpu_microseconds > 0.0) {
    summary.total_gpu_stall_microseconds = std::min(
        summary.total_gpu_stall_microseconds, overlap.gpu_stalled_on_cpu_microseconds);
  }

  for (const int cpu_position : blocking_cpu_positions) {
    summary.participating_positions.push_back(cpu_position);
    const GraphNode* producer_node = timeline_nodes[cpu_position].node;
    double attributed_us = advisor_context.node_position_to_cost_microseconds[cpu_position];
    if (static_cast<std::size_t>(cpu_position) < overlap.node_position_to_overlap.size() &&
        overlap.node_position_to_overlap[cpu_position].is_measured) {
      attributed_us =
          overlap.node_position_to_overlap[cpu_position].critical_path_gpu_stall_microseconds;
    }
    summary.top_cpu_producers.push_back(
        {producer_node->label + " (" + producer_node->op_name + ")", attributed_us});
  }
  for (const int gpu_position : stalled_gpu_positions) {
    summary.participating_positions.push_back(gpu_position);
  }
  std::sort(summary.top_cpu_producers.begin(), summary.top_cpu_producers.end(),
            [](const auto& left, const auto& right) { return left.second > right.second; });
  return summary;
}

std::string format_top_producers(const std::vector<std::pair<std::string, double>>& producers,
                                 double total_stall_us) {
  std::string text;
  std::size_t shown_count = 0;
  for (const auto& [producer_label, producer_us] : producers) {
    if (shown_count >= 3) {
      break;
    }
    const bool is_material = producer_us >= MIN_REPORTED_PRODUCER_STALL_MICROSECONDS &&
                             producer_us >= total_stall_us * MIN_REPORTED_PRODUCER_STALL_SHARE;
    if (shown_count > 0 && !is_material) {
      break;
    }
    if (shown_count > 0) {
      text += ", ";
    }
    text += producer_label + " " + format_microseconds(producer_us);
    ++shown_count;
  }
  return text;
}

void evaluate_storage_io_stall_findings(const PlanAdvisorContext& advisor_context,
                                        std::vector<AdvisorFinding>& findings) {
  std::vector<HostSpan> candidate_spans = advisor_context.gpu_timeline.execution_host_spans;
  if (candidate_spans.empty()) {
    for (const GraphBuildPass& pass : advisor_context.graph_build_passes) {
      if (pass.pass_name == "job_wall" || pass.pass_name == "timeline") {
        candidate_spans.insert(candidate_spans.end(), pass.host_spans.begin(),
                               pass.host_spans.end());
        break;
      }
    }
  }
  const StorageIoSummary io = summarize_storage_io_spans(candidate_spans);
  if (io.storage_io_microseconds < MIN_STORAGE_IO_STALL_MICROSECONDS || io.total_bytes() == 0) {
    return;
  }
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(advisor_context.gpu_timeline);
  std::vector<int> io_positions;
  for (const CorrelatedHostSpan& item : overlap.stall_decomposition.correlated_spans) {
    if (item.matched_node_position >= 0 && item.span.has_storage_io()) {
      io_positions.push_back(item.matched_node_position);
    }
  }

  const bool is_scattered_low_bw =
      io.total_io_operations >= 4 &&
      io.mean_transfer_bytes_per_op < SMALL_IO_MAX_MEAN_BYTES_PER_OP &&
      io.effective_bandwidth_gib_per_second < LOW_STORAGE_BANDWIDTH_GIB_PER_S;
  if (is_scattered_low_bw) {
    const double recoverable_us = io.storage_io_microseconds * 0.75;
    AdvisorFinding finding;
    finding.rule_id = "scattered_low_bandwidth_storage_io";
    finding.category = "storage_io";
    finding.kernel_family = "StorageIO";
    finding.severity = std::max(
        AdvisorSeverity::warning,
        classify_savings_severity(recoverable_us, advisor_context.total_reference_microseconds, 0));
    finding.title = "Scattered storage I/O (" + std::to_string(io.total_io_operations) +
                    " ops, " + format_bytes(static_cast<std::size_t>(io.mean_transfer_bytes_per_op)) +
                    "/op) achieved only " + format_gib_per_second(io.effective_bandwidth_gib_per_second);
    finding.summary =
        "Host storage spans moved " + format_bytes(static_cast<std::size_t>(io.total_bytes())) +
        " across " + std::to_string(io.total_io_operations) + " small I/O operations in " +
        format_microseconds(io.storage_io_microseconds) + " (" +
        format_gib_per_second(io.effective_bandwidth_gib_per_second) +
        "), indicating syscall fragmentation or uncoalesced random reads.";
    finding.recommendation =
        "Coalesce adjacent tensor/page reads into larger contiguous transfers (>= 1 MiB per "
        "pread/preadv) and review file-cache / read-ahead hints so streaming approaches peak "
        "NVMe bandwidth.";
    finding.node_positions = std::move(io_positions);
    finding.estimated_savings_microseconds = recoverable_us;
    finding.evidence = {
        {"effective_bandwidth_gib_per_s",
         format_gib_per_second(io.effective_bandwidth_gib_per_second)},
        {"io_operation_count", std::to_string(io.total_io_operations)},
        {"mean_transfer_bytes_per_op",
         std::to_string(static_cast<std::uint64_t>(io.mean_transfer_bytes_per_op))},
        {"storage_io_us", format_microseconds(io.storage_io_microseconds)},
        {"total_io_bytes", std::to_string(io.total_bytes())},
    };
    findings.push_back(std::move(finding));
    return;
  }

  const double critical_stall_us = overlap.is_mixed() && overlap.gpu_stalled_on_cpu_microseconds > 0.0
      ? std::min(io.storage_io_microseconds, overlap.gpu_stalled_on_cpu_microseconds)
      : 0.0;
  if (critical_stall_us >= MIN_STORAGE_IO_STALL_MICROSECONDS) {
    AdvisorFinding finding;
    finding.rule_id = "critical_path_storage_stall";
    finding.category = "storage_io";
    finding.kernel_family = "StorageIO";
    finding.severity = std::max(
        AdvisorSeverity::warning,
        classify_savings_severity(critical_stall_us,
                                  advisor_context.total_reference_microseconds + critical_stall_us,
                                  0));
    finding.title = "Critical-path storage I/O (" +
                    format_bytes(static_cast<std::size_t>(io.total_bytes())) + " at " +
                    format_gib_per_second(io.effective_bandwidth_gib_per_second) +
                    ") left GPU idle for " + format_microseconds(critical_stall_us);
    finding.summary =
        "CPU-stream storage transfers (" + format_bytes(static_cast<std::size_t>(io.total_bytes())) +
        " over " + format_microseconds(io.storage_io_microseconds) + " at " +
        format_gib_per_second(io.effective_bandwidth_gib_per_second) +
        ") executed synchronously on the GPU critical path.";
    finding.recommendation =
        "Double-buffer and prefetch upcoming layer weights/pages asynchronously while earlier GPU "
        "layers execute, or raise resident cache retention / narrower quantization to cut streamed "
        "bytes.";
    finding.node_positions = std::move(io_positions);
    finding.estimated_savings_microseconds = critical_stall_us;
    finding.evidence = {
        {"critical_gpu_stall_us", format_microseconds(critical_stall_us)},
        {"effective_bandwidth_gib_per_s",
         format_gib_per_second(io.effective_bandwidth_gib_per_second)},
        {"io_operation_count", std::to_string(io.total_io_operations)},
        {"storage_io_us", format_microseconds(io.storage_io_microseconds)},
        {"total_io_bytes", std::to_string(io.total_bytes())},
    };
    findings.push_back(std::move(finding));
  }
}

} // namespace

void evaluate_cross_stream_stall_rule(const PlanAdvisorContext& advisor_context,
                                      std::vector<AdvisorFinding>& findings) {
  evaluate_storage_io_stall_findings(advisor_context, findings);
  const BlockingCpuSummary summary = collect_blocking_cpu_producers(advisor_context);
  const double stall_us = summary.total_gpu_stall_microseconds;
  if (stall_us < MIN_CROSS_STREAM_STALL_MICROSECONDS) {
    return;
  }
  const double reference_us = advisor_context.total_reference_microseconds + stall_us;
  const double stall_share = reference_us > 0.0 ? stall_us / reference_us : 0.0;
  if (stall_share < MIN_CROSS_STREAM_STALL_SHARE) {
    return;
  }

  const std::string producers_text =
      format_top_producers(summary.top_cpu_producers, stall_us);
  AdvisorFinding finding;
  finding.rule_id = "cross_stream_cpu_stall";
  finding.category = "host_gpu_pipelining";
  finding.severity = classify_savings_severity(stall_us, reference_us, 0);
  finding.title = "GPU stalled " + format_microseconds(stall_us) + " (" +
                  format_percent_share(stall_share) + ") waiting on CPU stream producers";
  finding.summary = "GPU kernels waited " + format_microseconds(stall_us) +
                    " on cross-stream CPU dependencies (" + producers_text +
                    ") before launching.";
  finding.recommendation = "Prefetch or overlap CPU stream operations (such as streaming weight "
                           "Loads) ahead of the consuming GPU layer so cross-stream dependencies "
                           "are already satisfied when GPU kernels launch.";
  finding.node_positions = summary.participating_positions;
  finding.estimated_savings_microseconds = stall_us;
  finding.evidence = {
      {"blocking_cpu_producer_count", std::to_string(summary.top_cpu_producers.size())},
      {"gpu_stall_share", format_percent_share(stall_share)},
      {"gpu_stalled_on_cpu_us", format_microseconds(stall_us)},
      {"top_cpu_producers", producers_text},
  };
  findings.push_back(std::move(finding));
}

} // namespace mlx_perf
