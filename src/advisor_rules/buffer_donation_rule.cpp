#include "advisor_rules/buffer_donation_rule.h"

#include "text_format.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace mlx_perf {
namespace {

constexpr std::uint64_t MIN_AVOIDABLE_COPY_BYTES = 64ULL * 1024ULL;
constexpr std::uint64_t MIN_DESTINATION_TO_PATCH_RATIO = 4;

bool is_failed_donation(BufferDonationStatus status) {
  return status == BufferDonationStatus::failed_retained_input ||
         status == BufferDonationStatus::failed_multi_consumer ||
         status == BufferDonationStatus::failed_non_contiguous;
}

std::string describe_failure_cause(BufferDonationStatus status) {
  switch (status) {
    case BufferDonationStatus::failed_retained_input:
      return "an external array handle or view still retained the destination buffer";
    case BufferDonationStatus::failed_multi_consumer:
      return "the destination tensor had multiple consumers in the graph";
    case BufferDonationStatus::failed_non_contiguous:
      return "the destination tensor was not row-contiguous";
    case BufferDonationStatus::unknown:
    case BufferDonationStatus::donated_in_place:
      break;
  }
  return "buffer donation was unavailable";
}

std::string recommend_donation_fix(BufferDonationStatus status) {
  switch (status) {
    case BufferDonationStatus::failed_retained_input:
      return "Drop or overwrite external array/view handles to the destination tensor before "
             "evaluating SliceUpdate so MLX has unique ownership and donates the buffer in place.";
    case BufferDonationStatus::failed_multi_consumer:
      return "Order reads of the pre-update tensor before SliceUpdate or detach unused views "
             "so SliceUpdate is the sole consumer of the destination buffer.";
    case BufferDonationStatus::failed_non_contiguous:
      return "Keep persistent cache/ring destination buffers row-contiguous so SliceUpdate "
             "mutates target slices in place without materializing a contiguous copy.";
    case BufferDonationStatus::unknown:
    case BufferDonationStatus::donated_in_place:
      break;
  }
  return "Ensure the destination tensor is row-contiguous and uniquely owned at SliceUpdate.";
}

double estimate_copy_savings_us(const PlanAdvisorContext& advisor_context,
                                int node_position,
                                std::uint64_t destination_bytes,
                                std::uint64_t patch_bytes,
                                std::uint64_t avoidable_copy_bytes) {
  const double measured_cost_us =
      advisor_context.node_position_to_cost_microseconds[node_position];
  const std::uint64_t total_copy_traffic = 2ULL * destination_bytes + patch_bytes;
  if (measured_cost_us > 0.0 && total_copy_traffic > 0) {
    const double avoidable_fraction =
        static_cast<double>(avoidable_copy_bytes) / static_cast<double>(total_copy_traffic);
    return measured_cost_us * std::clamp(avoidable_fraction, 0.0, 0.98);
  }
  const double bandwidth_bps = advisor_context.machine_ceilings.memory_read_bytes_per_second;
  return bandwidth_bps > 0.0
      ? (static_cast<double>(avoidable_copy_bytes) / bandwidth_bps) * 1e6
      : 0.0;
}

} // namespace

void evaluate_buffer_donation_rule(const PlanAdvisorContext& advisor_context,
                                   std::vector<AdvisorFinding>& findings) {
  const int node_count = static_cast<int>(advisor_context.gpu_timeline.nodes.size());
  for (int position = 0; position < node_count; ++position) {
    const GraphNode* node = advisor_context.gpu_timeline.nodes[position].node;
    if (node == nullptr || node->op_name != "SliceUpdate" || !node->work.is_slice_update) {
      continue;
    }
    const NodeWork& work = node->work;
    if (!is_failed_donation(work.donation_status) ||
        work.slice_update_destination_bytes <= work.slice_update_patch_bytes) {
      continue;
    }
    const std::uint64_t patch_floor = std::max<std::uint64_t>(1, work.slice_update_patch_bytes);
    if (work.slice_update_destination_bytes / patch_floor < MIN_DESTINATION_TO_PATCH_RATIO) {
      continue;
    }
    const std::uint64_t avoidable_copy_bytes =
        2ULL * (work.slice_update_destination_bytes - work.slice_update_patch_bytes);
    if (avoidable_copy_bytes < MIN_AVOIDABLE_COPY_BYTES) {
      continue;
    }
    const double savings_us = estimate_copy_savings_us(
        advisor_context, position, work.slice_update_destination_bytes,
        work.slice_update_patch_bytes, avoidable_copy_bytes);
    AdvisorFinding finding;
    finding.rule_id = "failed_inplace_buffer_donation";
    finding.category = "memory_traffic";
    finding.kernel_family = "SliceUpdate";
    finding.severity = std::max(
        AdvisorSeverity::warning,
        classify_savings_severity(savings_us, advisor_context.total_reference_microseconds,
                                  avoidable_copy_bytes));
    finding.title = "SliceUpdate copied " + format_bytes(work.slice_update_destination_bytes) +
                    " destination buffer to update " + format_bytes(work.slice_update_patch_bytes);
    finding.summary = "SliceUpdate " + node->label + " " + node->shape_string +
                      " could not donate its destination buffer in place because " +
                      describe_failure_cause(work.donation_status) + ", causing " +
                      format_bytes(avoidable_copy_bytes) +
                      " of avoidable copy-on-write DRAM traffic.";
    finding.recommendation = recommend_donation_fix(work.donation_status);
    finding.node_positions = {position};
    finding.estimated_savings_microseconds = savings_us;
    finding.estimated_savings_bytes = avoidable_copy_bytes;
    finding.evidence = {
        {"donation_status", std::string(buffer_donation_status_name(work.donation_status))},
        {"destination_bytes", std::to_string(work.slice_update_destination_bytes)},
        {"patch_bytes", std::to_string(work.slice_update_patch_bytes)},
        {"avoidable_copy_bytes", std::to_string(avoidable_copy_bytes)},
    };
    findings.push_back(std::move(finding));
  }
}

} // namespace mlx_perf
