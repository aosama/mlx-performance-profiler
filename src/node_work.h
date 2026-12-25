#pragma once

// Node work: one concern only — what one operation has to move and compute,
// as plain numbers. Filled by node_work_estimate from the captured graph and
// judged against the machine's ceilings by work_limits; free of MLX so both
// the judgement and the reports are tested without a GPU.

#include <cstdint>
#include <string_view>

namespace mlx_perf {

// Whether a node's work counts were inferred by the profiler from MLX's
// graph or explicitly declared by the caller for a custom kernel (#65).
enum class WorkSource { inferred, caller_declared };

// Whether a SliceUpdate mutated its destination buffer in place or copied the
// full destination tensor (#126).
enum class BufferDonationStatus {
  unknown,
  donated_in_place,
  failed_retained_input,
  failed_multi_consumer,
  failed_non_contiguous,
};

std::string_view buffer_donation_status_name(BufferDonationStatus status);

struct NodeWork {
  // Every distinct input at its stored size, and every output. Counted as
  // traffic to and from unified memory: a small intermediate that stays in a
  // cache between kernels is counted all the same, so for small tensors the
  // figure can sit above the true traffic. Weights dominate the large
  // kernels, where it is close.
  std::uint64_t bytes_read = 0;
  std::uint64_t bytes_written = 0;
  // Two operations per multiply-add. Counted for the matrix-multiply family
  // and fused attention only; other operations leave it uncounted rather
  // than guess, and a reader sees null.
  bool is_arithmetic_counted = false;
  double arithmetic_operations = 0.0;
  // A gathered multiply (GatherQMM, GatherMM) reads only the experts its
  // indices name. Until those indices are read (after evaluation),
  // bytes_read counts every expert and gathered_experts_used stays 0.
  bool is_gathered = false;
  int gathered_experts_total = 0;
  int gathered_experts_used = 0;
  std::uint64_t gathered_weight_bytes_all_experts = 0;
  std::uintptr_t gathered_index_array_id = 0;
  // SliceUpdate buffer-donation tracking (#126): narrowed to 2 × patch_bytes
  // when donated in place, or kept at full copy-on-write bytes when donation failed.
  bool is_slice_update = false;
  std::uint64_t slice_update_destination_bytes = 0;
  std::uint64_t slice_update_patch_bytes = 0;
  BufferDonationStatus donation_status = BufferDonationStatus::unknown;
  WorkSource work_source = WorkSource::inferred;
};

// "inferred" or "caller_declared".
std::string_view work_source_name(WorkSource work_source);

// True when a node or stage moved bytes or has positive counted arithmetic.
inline bool has_recorded_work(const NodeWork& node_work) {
  return (node_work.bytes_read + node_work.bytes_written > 0) ||
         (node_work.is_arithmetic_counted && node_work.arithmetic_operations > 0.0);
}

// Adds `addend` into `total`: a stage's work is its members' work. The
// arithmetic total holds the members that counted theirs and is counted when
// any did. Members left uncounted (elementwise, normalization) do little
// arithmetic beside a stage's multiplies, so the total stays a fair floor.
void add_node_work(NodeWork& total, const NodeWork& addend);

} // namespace mlx_perf
