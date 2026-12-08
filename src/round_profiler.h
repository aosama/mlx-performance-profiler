#pragma once

// Multi-stage round profiler (#73): observes a multi-evaluation round (such as
// target verify + draft chain + top-k sampling + host readback) without
// inserting extra GPU synchronizations, attributing GPU busy time, host stalls,
// blocking waits, and repeated heavyweight projections across stages.

#include "dispatch_occupancy.h"
#include "dispatch_recorder.h"
#include "gpu_device_facts.h"
#include "host_span_recorder.h"
#include "submission_recorder.h"

#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace mlx_perf {

struct RoundStageInput {
  std::string stage_name;
  double start_microseconds = 0.0;
  double end_microseconds = 0.0;
  SubmissionRecord submission_record;
  std::vector<KernelDispatch> kernel_dispatches;
  std::vector<HostSpan> host_spans;
};

struct RoundStageMetrics {
  std::string stage_name;
  double start_microseconds = 0.0;
  double end_microseconds = 0.0;
  double wall_microseconds = 0.0;
  double gpu_busy_microseconds = 0.0;
  double gpu_idle_microseconds = 0.0;
  double blocking_wait_microseconds = 0.0;
  double host_span_microseconds = 0.0;
  int blocking_wait_count = 0;
  int command_buffer_count = 0;
  int kernel_dispatch_count = 0;
  std::vector<HostSpan> host_spans;
};

struct RepeatedProjectionWarning {
  std::string kernel_function_name;
  std::vector<std::string> stage_names;
  int total_launch_count = 0;
};

struct RoundProfileResult {
  std::string round_name;
  double round_wall_microseconds = 0.0;
  double total_gpu_busy_microseconds = 0.0;
  double total_gpu_idle_microseconds = 0.0;
  double gpu_utilization_share = 0.0;
  double total_blocking_wait_microseconds = 0.0;
  double total_host_span_microseconds = 0.0;
  int total_blocking_wait_count = 0;
  int total_command_buffer_count = 0;
  int total_kernel_dispatch_count = 0;
  GpuDeviceFacts gpu_device_facts;
  std::vector<RoundStageMetrics> stages;
  std::vector<RepeatedProjectionWarning> repeated_projections;
};

// Pure aggregation over recorded stages (no GPU needed; unit-tested directly).
RoundProfileResult summarize_round_stages(const std::string& round_name,
                                          double round_wall_microseconds,
                                          const std::vector<RoundStageInput>& stage_inputs,
                                          const GpuDeviceFacts& gpu_device_facts);

// Live multi-stage profiler wrapping SubmissionRecordingScope,
// DispatchRecordingScope, and HostSpanRecordingScope across a round.
class RoundProfiler {
 public:
  explicit RoundProfiler(std::string round_name,
                         RecordingReach recording_reach = RecordingReach::calling_thread);
  ~RoundProfiler();
  RoundProfiler(const RoundProfiler&) = delete;
  RoundProfiler& operator=(const RoundProfiler&) = delete;

  void begin_stage(const std::string& stage_name);
  void end_stage();

  // Ends any open stage, waits for remaining submissions, and summarizes the round.
  RoundProfileResult finish_round();

 private:
  using Clock = std::chrono::steady_clock;

  double elapsed_microseconds() const;

  std::string round_name_;
  RecordingReach recording_reach_;
  Clock::time_point round_started_at_;
  bool is_stage_open_ = false;
  std::string active_stage_name_;
  double active_stage_started_us_ = 0.0;
  std::unique_ptr<SubmissionRecordingScope> active_submission_scope_;
  std::unique_ptr<DispatchRecordingScope> active_dispatch_scope_;
  std::unique_ptr<HostSpanRecordingScope> active_host_span_scope_;
  std::vector<RoundStageInput> stage_inputs_;
};

} // namespace mlx_perf
