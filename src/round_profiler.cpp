#include "round_profiler.h"

#include "gpu_busy_time.h"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

namespace mlx_perf {
namespace {

bool looks_like_heavy_projection_kernel(const KernelDispatch& kernel_dispatch) {
  const std::string& kernel_name = kernel_dispatch.kernel_function_name;
  if (kernel_name.empty()) {
    return false;
  }
  const bool is_matmul_family =
      kernel_name.find("qmm") != std::string::npos ||
      kernel_name.find("qmv") != std::string::npos ||
      kernel_name.find("gemm") != std::string::npos ||
      kernel_name.find("gemv") != std::string::npos ||
      kernel_name.find("lm_head") != std::string::npos;
  return is_matmul_family && count_threadgroups(kernel_dispatch) >= 64;
}

double sum_top_level_host_spans(const std::vector<HostSpan>& host_spans) {
  double total_microseconds = 0.0;
  for (const HostSpan& span : host_spans) {
    if (span.depth == 0) {
      total_microseconds += span.duration_microseconds();
    }
  }
  return total_microseconds;
}

double union_gpu_busy_microseconds(const std::vector<GpuWindow>& windows) {
  if (windows.empty()) {
    return 0.0;
  }
  double earliest_start = windows.front().started_seconds;
  double latest_end = windows.front().finished_seconds;
  for (const GpuWindow& window : windows) {
    earliest_start = std::min(earliest_start, window.started_seconds);
    latest_end = std::max(latest_end, window.finished_seconds);
  }
  return measure_gpu_busy_microseconds(windows, earliest_start, latest_end);
}

std::vector<RepeatedProjectionWarning> detect_repeated_heavy_projections(
    const std::vector<RoundStageInput>& stage_inputs) {
  struct ProjectionSighting {
    std::set<std::string> stage_names;
    int launch_count = 0;
  };
  std::map<std::string, ProjectionSighting> kernel_to_sighting;
  for (const RoundStageInput& stage_input : stage_inputs) {
    for (const KernelDispatch& dispatch : stage_input.kernel_dispatches) {
      if (!looks_like_heavy_projection_kernel(dispatch)) {
        continue;
      }
      ProjectionSighting& sighting = kernel_to_sighting[dispatch.kernel_function_name];
      sighting.stage_names.insert(stage_input.stage_name);
      ++sighting.launch_count;
    }
  }
  std::vector<RepeatedProjectionWarning> warnings;
  for (const auto& [kernel_name, sighting] : kernel_to_sighting) {
    if (sighting.stage_names.size() >= 2) {
      warnings.push_back(RepeatedProjectionWarning{
          kernel_name,
          std::vector<std::string>(sighting.stage_names.begin(), sighting.stage_names.end()),
          sighting.launch_count});
    }
  }
  return warnings;
}

RoundStageMetrics summarize_single_stage(const RoundStageInput& stage_input) {
  RoundStageMetrics stage_metrics;
  stage_metrics.stage_name = stage_input.stage_name;
  stage_metrics.start_microseconds = stage_input.start_microseconds;
  stage_metrics.end_microseconds = stage_input.end_microseconds;
  stage_metrics.wall_microseconds =
      std::max(0.0, stage_input.end_microseconds - stage_input.start_microseconds);
  stage_metrics.gpu_busy_microseconds =
      union_gpu_busy_microseconds(stage_input.submission_record.command_buffer_windows);
  stage_metrics.gpu_idle_microseconds =
      std::max(0.0, stage_metrics.wall_microseconds - stage_metrics.gpu_busy_microseconds);
  stage_metrics.blocking_wait_microseconds =
      stage_input.submission_record.blocking_wait_microseconds;
  stage_metrics.blocking_wait_count = stage_input.submission_record.blocking_wait_count;
  stage_metrics.command_buffer_count =
      stage_input.submission_record.committed_command_buffer_count;
  stage_metrics.kernel_dispatch_count = static_cast<int>(stage_input.kernel_dispatches.size());
  stage_metrics.host_spans = stage_input.host_spans;
  stage_metrics.host_span_microseconds = sum_top_level_host_spans(stage_input.host_spans);
  return stage_metrics;
}

} // namespace

RoundProfileResult summarize_round_stages(const std::string& round_name,
                                          double round_wall_microseconds,
                                          const std::vector<RoundStageInput>& stage_inputs,
                                          const GpuDeviceFacts& gpu_device_facts) {
  RoundProfileResult round_profile;
  round_profile.round_name = round_name;
  round_profile.round_wall_microseconds = std::max(0.0, round_wall_microseconds);
  round_profile.gpu_device_facts = gpu_device_facts;

  std::vector<GpuWindow> all_gpu_windows;
  for (const RoundStageInput& stage_input : stage_inputs) {
    RoundStageMetrics stage_metrics = summarize_single_stage(stage_input);
    all_gpu_windows.insert(all_gpu_windows.end(),
                           stage_input.submission_record.command_buffer_windows.begin(),
                           stage_input.submission_record.command_buffer_windows.end());
    round_profile.total_blocking_wait_microseconds += stage_metrics.blocking_wait_microseconds;
    round_profile.total_blocking_wait_count += stage_metrics.blocking_wait_count;
    round_profile.total_command_buffer_count += stage_metrics.command_buffer_count;
    round_profile.total_kernel_dispatch_count += stage_metrics.kernel_dispatch_count;
    round_profile.total_host_span_microseconds += stage_metrics.host_span_microseconds;
    round_profile.stages.push_back(std::move(stage_metrics));
  }

  round_profile.total_gpu_busy_microseconds = union_gpu_busy_microseconds(all_gpu_windows);
  round_profile.total_gpu_idle_microseconds =
      std::max(0.0, round_profile.round_wall_microseconds - round_profile.total_gpu_busy_microseconds);
  round_profile.gpu_utilization_share = round_profile.round_wall_microseconds > 0.0
      ? std::min(1.0, round_profile.total_gpu_busy_microseconds / round_profile.round_wall_microseconds)
      : 0.0;
  round_profile.repeated_projections = detect_repeated_heavy_projections(stage_inputs);
  return round_profile;
}

RoundProfiler::RoundProfiler(std::string round_name, RecordingReach recording_reach)
    : round_name_(std::move(round_name)),
      recording_reach_(recording_reach),
      round_started_at_(Clock::now()) {
  install_submission_recorder();
  install_dispatch_recorder();
}

RoundProfiler::~RoundProfiler() {
  if (is_stage_open_) {
    end_stage();
  }
}

double RoundProfiler::elapsed_microseconds() const {
  return std::chrono::duration<double, std::micro>(Clock::now() - round_started_at_).count();
}

void RoundProfiler::begin_stage(const std::string& stage_name) {
  if (is_stage_open_) {
    end_stage();
  }
  active_stage_name_ = stage_name;
  active_stage_started_us_ = elapsed_microseconds();
  active_submission_scope_ = std::make_unique<SubmissionRecordingScope>(recording_reach_);
  active_dispatch_scope_ = std::make_unique<DispatchRecordingScope>(recording_reach_);
  active_host_span_scope_ =
      std::make_unique<HostSpanRecordingScope>(RecordingReach::whole_process);
  is_stage_open_ = true;
}

void RoundProfiler::end_stage() {
  if (!is_stage_open_) {
    return;
  }
  RoundStageInput stage_input;
  stage_input.stage_name = active_stage_name_;
  stage_input.start_microseconds = active_stage_started_us_;
  stage_input.end_microseconds = elapsed_microseconds();
  if (active_submission_scope_) {
    stage_input.submission_record = active_submission_scope_->finish_and_take_record();
    active_submission_scope_.reset();
  }
  if (active_dispatch_scope_) {
    stage_input.kernel_dispatches = active_dispatch_scope_->take_recorded_dispatches();
    active_dispatch_scope_.reset();
  }
  if (active_host_span_scope_) {
    stage_input.host_spans = active_host_span_scope_->take_spans();
    active_host_span_scope_.reset();
  }
  stage_inputs_.push_back(std::move(stage_input));
  is_stage_open_ = false;
}

RoundProfileResult RoundProfiler::finish_round() {
  if (is_stage_open_) {
    end_stage();
  }
  const double total_wall_us = elapsed_microseconds();
  return summarize_round_stages(round_name_, total_wall_us, stage_inputs_, read_gpu_device_facts());
}

} // namespace mlx_perf
