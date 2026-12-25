#include "graph_build_timer.h"

#include "gpu_busy_time.h"
#include "gpu_host_clock.h"

#include <chrono>
#include <memory>

namespace mlx_perf {
namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* UNLABELLED_PASS_NAME = "unlabelled";

double microseconds_between(Clock::time_point started_at, Clock::time_point finished_at) {
  return std::chrono::duration<double, std::micro>(finished_at - started_at).count();
}

struct TimedBuildCapture {
  double call_microseconds = 0.0;
  double mid_build_gpu_busy_microseconds = 0.0;
  SubmissionRecord mid_build_submissions;
  std::vector<HostSpan> host_spans;
};

bool should_record_mid_build_wait_details(const std::string& pass_name) {
  // Never symbolize stack frames on judged timing rounds (`job_wall`, `gpu_span`).
  return pass_name == "stream_discovery" || pass_name == "timeline" || pass_name == "serial";
}

template <typename BuildAction>
auto execute_with_build_capture(BuildAction&& build_action,
                                bool record_wait_details,
                                TimedBuildCapture& capture) {
  const bool observe_submissions = install_submission_recorder();
  HostSpanRecordingScope host_span_scope;
  std::unique_ptr<SubmissionRecordingScope> submission_scope =
      observe_submissions ? std::make_unique<SubmissionRecordingScope>() : nullptr;
  if (submission_scope && record_wait_details) {
    submission_scope->set_record_wait_details(true);
  }
  const double gpu_host_started_seconds = observe_submissions ? current_gpu_host_seconds() : 0.0;
  const Clock::time_point started_at = Clock::now();
  auto built_output = build_action();
  capture.call_microseconds = microseconds_between(started_at, Clock::now());
  const double gpu_host_finished_seconds = observe_submissions ? current_gpu_host_seconds() : 0.0;
  capture.mid_build_submissions =
      submission_scope ? submission_scope->finish_and_take_record() : SubmissionRecord{};
  if (!capture.mid_build_submissions.command_buffer_windows.empty()) {
    capture.mid_build_gpu_busy_microseconds = measure_gpu_busy_microseconds(
        capture.mid_build_submissions.command_buffer_windows,
        gpu_host_started_seconds, gpu_host_finished_seconds);
  }
  capture.host_spans = host_span_scope.take_spans();
  return built_output;
}

} // namespace

TimedGraphFactory::TimedGraphFactory(const GraphFactory& timed_factory)
    : timed_factory_(timed_factory) {}

void TimedGraphFactory::begin_pass(const std::string& pass_name) {
  GraphBuildPass pass;
  pass.pass_name = pass_name;
  build_passes_.push_back(std::move(pass));
}

// A call that throws is not recorded: it built no graph, and the exception
// carries the job's failure to the caller unchanged.
std::vector<mlx::core::array> TimedGraphFactory::build_fresh_graph() const {
  const std::string active_pass = build_passes_.empty() ? UNLABELLED_PASS_NAME
                                                        : build_passes_.back().pass_name;
  TimedBuildCapture capture;
  std::vector<mlx::core::array> output_arrays = execute_with_build_capture(
      [this]() { return timed_factory_.build_fresh_graph(); },
      should_record_mid_build_wait_details(active_pass), capture);
  record_call(capture.call_microseconds, capture.mid_build_gpu_busy_microseconds,
              capture.mid_build_submissions, std::move(capture.host_spans));
  return output_arrays;
}

std::vector<mlx::core::array> TimedGraphFactory::build_fresh_graph_for_round(
    int round_index) const {
  const std::string active_pass = build_passes_.empty() ? UNLABELLED_PASS_NAME
                                                        : build_passes_.back().pass_name;
  TimedBuildCapture capture;
  std::vector<mlx::core::array> output_arrays = execute_with_build_capture(
      [this, round_index]() { return timed_factory_.build_fresh_graph_for_round(round_index); },
      should_record_mid_build_wait_details(active_pass), capture);
  record_call(capture.call_microseconds, capture.mid_build_gpu_busy_microseconds,
              capture.mid_build_submissions, std::move(capture.host_spans));
  return output_arrays;
}

StagedGraph TimedGraphFactory::build_fresh_staged_graph() const {
  const std::string active_pass = build_passes_.empty() ? UNLABELLED_PASS_NAME
                                                        : build_passes_.back().pass_name;
  TimedBuildCapture capture;
  StagedGraph staged_graph = execute_with_build_capture(
      [this]() { return timed_factory_.build_fresh_staged_graph(); },
      should_record_mid_build_wait_details(active_pass), capture);
  record_call(capture.call_microseconds, capture.mid_build_gpu_busy_microseconds,
              capture.mid_build_submissions, std::move(capture.host_spans));
  return staged_graph;
}

void TimedGraphFactory::record_call(double call_microseconds,
                                    double mid_build_gpu_busy_microseconds,
                                    const SubmissionRecord& mid_build_submissions,
                                    std::vector<HostSpan> call_host_spans) const {
  if (build_passes_.empty()) {
    GraphBuildPass pass;
    pass.pass_name = UNLABELLED_PASS_NAME;
    build_passes_.push_back(std::move(pass));
  }
  GraphBuildPass& current_pass = build_passes_.back();
  current_pass.call_microseconds.push_back(call_microseconds);
  current_pass.mid_build_command_buffer_count +=
      mid_build_submissions.committed_command_buffer_count;
  current_pass.mid_build_blocking_wait_count += mid_build_submissions.blocking_wait_count;
  current_pass.mid_build_blocking_wait_microseconds +=
      mid_build_submissions.blocking_wait_microseconds;
  current_pass.mid_build_gpu_busy_microseconds += mid_build_gpu_busy_microseconds;
  for (const BlockingWaitEvent& wait_event : mid_build_submissions.blocking_wait_events) {
    current_pass.mid_build_wait_events.push_back(wait_event);
  }
  for (HostSpan& span : call_host_spans) {
    current_pass.host_spans.push_back(std::move(span));
  }
}

} // namespace mlx_perf
