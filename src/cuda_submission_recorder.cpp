#include "submission_recorder.h"

#include "cuda_gpu_synchronization.h"
#include "cuda_host_hand_off.h"
#include "cupti_session.h"
#include "dispatch_recorder.h"
#include "gpu_host_clock.h"
#include "recording_slots.h"
#include "wait_call_site.h"

#include <cuda.h>

#include <algorithm>
#include <cstdint>

namespace mlx_perf {

struct GraphLaunchEntry {
  std::uint32_t correlation_id = 0;
  double commit_host_seconds = 0.0;
};

struct SubmissionRecordingScope::RecordingState {
  // Each graph launch's CUPTI correlation id, watched in cupti_session until
  // its GPU span is read.
  std::vector<GraphLaunchEntry> launch_entries;
  int blocking_wait_count = 0;
  double blocking_wait_microseconds = 0.0;
  bool is_recording_wait_details = false;
  std::size_t launches_at_last_wait = 0;
  std::vector<BlockingWaitEvent> blocking_wait_events;
  EvaluationBoundaryListener* evaluation_boundary_listener = nullptr;
};

namespace {

using RecordingState = SubmissionRecordingScope::RecordingState;
using SubmissionSlots = RecordingSlots<RecordingState>;
using ActiveRecording = SubmissionSlots::ActiveRecording;

// When the calling thread's current wait began. A thread waits on one thing
// at a time, so one slot per thread is enough.
thread_local double wait_started_seconds = 0.0;

void record_graph_launch(RecordingState& recording_state, const DriverCall& driver_call) {
  recording_state.launch_entries.push_back(
      {driver_call.correlation_id, current_gpu_host_seconds()});
  watch_gpu_activity(driver_call.correlation_id);
}

// Looked up after the wait, never held across it: a process-wide recording's
// lock must not be held while a thread blocks on the GPU. A wait counts when
// a recording is open as it ends, as on Metal.
BlockingWaitCategory classify_cuda_wait_category(CUpti_CallbackId callback_id) {
  if (callback_id == CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize ||
      callback_id == CUPTI_DRIVER_TRACE_CBID_cuEventQuery) {
    return BlockingWaitCategory::eval_event_wait;
  }
  return BlockingWaitCategory::stream_synchronize;
}

void count_blocking_wait(BlockingWaitCategory wait_category) {
  const double wait_finished_seconds = current_gpu_host_seconds();
  const ActiveRecording active_recording;
  if (active_recording.recording_state() == nullptr) {
    return;
  }
  RecordingState& recording_state = *active_recording.recording_state();
  const double wait_duration_microseconds =
      std::max(0.0, (wait_finished_seconds - wait_started_seconds) * 1e6);
  ++recording_state.blocking_wait_count;
  recording_state.blocking_wait_microseconds += wait_duration_microseconds;
  if (recording_state.is_recording_wait_details) {
    const std::size_t current_launch_count = recording_state.launch_entries.size();
    const int launches_since_previous_wait =
        current_launch_count >= recording_state.launches_at_last_wait
            ? static_cast<int>(current_launch_count - recording_state.launches_at_last_wait)
            : 0;
    recording_state.launches_at_last_wait = current_launch_count;
    recording_state.blocking_wait_events.push_back(BlockingWaitEvent{
        wait_category, wait_duration_microseconds, launches_since_previous_wait,
        latest_recorded_dispatch_kernel_name(), capture_wait_caller_symbol()});
  }
  // Under the recording's lock, so the listener cannot be detached while it
  // runs; it only reads counters (see evaluation_boundary_listener.h).
  if (recording_state.evaluation_boundary_listener != nullptr) {
    recording_state.evaluation_boundary_listener->on_evaluation_boundary();
  }
}

class SubmissionObserver final : public DriverCallObserver {
 public:
  void on_driver_call(const DriverCall& driver_call) override {
    if (is_graph_launch(driver_call.callback_id)) {
      if (driver_call.is_entering) {
        const ActiveRecording active_recording;
        if (active_recording.recording_state() != nullptr) {
          record_graph_launch(*active_recording.recording_state(), driver_call);
        }
      }
      return;
    }
    // Every other observed call is a wait or a completion check. The clock
    // is read around each, recording or not: two clock reads, negligible
    // beside a wait for the GPU.
    if (driver_call.is_entering) {
      wait_started_seconds = current_gpu_host_seconds();
    } else if (counts_as_host_hand_off(driver_call.callback_id, driver_call.returned_result)) {
      count_blocking_wait(classify_cuda_wait_category(driver_call.callback_id));
    }
  }
};

// MLX commits each stream's work as one graph launch (cu::CommandEncoder::
// commit); a blocking eval waits on a CUDA event (cu::CudaEvent::wait,
// cudaEventSynchronize) and synchronize on the stream (cudaStreamSynchronize).
// The context-wide wait is included for callers that synchronize the device,
// and the event check MLX makes before it waits (cuda_host_hand_off).
constexpr CUpti_CallbackId OBSERVED_SUBMISSION_CALLS[] = {
    CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,           CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize,      CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
    CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz, CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize,
    CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2,     CUPTI_DRIVER_TRACE_CBID_cuEventQuery,
};

bool install_submission_observer() {
  static SubmissionObserver submission_observer;
  bool is_installed = true;
  for (const CUpti_CallbackId submission_call : OBSERVED_SUBMISSION_CALLS) {
    is_installed &= observe_driver_call(submission_call, &submission_observer);
  }
  return is_installed;
}

// Seconds on gpu_host_clock, which is the session's clock in nanoseconds.
GpuWindow to_gpu_window(const GpuActivitySpan& activity_span) {
  return GpuWindow{static_cast<double>(activity_span.started_nanoseconds) / 1e9,
                   static_cast<double>(activity_span.finished_nanoseconds) / 1e9};
}

} // namespace

bool install_submission_recorder() {
  static const bool is_installed = install_submission_observer();
  return is_installed;
}

SubmissionProgressSnapshot active_submission_progress() {
  const ActiveRecording active_recording;
  if (active_recording.recording_state() == nullptr) {
    return {};
  }
  const RecordingState& state = *active_recording.recording_state();
  return SubmissionProgressSnapshot{
      static_cast<int>(state.launch_entries.size()),
      state.blocking_wait_count,
      state.blocking_wait_microseconds};
}

SubmissionRecordingScope::SubmissionRecordingScope(RecordingReach recording_reach)
    : recording_state_(std::make_unique<RecordingState>()), recording_reach_(recording_reach) {
  enclosing_recording_state_ = SubmissionSlots::swap_open_recording(recording_reach_, recording_state_.get());
}

// Closed first, so no hook on another thread can add a launch while the
// watched ones are given up.
SubmissionRecordingScope::~SubmissionRecordingScope() {
  SubmissionSlots::swap_open_recording(recording_reach_, enclosing_recording_state_);
  for (const GraphLaunchEntry& entry : recording_state_->launch_entries) {
    take_gpu_activity_span(entry.correlation_id);
  }
}

// Paused while attached, like a take, so no hook reads the pointer mid-write.
void SubmissionRecordingScope::set_evaluation_boundary_listener(
    EvaluationBoundaryListener* evaluation_boundary_listener) {
  SubmissionSlots::swap_open_recording(recording_reach_, nullptr);
  recording_state_->evaluation_boundary_listener = evaluation_boundary_listener;
  SubmissionSlots::swap_open_recording(recording_reach_, recording_state_.get());
}

void SubmissionRecordingScope::set_record_wait_details(bool is_enabled) {
  SubmissionSlots::swap_open_recording(recording_reach_, nullptr);
  recording_state_->is_recording_wait_details = is_enabled;
  SubmissionSlots::swap_open_recording(recording_reach_, recording_state_.get());
}

SubmissionRecord SubmissionRecordingScope::finish_and_take_record() {
  // The profiler's own waits below are not the procedure's: recording
  // pauses while they run (and, process-wide, while the record is read).
  SubmissionSlots::swap_open_recording(recording_reach_, nullptr);
  wait_for_every_gpu_submission();
  flush_gpu_activity();
  SubmissionRecord submission_record;
  submission_record.committed_command_buffer_count =
      static_cast<int>(recording_state_->launch_entries.size());
  const double origin_seconds = recording_state_->launch_entries.empty()
      ? 0.0
      : recording_state_->launch_entries.front().commit_host_seconds;
  double previous_gpu_end_seconds = 0.0;
  bool has_previous_gpu_window = false;
  int buffer_index = 0;
  for (const GraphLaunchEntry& entry : recording_state_->launch_entries) {
    const GpuActivitySpan activity_span = take_gpu_activity_span(entry.correlation_id);
    if (activity_span.is_measured) {
      const GpuWindow window = to_gpu_window(activity_span);
      submission_record.command_buffer_windows.push_back(window);
      CommandBufferRecord buffer_record;
      buffer_record.command_buffer_index = buffer_index++;
      buffer_record.commit_host_microseconds =
          std::max(0.0, (entry.commit_host_seconds - origin_seconds) * 1e6);
      buffer_record.gpu_start_microseconds =
          std::max(0.0, (window.started_seconds - origin_seconds) * 1e6);
      buffer_record.gpu_end_microseconds =
          std::max(buffer_record.gpu_start_microseconds,
                   (window.finished_seconds - origin_seconds) * 1e6);
      buffer_record.submit_to_start_microseconds =
          std::max(0.0, (window.started_seconds - entry.commit_host_seconds) * 1e6);
      if (has_previous_gpu_window) {
        buffer_record.gpu_gap_before_microseconds =
            std::max(0.0, (window.started_seconds - previous_gpu_end_seconds) * 1e6);
        submission_record.total_command_buffer_gap_microseconds +=
            buffer_record.gpu_gap_before_microseconds;
      }
      previous_gpu_end_seconds = std::max(previous_gpu_end_seconds, window.finished_seconds);
      has_previous_gpu_window = true;
      submission_record.command_buffers.push_back(std::move(buffer_record));
    }
  }
  submission_record.blocking_wait_count = recording_state_->blocking_wait_count;
  submission_record.blocking_wait_microseconds = recording_state_->blocking_wait_microseconds;
  submission_record.blocking_wait_events = std::move(recording_state_->blocking_wait_events);
  EvaluationBoundaryListener* evaluation_boundary_listener = recording_state_->evaluation_boundary_listener;
  const bool is_recording_wait_details = recording_state_->is_recording_wait_details;
  *recording_state_ = RecordingState{};
  recording_state_->evaluation_boundary_listener = evaluation_boundary_listener;
  recording_state_->is_recording_wait_details = is_recording_wait_details;
  SubmissionSlots::swap_open_recording(recording_reach_, recording_state_.get());
  return submission_record;
}

} // namespace mlx_perf
