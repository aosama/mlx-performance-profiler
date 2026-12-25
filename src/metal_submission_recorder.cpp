#include "submission_recorder.h"

#include "dispatch_recorder.h"
#include "gpu_host_clock.h"
#include "metal_object_classes.h"
#include "objc_method_hooks.h"
#include "recording_slots.h"
#include "wait_call_site.h"

#include "mlx/backend/metal/device.h"

#include <algorithm>
#include <cstdint>

namespace mlx_perf {

struct CommittedBufferEntry {
  MTL::CommandBuffer* command_buffer = nullptr;
  double commit_host_seconds = 0.0;
};

struct SubmissionRecordingScope::RecordingState {
  // Retained until read: MLX releases a buffer once it completes, and its
  // GPU window is read after that.
  std::vector<CommittedBufferEntry> committed_buffers;
  int blocking_wait_count = 0;
  double blocking_wait_microseconds = 0.0;
  bool is_recording_wait_details = false;
  std::size_t committed_buffers_at_last_wait = 0;
  std::vector<BlockingWaitEvent> blocking_wait_events;
  EvaluationBoundaryListener* evaluation_boundary_listener = nullptr;
};

namespace {

using RecordingState = SubmissionRecordingScope::RecordingState;

using SubmissionSlots = RecordingSlots<RecordingState>;
using ActiveRecording = SubmissionSlots::ActiveRecording;

using CommitImp = void (*)(id, SEL);
using WaitUntilCompletedImp = void (*)(id, SEL);
using WaitUntilSignaledValueImp = bool (*)(id, SEL, std::uint64_t, std::uint64_t);

CommitImp original_commit = nullptr;
WaitUntilCompletedImp original_wait_until_completed = nullptr;
WaitUntilSignaledValueImp original_wait_until_signaled_value = nullptr;

// Looked up after the wait, never held across it: a process-wide recording's
// lock must not be held while a thread blocks on the GPU. A wait counts when
// a recording is open as it ends.
void count_blocking_wait(double wait_started_seconds, BlockingWaitCategory wait_category) {
  const double wait_finished_seconds = current_gpu_host_seconds();
  const ActiveRecording active_recording;
  if (active_recording.recording_state() != nullptr) {
    RecordingState& recording_state = *active_recording.recording_state();
    const double wait_duration_microseconds =
        std::max(0.0, (wait_finished_seconds - wait_started_seconds) * 1e6);
    ++recording_state.blocking_wait_count;
    recording_state.blocking_wait_microseconds += wait_duration_microseconds;
    if (recording_state.is_recording_wait_details) {
      const std::size_t current_buffer_count = recording_state.committed_buffers.size();
      const int buffers_since_previous_wait = current_buffer_count >= recording_state.committed_buffers_at_last_wait
          ? static_cast<int>(current_buffer_count - recording_state.committed_buffers_at_last_wait)
          : 0;
      recording_state.committed_buffers_at_last_wait = current_buffer_count;
      recording_state.blocking_wait_events.push_back(BlockingWaitEvent{
          wait_category, wait_duration_microseconds, buffers_since_previous_wait,
          latest_recorded_dispatch_kernel_name(), capture_wait_caller_symbol()});
    }
    // Under the recording's lock, so the listener cannot be detached while
    // it runs. It only reads counters (see evaluation_boundary_listener.h);
    // the wired memory sampler takes MLX's allocator lock, which is safe
    // because MLX's allocator never calls a hooked Metal method while
    // holding it (mlx/backend/metal/allocator.cpp unlocks around newBuffer
    // and release).
    if (recording_state.evaluation_boundary_listener != nullptr) {
      recording_state.evaluation_boundary_listener->on_evaluation_boundary();
    }
  }
}

void commit_hook(id command_buffer_object, SEL selector) {
  const double commit_host_seconds = current_gpu_host_seconds();
  original_commit(command_buffer_object, selector);
  const ActiveRecording active_recording;
  if (active_recording.recording_state() != nullptr) {
    auto* command_buffer = reinterpret_cast<MTL::CommandBuffer*>(command_buffer_object);
    command_buffer->retain();
    active_recording.recording_state()->committed_buffers.push_back(
        {command_buffer, commit_host_seconds});
  }
}

// The clock is read around every wait, recording or not: two reads of
// mach_absolute_time, negligible beside a wait for the GPU.
void wait_until_completed_hook(id command_buffer_object, SEL selector) {
  const double wait_started_seconds = current_gpu_host_seconds();
  original_wait_until_completed(command_buffer_object, selector);
  count_blocking_wait(wait_started_seconds, BlockingWaitCategory::stream_synchronize);
}

bool wait_until_signaled_value_hook(id shared_event_object, SEL selector, std::uint64_t awaited_value,
                                    std::uint64_t timeout_milliseconds) {
  const double wait_started_seconds = current_gpu_host_seconds();
  const bool is_signaled =
      original_wait_until_signaled_value(shared_event_object, selector, awaited_value, timeout_milliseconds);
  count_blocking_wait(wait_started_seconds, BlockingWaitCategory::eval_event_wait);
  return is_signaled;
}

bool install_hooks() {
  const MetalObjectClasses& metal_object_classes = find_metal_object_classes();
  if (metal_object_classes.command_buffer_class == nullptr || metal_object_classes.shared_event_class == nullptr) {
    return false;
  }
  bool is_installed = replace_method(metal_object_classes.command_buffer_class, "commit",
                                     reinterpret_cast<IMP>(commit_hook), original_commit);
  is_installed &= replace_method(metal_object_classes.command_buffer_class, "waitUntilCompleted",
                                 reinterpret_cast<IMP>(wait_until_completed_hook), original_wait_until_completed);
  is_installed &= replace_method(metal_object_classes.shared_event_class, "waitUntilSignaledValue:timeoutMS:",
                                 reinterpret_cast<IMP>(wait_until_signaled_value_hook),
                                 original_wait_until_signaled_value);
  return is_installed;
}

// A completed buffer's GPU window; buffers that errored or never ran have no
// trustworthy window and are left out.
void read_window(MTL::CommandBuffer* command_buffer, std::vector<GpuWindow>& command_buffer_windows) {
  if (command_buffer->status() != MTL::CommandBufferStatusCompleted) {
    return;
  }
  const double started_seconds = command_buffer->GPUStartTime();
  const double finished_seconds = command_buffer->GPUEndTime();
  if (started_seconds > 0.0 && finished_seconds >= started_seconds) {
    command_buffer_windows.push_back(GpuWindow{started_seconds, finished_seconds});
  }
}

CommandBufferRecord build_command_buffer_record(int command_buffer_index,
                                                double origin_seconds,
                                                double commit_host_seconds,
                                                const GpuWindow& gpu_window,
                                                bool has_previous_gpu_window,
                                                double previous_gpu_end_seconds) {
  CommandBufferRecord buffer_record;
  buffer_record.command_buffer_index = command_buffer_index;
  buffer_record.commit_host_microseconds =
      std::max(0.0, (commit_host_seconds - origin_seconds) * 1e6);
  buffer_record.gpu_start_microseconds =
      std::max(0.0, (gpu_window.started_seconds - origin_seconds) * 1e6);
  buffer_record.gpu_end_microseconds =
      std::max(buffer_record.gpu_start_microseconds,
               (gpu_window.finished_seconds - origin_seconds) * 1e6);
  buffer_record.submit_to_start_microseconds =
      std::max(0.0, (gpu_window.started_seconds - commit_host_seconds) * 1e6);
  if (has_previous_gpu_window) {
    buffer_record.gpu_gap_before_microseconds =
        std::max(0.0, (gpu_window.started_seconds - previous_gpu_end_seconds) * 1e6);
  }
  return buffer_record;
}

} // namespace

bool install_submission_recorder() {
  static const bool is_installed = install_hooks();
  return is_installed;
}

SubmissionProgressSnapshot active_submission_progress() {
  const ActiveRecording active_recording;
  if (active_recording.recording_state() == nullptr) {
    return {};
  }
  const RecordingState& state = *active_recording.recording_state();
  return SubmissionProgressSnapshot{
      static_cast<int>(state.committed_buffers.size()),
      state.blocking_wait_count,
      state.blocking_wait_microseconds};
}

SubmissionRecordingScope::SubmissionRecordingScope(RecordingReach recording_reach)
    : recording_state_(std::make_unique<RecordingState>()), recording_reach_(recording_reach) {
  enclosing_recording_state_ = SubmissionSlots::swap_open_recording(recording_reach_, recording_state_.get());
}

// Closed first, so no hook on another thread can add a buffer while the
// retained ones are released.
SubmissionRecordingScope::~SubmissionRecordingScope() {
  SubmissionSlots::swap_open_recording(recording_reach_, enclosing_recording_state_);
  for (const CommittedBufferEntry& entry : recording_state_->committed_buffers) {
    entry.command_buffer->release();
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
  SubmissionRecord submission_record;
  submission_record.committed_command_buffer_count =
      static_cast<int>(recording_state_->committed_buffers.size());
  const double origin_seconds = recording_state_->committed_buffers.empty()
      ? 0.0
      : recording_state_->committed_buffers.front().commit_host_seconds;
  double previous_gpu_end_seconds = 0.0;
  bool has_previous_gpu_window = false;
  int buffer_index = 0;
  for (const CommittedBufferEntry& entry : recording_state_->committed_buffers) {
    entry.command_buffer->waitUntilCompleted();
    const std::size_t before_count = submission_record.command_buffer_windows.size();
    read_window(entry.command_buffer, submission_record.command_buffer_windows);
    if (submission_record.command_buffer_windows.size() > before_count) {
      const GpuWindow& gpu_window = submission_record.command_buffer_windows.back();
      CommandBufferRecord buffer_record = build_command_buffer_record(
          buffer_index++, origin_seconds, entry.commit_host_seconds, gpu_window,
          has_previous_gpu_window, previous_gpu_end_seconds);
      submission_record.total_command_buffer_gap_microseconds +=
          buffer_record.gpu_gap_before_microseconds;
      previous_gpu_end_seconds = std::max(previous_gpu_end_seconds, gpu_window.finished_seconds);
      has_previous_gpu_window = true;
      submission_record.command_buffers.push_back(std::move(buffer_record));
    }
    entry.command_buffer->release();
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
