#include "procedure_step_recorder.h"

#include "dispatch_recorder.h"
#include "gpu_host_clock.h"
#include "submission_recorder.h"

#include "mlx/memory.h"

#include <algorithm>
#include <cstddef>
#include <string>

namespace mlx_perf {

struct ProcedureStepRecordingScope::RecordingState {
  double last_boundary_seconds = 0.0;
  std::size_t last_dispatch_count = 0;
  int last_command_buffer_count = 0;
  int last_blocking_wait_count = 0;
  double last_blocking_wait_microseconds = 0.0;
  std::vector<ProcedureStepSample> recorded_steps;
};

namespace {

using RecordingState = ProcedureStepRecordingScope::RecordingState;
using StepSlots = RecordingSlots<RecordingState>;

} // namespace

void mark_active_procedure_step(const char* optional_step_label) {
  // Fast check before reading clocks or MLX counters so uninstrumented and
  // judged rounds pay only one relaxed pointer load.
  {
    const StepSlots::ActiveRecording probe;
    if (probe.recording_state() == nullptr) {
      return;
    }
  }
  const double now_seconds = current_gpu_host_seconds();
  const std::size_t dispatch_count = active_recorded_dispatch_count();
  const SubmissionProgressSnapshot submission = active_submission_progress();
  const std::uint64_t active_bytes =
      static_cast<std::uint64_t>(mlx::core::get_active_memory());
  const std::uint64_t cache_bytes =
      static_cast<std::uint64_t>(mlx::core::get_cache_memory());

  const StepSlots::ActiveRecording active_recording;
  RecordingState* state = active_recording.recording_state();
  if (state == nullptr) {
    return;
  }
  const int step_index = static_cast<int>(state->recorded_steps.size());
  ProcedureStepSample sample;
  sample.step_index = step_index;
  sample.step_label = (optional_step_label != nullptr && optional_step_label[0] != '\0')
      ? std::string(optional_step_label)
      : "step_" + std::to_string(step_index);
  sample.duration_microseconds =
      std::max(0.0, (now_seconds - state->last_boundary_seconds) * 1e6);
  sample.kernel_launch_count = dispatch_count >= state->last_dispatch_count
      ? static_cast<int>(dispatch_count - state->last_dispatch_count)
      : 0;
  sample.command_buffer_count =
      std::max(0, submission.command_buffer_count - state->last_command_buffer_count);
  sample.blocking_wait_count =
      std::max(0, submission.blocking_wait_count - state->last_blocking_wait_count);
  sample.blocking_wait_microseconds =
      std::max(0.0, submission.blocking_wait_microseconds -
                        state->last_blocking_wait_microseconds);
  sample.mlx_active_bytes = active_bytes;
  sample.mlx_cache_bytes = cache_bytes;

  state->last_boundary_seconds = now_seconds;
  state->last_dispatch_count = dispatch_count;
  state->last_command_buffer_count = submission.command_buffer_count;
  state->last_blocking_wait_count = submission.blocking_wait_count;
  state->last_blocking_wait_microseconds = submission.blocking_wait_microseconds;
  state->recorded_steps.push_back(std::move(sample));
}

ProcedureStepRecordingScope::ProcedureStepRecordingScope(double run_started_seconds,
                                                         RecordingReach recording_reach)
    : recording_state_(std::make_unique<RecordingState>()), recording_reach_(recording_reach) {
  recording_state_->last_boundary_seconds = run_started_seconds;
  enclosing_recording_state_ =
      StepSlots::swap_open_recording(recording_reach_, recording_state_.get());
}

ProcedureStepRecordingScope::~ProcedureStepRecordingScope() {
  StepSlots::swap_open_recording(recording_reach_, enclosing_recording_state_);
}

std::vector<ProcedureStepSample> ProcedureStepRecordingScope::finish_and_take_steps() {
  StepSlots::swap_open_recording(recording_reach_, nullptr);
  std::vector<ProcedureStepSample> steps = std::move(recording_state_->recorded_steps);
  recording_state_->recorded_steps.clear();
  return steps;
}

} // namespace mlx_perf
