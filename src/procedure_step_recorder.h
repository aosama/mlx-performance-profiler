#pragma once

// Procedure step boundary recorder (#129): captures per-step wall duration,
// GPU submission/wait/launch deltas, and MLX active/cache memory on a
// procedure's observed pass while staying a zero-cost atomic check on judged
// rounds and outside procedure comparisons.

#include "procedure_step_analysis.h"
#include "recording_slots.h"

#include <memory>
#include <vector>

namespace mlx_perf {

// Records one completed step boundary when a ProcedureStepRecordingScope is
// active (`optional_step_label` may be nullptr or empty for default naming).
void mark_active_procedure_step(const char* optional_step_label);

class ProcedureStepRecordingScope {
 public:
  explicit ProcedureStepRecordingScope(
      double run_started_seconds,
      RecordingReach recording_reach = RecordingReach::whole_process);
  ~ProcedureStepRecordingScope();
  ProcedureStepRecordingScope(const ProcedureStepRecordingScope&) = delete;
  ProcedureStepRecordingScope& operator=(const ProcedureStepRecordingScope&) = delete;

  std::vector<ProcedureStepSample> finish_and_take_steps();

  struct RecordingState;

 private:
  std::unique_ptr<RecordingState> recording_state_;
  RecordingReach recording_reach_;
  RecordingState* enclosing_recording_state_ = nullptr;
};

} // namespace mlx_perf
