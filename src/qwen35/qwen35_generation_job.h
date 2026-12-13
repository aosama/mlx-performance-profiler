#pragma once

// Qwen3.5 whole-generation procedure: one concern only — supply a full
// prefill + N-step decode loop as a ProcedureJob so the generic procedure
// comparison can judge readback-every-step vs async-no-readback loops, plus
// pure generation summary arithmetic (tokens/sec, prefill/decode split, and
// per-step spread) (#95).

#include "procedure_job.h"
#include "qwen35_config.h"
#include "qwen35_decode_step.h"
#include "qwen35_weights.h"
#include "sample_statistics.h"

#include <optional>
#include <vector>

namespace mlx_perf::qwen35 {

enum class DecodeReadbackMode {
  readback_every_step,
  async_no_readback,
};

struct GenerationLoopConfig {
  std::vector<int> prompt_token_ids;
  int decode_step_count = 16;
};

struct GenerationPhaseSplit {
  double prefill_microseconds = 0.0;
  double decode_total_microseconds = 0.0;
  std::vector<double> per_step_decode_microseconds;
};

struct GenerationLoopSummary {
  int prompt_token_count = 0;
  int decode_step_count = 0;
  double median_total_microseconds = 0.0;
  double end_to_end_tokens_per_second = 0.0;
  double decode_tokens_per_second = 0.0;
  double prefill_microseconds = 0.0;
  double decode_microseconds = 0.0;
  double prefill_share = 0.0;
  double decode_share = 0.0;
  SampleSummary per_step_duration_summary;
};

// Pure summary arithmetic over measured generation timings (no GPU).
GenerationLoopSummary compute_generation_summary(
    int prompt_token_count,
    int decode_step_count,
    double median_total_microseconds,
    double prefill_microseconds,
    const std::vector<double>& per_step_decode_microseconds);

// Runs one untimed-by-procedure-harness generation pass to isolate the prefill
// duration and per-step decode duration spread (#95).
GenerationPhaseSplit measure_generation_phase_split(
    const Qwen35Weights& weights,
    const Qwen35TextConfig& config,
    const GenerationLoopConfig& loop_config);

// ProcedureJob running prompt prefill in one async_eval followed by
// `decode_step_count` decode steps in either readback-every-step or
// async-no-readback mode (#95).
class Qwen35GenerationProcedure final : public ProcedureJob {
 public:
  Qwen35GenerationProcedure(const Qwen35Weights& weights,
                            const Qwen35TextConfig& config,
                            GenerationLoopConfig loop_config,
                            DecodeReadbackMode readback_mode);

  void prepare() override;
  void run() override;

 private:
  const Qwen35Weights* weights_;
  const Qwen35TextConfig* config_;
  GenerationLoopConfig loop_config_;
  DecodeReadbackMode readback_mode_;
  std::optional<DecodeState> initial_state_;
};

} // namespace mlx_perf::qwen35
