#include "qwen35/qwen35_generation_job.h"

#include "mlx/ops.h"
#include "mlx/transforms.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace mlx_perf::qwen35 {
namespace {

using namespace mlx::core;
using SteadyClock = std::chrono::steady_clock;

void validate_loop_config(const GenerationLoopConfig& loop_config) {
  if (loop_config.prompt_token_ids.empty()) {
    throw std::invalid_argument("generation loop requires at least one prompt token");
  }
  if (loop_config.decode_step_count <= 0) {
    throw std::invalid_argument("generation loop requires a positive decode_step_count");
  }
}

DecodeStepResult build_lazy_prefill(const Qwen35Weights& weights,
                                    const Qwen35TextConfig& config,
                                    const std::vector<int>& prompt_token_ids,
                                    DecodeState decode_state) {
  DecodeStepResult step_result{array(0.0f), decode_state};
  for (const int prompt_token_id : prompt_token_ids) {
    step_result =
        run_decode_step(weights, config, array({prompt_token_id}, {1, 1}), decode_state);
    decode_state = step_result.next_state;
  }
  return step_result;
}

array sample_next_token_on_gpu(const array& logits) {
  return reshape(astype(argmax(reshape(logits, {-1})), int32), {1, 1});
}

double elapsed_microseconds_since(SteadyClock::time_point started_at) {
  return std::chrono::duration<double, std::micro>(SteadyClock::now() - started_at).count();
}

} // namespace

GenerationLoopSummary compute_generation_summary(
    int prompt_token_count,
    int decode_step_count,
    double median_total_microseconds,
    double prefill_microseconds,
    const std::vector<double>& per_step_decode_microseconds) {
  GenerationLoopSummary summary;
  summary.prompt_token_count = std::max(0, prompt_token_count);
  summary.decode_step_count = std::max(0, decode_step_count);
  summary.median_total_microseconds = std::max(0.0, median_total_microseconds);
  summary.prefill_microseconds = std::max(0.0, prefill_microseconds);
  std::vector<double> clamped_step_microseconds;
  clamped_step_microseconds.reserve(per_step_decode_microseconds.size());
  double summed_decode_microseconds = 0.0;
  for (const double step_microseconds : per_step_decode_microseconds) {
    const double clamped_value = std::max(0.0, step_microseconds);
    clamped_step_microseconds.push_back(clamped_value);
    summed_decode_microseconds += clamped_value;
  }
  summary.decode_microseconds = summed_decode_microseconds;
  if (!clamped_step_microseconds.empty()) {
    summary.per_step_duration_summary = summarize_samples(clamped_step_microseconds);
  }
  const double combined_phase_microseconds =
      summary.prefill_microseconds + summary.decode_microseconds;
  if (combined_phase_microseconds > 0.0) {
    summary.prefill_share = summary.prefill_microseconds / combined_phase_microseconds;
    summary.decode_share = summary.decode_microseconds / combined_phase_microseconds;
  }
  if (summary.median_total_microseconds > 0.0 && summary.decode_step_count > 0) {
    summary.end_to_end_tokens_per_second =
        static_cast<double>(summary.decode_step_count) * 1e6 / summary.median_total_microseconds;
  }
  if (summary.decode_microseconds > 0.0 && summary.decode_step_count > 0) {
    summary.decode_tokens_per_second =
        static_cast<double>(summary.decode_step_count) * 1e6 / summary.decode_microseconds;
  }
  return summary;
}

GenerationPhaseSplit measure_generation_phase_split(
    const Qwen35Weights& weights,
    const Qwen35TextConfig& config,
    const GenerationLoopConfig& loop_config) {
  validate_loop_config(loop_config);
  DecodeState decode_state = make_empty_decode_state(config);
  eval(flatten_step_inputs(array({loop_config.prompt_token_ids.front()}, {1, 1}), decode_state));
  synchronize();

  GenerationPhaseSplit phase_split;
  const SteadyClock::time_point prefill_started = SteadyClock::now();
  DecodeStepResult step_result =
      build_lazy_prefill(weights, config, loop_config.prompt_token_ids, decode_state);
  eval(flatten_step_outputs(step_result));
  synchronize();
  phase_split.prefill_microseconds = elapsed_microseconds_since(prefill_started);
  decode_state = step_result.next_state;

  for (int step_index = 0; step_index < loop_config.decode_step_count; ++step_index) {
    const SteadyClock::time_point step_started = SteadyClock::now();
    const array next_token = sample_next_token_on_gpu(step_result.logits);
    step_result = run_decode_step(weights, config, next_token, decode_state);
    eval(flatten_step_outputs(step_result));
    synchronize();
    const double step_microseconds = elapsed_microseconds_since(step_started);
    phase_split.per_step_decode_microseconds.push_back(step_microseconds);
    phase_split.decode_total_microseconds += step_microseconds;
    decode_state = step_result.next_state;
  }
  return phase_split;
}

Qwen35GenerationProcedure::Qwen35GenerationProcedure(const Qwen35Weights& weights,
                                                     const Qwen35TextConfig& config,
                                                     GenerationLoopConfig loop_config,
                                                     DecodeReadbackMode readback_mode)
    : weights_(&weights),
      config_(&config),
      loop_config_(std::move(loop_config)),
      readback_mode_(readback_mode) {
  validate_loop_config(loop_config_);
}

void Qwen35GenerationProcedure::prepare() {
  initial_state_ = make_empty_decode_state(*config_);
  eval(flatten_step_inputs(array({loop_config_.prompt_token_ids.front()}, {1, 1}), *initial_state_));
}

void Qwen35GenerationProcedure::run() {
  DecodeState decode_state = initial_state_.value_or(make_empty_decode_state(*config_));
  // Prefill evaluated as a single async_eval so the entire prompt submits
  // without per-token host waits.
  DecodeStepResult step_result =
      build_lazy_prefill(*weights_, *config_, loop_config_.prompt_token_ids, decode_state);
  async_eval(flatten_step_outputs(step_result));
  decode_state = step_result.next_state;

  std::vector<array> pending_tokens;
  pending_tokens.reserve(static_cast<std::size_t>(loop_config_.decode_step_count));
  for (int step_index = 0; step_index < loop_config_.decode_step_count; ++step_index) {
    if (readback_mode_ == DecodeReadbackMode::readback_every_step) {
      // Mirrors a synchronous sampler that pulls each token id back to the host.
      const int next_token_id =
          static_cast<int>(argmax(reshape(step_result.logits, {-1})).item<uint32_t>());
      step_result =
          run_decode_step(*weights_, *config_, array({next_token_id}, {1, 1}), decode_state);
      async_eval(flatten_step_outputs(step_result));
    } else {
      const array next_token = sample_next_token_on_gpu(step_result.logits);
      pending_tokens.push_back(next_token);
      step_result = run_decode_step(*weights_, *config_, next_token, decode_state);
      std::vector<array> step_outputs = flatten_step_outputs(step_result);
      step_outputs.push_back(next_token);
      async_eval(step_outputs);
    }
    decode_state = step_result.next_state;
  }
  if (readback_mode_ == DecodeReadbackMode::readback_every_step) {
    argmax(reshape(step_result.logits, {-1})).item<uint32_t>();
  } else {
    pending_tokens.push_back(sample_next_token_on_gpu(step_result.logits));
    eval(pending_tokens);
  }
}

} // namespace mlx_perf::qwen35
