#include "speculative_plan_simulator.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mlx_perf {
namespace {

void validate_speculative_input(const SpeculativeCostModelInput& input) {
  if (input.plain_decode_1_microseconds <= 0.0 || !std::isfinite(input.plain_decode_1_microseconds)) {
    throw std::invalid_argument("speculative_plan_simulator: plain_decode_1_microseconds must be > 0");
  }
  if (input.verify_latency_by_rows_microseconds.empty()) {
    throw std::invalid_argument("speculative_plan_simulator: verify_latency_by_rows_microseconds cannot be empty");
  }
  for (const double verify_us : input.verify_latency_by_rows_microseconds) {
    if (verify_us <= 0.0 || !std::isfinite(verify_us)) {
      throw std::invalid_argument("speculative_plan_simulator: verify latencies must be > 0");
    }
  }
  if (input.draft_step_microseconds < 0.0 || !std::isfinite(input.draft_step_microseconds) ||
      input.kept_row_sync_microseconds < 0.0 || !std::isfinite(input.kept_row_sync_microseconds)) {
    throw std::invalid_argument("speculative_plan_simulator: draft/sync latencies must be >= 0");
  }
  if (input.conditional_acceptance_probs.empty()) {
    if (input.uniform_acceptance_probability < 0.0 || input.uniform_acceptance_probability > 1.0 ||
        !std::isfinite(input.uniform_acceptance_probability)) {
      throw std::invalid_argument("speculative_plan_simulator: acceptance probability must be in [0, 1]");
    }
  } else {
    for (const double prob : input.conditional_acceptance_probs) {
      if (prob < 0.0 || prob > 1.0 || !std::isfinite(prob)) {
        throw std::invalid_argument("speculative_plan_simulator: conditional probabilities must be in [0, 1]");
      }
    }
  }
}

std::vector<double> resolve_acceptance_probs(const SpeculativeCostModelInput& input, int max_depth) {
  std::vector<double> probs;
  probs.reserve(static_cast<std::size_t>(max_depth));
  if (input.conditional_acceptance_probs.empty()) {
    probs.assign(static_cast<std::size_t>(max_depth), input.uniform_acceptance_probability);
    return probs;
  }
  for (int pos = 0; pos < max_depth; ++pos) {
    const std::size_t clamped =
        std::min<std::size_t>(static_cast<std::size_t>(pos), input.conditional_acceptance_probs.size() - 1);
    probs.push_back(input.conditional_acceptance_probs[clamped]);
  }
  return probs;
}

std::vector<SpeculativeDepthEvaluation> evaluate_depth_curve(
    const SpeculativeCostModelInput& input,
    const std::vector<double>& probs) {
  const int max_depth = static_cast<int>(input.verify_latency_by_rows_microseconds.size()) - 1;
  const double plain_tps = 1e6 / input.plain_decode_1_microseconds;
  std::vector<SpeculativeDepthEvaluation> curve;
  curve.reserve(static_cast<std::size_t>(max_depth + 1));

  // d = 0 represents plain decode (auto-parked speculative engine).
  curve.push_back(SpeculativeDepthEvaluation{
      0, 1, 1.0, input.plain_decode_1_microseconds, plain_tps, 1.0});

  double survival_product = 1.0;
  double expected_tokens = 1.0;
  for (int depth = 1; depth <= max_depth; ++depth) {
    survival_product *= probs[static_cast<std::size_t>(depth - 1)];
    expected_tokens += survival_product;
    const double round_us =
        static_cast<double>(depth) * input.draft_step_microseconds +
        input.verify_latency_by_rows_microseconds[static_cast<std::size_t>(depth)] +
        input.kept_row_sync_microseconds;
    const double tps = expected_tokens / (round_us * 1e-6);
    curve.push_back(SpeculativeDepthEvaluation{
        depth, depth + 1, expected_tokens, round_us, tps, tps / plain_tps});
  }
  return curve;
}

double best_speculative_tps_for_uniform_p(const SpeculativeCostModelInput& input, double uniform_p) {
  const int max_depth = static_cast<int>(input.verify_latency_by_rows_microseconds.size()) - 1;
  if (max_depth <= 0) {
    return 0.0;
  }
  double best_tps = 0.0;
  double survival_product = 1.0;
  double expected_tokens = 1.0;
  for (int depth = 1; depth <= max_depth; ++depth) {
    survival_product *= uniform_p;
    expected_tokens += survival_product;
    const double round_us =
        static_cast<double>(depth) * input.draft_step_microseconds +
        input.verify_latency_by_rows_microseconds[static_cast<std::size_t>(depth)] +
        input.kept_row_sync_microseconds;
    best_tps = std::max(best_tps, expected_tokens / (round_us * 1e-6));
  }
  return best_tps;
}

// Bisection solver for exact uniform p where max_{d>=1} tok/s(d) == plain_tps.
double solve_break_even_acceptance(const SpeculativeCostModelInput& input, double plain_tps) {
  if (best_speculative_tps_for_uniform_p(input, 0.0) >= plain_tps) {
    return 0.0;
  }
  if (best_speculative_tps_for_uniform_p(input, 1.0) < plain_tps) {
    return 1.0;
  }
  double low = 0.0;
  double high = 1.0;
  for (int iteration = 0; iteration < 50; ++iteration) {
    const double mid = 0.5 * (low + high);
    if (best_speculative_tps_for_uniform_p(input, mid) >= plain_tps) {
      high = mid;
    } else {
      low = mid;
    }
  }
  return high;
}

std::vector<SpeculativeSensitivityEntry> compute_sensitivity_table(
    const SpeculativeCostModelInput& base_input,
    const std::vector<double>& probs,
    double base_optimal_tps,
    int base_optimal_depth) {
  constexpr double REDUCTIONS[] = {0.10, 0.25, 0.50};
  const char* COMPONENTS[] = {"draft_step", "verify_latency", "kept_row_sync"};
  std::vector<SpeculativeSensitivityEntry> entries;
  const int ref_depth = std::max(1, base_optimal_depth);
  const std::size_t ref_verify_index = std::min<std::size_t>(
      static_cast<std::size_t>(ref_depth), base_input.verify_latency_by_rows_microseconds.size() - 1);

  for (const char* component_name : COMPONENTS) {
    for (const double reduction : REDUCTIONS) {
      SpeculativeCostModelInput perturbed = base_input;
      double saved_ms = 0.0;
      if (std::string(component_name) == "draft_step") {
        saved_ms = (static_cast<double>(ref_depth) * base_input.draft_step_microseconds * reduction) / 1000.0;
        perturbed.draft_step_microseconds *= (1.0 - reduction);
      } else if (std::string(component_name) == "verify_latency") {
        saved_ms = (base_input.verify_latency_by_rows_microseconds[ref_verify_index] * reduction) / 1000.0;
        for (double& latency : perturbed.verify_latency_by_rows_microseconds) {
          latency *= (1.0 - reduction);
        }
      } else {
        saved_ms = (base_input.kept_row_sync_microseconds * reduction) / 1000.0;
        perturbed.kept_row_sync_microseconds *= (1.0 - reduction);
      }
      const std::vector<SpeculativeDepthEvaluation> curve = evaluate_depth_curve(perturbed, probs);
      const auto best_it = std::max_element(
          curve.begin(), curve.end(),
          [](const SpeculativeDepthEvaluation& left, const SpeculativeDepthEvaluation& right) {
            return left.tokens_per_second < right.tokens_per_second;
          });
      const double gain_tps = std::max(0.0, best_it->tokens_per_second - base_optimal_tps);
      entries.push_back(SpeculativeSensitivityEntry{
          component_name, reduction, best_it->draft_depth, best_it->tokens_per_second, gain_tps,
          saved_ms > 0.0 ? (gain_tps / saved_ms) : 0.0});
    }
  }
  std::sort(entries.begin(), entries.end(),
            [](const SpeculativeSensitivityEntry& left, const SpeculativeSensitivityEntry& right) {
              return left.throughput_gain_tokens_per_second >
                     right.throughput_gain_tokens_per_second;
            });
  return entries;
}

} // namespace

SpeculativePlanResult simulate_speculative_plan(const SpeculativeCostModelInput& input) {
  validate_speculative_input(input);
  const int max_depth = static_cast<int>(input.verify_latency_by_rows_microseconds.size()) - 1;
  const std::vector<double> probs = resolve_acceptance_probs(input, max_depth);

  SpeculativePlanResult plan_result;
  plan_result.plain_decode_tokens_per_second = 1e6 / input.plain_decode_1_microseconds;
  plan_result.depth_curve = evaluate_depth_curve(input, probs);

  const auto best_it = std::max_element(
      plan_result.depth_curve.begin(), plan_result.depth_curve.end(),
      [](const SpeculativeDepthEvaluation& left, const SpeculativeDepthEvaluation& right) {
        return left.tokens_per_second < right.tokens_per_second;
      });
  plan_result.optimal_depth = best_it->draft_depth;
  plan_result.optimal_tokens_per_second = best_it->tokens_per_second;
  plan_result.speedup_vs_plain_decode = best_it->speedup_vs_plain_decode;
  plan_result.should_auto_park = (plan_result.optimal_depth == 0);
  plan_result.recommended_verify_width_cap = best_it->verify_width;
  plan_result.break_even_acceptance_probability =
      solve_break_even_acceptance(input, plan_result.plain_decode_tokens_per_second);
  plan_result.sensitivity_table = compute_sensitivity_table(
      input, probs, plan_result.optimal_tokens_per_second, plan_result.optimal_depth);
  return plan_result;
}

} // namespace mlx_perf
