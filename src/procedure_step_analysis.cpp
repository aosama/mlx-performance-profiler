#include "procedure_step_analysis.h"

#include "sample_statistics.h"
#include "text_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace mlx_perf {
namespace {

constexpr int MIN_STEPS_FOR_STEADY_SPLIT = 4;
constexpr int MIN_STEPS_FOR_DYNAMICS_DETECTION = 6;
constexpr double STEP_ZERO_SPIKE_RATIO_THRESHOLD = 1.5;
constexpr double STEP_ZERO_SPIKE_MIN_DELTA_US = 50.0;
constexpr double SAWTOOTH_LAG1_THRESHOLD = -0.45;
constexpr double SAWTOOTH_REVERSAL_RATE_THRESHOLD = 0.65;
constexpr double SAWTOOTH_MIN_RELATIVE_SWING = 0.15;
constexpr double REGIME_CLIFF_RATIO_THRESHOLD = 1.5;
constexpr double REGIME_CLIFF_MIN_DELTA_US = 50.0;

std::string format_ratio_text(double ratio) {
  char text[24];
  std::snprintf(text, sizeof(text), "%.2fx", ratio);
  return text;
}

double compute_lag1_autocorrelation(const std::vector<double>& series) {
  if (series.size() < 3) {
    return 0.0;
  }
  const double mean =
      std::accumulate(series.begin(), series.end(), 0.0) / static_cast<double>(series.size());
  double variance_sum = 0.0;
  double cross_sum = 0.0;
  for (std::size_t idx = 0; idx < series.size(); ++idx) {
    const double centered = series[idx] - mean;
    variance_sum += centered * centered;
    if (idx + 1 < series.size()) {
      cross_sum += centered * (series[idx + 1] - mean);
    }
  }
  if (variance_sum <= 1e-12) {
    return 0.0;
  }
  return std::clamp(cross_sum / variance_sum, -1.0, 1.0);
}

struct SeriesOscillationResult {
  bool is_oscillating = false;
  double lag1_correlation = 0.0;
};

// Detects both 2-step alternating ping-pong (negative lag-1 autocorrelation +
// high sign-reversal rate) and multi-step periodic sawtooth drop/rebound cycles,
// while rejecting monotonic growth (e.g. steady per-step KV cache appends).
SeriesOscillationResult check_series_oscillation(const std::vector<double>& steady_values,
                                                 double min_absolute_swing) {
  SeriesOscillationResult check;
  if (steady_values.size() < 5) {
    return check;
  }
  const SampleSummary stats = summarize_samples(steady_values);
  const double swing = stats.maximum - stats.minimum;
  const double baseline_scale = std::max(std::abs(stats.median), 1e-9);
  check.lag1_correlation = compute_lag1_autocorrelation(steady_values);
  if (swing < min_absolute_swing || (swing / baseline_scale) < SAWTOOTH_MIN_RELATIVE_SWING) {
    return check;
  }

  int positive_deltas = 0;
  int negative_deltas = 0;
  int sign_reversals = 0;
  int previous_sign = 0;
  int non_zero_transitions = 0;
  const double noise_floor = swing * 0.1;
  for (std::size_t idx = 1; idx < steady_values.size(); ++idx) {
    const double delta = steady_values[idx] - steady_values[idx - 1];
    const int sign = delta > noise_floor ? 1 : (delta < -noise_floor ? -1 : 0);
    if (sign > 0) {
      ++positive_deltas;
    } else if (sign < 0) {
      ++negative_deltas;
    }
    if (sign != 0) {
      if (previous_sign != 0) {
        ++non_zero_transitions;
        if (sign != previous_sign) {
          ++sign_reversals;
        }
      }
      previous_sign = sign;
    }
  }
  // Monotonic trends (only rises or only drops) are growth/decay, not oscillation.
  if (positive_deltas < 2 || negative_deltas < 2) {
    return check;
  }
  const double reversal_rate = non_zero_transitions > 0
      ? static_cast<double>(sign_reversals) / static_cast<double>(non_zero_transitions)
      : 0.0;
  if (check.lag1_correlation <= SAWTOOTH_LAG1_THRESHOLD &&
      reversal_rate >= SAWTOOTH_REVERSAL_RATE_THRESHOLD) {
    check.is_oscillating = true;
    return check;
  }
  // Periodic sawtooth (e.g. grow for 2-3 steps, trim/realloc spike, repeat >= 2 cycles):
  // >= 2 distinct spikes >= 1.35x median separated by drops back near median.
  int spike_cycles = 0;
  bool was_above = false;
  for (const double value : steady_values) {
    const bool is_above = value >= stats.median + 0.5 * swing && value >= stats.median * 1.30;
    if (is_above && !was_above) {
      ++spike_cycles;
    }
    was_above = is_above;
  }
  if (spike_cycles >= 2 && negative_deltas >= 2) {
    check.is_oscillating = true;
  }
  return check;
}

void detect_oscillations(const std::vector<ProcedureStepSample>& steps,
                         ProcedureStepAnalysis& analysis) {
  if (static_cast<int>(steps.size()) < MIN_STEPS_FOR_DYNAMICS_DETECTION) {
    return;
  }
  std::vector<double> durations;
  std::vector<double> launches;
  std::vector<double> waits;
  std::vector<double> active_bytes;
  for (std::size_t idx = 1; idx < steps.size(); ++idx) {
    durations.push_back(steps[idx].duration_microseconds);
    launches.push_back(static_cast<double>(steps[idx].kernel_launch_count));
    waits.push_back(static_cast<double>(steps[idx].blocking_wait_count));
    active_bytes.push_back(static_cast<double>(steps[idx].mlx_active_bytes));
  }
  const SeriesOscillationResult duration_check = check_series_oscillation(durations, 20.0);
  analysis.has_lag1_autocorrelation = true;
  analysis.lag1_autocorrelation = duration_check.lag1_correlation;

  const struct {
    const char* metric_name;
    SeriesOscillationResult result;
  } candidates[] = {
      {"duration_us", duration_check},
      {"kernel_launch_count", check_series_oscillation(launches, 2.0)},
      {"blocking_wait_count", check_series_oscillation(waits, 1.0)},
      {"mlx_active_bytes", check_series_oscillation(active_bytes, 1024.0 * 1024.0)},
  };
  for (const auto& candidate : candidates) {
    if (candidate.result.is_oscillating) {
      analysis.has_sawtooth_oscillation = true;
      analysis.oscillating_metric = candidate.metric_name;
      analysis.lag1_autocorrelation = candidate.result.lag1_correlation;
      return;
    }
  }
}

void detect_regime_cliff(const std::vector<ProcedureStepSample>& steps,
                         ProcedureStepAnalysis& analysis) {
  const int count = static_cast<int>(steps.size());
  if (count < MIN_STEPS_FOR_DYNAMICS_DETECTION || analysis.has_sawtooth_oscillation) {
    return;
  }
  double lowest_l1_residual = std::numeric_limits<double>::infinity();
  double best_ratio = 0.0;
  int best_split = -1;
  for (int split = 3; split <= count - 2; ++split) {
    std::vector<double> leading_us;
    std::vector<double> trailing_us;
    for (int idx = 1; idx < split; ++idx) {
      leading_us.push_back(steps[idx].duration_microseconds);
    }
    for (int idx = split; idx < count; ++idx) {
      trailing_us.push_back(steps[idx].duration_microseconds);
    }
    const double leading_median = summarize_samples(leading_us).median;
    const double trailing_median = summarize_samples(trailing_us).median;
    if (leading_median <= 0.0 ||
        trailing_median - leading_median < REGIME_CLIFF_MIN_DELTA_US ||
        steps[split].duration_microseconds < leading_median * 1.30) {
      continue;
    }
    const double ratio = trailing_median / leading_median;
    if (ratio < REGIME_CLIFF_RATIO_THRESHOLD) {
      continue;
    }
    const int elevated_steps = static_cast<int>(std::count_if(
        trailing_us.begin(), trailing_us.end(),
        [&](double v) { return v >= leading_median * 1.30; }));
    if (elevated_steps * 4 < static_cast<int>(trailing_us.size()) * 3) {
      continue;
    }
    double l1_residual = 0.0;
    for (const double v : leading_us) {
      l1_residual += std::abs(v - leading_median);
    }
    for (const double v : trailing_us) {
      l1_residual += std::abs(v - trailing_median);
    }
    if (l1_residual < lowest_l1_residual) {
      lowest_l1_residual = l1_residual;
      best_ratio = ratio;
      best_split = split;
    }
  }
  if (best_split >= 0) {
    analysis.regime_cliff_step_index = best_split;
    analysis.regime_cliff_ratio = best_ratio;
  }
}

void populate_step_narrative(ProcedureStepAnalysis& analysis) {
  if (analysis.step_count == 0) {
    analysis.summary =
        "No per-step markers recorded (call mlx_perf_procedure_mark_step inside run to partition steps).";
    return;
  }
  if (!analysis.has_steady_state_split) {
    analysis.summary = std::to_string(analysis.step_count) +
                       " marked step(s); mark at least 4 steps to separate Step 0 from steady state.";
    return;
  }
  std::string prose =
      "Step 0 took " + format_microseconds(analysis.step_zero_duration_microseconds) +
      " vs steady-state median " +
      format_microseconds(analysis.steady_state_median_duration_microseconds) + " (IQR " +
      format_microseconds(analysis.steady_state_iqr_duration_microseconds) + ").";
  if (analysis.has_step_zero_spike) {
    prose += " Step 0 handoff spike is " +
             format_ratio_text(analysis.step_zero_to_steady_duration_ratio) +
             " of steady state.";
  }
  if (analysis.has_sawtooth_oscillation) {
    prose += " Sawtooth oscillation detected on " + analysis.oscillating_metric + ".";
    analysis.recommendation =
        "Add a hysteresis slack band between cache/table eviction and growth thresholds so "
        "consecutive steps do not alternate between trimming and reallocating.";
  } else if (analysis.regime_cliff_step_index >= 0) {
    prose += " Permanent " + format_ratio_text(analysis.regime_cliff_ratio) +
             " latency cliff starts at step " +
             std::to_string(analysis.regime_cliff_step_index) + ".";
    analysis.recommendation =
        "Inspect context-capacity, block-table, or kernel tile-dispatch thresholds crossed at step " +
        std::to_string(analysis.regime_cliff_step_index) + ".";
  } else if (analysis.has_step_zero_spike) {
    analysis.recommendation =
        "Preallocate steady-state tables or pre-materialize views before the decode loop if Step 0 "
        "latency dominates time-to-second-token.";
  }
  analysis.summary = std::move(prose);
}

} // namespace

ProcedureStepAnalysis analyze_procedure_steps(const std::vector<ProcedureStepSample>& steps) {
  ProcedureStepAnalysis analysis;
  analysis.step_count = static_cast<int>(steps.size());
  if (analysis.step_count >= MIN_STEPS_FOR_STEADY_SPLIT) {
    analysis.has_steady_state_split = true;
    analysis.step_zero_duration_microseconds = steps[0].duration_microseconds;
    analysis.step_zero_kernel_launch_count = steps[0].kernel_launch_count;
    analysis.step_zero_blocking_wait_count = steps[0].blocking_wait_count;
    analysis.step_zero_mlx_active_bytes = steps[0].mlx_active_bytes;

    std::vector<double> steady_durations;
    std::vector<double> steady_launches;
    std::vector<double> steady_waits;
    std::vector<double> steady_active;
    for (std::size_t idx = 1; idx < steps.size(); ++idx) {
      steady_durations.push_back(steps[idx].duration_microseconds);
      steady_launches.push_back(static_cast<double>(steps[idx].kernel_launch_count));
      steady_waits.push_back(static_cast<double>(steps[idx].blocking_wait_count));
      steady_active.push_back(static_cast<double>(steps[idx].mlx_active_bytes));
    }
    const SampleSummary dur_stats = summarize_samples(steady_durations);
    analysis.steady_state_median_duration_microseconds = dur_stats.median;
    analysis.steady_state_iqr_duration_microseconds =
        std::max(0.0, dur_stats.upper_quartile - dur_stats.lower_quartile);
    analysis.steady_state_median_kernel_launch_count = summarize_samples(steady_launches).median;
    analysis.steady_state_median_blocking_wait_count = summarize_samples(steady_waits).median;
    analysis.steady_state_median_mlx_active_bytes =
        static_cast<std::uint64_t>(std::max(0.0, summarize_samples(steady_active).median));
    analysis.step_zero_to_steady_duration_ratio =
        dur_stats.median > 0.0 ? steps[0].duration_microseconds / dur_stats.median : 0.0;
    analysis.has_step_zero_spike =
        (analysis.step_zero_to_steady_duration_ratio >= STEP_ZERO_SPIKE_RATIO_THRESHOLD &&
         (steps[0].duration_microseconds - dur_stats.median) >= STEP_ZERO_SPIKE_MIN_DELTA_US) ||
        (static_cast<double>(steps[0].kernel_launch_count) >=
         1.5 * analysis.steady_state_median_kernel_launch_count + 2.0);
  }
  detect_oscillations(steps, analysis);
  detect_regime_cliff(steps, analysis);
  populate_step_narrative(analysis);
  return analysis;
}

} // namespace mlx_perf
