#pragma once

// Automated break-even crossover finder (#84): locates the exact parameter
// interval [last_baseline_win, first_candidate_win] where a candidate kernel
// flips from slower to faster than the baseline via bracketed binary search.

#include "json_value.h"
#include "paired_measurement.h"
#include "sample_statistics.h"

#include <functional>
#include <string>
#include <vector>

namespace mlx_perf {

enum class CrossoverStatus {
  found,
  candidate_always_faster,
  candidate_always_slower,
  inconclusive_endpoints,
};

struct CrossoverProbePoint {
  double parameter_value = 0.0;
  double baseline_median_microseconds = 0.0;
  double candidate_median_microseconds = 0.0;
  ComparisonVerdict verdict = ComparisonVerdict::within_spread;
};

struct CrossoverOptions {
  // Stop bisecting once (hi - lo) <= min_step or <= relative_tolerance * hi.
  double min_step = 0.0;
  double relative_tolerance = 0.10;
  int max_probes = 12;
  bool round_to_integer = true;
};

struct CrossoverResult {
  CrossoverStatus status = CrossoverStatus::inconclusive_endpoints;
  double range_low = 0.0;
  double range_high = 0.0;
  double last_baseline_win = 0.0;
  double first_candidate_win = 0.0;
  bool has_bracket = false;
  std::vector<CrossoverProbePoint> probes;
};

const char* crossover_status_name(CrossoverStatus status);

// Pure testable bracketed binary search given an arbitrary probe callback.
// Throws std::invalid_argument if range_low >= range_high or max_probes < 2.
CrossoverResult find_crossover_with_probe(
    double range_low,
    double range_high,
    const std::function<CrossoverProbePoint(double)>& probe_fn,
    const CrossoverOptions& options = {});

JsonValue build_crossover_record(const CrossoverResult& crossover_result,
                                 const std::string& parameter_name);

std::string build_crossover_report_document(const CrossoverResult& crossover_result,
                                            const std::string& report_title,
                                            const std::string& parameter_name);

} // namespace mlx_perf
