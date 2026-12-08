// Unit tests for crossover_finder (#84): bracket convergence, always-faster /
// always-slower edge cases, JSON/HTML output, and invalid-range rejection. No GPU.

#include "crossover_finder.h"
#include "json_writer.h"
#include "test_harness.h"

#include <stdexcept>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_converge_to_exact_crossover_bracket() {
  // Candidate flips from slower to faster at K >= 10,000.
  const auto probe = [](double k) -> CrossoverProbePoint {
    const double base_us = 0.1 * k;
    const double cand_us = 400.0 + 0.06 * k;  // equals base_us at k = 10,000
    const ComparisonVerdict verdict =
        cand_us < base_us ? ComparisonVerdict::candidate_faster
                          : ComparisonVerdict::candidate_slower;
    return CrossoverProbePoint{k, base_us, cand_us, verdict};
  };
  CrossoverOptions options;
  options.min_step = 250.0;
  options.relative_tolerance = 0.01;
  options.max_probes = 12;

  const CrossoverResult crossover = find_crossover_with_probe(2000.0, 32000.0, probe, options);
  EXPECT_TRUE(crossover.status == CrossoverStatus::found);
  EXPECT_TRUE(crossover.has_bracket);
  EXPECT_TRUE(crossover.last_baseline_win <= 10000.0);
  EXPECT_TRUE(crossover.first_candidate_win >= 10000.0);
  EXPECT_TRUE((crossover.first_candidate_win - crossover.last_baseline_win) <= 250.0);

  const JsonValue record = parse_json(write_json(build_crossover_record(crossover, "context_len")));
  EXPECT_TRUE(record.at("kind").as_string() == "crossover");
  EXPECT_TRUE(record.at("status").as_string() == "found");
  EXPECT_TRUE(build_crossover_report_document(crossover, "Crossover", "context_len")
                  .find("context_len") != std::string::npos);
}

// --- edge / boundary & negative ---

void should_handle_always_faster_always_slower_and_invalid_bounds() {
  const auto always_fast = [](double k) {
    return CrossoverProbePoint{k, 500.0, 200.0, ComparisonVerdict::candidate_faster};
  };
  const CrossoverResult fast_res = find_crossover_with_probe(100.0, 1000.0, always_fast);
  EXPECT_TRUE(fast_res.status == CrossoverStatus::candidate_always_faster);
  EXPECT_TRUE(fast_res.probes.size() == 2);

  const auto always_slow = [](double k) {
    return CrossoverProbePoint{k, 200.0, 500.0, ComparisonVerdict::candidate_slower};
  };
  const CrossoverResult slow_res = find_crossover_with_probe(100.0, 1000.0, always_slow);
  EXPECT_TRUE(slow_res.status == CrossoverStatus::candidate_always_slower);

  const auto inconclusive_probe = [](double k) {
    return CrossoverProbePoint{k, 300.0, 302.0, ComparisonVerdict::within_spread};
  };
  const CrossoverResult noisy_res = find_crossover_with_probe(100.0, 1000.0, inconclusive_probe);
  EXPECT_TRUE(noisy_res.status == CrossoverStatus::inconclusive_endpoints);

  bool threw = false;
  try {
    (void)find_crossover_with_probe(1000.0, 1000.0, always_fast);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_converge_to_exact_crossover_bracket),
      TEST_CASE(should_handle_always_faster_always_slower_and_invalid_bounds),
  });
}
