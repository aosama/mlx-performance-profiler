// Unit tests for kernel_variant_sweep (#87): Pareto ranking, lower-SRAM
// barrier-vs-serialization tradeoff attribution, output-mismatch rejection, and
// JSON/HTML export. Pure — no GPU.

#include "json_writer.h"
#include "kernel_variant_sweep.h"
#include "test_harness.h"

#include <stdexcept>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_rank_variants_and_annotate_lower_sram_barrier_tradeoff() {
  const KernelVariantPointInput baseline{
      "baseline_composed", 1000.0, 1050.0, 0.0, true, 64ULL * 1024 * 1024, 0, 1024, 1.0, 0};
  const std::vector<KernelVariantPointInput> candidates = {
      {"heads_2_zero_sram", 420.0, 440.0, 1e-4, true, 64ULL * 1024 * 1024, 0, 1024, 1.0, 0},
      {"tiled_16kb_kv", 520.0, 550.0, 1e-4, true, 64ULL * 1024 * 1024, 16384, 512, 1.0, 2},
      // Reuses one 8 KB tile (half the SRAM) but doubles barriers and runs slower!
      {"reused_8kb_double_barrier", 740.0, 770.0, 1e-4, true, 64ULL * 1024 * 1024, 8192, 512, 1.0, 4},
  };

  const KernelVariantSweepResult sweep = rank_kernel_variants(baseline, candidates);
  EXPECT_TRUE(sweep.winning_variant_name == "heads_2_zero_sram");
  EXPECT_NEAR(sweep.best_speedup_vs_baseline, 1000.0 / 420.0, 1e-6);
  EXPECT_TRUE(sweep.ranked_variants.size() == 4);
  EXPECT_TRUE(sweep.ranked_variants[0].variant_name == "heads_2_zero_sram");
  EXPECT_TRUE(sweep.ranked_variants[1].variant_name == "tiled_16kb_kv");
  EXPECT_TRUE(sweep.ranked_variants[2].variant_name == "reused_8kb_double_barrier");
  EXPECT_TRUE(sweep.ranked_variants[2].has_barrier_or_serialization_tradeoff);
  EXPECT_TRUE(sweep.ranked_variants[2].tradeoff_note.find("barriers/iter: 4 vs 2") !=
              std::string::npos);

  const JsonValue record = parse_json(write_json(build_kernel_variant_sweep_record(sweep)));
  EXPECT_TRUE(record.at("kind").as_string() == "kernel_variant_sweep");
  EXPECT_TRUE(record.at("winning_variant_name").as_string() == "heads_2_zero_sram");
  EXPECT_TRUE(build_kernel_variant_sweep_report_document(sweep, "Metal Grid Sweep")
                  .find("reused_8kb_double_barrier") != std::string::npos);
}

// --- negative ---

void should_reject_candidate_with_output_mismatch() {
  const KernelVariantPointInput baseline{"base", 500.0, 520.0, 0.0, true};
  const std::vector<KernelVariantPointInput> bad_candidates = {
      {"broken_kernel", 200.0, 210.0, 0.75, true},  // exceeds default 1e-2 tolerance
  };
  bool threw = false;
  try {
    (void)rank_kernel_variants(baseline, bad_candidates);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_rank_variants_and_annotate_lower_sram_barrier_tradeoff),
      TEST_CASE(should_reject_candidate_with_output_mismatch),
  });
}
