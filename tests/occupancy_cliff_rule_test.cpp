// Unit tests for occupancy_cliff_rule, estimate_occupancy_bounds, and
// comparison regression_attribution (#80). No GPU.

#include "advisor_fixture.h"
#include "advisor_rules/occupancy_cliff_rule.h"
#include "comparison_record.h"
#include "dispatch_occupancy.h"
#include "json_writer.h"
#include "plan_advisor.h"
#include "test_harness.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

std::vector<AdvisorFinding> run_rule(const VariantMeasurement& run) {
  const std::vector<OperationTotal> totals = compute_operation_totals(
      run.gpu_timeline, run.serial_telemetry, run.machine_ceilings);
  const PlanAdvisorContext context = build_plan_advisor_context(
      run.timeline_graph, run.gpu_timeline, run.serial_telemetry, run.job_totals,
      run.machine_ceilings, totals);
  std::vector<AdvisorFinding> findings;
  evaluate_occupancy_cliff_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_16_kib_threadgroup_sram_occupancy_cliff() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"K0", "CustomKernel", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
            16'384, 0, {}, 300.0, 2.0, 310.0, 16ULL * 1024 * 1024, 16'384,
            false, 0.0, 64, true, "custom_kernel_sram_heavy"});
  advisor_fixture::finalize_run(run, 32);
  run.serial_telemetry.gpu_device_facts.max_threadgroup_memory_bytes = 32768;
  run.serial_telemetry.attributed_nodes[0].kernel_dispatches[0].threadgroup_memory_bytes = 16384;

  const OccupancyBounds bounds = estimate_occupancy_bounds(
      run.serial_telemetry.attributed_nodes[0].kernel_dispatches[0],
      run.serial_telemetry.gpu_device_facts);
  EXPECT_TRUE(bounds.is_sram_occupancy_limited);
  EXPECT_TRUE(bounds.max_threadgroups_per_core_by_sram == 2);
  EXPECT_TRUE(bounds.limiting_factor == "threadgroup_memory");

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "sram_occupancy_cliff");
  EXPECT_TRUE(findings[0].evidence.at("peak_threadgroup_memory_bytes") == "16384");
}

void should_flag_low_max_threads_register_pressure_cliff() {
  VariantMeasurement run;
  // 256 max threads/TG + low data movement share (~10%) on a 400 µs kernel.
  advisor_fixture::append_node(
      run, {"K0", "CustomKernel", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
            16'384, 0, {}, 400.0, 2.0, 410.0, 16ULL * 1024 * 1024, 16'384,
            false, 0.0, 64, true, "custom_kernel_reg_heavy", true, false,
            0, 0, 0, 0.0, 256});
  advisor_fixture::finalize_run(run, 32);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "register_pressure_occupancy_cliff");
  EXPECT_TRUE(findings[0].evidence.at("lowest_max_threads_per_threadgroup") == "256");
}

void should_emit_regression_attribution_when_lower_bytes_candidate_regresses_gpu_span() {
  PairedMeasurement paired;
  paired.baseline.variant_name = "baseline";
  paired.candidate.variant_name = "candidate";
  advisor_fixture::append_node(
      paired.baseline, {"K0", "CustomKernel", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
                        16'384, 0, {}, 200.0, 2.0, 210.0, 32ULL * 1024 * 1024, 16'384,
                        false, 0.0, 64, true, "k_base", true, false, 0, 0, 0, 0.0, 1024});
  advisor_fixture::finalize_run(paired.baseline, 32);
  paired.baseline.serial_telemetry.attributed_nodes[0].kernel_dispatches[0]
      .threadgroup_memory_bytes = 4096;

  // Candidate reads half the bytes (16 MiB) but jumps to 16 KiB SRAM and runs slower!
  advisor_fixture::append_node(
      paired.candidate, {"K0", "CustomKernel", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
                         16'384, 0, {}, 280.0, 2.0, 290.0, 16ULL * 1024 * 1024, 16'384,
                         false, 0.0, 64, true, "k_cand", true, false, 0, 0, 0, 0.0, 512});
  advisor_fixture::finalize_run(paired.candidate, 32);
  paired.candidate.serial_telemetry.attributed_nodes[0].kernel_dispatches[0]
      .threadgroup_memory_bytes = 16384;

  paired.baseline_rounds.job_wall_microseconds.assign(12, 200.0);
  paired.baseline_rounds.gpu_span_microseconds.assign(12, 200.0);
  paired.baseline_rounds.host_submission_microseconds.assign(12, 20.0);
  paired.candidate_rounds.job_wall_microseconds.assign(12, 280.0);
  paired.candidate_rounds.gpu_span_microseconds.assign(12, 280.0);
  paired.candidate_rounds.host_submission_microseconds.assign(12, 20.0);

  const JsonValue record =
      parse_json(write_json(build_comparison_record(paired, "base.json", "cand.json")));
  const JsonValue& attribution = record.at("regression_attribution");
  EXPECT_TRUE(!attribution.is_null());
  EXPECT_TRUE(attribution.at("suspected_cause").as_string() == "increased_threadgroup_memory");
  EXPECT_TRUE(attribution.at("reduced_bytes_read").as_bool());
  EXPECT_TRUE(attribution.at("candidate_peak_threadgroup_memory_bytes").as_number() == 16384);
}

// --- edge / boundary & negative ---

void should_not_flag_arithmetic_limited_kernel_or_faster_candidate() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 512, 4096}, "[1, 512, 4096]", "bfloat16",
            4ULL * 1024 * 1024, 0, {}, 400.0, 2.0, 410.0,
            16ULL * 1024 * 1024, 4ULL * 1024 * 1024, true, 16e9, 64, true,
            "gemm_compute_bound", true, false, 0, 0, 0, 0.0, 256});
  advisor_fixture::finalize_run(run, 32);
  run.serial_telemetry.gpu_device_facts.max_threadgroup_memory_bytes = 32768;
  run.serial_telemetry.attributed_nodes[0].kernel_dispatches[0].threadgroup_memory_bytes = 16384;
  EXPECT_TRUE(run_rule(run).empty());

  PairedMeasurement faster_pair;
  faster_pair.baseline.variant_name = "baseline";
  faster_pair.candidate.variant_name = "candidate";
  advisor_fixture::append_node(
      faster_pair.baseline, {"K0", "CustomKernel", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
                             16'384, 0, {}, 300.0, 2.0, 310.0, 32ULL * 1024 * 1024, 16'384});
  advisor_fixture::finalize_run(faster_pair.baseline, 32);
  advisor_fixture::append_node(
      faster_pair.candidate, {"K0", "CustomKernel", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
                              16'384, 0, {}, 200.0, 2.0, 210.0, 16ULL * 1024 * 1024, 16'384});
  advisor_fixture::finalize_run(faster_pair.candidate, 32);
  faster_pair.baseline_rounds.job_wall_microseconds.assign(12, 300.0);
  faster_pair.baseline_rounds.gpu_span_microseconds.assign(12, 300.0);
  faster_pair.baseline_rounds.host_submission_microseconds.assign(12, 20.0);
  faster_pair.candidate_rounds.job_wall_microseconds.assign(12, 200.0);
  faster_pair.candidate_rounds.gpu_span_microseconds.assign(12, 200.0);
  faster_pair.candidate_rounds.host_submission_microseconds.assign(12, 20.0);
  const JsonValue record =
      parse_json(write_json(build_comparison_record(faster_pair, "base.json", "cand.json")));
  EXPECT_TRUE(record.at("regression_attribution").is_null());
}

void should_not_flag_4_kib_sram_1024_thread_saturated_kernel() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"K0", "CustomKernel", {1, 2048, 4096}, "[1, 2048, 4096]", "bfloat16",
            16ULL * 1024 * 1024, 0, {}, 250.0, 2.0, 260.0,
            64ULL * 1024 * 1024, 16ULL * 1024 * 1024, false, 0.0, 64, true,
            "custom_kernel_fast", true, false, 0, 0, 0, 0.0, 1024});
  advisor_fixture::finalize_run(run, 32);
  run.serial_telemetry.gpu_device_facts.max_threadgroup_memory_bytes = 32768;
  run.serial_telemetry.attributed_nodes[0].kernel_dispatches[0].threadgroup_memory_bytes = 4096;

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_16_kib_threadgroup_sram_occupancy_cliff),
      TEST_CASE(should_flag_low_max_threads_register_pressure_cliff),
      TEST_CASE(should_emit_regression_attribution_when_lower_bytes_candidate_regresses_gpu_span),
      TEST_CASE(should_not_flag_arithmetic_limited_kernel_or_faster_candidate),
      TEST_CASE(should_not_flag_4_kib_sram_1024_thread_saturated_kernel),
  });
}
