// Unit tests for cross_stream_stall_rule: attributes measured GPU idle time
// waiting on non-GPU (CPU stream) producer operations such as weight Loads.

#include "advisor_fixture.h"
#include "advisor_rules/cross_stream_stall_rule.h"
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
  evaluate_cross_stream_stall_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_gpu_stalled_on_cpu_weight_loads() {
  VariantMeasurement run;
  const int load_node = advisor_fixture::append_node(
      run, {"G", "Load", {256, 2048}, "[256, 2048]", "uint32",
            2ULL * 1024 * 1024, 1, {}, 5000.0, 0.0, 5000.0, 0, 0, false, 0.0, 0, false});
  const int gemm_node = advisor_fixture::append_node(
      run, {"T", "QuantizedMatmul", {2048, 512}, "[2048, 512]", "bfloat16",
            2ULL * 1024 * 1024, 0, {load_node}, 4000.0, 2.0, 4100.0});
  advisor_fixture::finalize_run(run, 16);
  run.gpu_timeline.streams[1].is_gpu = false;
  run.gpu_timeline.nodes[load_node].breakdown.is_compute_measured = false;
  run.gpu_timeline.nodes[gemm_node].cross_stream_producer_positions = {load_node};
  run.gpu_timeline.nodes[gemm_node].breakdown.wait_on_dependency_microseconds = 4800.0;

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "cross_stream_cpu_stall");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::high_impact);
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, 4800.0, 1e-6);
  EXPECT_TRUE(findings[0].evidence.at("top_cpu_producers").find("G (Load)") != std::string::npos);
}

// --- edge / boundary ---

void should_filter_trivial_cpu_producers_and_ignore_sub_threshold_stall() {
  // Dominant producer (3 ms) + tiny noise producer (0.5 µs) should omit noise producer.
  VariantMeasurement run;
  const int big_load = advisor_fixture::append_node(
      run, {"D", "Load", {256, 2048}, "[256, 2048]", "uint32",
            2ULL * 1024 * 1024, 1, {}, 3000.0, 0.0, 3000.0, 0, 0, false, 0.0, 0, false});
  const int tiny_load = advisor_fixture::append_node(
      run, {"H", "Load", {64}, "[64]", "uint32",
            256, 1, {}, 0.5, 0.0, 0.5, 0, 0, false, 0.0, 0, false});
  const int gemm_node = advisor_fixture::append_node(
      run, {"T", "QuantizedMatmul", {2048, 512}, "[2048, 512]", "bfloat16",
            2ULL * 1024 * 1024, 0, {big_load, tiny_load}, 4000.0, 2.0, 4100.0});
  advisor_fixture::finalize_run(run, 16);
  run.gpu_timeline.streams[1].is_gpu = false;
  run.gpu_timeline.nodes[big_load].breakdown.is_compute_measured = false;
  run.gpu_timeline.nodes[tiny_load].breakdown.is_compute_measured = false;
  run.gpu_timeline.nodes[gemm_node].cross_stream_producer_positions = {big_load, tiny_load};
  run.gpu_timeline.nodes[gemm_node].breakdown.wait_on_dependency_microseconds = 2900.0;

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].evidence.at("top_cpu_producers").find("D (Load)") != std::string::npos);
  EXPECT_TRUE(findings[0].evidence.at("top_cpu_producers").find("H (Load)") == std::string::npos);

  // Sub-threshold stall (150 µs < 250 µs) must not fire.
  run.gpu_timeline.nodes[gemm_node].breakdown.wait_on_dependency_microseconds = 150.0;
  EXPECT_TRUE(run_rule(run).empty());
}

// --- negative ---

void should_not_flag_small_or_gpu_to_gpu_cross_stream_wait() {
  VariantMeasurement run;
  const int producer = advisor_fixture::append_node(
      run, {"A", "Matmul", {64, 512}, "[64, 512]", "bfloat16", 65'536, 1, {}, 500.0});
  const int consumer = advisor_fixture::append_node(
      run, {"B", "Matmul", {64, 512}, "[64, 512]", "bfloat16", 65'536, 0, {producer}, 4000.0});
  advisor_fixture::finalize_run(run, 16);
  // Both stream 0 and stream 1 are GPU streams -> not a CPU stream stall.
  run.gpu_timeline.nodes[consumer].cross_stream_producer_positions = {producer};
  run.gpu_timeline.nodes[consumer].breakdown.wait_on_dependency_microseconds = 400.0;

  EXPECT_TRUE(run_rule(run).empty());
}

void should_distinguish_scattered_low_bandwidth_storage_io_from_high_bandwidth_critical_stall() {
  // 1. Scattered small syscalls: 64 ops reading 4 MiB total (64 KiB/op) in 20 ms (~0.20 GiB/s).
  VariantMeasurement scattered_run;
  const int cpu_load = advisor_fixture::append_node(
      scattered_run, {"LD", "Load", {1024, 1024}, "[1024, 1024]", "float32", 4ULL << 20, 1, {},
                      20'500.0, 0.0, 20'500.0, 0, 0, false, 0.0, 0, false});
  const int gpu_mm = advisor_fixture::append_node(
      scattered_run, {"MM", "Matmul", {1024, 1024}, "[1024, 1024]", "float32", 4ULL << 20, 0,
                      {cpu_load}, 2000.0, 2.0, 2100.0});
  advisor_fixture::finalize_run(scattered_run, 16);
  scattered_run.gpu_timeline.streams[1].is_gpu = false;
  scattered_run.gpu_timeline.nodes[cpu_load].breakdown.is_compute_measured = false;
  scattered_run.gpu_timeline.nodes[cpu_load].timestamps.completed_microseconds = 20'500.0;
  scattered_run.gpu_timeline.nodes[gpu_mm].cross_stream_producer_positions = {cpu_load};
  scattered_run.gpu_timeline.nodes[gpu_mm].breakdown.wait_on_dependency_microseconds = 20'000.0;
  scattered_run.gpu_timeline.nodes[gpu_mm].timestamps.issue_started_microseconds = 10.0;
  scattered_run.gpu_timeline.nodes[gpu_mm].timestamps.gpu_started_microseconds = 20'510.0;
  scattered_run.gpu_timeline.nodes[gpu_mm].timestamps.gpu_finished_microseconds = 22'510.0;
  scattered_run.gpu_timeline.nodes[gpu_mm].timestamps.has_gpu_window = true;
  scattered_run.gpu_timeline.execution_host_spans.push_back(
      HostSpan{"pread_pages", 100.0, 20'100.0, 0, 4ULL << 20, 0, 64, true});

  const std::vector<AdvisorFinding> scattered_findings = run_rule(scattered_run);
  bool saw_scattered = false;
  for (const AdvisorFinding& f : scattered_findings) {
    if (f.rule_id == "scattered_low_bandwidth_storage_io") {
      saw_scattered = true;
      EXPECT_TRUE(f.evidence.at("io_operation_count") == "64");
    }
  }
  EXPECT_TRUE(saw_scattered);

  // 2. High-bandwidth NVMe saturation: 80 MiB read in 20 ms (~3.91 GiB/s) across 4 large reads.
  scattered_run.gpu_timeline.execution_host_spans = {
      HostSpan{"pread_large", 100.0, 20'100.0, 0, 80ULL << 20, 0, 4, true}};
  const std::vector<AdvisorFinding> saturated_findings = run_rule(scattered_run);
  bool saw_critical_storage = false;
  for (const AdvisorFinding& f : saturated_findings) {
    if (f.rule_id == "critical_path_storage_stall") {
      saw_critical_storage = true;
    }
  }
  EXPECT_TRUE(saw_critical_storage);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_gpu_stalled_on_cpu_weight_loads),
      TEST_CASE(should_filter_trivial_cpu_producers_and_ignore_sub_threshold_stall),
      TEST_CASE(should_not_flag_small_or_gpu_to_gpu_cross_stream_wait),
      TEST_CASE(should_distinguish_scattered_low_bandwidth_storage_io_from_high_bandwidth_critical_stall),
  });
}
