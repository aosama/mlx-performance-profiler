// Unit tests for sweep_cliff_analysis (#84): fallback-cliff detection at 65K
// tokens, empirical O(1)/O(N)/O(N^2) scaling classification, and clean sweep
// negative case. Pure — no GPU.

#include "json_writer.h"
#include "sweep_cliff_analysis.h"
#include "test_harness.h"

#include <cmath>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

OperationTotal make_op(const std::string& op_name,
                       const std::string& kernel_name,
                       int count,
                       double compute_us) {
  OperationTotal total;
  total.key = {op_name, kernel_name, {1, 1, 1024}, "bfloat16"};
  total.node_count = count;
  total.is_per_node_timed = true;
  total.total_compute_microseconds = compute_us;
  return total;
}

// --- positive ---

void should_detect_65k_fallback_cliff_and_classify_scaling_exponents() {
  std::vector<SweepCliffPoint> points;
  const double lengths[] = {16384.0, 32768.0, 65536.0, 70000.0};
  for (int idx = 0; idx < 4; ++idx) {
    const double n = lengths[idx];
    const double scale = n / 16384.0;
    SweepCliffPoint point;
    point.point_name = "K=" + std::to_string(static_cast<int>(n));
    point.has_parameter_value = true;
    point.parameter_value = n;
    point.operation_totals.push_back(make_op("RMSNorm", "const_norm", 1, 100.0));              // O(1)
    point.operation_totals.push_back(make_op("Matmul", "linear_proj", 1, 200.0 * scale));      // O(N)
    point.operation_totals.push_back(make_op("SDPA", "quad_attn", 1, 50.0 * scale * scale));   // O(N^2)
    if (idx < 3) {
      point.executed_node_count = 40;
      point.gpu_span_microseconds = 400.0 * scale;
      point.operation_totals.push_back(make_op("CustomKernel", "bitset_mask_64k", 1, 100.0 * scale));
    } else {
      // One step past 65,536: bitset_mask_64k vanishes into Scatter + Broadcast!
      point.executed_node_count = 64;
      point.gpu_span_microseconds = 4500.0;
      point.operation_totals.push_back(make_op("Scatter", "", 12, 1800.0));
      point.operation_totals.push_back(make_op("Broadcast", "", 12, 600.0));
    }
    points.push_back(std::move(point));
  }

  const SweepCliffAnalysisResult analysis = analyze_sweep_cliffs_and_scaling(points);
  EXPECT_TRUE(analysis.cliffs.size() == 1);
  EXPECT_TRUE(analysis.cliffs[0].from_point == "K=65536");
  EXPECT_TRUE(analysis.cliffs[0].to_point == "K=70000");
  EXPECT_TRUE(analysis.cliffs[0].vanished_kernels.size() == 1);
  EXPECT_TRUE(analysis.cliffs[0].vanished_kernels[0] == "bitset_mask_64k");
  EXPECT_TRUE(analysis.cliffs[0].node_count_delta == 24);

  std::string const_class;
  std::string linear_class;
  std::string quad_class;
  for (const EmpiricalScalingFit& fit : analysis.scaling_fits) {
    if (fit.op_family == "const_norm") const_class = fit.complexity_class;
    if (fit.op_family == "linear_proj") linear_class = fit.complexity_class;
    if (fit.op_family == "quad_attn") quad_class = fit.complexity_class;
  }
  EXPECT_TRUE(const_class == "O(1)");
  EXPECT_TRUE(linear_class == "O(N)");
  EXPECT_TRUE(quad_class == "O(N^2)");

  const JsonValue record = parse_json(write_json(build_sweep_cliff_analysis_record(analysis)));
  EXPECT_TRUE(record.at("cliffs").as_array().size() == 1);
}

// --- negative ---

void should_report_no_cliffs_on_smooth_linear_sweep() {
  std::vector<SweepCliffPoint> points;
  for (int mult = 1; mult <= 4; ++mult) {
    SweepCliffPoint point;
    point.point_name = "N=" + std::to_string(mult * 1000);
    point.has_parameter_value = true;
    point.parameter_value = static_cast<double>(mult * 1000);
    point.executed_node_count = 30;
    point.gpu_span_microseconds = 250.0 * mult;
    point.operation_totals.push_back(make_op("CustomKernel", "stable_fused", 1, 250.0 * mult));
    points.push_back(std::move(point));
  }
  const SweepCliffAnalysisResult analysis = analyze_sweep_cliffs_and_scaling(points);
  EXPECT_TRUE(analysis.cliffs.empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_detect_65k_fallback_cliff_and_classify_scaling_exponents),
      TEST_CASE(should_report_no_cliffs_on_smooth_linear_sweep),
  });
}
