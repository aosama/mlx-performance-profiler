// Unit and GPU integration tests for cold-memory mode, round-indexed graph
// building, and automatic on-chip residency detection (#66).

#include "cold_memory_sweep.h"
#include "json_value.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "measurement_session.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "paired_measurement.h"
#include "report_fixture.h"
#include "report_work_limits_section.h"
#include "test_harness.h"
#include "work_limits.h"
#include "work_record.h"

#include "mlx/c/array.h"
#include "mlx/c/ops.h"
#include "mlx/c/stream.h"
#include "mlx/memory.h"
#include "mlx/mlx.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;
using mlx::core::array;
using mlx::core::Stream;

const MachineCeilings ROUND_CEILINGS{true, 1e9, 1e12, "bfloat16", {}};

// Records every round index passed to build_fresh_graph_for_round while
// building a small GPU projection.
class RoundRecordingJob final : public GraphFactory {
 public:
  RoundRecordingJob(const Stream& job_stream, array weights, array activation,
                    std::vector<int>& seen_rounds)
      : job_stream_(job_stream),
        weights_(std::move(weights)),
        activation_(std::move(activation)),
        seen_rounds_(seen_rounds) {}

  std::vector<array> build_fresh_graph() const override {
    return {mlx::core::matmul(activation_, weights_, job_stream_)};
  }

  std::vector<array> build_fresh_graph_for_round(int round_index) const override {
    seen_rounds_.push_back(round_index);
    return build_fresh_graph();
  }

 private:
  Stream job_stream_;
  array weights_;
  array activation_;
  std::vector<int>& seen_rounds_;
};

struct CRoundPayload {
  mlx_stream stream;
  std::vector<int> seen_rounds;
};

int build_c_for_round(mlx_vector_array fresh_outputs, int round_index, void* builder_payload) {
  auto* payload = static_cast<CRoundPayload*>(builder_payload);
  payload->seen_rounds.push_back(round_index);
  const int shape[] = {64, 64};
  mlx_array ones_input = mlx_array_new();
  mlx_array product = mlx_array_new();
  int status = mlx_ones(&ones_input, shape, 2, MLX_FLOAT32, payload->stream);
  status |= mlx_matmul(&product, ones_input, ones_input, payload->stream);
  status |= mlx_vector_array_append_value(fresh_outputs, product);
  mlx_array_free(ones_input);
  mlx_array_free(product);
  return status;
}

// --- positive ---

void should_flag_likely_on_chip_resident_when_read_bandwidth_exceeds_ceiling_by_over_ten_percent() {
  NodeWork small_read_work;
  small_read_work.bytes_read = 120'000;  // 120 µs at 1 GB/s ceiling
  small_read_work.bytes_written = 0;
  // Finished in 100 µs -> 1.20× reading ceiling -> flagged.
  const WorkJudgement resident_judgement =
      judge_work(small_read_work, ROUND_CEILINGS, 100.0, true);
  EXPECT_TRUE(resident_judgement.has_shares);
  EXPECT_TRUE(resident_judgement.is_likely_on_chip_resident);

  const JsonValue work_json = build_work_record(small_read_work, resident_judgement);
  EXPECT_TRUE(work_json.at("likely_on_chip_resident").as_bool());
}

void should_render_on_chip_residency_warning_and_badge_in_report() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  // Producer runs 100 µs on GPU; 150,000 bytes read -> 1.50× reading ceiling.
  synthetic_run.timeline_graph.nodes[0].work.bytes_read = 150'000;
  synthetic_run.timeline_graph.nodes[0].work.bytes_written = 1'000;
  const ReportInputs report_inputs{"Residency test", synthetic_run.timeline_graph,
                                   synthetic_run.gpu_timeline, synthetic_run.serial_telemetry,
                                   synthetic_run.job_totals, ROUND_CEILINGS};
  const std::string html = render_work_limits_section(report_inputs);
  EXPECT_TRUE(html.find("note on-chip-residency") != std::string::npos);
  EXPECT_TRUE(html.find("⚠ on-chip cache") != std::string::npos);
  EXPECT_TRUE(html.find("cold-memory mode") != std::string::npos);
}

void should_pass_round_indices_and_release_cold_memory_sweep_buffer() {
  const Stream job_stream = mlx::core::new_stream(mlx::core::Device::gpu);
  // 16 MiB weight matrix: fits in on-chip caches without a cold sweep.
  array weights = mlx::core::ones({2048, 2048}, mlx::core::float32, job_stream);
  array activation = mlx::core::ones({1, 2048}, mlx::core::float32, job_stream);
  mlx::core::eval({weights, activation});

  std::vector<int> seen_rounds;
  const RoundRecordingJob job_factory(job_stream, weights, activation, seen_rounds);
  TimelineOptions options;
  options.cold_memory = true;
  const VariantMeasurement measurement = measure_variant(
      "cold_proj", job_factory, {{job_stream.index, job_stream}}, nullptr, options);

  EXPECT_TRUE(seen_rounds.size() == JOB_WALL_SAMPLE_COUNT);
  for (int expected_round = 0; expected_round < JOB_WALL_SAMPLE_COUNT; ++expected_round) {
    EXPECT_TRUE(seen_rounds[static_cast<std::size_t>(expected_round)] == expected_round);
  }
  EXPECT_TRUE(measurement.job_totals.job_wall_microseconds > 0.0);
  // Sweeper released its 512 MiB buffer and cleared cache before returning.
  EXPECT_TRUE(mlx::core::get_cache_memory() < 128 * 1024 * 1024);
}

void should_support_cold_memory_and_round_callback_through_c_api() {
  CRoundPayload payload{mlx_default_gpu_stream_new(), {}};
  mlx_perf_profile_options options{};
  options.struct_size = sizeof(mlx_perf_profile_options);
  options.cold_memory = 1;
  options.build_graph_for_round = build_c_for_round;
  mlx_perf_job_summary summary{};
  // Passing NULL for build_graph is valid when build_graph_for_round is supplied.
  const int status = mlx_perf_profile_to_measurements_with_options(
      nullptr, &payload, "c_cold", ".", "c_api_cold_memory", &options, &summary);
  mlx_stream_free(payload.stream);
  EXPECT_TRUE(status == 0);
  EXPECT_TRUE(summary.executed_node_count > 0);
  // Expects non-round calls (-1) plus timed rounds 0..6.
  int timed_round_count = 0;
  for (const int round_index : payload.seen_rounds) {
    if (round_index >= 0) {
      EXPECT_TRUE(round_index == timed_round_count);
      ++timed_round_count;
    }
  }
  EXPECT_TRUE(timed_round_count == JOB_WALL_SAMPLE_COUNT);

  // When both build_graph and build_graph_for_round are NULL, the call must fail.
  mlx_perf_profile_options empty_options{};
  empty_options.struct_size = sizeof(mlx_perf_profile_options);
  EXPECT_TRUE(mlx_perf_profile_to_measurements_with_options(
                  nullptr, nullptr, "c_cold", ".", "c_api_cold_memory",
                  &empty_options, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("null argument") != std::string::npos);
}

// --- edge / boundary ---

void should_not_flag_on_chip_resident_at_or_below_the_ten_percent_margin() {
  NodeWork boundary_work;
  boundary_work.bytes_read = 110'000;  // exactly 1.10× ceiling for 100 µs compute
  const WorkJudgement boundary_judgement =
      judge_work(boundary_work, ROUND_CEILINGS, 100.0, true);
  EXPECT_TRUE(boundary_judgement.has_shares);
  EXPECT_TRUE(!boundary_judgement.is_likely_on_chip_resident);

  const JsonValue unmeasured_json =
      build_work_record(boundary_work, judge_work(boundary_work, ROUND_CEILINGS, 100.0, false));
  EXPECT_TRUE(unmeasured_json.at("likely_on_chip_resident").is_null());
}

void should_be_a_no_op_when_cold_memory_sweeper_is_disabled() {
  ColdMemorySweeper disabled_sweeper(false);
  EXPECT_TRUE(!disabled_sweeper.is_enabled());
  disabled_sweeper.sweep();
  disabled_sweeper.release();
}

// --- negative ---

void should_not_flag_write_only_operation_as_on_chip_read_resident() {
  NodeWork write_only_work;
  write_only_work.bytes_read = 0;
  write_only_work.bytes_written = 200'000;  // 2.0× total data movement, 0 bytes read
  const WorkJudgement judgement = judge_work(write_only_work, ROUND_CEILINGS, 100.0, true);
  EXPECT_TRUE(judgement.has_shares);
  EXPECT_TRUE(!judgement.is_likely_on_chip_resident);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_likely_on_chip_resident_when_read_bandwidth_exceeds_ceiling_by_over_ten_percent),
      TEST_CASE(should_render_on_chip_residency_warning_and_badge_in_report),
      TEST_CASE(should_pass_round_indices_and_release_cold_memory_sweep_buffer),
      TEST_CASE(should_support_cold_memory_and_round_callback_through_c_api),
      TEST_CASE(should_not_flag_on_chip_resident_at_or_below_the_ten_percent_margin),
      TEST_CASE(should_be_a_no_op_when_cold_memory_sweeper_is_disabled),
      TEST_CASE(should_not_flag_write_only_operation_as_on_chip_read_resident),
  });
}
