// Unit, component, and GPU integration tests for N-way interleaved scaling
// sweeps (#67): rotated visit order, differing output shapes, JSON sweep
// record, HTML chart and table, C API entry point, and error handling.

#include "json_value.h"
#include "json_writer.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "report_sweep_page.h"
#include "sweep_measurement.h"
#include "sweep_record.h"
#include "test_harness.h"

#include "mlx/c/array.h"
#include "mlx/c/ops.h"
#include "mlx/c/stream.h"
#include "mlx/mlx.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;
using mlx::core::array;
using mlx::core::Stream;

class RowBatchJob final : public GraphFactory {
 public:
  RowBatchJob(std::string point_name, const Stream& job_stream, int row_count,
              array weights, std::vector<std::string>& build_log)
      : point_name_(std::move(point_name)),
        job_stream_(job_stream),
        row_count_(row_count),
        weights_(std::move(weights)),
        build_log_(build_log) {}

  std::vector<array> build_fresh_graph() const override {
    build_log_.push_back(point_name_);
    const array input = mlx::core::ones({row_count_, 128}, mlx::core::float32, job_stream_);
    return {mlx::core::matmul(input, weights_, job_stream_)};
  }

 private:
  std::string point_name_;
  Stream job_stream_;
  int row_count_;
  array weights_;
  std::vector<std::string>& build_log_;
};

struct CRowPayload {
  mlx_stream stream;
  int row_count;
};

int build_c_row_graph(mlx_vector_array fresh_outputs, void* builder_payload) {
  const auto* payload = static_cast<const CRowPayload*>(builder_payload);
  const int a_shape[] = {payload->row_count, 64};
  const int b_shape[] = {64, 64};
  mlx_array left = mlx_array_new();
  mlx_array right = mlx_array_new();
  mlx_array product = mlx_array_new();
  int status = mlx_ones(&left, a_shape, 2, MLX_FLOAT32, payload->stream);
  status |= mlx_ones(&right, b_shape, 2, MLX_FLOAT32, payload->stream);
  status |= mlx_matmul(&product, left, right, payload->stream);
  status |= mlx_vector_array_append_value(fresh_outputs, product);
  mlx_array_free(left);
  mlx_array_free(right);
  mlx_array_free(product);
  return status;
}

std::string read_file(const std::string& path) {
  std::ifstream input_stream(path);
  return std::string(std::istreambuf_iterator<char>(input_stream), {});
}

// --- positive ---

void should_rotate_visit_order_every_round() {
  EXPECT_TRUE((sweep_visit_order_for_round(0, 4) == std::vector<std::size_t>{0, 1, 2, 3}));
  EXPECT_TRUE((sweep_visit_order_for_round(1, 4) == std::vector<std::size_t>{1, 2, 3, 0}));
  EXPECT_TRUE((sweep_visit_order_for_round(2, 4) == std::vector<std::size_t>{2, 3, 0, 1}));
  EXPECT_TRUE((sweep_visit_order_for_round(3, 4) == std::vector<std::size_t>{3, 0, 1, 2}));
  EXPECT_TRUE((sweep_visit_order_for_round(4, 4) == std::vector<std::size_t>{0, 1, 2, 3}));
}

void should_measure_four_batch_sizes_in_rotated_order_and_write_report() {
  const Stream job_stream = mlx::core::new_stream(mlx::core::Device::gpu);
  array weights = mlx::core::ones({128, 128}, mlx::core::float32, job_stream);
  weights.eval();
  std::vector<std::string> build_log;
  const RowBatchJob rows_1("rows_1", job_stream, 1, weights, build_log);
  const RowBatchJob rows_4("rows_4", job_stream, 4, weights, build_log);
  const RowBatchJob rows_6("rows_6", job_stream, 6, weights, build_log);
  const RowBatchJob rows_8("rows_8", job_stream, 8, weights, build_log);

  SweepOptions options;
  options.round_count = 4;
  const SweepMeasurement sweep = measure_sweep(
      {{"rows_1", rows_1}, {"rows_4", rows_4}, {"rows_6", rows_6}, {"rows_8", rows_8}},
      {{job_stream.index, job_stream}}, options);

  EXPECT_TRUE(sweep.points.size() == 4);
  EXPECT_TRUE(sweep.machine_ceilings.is_measured);
  // Warm-ups (4) followed by round 0 (rows_1 first) and round 1 (rows_4 first).
  EXPECT_TRUE(build_log.size() >= 4 + 8);
  EXPECT_TRUE(build_log[4] == "rows_1");
  EXPECT_TRUE(build_log[8] == "rows_4");

  EXPECT_TRUE(write_sweep_report_files("Batch size sweep", sweep, ".", "sweep_test_batch"));
  const JsonValue record = parse_json_file("sweep_test_batch.json");
  EXPECT_TRUE(record.at("kind").as_string() == "sweep");
  EXPECT_TRUE(record.at("round_count").as_number() == 4);
  const auto& points = record.at("points").as_array();
  EXPECT_TRUE(points.size() == 4);
  EXPECT_TRUE(points[0].at("vs_previous").is_null());
  EXPECT_TRUE(!points[1].at("vs_previous").is_null());
  EXPECT_NEAR(points[0].at("vs_baseline").at("ratio_job_wall").as_number(), 1.0, 1e-12);
  EXPECT_TRUE(points[3].at("total_arithmetic_ops").as_number() >
              points[0].at("total_arithmetic_ops").as_number());

  const std::string html = read_file("sweep_test_batch.html");
  EXPECT_TRUE(html.find("class=\"sweep-chart\"") != std::string::npos);
  EXPECT_TRUE(html.find("rows_1") != std::string::npos);
  EXPECT_TRUE(html.find("rows_8") != std::string::npos);
}

void should_run_an_interleaved_sweep_through_the_c_api() {
  mlx_stream gpu_stream = mlx_default_gpu_stream_new();
  CRowPayload p1{gpu_stream, 1};
  CRowPayload p4{gpu_stream, 4};
  CRowPayload p6{gpu_stream, 6};
  CRowPayload p8{gpu_stream, 8};
  const mlx_perf_variant points[] = {
      {"r1", build_c_row_graph, &p1},
      {"r4", build_c_row_graph, &p4},
      {"r6", build_c_row_graph, &p6},
      {"r8", build_c_row_graph, &p8},
  };
  mlx_perf_sweep_options options{};
  options.struct_size = sizeof(mlx_perf_sweep_options);
  options.round_count = 3;
  mlx_perf_sweep_point_summary summaries[4]{};
  const int status = mlx_perf_measure_sweep_to_report(
      points, 4, "C API sweep", ".", "c_api_sweep_test", &options, summaries);
  mlx_stream_free(gpu_stream);
  EXPECT_TRUE(status == 0);
  EXPECT_TRUE(summaries[0].job_wall_median_us > 0.0);
  EXPECT_TRUE(std::isnan(summaries[0].delta_vs_previous_us));
  EXPECT_TRUE(!std::isnan(summaries[3].delta_vs_previous_us));
  EXPECT_NEAR(summaries[0].ratio_vs_baseline, 1.0, 1e-12);
  EXPECT_TRUE(parse_json_file("c_api_sweep_test.json").at("kind").as_string() == "sweep");
}

// --- edge / boundary ---

void should_render_zero_baseline_and_hostile_names_safely() {
  SweepMeasurement synthetic;
  synthetic.round_count = 2;
  SweepPointMeasurement p0;
  p0.point_name = "<bad>";
  p0.job_wall_microseconds = {0.0, 0.0};
  p0.gpu_span_microseconds = {0.0, 0.0};
  p0.host_submission_microseconds = {0.0, 0.0};
  p0.job_wall_summary = summarize_samples(p0.job_wall_microseconds);
  p0.gpu_span_summary = summarize_samples(p0.gpu_span_microseconds);
  p0.host_submission_summary = summarize_samples(p0.host_submission_microseconds);
  synthetic.points.push_back(std::move(p0));

  const JsonValue record = parse_json(write_json(build_sweep_record(synthetic)));
  EXPECT_TRUE(record.at("points").as_array()[0].at("vs_baseline").at("ratio_job_wall").is_null());
  EXPECT_TRUE(record.at("points").as_array()[0].at("vs_previous").is_null());
  const std::string html = build_sweep_document("Safe", synthetic);
  EXPECT_TRUE(html.find("&lt;bad&gt;") != std::string::npos);
  EXPECT_TRUE(html.find("<bad>") == std::string::npos);
}

void should_handle_negative_round_index_and_empty_sweep_safely() {
  EXPECT_TRUE(sweep_visit_order_for_round(-1, 4).empty());
  EXPECT_TRUE(sweep_visit_order_for_round(0, 0).empty());
  const SweepMeasurement empty_sweep;
  const JsonValue empty_record = parse_json(write_json(build_sweep_record(empty_sweep)));
  EXPECT_TRUE(empty_record.at("points").as_array().empty());
  const std::string empty_html = build_sweep_document("Empty", empty_sweep);
  EXPECT_TRUE(empty_html.find("0 points") != std::string::npos);
}

// --- negative ---

void should_refuse_empty_or_invalid_sweep_requests() {
  EXPECT_TRUE(mlx_perf_measure_sweep_to_report(nullptr, 0, "t", ".", "x", nullptr, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("null or empty points") != std::string::npos);

  mlx_stream gpu_stream = mlx_default_gpu_stream_new();
  CRowPayload p1{gpu_stream, 1};
  const mlx_perf_variant dup_points[] = {
      {"Rows1", build_c_row_graph, &p1},
      {"rows1", build_c_row_graph, &p1},
  };
  EXPECT_TRUE(mlx_perf_measure_sweep_to_report(dup_points, 2, "t", ".", "x", nullptr, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("duplicate sweep point name") !=
              std::string::npos);

  mlx_perf_sweep_options negative_rounds{};
  negative_rounds.struct_size = sizeof(mlx_perf_sweep_options);
  negative_rounds.round_count = -2;
  const mlx_perf_variant one_point[] = {{"r1", build_c_row_graph, &p1}};
  EXPECT_TRUE(mlx_perf_measure_sweep_to_report(
                  one_point, 1, "t", ".", "x", &negative_rounds, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("round_count must not be negative") !=
              std::string::npos);
  mlx_stream_free(gpu_stream);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_rotate_visit_order_every_round),
      TEST_CASE(should_measure_four_batch_sizes_in_rotated_order_and_write_report),
      TEST_CASE(should_run_an_interleaved_sweep_through_the_c_api),
      TEST_CASE(should_render_zero_baseline_and_hostile_names_safely),
      TEST_CASE(should_handle_negative_round_index_and_empty_sweep_safely),
      TEST_CASE(should_refuse_empty_or_invalid_sweep_requests),
  });
}
