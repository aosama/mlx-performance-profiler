// Unit and live GPU C API tests for regime_map_2d (#130): coarse-to-fine
// adaptive frontier sampling, 3-way variant maps, synthesized piecewise
// dispatch rules, HTML heatmap rendering, and error guards.

#include "json_value.h"
#include "json_writer.h"
#include "mlx/c/array.h"
#include "mlx/c/ops.h"
#include "mlx/c/stream.h"
#include "mlx/c/vector.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "regime_map_2d.h"
#include "report_regime_map_page.h"
#include "test_harness.h"

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_cut_evaluations_via_adaptive_frontier_sampling_and_synthesize_piecewise_rules() {
  // 7 × 7 = 49 grid over query_rows Q × kv_length K.
  // gather_sdpa: base overhead + linear in K, independent of Q up to tile size.
  // block_sdpa:  higher fixed launch cost, lower per-K cost, and shares block
  //              loads across Q so its K crossover drops as Q grows!
  const std::vector<double> q_values = {1, 2, 4, 8, 16, 32, 64};
  const std::vector<double> k_values = {128, 256, 512, 1024, 2048, 4096, 8192};

  int probe_invocations = 0;
  const RegimeCellProbeFn probe = [&](std::size_t qi, std::size_t ki, int rounds) {
    ++probe_invocations;
    const double q = q_values[qi];
    const double k = k_values[ki];
    const double gather_us = 40.0 + (0.04 + 0.004 * q) * k;
    const double block_us = 130.0 + 2.0 * q + 0.015 * k;
    RegimeCellProbeSamples out;
    out.variant_round_samples = {
        std::vector<double>(static_cast<std::size_t>(rounds), gather_us),
        std::vector<double>(static_cast<std::size_t>(rounds), block_us),
    };
    return out;
  };

  RegimeMapOptions options;
  options.round_count = 12;
  options.screening_round_count = 4;
  options.adaptive_sampling = true;

  const RegimeMapResult result = map_2d_regime_with_probe(
      "query_rows", q_values, "kv_length", k_values, {"gather_sdpa", "block_sdpa"}, probe,
      options);

  EXPECT_TRUE(result.total_cell_count == 49);
  EXPECT_TRUE(result.evaluated_cell_count < 49);
  EXPECT_TRUE(result.interpolated_cell_count > 0);
  EXPECT_TRUE(result.frontier_cell_count > 0);
  // Q=1 crosses at larger K than Q=64, producing >= 2 distinct X dispatch buckets.
  EXPECT_TRUE(result.dispatch_rules.size() >= 2);
  EXPECT_TRUE(result.dispatch_rules.front().segments.front().variant_name == "gather_sdpa");
  EXPECT_TRUE(result.dispatch_rules.back().segments.back().variant_name == "block_sdpa");

  const JsonValue json_doc = parse_json(write_json(build_regime_map_record(result)));
  EXPECT_TRUE(json_doc.at("kind").as_string() == "regime_map_2d");
  EXPECT_TRUE(json_doc.at("cells").as_array().size() == 49);

  const std::string html = build_regime_map_report_document(result, "Attention Regime Map");
  EXPECT_TRUE(html.find("id=\"regime-heatmap\"") != std::string::npos);
  EXPECT_TRUE(html.find("id=\"dispatch-table\"") != std::string::npos);
  EXPECT_TRUE(html.find("gather_sdpa") != std::string::npos);
  EXPECT_TRUE(html.find("block_sdpa") != std::string::npos);
}

void should_support_three_way_variant_regime_maps_and_exhaustive_mode() {
  const std::vector<double> m_values = {1, 8, 64};
  const std::vector<double> e_values = {2, 8, 32};
  const RegimeCellProbeFn probe = [&](std::size_t mi, std::size_t ei, int rounds) {
    const double m = m_values[mi];
    const double e = e_values[ei];
    const double vec_us = 20.0 + 18.0 * m * e;
    const double tree_us = 60.0 + 4.0 * m * e;
    const double tiled_us = 260.0 + 0.5 * m * e;
    return RegimeCellProbeSamples{
        {std::vector<double>(static_cast<std::size_t>(rounds), vec_us),
         std::vector<double>(static_cast<std::size_t>(rounds), tree_us),
         std::vector<double>(static_cast<std::size_t>(rounds), tiled_us)},
        0.0};
  };
  RegimeMapOptions exhaustive;
  exhaustive.round_count = 6;
  exhaustive.adaptive_sampling = false;
  const RegimeMapResult result = map_2d_regime_with_probe(
      "token_rows", m_values, "active_experts", e_values,
      {"fused_qmv", "tree_qmm", "sorted_gather_qmm"}, probe, exhaustive);
  EXPECT_TRUE(result.evaluated_cell_count == 9);
  EXPECT_TRUE(result.interpolated_cell_count == 0);
  // (1, 2) -> fused_qmv (56 vs 76 vs 261), (8, 2) -> tree_qmm (124 vs 308 vs 268),
  // (64, 32) -> sorted_gather_qmm (1284 vs 8252 vs 36884).
  EXPECT_TRUE(result.cells[0].winning_variant_index == 0);
  EXPECT_TRUE(result.cells[1 * 3 + 0].winning_variant_index == 1);
  EXPECT_TRUE(result.cells[2 * 3 + 2].winning_variant_index == 2);
}

int build_2d_variant_direct(mlx_vector_array fresh_outputs,
                            double x_value,
                            double y_value,
                            void* /*payload*/) {
  const mlx_stream gpu_stream = mlx_default_gpu_stream_new();
  const int shape[2] = {static_cast<int>(x_value), static_cast<int>(y_value)};
  mlx_array a = mlx_array_new();
  int status = mlx_ones(&a, shape, 2, MLX_FLOAT32, gpu_stream);
  mlx_array doubled = mlx_array_new();
  status |= mlx_add(&doubled, a, a, gpu_stream);
  mlx_vector_array_append_value(fresh_outputs, doubled);
  mlx_array_free(a);
  mlx_array_free(doubled);
  mlx_stream_free(gpu_stream);
  return status;
}

int build_2d_variant_mul(mlx_vector_array fresh_outputs,
                         double x_value,
                         double y_value,
                         void* payload) {
  const float factor = payload != nullptr ? *static_cast<const float*>(payload) : 2.0f;
  const mlx_stream gpu_stream = mlx_default_gpu_stream_new();
  const int shape[2] = {static_cast<int>(x_value), static_cast<int>(y_value)};
  mlx_array a = mlx_array_new();
  int status = mlx_ones(&a, shape, 2, MLX_FLOAT32, gpu_stream);
  mlx_array scale = mlx_array_new_float(factor);
  mlx_array prod = mlx_array_new();
  status |= mlx_multiply(&prod, a, scale, gpu_stream);
  mlx_vector_array_append_value(fresh_outputs, prod);
  mlx_array_free(a);
  mlx_array_free(scale);
  mlx_array_free(prod);
  mlx_stream_free(gpu_stream);
  return status;
}

void should_map_2d_regime_via_c_api_on_live_gpu() {
  const double x_vals[2] = {16.0, 64.0};
  const double y_vals[2] = {64.0, 256.0};
  float two = 2.0f;
  const mlx_perf_2d_variant variants[2] = {
      {"add_self", build_2d_variant_direct, nullptr},
      {"mul_two", build_2d_variant_mul, &two},
  };
  mlx_perf_regime_map_options opts{};
  opts.struct_size = sizeof(opts);
  opts.round_count = 4;
  opts.screening_round_count = 2;

  mlx_perf_set_console_output(0);
  mlx_perf_regime_map_summary summary{};
  const int status = mlx_perf_map_2d_regime_to_report(
      "rows", x_vals, 2, "cols", y_vals, 2, variants, 2, "Live 2D Map", ".",
      "regime_map_2d_live_test", &opts, &summary);
  mlx_perf_set_console_output(1);
  EXPECT_TRUE(status == 0);
  EXPECT_TRUE(summary.variant_count == 2);
  EXPECT_TRUE(summary.total_cell_count == 4);
  EXPECT_TRUE(summary.evaluated_cell_count == 4);
  EXPECT_TRUE(summary.dispatch_rule_count >= 1);
  EXPECT_TRUE(std::ifstream("regime_map_2d_live_test.html").good());
  const JsonValue doc = parse_json_file("regime_map_2d_live_test.json");
  EXPECT_TRUE(doc.at("kind").as_string() == "regime_map_2d");
}

// --- edge / boundary ---

void should_handle_single_cell_and_tie_band_boundaries() {
  const RegimeCellProbeFn tie_probe = [](std::size_t, std::size_t, int rounds) {
    return RegimeCellProbeSamples{
        {std::vector<double>(static_cast<std::size_t>(rounds), 100.0),
         std::vector<double>(static_cast<std::size_t>(rounds), 100.0)},
        0.0};
  };
  const RegimeMapResult single = map_2d_regime_with_probe(
      "x", {1.0}, "y", {128.0}, {"v0", "v1"}, tie_probe);
  EXPECT_TRUE(single.total_cell_count == 1);
  EXPECT_TRUE(single.cells[0].is_within_spread);
  EXPECT_TRUE(single.dispatch_rules.size() == 1);
  EXPECT_TRUE(single.dispatch_rules[0].segments[0].variant_name == "v0");
}

// --- negative ---

void should_reject_invalid_axes_duplicate_variants_and_output_mismatches() {
  const RegimeCellProbeFn dummy_probe = [](std::size_t, std::size_t, int r) {
    return RegimeCellProbeSamples{
        {std::vector<double>(static_cast<std::size_t>(r), 10.0),
         std::vector<double>(static_cast<std::size_t>(r), 20.0)},
        0.0};
  };
  // Non-increasing X axis must throw.
  bool threw_non_increasing = false;
  try {
    (void)map_2d_regime_with_probe("x", {4.0, 4.0}, "y", {8.0}, {"a", "b"}, dummy_probe);
  } catch (const std::invalid_argument&) {
    threw_non_increasing = true;
  }
  EXPECT_TRUE(threw_non_increasing);

  // Duplicate variant name (case-insensitive) must throw.
  bool threw_duplicate = false;
  try {
    (void)map_2d_regime_with_probe("x", {1.0}, "y", {8.0}, {"KernelA", "kernela"}, dummy_probe);
  } catch (const std::invalid_argument&) {
    threw_duplicate = true;
  }
  EXPECT_TRUE(threw_duplicate);

  // Live C API output mismatch (2.0 vs 5.0) must fail when allow_different_outputs == 0.
  const double x_vals[1] = {8.0};
  const double y_vals[1] = {8.0};
  float wrong_factor = 5.0f;
  const mlx_perf_2d_variant mismatch_variants[2] = {
      {"add_self", build_2d_variant_direct, nullptr},
      {"mul_five", build_2d_variant_mul, &wrong_factor},
  };
  EXPECT_TRUE(mlx_perf_map_2d_regime_to_report(
                  "rows", x_vals, 1, "cols", y_vals, 1, mismatch_variants, 2, "Mismatch", ".",
                  "regime_map_2d_mismatch", nullptr, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("output mismatch") != std::string::npos);

  // Invalid struct_size must fail cleanly.
  mlx_perf_regime_map_options bad_opts{};
  bad_opts.struct_size = 1;
  EXPECT_TRUE(mlx_perf_map_2d_regime_to_report(
                  "rows", x_vals, 1, "cols", y_vals, 1, mismatch_variants, 2, "BadOpts", ".",
                  "regime_map_2d_bad_opts", &bad_opts, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("invalid options struct_size") !=
              std::string::npos);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_cut_evaluations_via_adaptive_frontier_sampling_and_synthesize_piecewise_rules),
      TEST_CASE(should_support_three_way_variant_regime_maps_and_exhaustive_mode),
      TEST_CASE(should_map_2d_regime_via_c_api_on_live_gpu),
      TEST_CASE(should_handle_single_cell_and_tie_band_boundaries),
      TEST_CASE(should_reject_invalid_axes_duplicate_variants_and_output_mismatches),
  });
}
