#pragma once

// 2D adaptive regime-map & piecewise dispatch-frontier finder (#130): maps
// the fastest variant across two interacting dimensions (e.g. query_rows ×
// kv_length) using coarse-to-fine quadtree frontier sampling and synthesizes
// an auditable piecewise dispatch predicate table.

#include "graph_model.h"
#include "json_value.h"
#include "measurement_session.h"
#include "sample_statistics.h"

#include "mlx/stream.h"

#include <cstddef>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_perf {

enum class RegimeCellSampleSource {
  frontier_full,
  coarse_screened,
  interpolated,
};

const char* regime_cell_sample_source_name(RegimeCellSampleSource source);

struct RegimeCellEvaluation {
  std::size_t x_index = 0;
  std::size_t y_index = 0;
  double x_value = 0.0;
  double y_value = 0.0;
  RegimeCellSampleSource sample_source = RegimeCellSampleSource::frontier_full;
  int round_count = 0;
  std::vector<double> variant_median_microseconds;
  int winning_variant_index = 0;
  int runner_up_variant_index = 1;
  bool is_within_spread = false;
  double speedup_vs_runner_up = 1.0;
  int rounds_winner_faster = 0;
  double sign_test_p_value = 1.0;
  double max_abs_output_difference = 0.0;
};

struct RegimeDispatchSegment {
  double y_min = 0.0;
  double y_max = 0.0;
  int variant_index = 0;
  std::string variant_name;
};

struct RegimeDispatchRule {
  double x_min = 0.0;
  double x_max = 0.0;
  std::vector<RegimeDispatchSegment> segments;
  std::string predicate_text;
};

struct RegimeMapOptions {
  int round_count = 12;
  int screening_round_count = 4;
  bool adaptive_sampling = true;
  bool allow_different_outputs = false;
  double max_allowed_output_difference = 1e-2;
};

struct RegimeMapResult {
  std::string x_parameter_name;
  std::string y_parameter_name;
  std::vector<double> x_values;
  std::vector<double> y_values;
  std::vector<std::string> variant_names;
  // Row-major by x_index: cells[x_index * y_values.size() + y_index].
  std::vector<RegimeCellEvaluation> cells;
  int total_cell_count = 0;
  int evaluated_cell_count = 0;
  int frontier_cell_count = 0;
  int interpolated_cell_count = 0;
  std::vector<RegimeDispatchRule> dispatch_rules;
};

// Pure probe callback returning per-variant round samples (size [V][target_rounds])
// and max output difference at grid coordinates (x_index, y_index).
struct RegimeCellProbeSamples {
  std::vector<std::vector<double>> variant_round_samples;
  double max_abs_output_difference = 0.0;
};

using RegimeCellProbeFn =
    std::function<RegimeCellProbeSamples(std::size_t x_index,
                                         std::size_t y_index,
                                         int target_rounds)>;

// Pure coarse-to-fine 2D regime mapper (zero GPU dependency).
RegimeMapResult map_2d_regime_with_probe(
    const std::string& x_parameter_name,
    const std::vector<double>& x_values,
    const std::string& y_parameter_name,
    const std::vector<double>& y_values,
    const std::vector<std::string>& variant_names,
    const RegimeCellProbeFn& probe_fn,
    const RegimeMapOptions& options = {});

struct Regime2DVariantBuilder {
  std::string variant_name;
  std::function<std::vector<mlx::core::array>(double x_value, double y_value)> build_graph;
};

// Live GPU 2D regime mapper executing rotated interleaved GPU-span rounds.
RegimeMapResult map_2d_regime(
    const std::string& x_parameter_name,
    const std::vector<double>& x_values,
    const std::string& y_parameter_name,
    const std::vector<double>& y_values,
    const std::vector<Regime2DVariantBuilder>& variants,
    const RegimeMapOptions& options = {});

JsonValue build_regime_map_record(const RegimeMapResult& regime_map);

} // namespace mlx_perf
