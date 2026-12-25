#include "regime_map_2d.h"

#include "measurement_document.h"
#include "output_agreement.h"
#include "sweep_measurement.h"
#include "text_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace mlx_perf {
namespace {

constexpr double SCREENING_CONFIDENT_SPEEDUP = 1.08;

std::string format_axis_number(double value) {
  if (std::isfinite(value) && std::abs(value - std::round(value)) < 1e-9) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.0f", std::round(value));
    return text;
  }
  char text[32];
  std::snprintf(text, sizeof(text), "%.4g", value);
  return text;
}

void validate_axis(const std::string& axis_name, const std::vector<double>& values) {
  if (axis_name.empty()) {
    throw std::invalid_argument("regime_map_2d: parameter names must be non-empty");
  }
  if (values.empty()) {
    throw std::invalid_argument("regime_map_2d: axis values must not be empty");
  }
  for (std::size_t idx = 0; idx < values.size(); ++idx) {
    if (!std::isfinite(values[idx])) {
      throw std::invalid_argument("regime_map_2d: axis values must be finite");
    }
    if (idx > 0 && !(values[idx] > values[idx - 1])) {
      throw std::invalid_argument("regime_map_2d: axis values must be strictly increasing");
    }
  }
}

void validate_variant_names(const std::vector<std::string>& variant_names) {
  if (variant_names.size() < 2) {
    throw std::invalid_argument("regime_map_2d: at least 2 variants are required");
  }
  for (std::size_t idx = 0; idx < variant_names.size(); ++idx) {
    if (variant_names[idx].empty() || variant_names[idx].find('/') != std::string::npos) {
      throw std::invalid_argument("variant name \"" + variant_names[idx] +
                                  "\" must be non-empty without '/'");
    }
    for (std::size_t prev = 0; prev < idx; ++prev) {
      if (are_equal_ignoring_case(variant_names[prev], variant_names[idx])) {
        throw std::invalid_argument("both variants are named \"" + variant_names[idx] +
                                    "\" (ignoring case)");
      }
    }
  }
}

RegimeCellEvaluation summarize_probed_cell(std::size_t x_idx,
                                           std::size_t y_idx,
                                           double x_val,
                                           double y_val,
                                           RegimeCellSampleSource source,
                                           const RegimeCellProbeSamples& samples) {
  RegimeCellEvaluation cell;
  cell.x_index = x_idx;
  cell.y_index = y_idx;
  cell.x_value = x_val;
  cell.y_value = y_val;
  cell.sample_source = source;
  cell.max_abs_output_difference = samples.max_abs_output_difference;
  const std::size_t variant_count = samples.variant_round_samples.size();
  cell.variant_median_microseconds.resize(variant_count, 0.0);
  for (std::size_t v = 0; v < variant_count; ++v) {
    cell.variant_median_microseconds[v] =
        summarize_samples(samples.variant_round_samples[v]).median;
  }
  cell.round_count = samples.variant_round_samples.empty()
      ? 0
      : static_cast<int>(samples.variant_round_samples.front().size());

  int best = 0;
  int runner_up = 1;
  if (cell.variant_median_microseconds[1] < cell.variant_median_microseconds[0]) {
    best = 1;
    runner_up = 0;
  }
  for (int v = 2; v < static_cast<int>(variant_count); ++v) {
    if (cell.variant_median_microseconds[v] < cell.variant_median_microseconds[best]) {
      runner_up = best;
      best = v;
    } else if (cell.variant_median_microseconds[v] <
               cell.variant_median_microseconds[runner_up]) {
      runner_up = v;
    }
  }
  cell.winning_variant_index = best;
  cell.runner_up_variant_index = runner_up;
  const double best_us = cell.variant_median_microseconds[best];
  const double runner_us = cell.variant_median_microseconds[runner_up];
  cell.speedup_vs_runner_up = (best_us > 0.0 && runner_us > 0.0) ? (runner_us / best_us) : 1.0;

  const PairedComparison cmp = compare_paired_samples(
      samples.variant_round_samples[runner_up], samples.variant_round_samples[best]);
  cell.rounds_winner_faster = cmp.rounds_candidate_faster;
  cell.sign_test_p_value = cmp.sign_test_p_value;
  if (cell.round_count >= 6) {
    cell.is_within_spread = (cmp.verdict != ComparisonVerdict::candidate_faster);
  } else {
    const int min_wins = std::max(1, (cell.round_count * 3 + 3) / 4);
    cell.is_within_spread =
        (cell.rounds_winner_faster < min_wins ||
         cell.speedup_vs_runner_up < SCREENING_CONFIDENT_SPEEDUP);
  }
  return cell;
}

struct GridSamplerState {
  const std::vector<double>& x_values;
  const std::vector<double>& y_values;
  std::size_t variant_count = 0;
  int full_rounds = 12;
  int screen_rounds = 4;
  const RegimeCellProbeFn& probe_fn;
  std::vector<bool> is_populated;
  std::vector<RegimeCellEvaluation> cells;

  std::size_t flat_index(std::size_t xi, std::size_t yi) const {
    return xi * y_values.size() + yi;
  }

  const RegimeCellEvaluation& ensure_probed(std::size_t xi,
                                            std::size_t yi,
                                            int rounds,
                                            RegimeCellSampleSource source) {
    const std::size_t idx = flat_index(xi, yi);
    if (!is_populated[idx] ||
        cells[idx].sample_source == RegimeCellSampleSource::interpolated ||
        cells[idx].round_count < rounds) {
      const RegimeCellProbeSamples samples = probe_fn(xi, yi, rounds);
      if (samples.variant_round_samples.size() != variant_count) {
        throw std::invalid_argument("regime_map_2d: probe returned wrong variant count");
      }
      cells[idx] = summarize_probed_cell(xi, yi, x_values[xi], y_values[yi], source, samples);
      is_populated[idx] = true;
    } else if (source == RegimeCellSampleSource::frontier_full) {
      cells[idx].sample_source = RegimeCellSampleSource::frontier_full;
    }
    return cells[idx];
  }
};

void interpolate_unanimous_box(GridSamplerState& grid,
                               std::size_t x0,
                               std::size_t x1,
                               std::size_t y0,
                               std::size_t y1,
                               int winner) {
  const auto& c00 = grid.cells[grid.flat_index(x0, y0)];
  const auto& c10 = grid.cells[grid.flat_index(x1, y0)];
  const auto& c01 = grid.cells[grid.flat_index(x0, y1)];
  const auto& c11 = grid.cells[grid.flat_index(x1, y1)];
  const double dx = x1 > x0 ? static_cast<double>(x1 - x0) : 1.0;
  const double dy = y1 > y0 ? static_cast<double>(y1 - y0) : 1.0;

  for (std::size_t xi = x0; xi <= x1; ++xi) {
    for (std::size_t yi = y0; yi <= y1; ++yi) {
      const std::size_t idx = grid.flat_index(xi, yi);
      if (grid.is_populated[idx]) {
        continue;
      }
      const double tx = x1 > x0 ? static_cast<double>(xi - x0) / dx : 0.0;
      const double ty = y1 > y0 ? static_cast<double>(yi - y0) / dy : 0.0;
      RegimeCellEvaluation interp;
      interp.x_index = xi;
      interp.y_index = yi;
      interp.x_value = grid.x_values[xi];
      interp.y_value = grid.y_values[yi];
      interp.sample_source = RegimeCellSampleSource::interpolated;
      interp.winning_variant_index = winner;
      interp.variant_median_microseconds.resize(grid.variant_count, 0.0);
      for (std::size_t v = 0; v < grid.variant_count; ++v) {
        interp.variant_median_microseconds[v] =
            (1.0 - tx) * (1.0 - ty) * c00.variant_median_microseconds[v] +
            tx * (1.0 - ty) * c10.variant_median_microseconds[v] +
            (1.0 - tx) * ty * c01.variant_median_microseconds[v] +
            tx * ty * c11.variant_median_microseconds[v];
      }
      int runner = winner == 0 ? 1 : 0;
      for (int v = 0; v < static_cast<int>(grid.variant_count); ++v) {
        if (v != winner &&
            interp.variant_median_microseconds[v] < interp.variant_median_microseconds[runner]) {
          runner = v;
        }
      }
      interp.runner_up_variant_index = runner;
      const double win_us = interp.variant_median_microseconds[winner];
      const double run_us = interp.variant_median_microseconds[runner];
      interp.speedup_vs_runner_up = (win_us > 0.0 && run_us > 0.0) ? (run_us / win_us) : 1.0;
      grid.cells[idx] = std::move(interp);
      grid.is_populated[idx] = true;
    }
  }
}

void subdivide_box(GridSamplerState& grid,
                   std::size_t x0,
                   std::size_t x1,
                   std::size_t y0,
                   std::size_t y1) {
  const auto& c00 = grid.ensure_probed(x0, y0, grid.screen_rounds,
                                       RegimeCellSampleSource::coarse_screened);
  const auto& c10 = grid.ensure_probed(x1, y0, grid.screen_rounds,
                                       RegimeCellSampleSource::coarse_screened);
  const auto& c01 = grid.ensure_probed(x0, y1, grid.screen_rounds,
                                       RegimeCellSampleSource::coarse_screened);
  const auto& c11 = grid.ensure_probed(x1, y1, grid.screen_rounds,
                                       RegimeCellSampleSource::coarse_screened);
  const bool unanimous =
      !c00.is_within_spread && !c10.is_within_spread && !c01.is_within_spread &&
      !c11.is_within_spread &&
      c00.winning_variant_index == c10.winning_variant_index &&
      c00.winning_variant_index == c01.winning_variant_index &&
      c00.winning_variant_index == c11.winning_variant_index;
  if (unanimous) {
    interpolate_unanimous_box(grid, x0, x1, y0, y1, c00.winning_variant_index);
    return;
  }
  if (x1 - x0 <= 1 && y1 - y0 <= 1) {
    return;
  }
  if (x1 - x0 >= y1 - y0 && x1 - x0 > 1) {
    const std::size_t xm = x0 + (x1 - x0) / 2;
    subdivide_box(grid, x0, xm, y0, y1);
    subdivide_box(grid, xm, x1, y0, y1);
    return;
  }
  const std::size_t ym = y0 + (y1 - y0) / 2;
  subdivide_box(grid, x0, x1, y0, ym);
  subdivide_box(grid, x0, x1, ym, y1);
}

std::vector<std::size_t> build_coarse_anchors(std::size_t length) {
  if (length <= 1) {
    return {0};
  }
  std::vector<std::size_t> anchors{0};
  const std::size_t stride = std::max<std::size_t>(2, (length - 1 + 1) / 2);
  for (std::size_t pos = stride; pos + 1 < length; pos += stride) {
    anchors.push_back(pos);
  }
  anchors.push_back(length - 1);
  return anchors;
}

std::string format_dispatch_predicate(const std::string& x_name,
                                      const std::string& y_name,
                                      double x_min,
                                      double x_max,
                                      const std::vector<RegimeDispatchSegment>& segments) {
  std::ostringstream pred;
  if (x_min == x_max) {
    pred << x_name << " == " << format_axis_number(x_min) << ": ";
  } else {
    pred << x_name << " in [" << format_axis_number(x_min) << ", "
         << format_axis_number(x_max) << "]: ";
  }
  if (segments.size() == 1) {
    pred << "always " << segments.front().variant_name;
    return pred.str();
  }
  for (std::size_t idx = 0; idx < segments.size(); ++idx) {
    if (idx > 0) {
      pred << "; else ";
    }
    if (idx + 1 < segments.size()) {
      pred << "if " << y_name << " <= " << format_axis_number(segments[idx].y_max)
           << " => " << segments[idx].variant_name;
    } else {
      pred << "=> " << segments[idx].variant_name << " (" << y_name << " >= "
           << format_axis_number(segments[idx].y_min) << ")";
    }
  }
  return pred.str();
}

std::vector<RegimeDispatchRule> synthesize_dispatch_rules(const RegimeMapResult& regime_map) {
  const std::size_t x_count = regime_map.x_values.size();
  const std::size_t y_count = regime_map.y_values.size();
  std::vector<std::vector<RegimeDispatchSegment>> per_x_segments(x_count);

  for (std::size_t xi = 0; xi < x_count; ++xi) {
    int current_variant = 0;
    for (std::size_t yi = 0; yi < y_count; ++yi) {
      const RegimeCellEvaluation& cell = regime_map.cells[xi * y_count + yi];
      const int chosen = (yi == 0)
          ? (cell.is_within_spread ? 0 : cell.winning_variant_index)
          : (cell.is_within_spread ? current_variant : cell.winning_variant_index);
      current_variant = chosen;
      auto& segs = per_x_segments[xi];
      if (!segs.empty() && segs.back().variant_index == chosen) {
        segs.back().y_max = regime_map.y_values[yi];
      } else {
        segs.push_back(RegimeDispatchSegment{
            regime_map.y_values[yi], regime_map.y_values[yi], chosen,
            regime_map.variant_names[chosen]});
      }
    }
  }

  auto same_segments = [](const std::vector<RegimeDispatchSegment>& left,
                          const std::vector<RegimeDispatchSegment>& right) {
    if (left.size() != right.size()) {
      return false;
    }
    for (std::size_t idx = 0; idx < left.size(); ++idx) {
      if (left[idx].variant_index != right[idx].variant_index ||
          left[idx].y_min != right[idx].y_min || left[idx].y_max != right[idx].y_max) {
        return false;
      }
    }
    return true;
  };

  std::vector<RegimeDispatchRule> rules;
  for (std::size_t xi = 0; xi < x_count; ++xi) {
    if (!rules.empty() && same_segments(rules.back().segments, per_x_segments[xi])) {
      rules.back().x_max = regime_map.x_values[xi];
      rules.back().predicate_text = format_dispatch_predicate(
          regime_map.x_parameter_name, regime_map.y_parameter_name, rules.back().x_min,
          rules.back().x_max, rules.back().segments);
    } else {
      RegimeDispatchRule rule;
      rule.x_min = regime_map.x_values[xi];
      rule.x_max = regime_map.x_values[xi];
      rule.segments = per_x_segments[xi];
      rule.predicate_text = format_dispatch_predicate(
          regime_map.x_parameter_name, regime_map.y_parameter_name, rule.x_min, rule.x_max,
          rule.segments);
      rules.push_back(std::move(rule));
    }
  }
  return rules;
}

} // namespace

const char* regime_cell_sample_source_name(RegimeCellSampleSource source) {
  switch (source) {
    case RegimeCellSampleSource::frontier_full: return "frontier_full";
    case RegimeCellSampleSource::coarse_screened: return "coarse_screened";
    case RegimeCellSampleSource::interpolated: break;
  }
  return "interpolated";
}

RegimeMapResult map_2d_regime_with_probe(
    const std::string& x_parameter_name,
    const std::vector<double>& x_values,
    const std::string& y_parameter_name,
    const std::vector<double>& y_values,
    const std::vector<std::string>& variant_names,
    const RegimeCellProbeFn& probe_fn,
    const RegimeMapOptions& options) {
  validate_axis(x_parameter_name, x_values);
  validate_axis(y_parameter_name, y_values);
  validate_variant_names(variant_names);
  if (!probe_fn) {
    throw std::invalid_argument("regime_map_2d: probe_fn must not be empty");
  }
  const int full_rounds = options.round_count > 0 ? options.round_count : 12;
  const int screen_rounds = options.screening_round_count > 0
      ? std::min(options.screening_round_count, full_rounds)
      : std::min(4, full_rounds);

  const std::size_t width = x_values.size();
  const std::size_t height = y_values.size();
  GridSamplerState grid{x_values,
                        y_values,
                        variant_names.size(),
                        full_rounds,
                        screen_rounds,
                        probe_fn,
                        std::vector<bool>(width * height, false),
                        std::vector<RegimeCellEvaluation>(width * height)};

  if (!options.adaptive_sampling || (width <= 2 && height <= 2)) {
    for (std::size_t xi = 0; xi < width; ++xi) {
      for (std::size_t yi = 0; yi < height; ++yi) {
        grid.ensure_probed(xi, yi, full_rounds, RegimeCellSampleSource::frontier_full);
      }
    }
  } else {
    const std::vector<std::size_t> x_anchors = build_coarse_anchors(width);
    const std::vector<std::size_t> y_anchors = build_coarse_anchors(height);
    for (std::size_t ax = 0; ax + 1 < x_anchors.size(); ++ax) {
      for (std::size_t ay = 0; ay + 1 < y_anchors.size(); ++ay) {
        subdivide_box(grid, x_anchors[ax], x_anchors[ax + 1],
                      y_anchors[ay], y_anchors[ay + 1]);
      }
    }
    if (x_anchors.size() == 1 || y_anchors.size() == 1) {
      subdivide_box(grid, 0, width - 1, 0, height - 1);
    }

    // Upgrade every cell bordering a regime transition (or sitting in a tie band)
    // to full interleaved sign-test rounds.
    std::vector<std::pair<std::size_t, std::size_t>> frontier_coords;
    for (std::size_t xi = 0; xi < width; ++xi) {
      for (std::size_t yi = 0; yi < height; ++yi) {
        const auto& cell = grid.cells[grid.flat_index(xi, yi)];
        if (cell.sample_source == RegimeCellSampleSource::interpolated) {
          continue;
        }
        bool borders_transition = cell.is_within_spread;
        const int deltas[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        for (const auto& d : deltas) {
          const int nx = static_cast<int>(xi) + d[0];
          const int ny = static_cast<int>(yi) + d[1];
          if (nx >= 0 && nx < static_cast<int>(width) &&
              ny >= 0 && ny < static_cast<int>(height)) {
            const auto& neighbor = grid.cells[grid.flat_index(
                static_cast<std::size_t>(nx), static_cast<std::size_t>(ny))];
            if (neighbor.winning_variant_index != cell.winning_variant_index ||
                neighbor.is_within_spread) {
              borders_transition = true;
              break;
            }
          }
        }
        if (borders_transition) {
          frontier_coords.emplace_back(xi, yi);
        }
      }
    }
    for (const auto& [xi, yi] : frontier_coords) {
      grid.ensure_probed(xi, yi, full_rounds, RegimeCellSampleSource::frontier_full);
    }
  }

  RegimeMapResult regime_map;
  regime_map.x_parameter_name = x_parameter_name;
  regime_map.y_parameter_name = y_parameter_name;
  regime_map.x_values = x_values;
  regime_map.y_values = y_values;
  regime_map.variant_names = variant_names;
  regime_map.cells = std::move(grid.cells);
  regime_map.total_cell_count = static_cast<int>(width * height);
  for (const RegimeCellEvaluation& cell : regime_map.cells) {
    if (cell.sample_source == RegimeCellSampleSource::interpolated) {
      ++regime_map.interpolated_cell_count;
    } else {
      ++regime_map.evaluated_cell_count;
      if (cell.sample_source == RegimeCellSampleSource::frontier_full) {
        ++regime_map.frontier_cell_count;
      }
    }
  }
  regime_map.dispatch_rules = synthesize_dispatch_rules(regime_map);
  return regime_map;
}

namespace {

class FixedCellGraphFactory final : public GraphFactory {
 public:
  FixedCellGraphFactory(
      const std::function<std::vector<mlx::core::array>(double, double)>& builder,
      double x_val,
      double y_val)
      : builder_(builder), x_val_(x_val), y_val_(y_val) {}

  std::vector<mlx::core::array> build_fresh_graph() const override {
    return builder_(x_val_, y_val_);
  }

 private:
  const std::function<std::vector<mlx::core::array>(double, double)>& builder_;
  double x_val_ = 0.0;
  double y_val_ = 0.0;
};

} // namespace

RegimeMapResult map_2d_regime(
    const std::string& x_parameter_name,
    const std::vector<double>& x_values,
    const std::string& y_parameter_name,
    const std::vector<double>& y_values,
    const std::vector<Regime2DVariantBuilder>& variants,
    const RegimeMapOptions& options) {
  std::vector<std::string> variant_names;
  variant_names.reserve(variants.size());
  for (const Regime2DVariantBuilder& v : variants) {
    if (!v.build_graph) {
      throw std::invalid_argument("regime_map_2d: variant build_graph must not be empty");
    }
    variant_names.push_back(v.variant_name);
  }
  validate_axis(x_parameter_name, x_values);
  validate_axis(y_parameter_name, y_values);
  validate_variant_names(variant_names);

  struct CachedCellRounds {
    bool warmed_up = false;
    double max_abs_diff = 0.0;
    std::unordered_map<int, mlx::core::Stream> streams;
    std::vector<std::vector<double>> samples;
  };
  std::vector<CachedCellRounds> cache(x_values.size() * y_values.size());

  const RegimeCellProbeFn live_probe = [&](std::size_t xi,
                                           std::size_t yi,
                                           int target_rounds) -> RegimeCellProbeSamples {
    CachedCellRounds& entry = cache[xi * y_values.size() + yi];
    std::vector<FixedCellGraphFactory> factories;
    factories.reserve(variants.size());
    for (const Regime2DVariantBuilder& v : variants) {
      factories.emplace_back(v.build_graph, x_values[xi], y_values[yi]);
    }
    if (!entry.warmed_up) {
      entry.samples.resize(variants.size());
      std::vector<mlx::core::array> ref_outputs;
      for (std::size_t v = 0; v < variants.size(); ++v) {
        for (const auto& [stream_idx, stream] :
             collect_streams(capture_graph(factories[v].build_fresh_graph()))) {
          entry.streams.emplace(stream_idx, stream);
        }
        std::vector<mlx::core::array> warm_out = run_warm_up(factories[v]);
        if (v == 0) {
          ref_outputs = std::move(warm_out);
        } else if (!options.allow_different_outputs) {
          const OutputAgreement agreement = compare_outputs(ref_outputs, warm_out);
          entry.max_abs_diff = std::max(entry.max_abs_diff, agreement.max_absolute_difference);
          if (agreement.max_absolute_difference > options.max_allowed_output_difference) {
            throw std::invalid_argument("regime_map_2d: output mismatch in variant \"" +
                                        variants[v].variant_name + "\"");
          }
        }
      }
      entry.warmed_up = true;
    }
    const int existing_rounds = static_cast<int>(entry.samples.front().size());
    for (int round_idx = existing_rounds; round_idx < target_rounds; ++round_idx) {
      for (const std::size_t v : sweep_visit_order_for_round(round_idx, variants.size())) {
        entry.samples[v].push_back(
            measure_gpu_span_once_for_round(factories[v], entry.streams, round_idx));
      }
    }
    return RegimeCellProbeSamples{entry.samples, entry.max_abs_diff};
  };

  return map_2d_regime_with_probe(
      x_parameter_name, x_values, y_parameter_name, y_values, variant_names, live_probe, options);
}

JsonValue build_regime_map_record(const RegimeMapResult& regime_map) {
  using Object = JsonValue::Object;
  using Array = JsonValue::Array;

  Array x_json;
  for (const double x : regime_map.x_values) {
    x_json.push_back(json_number(x));
  }
  Array y_json;
  for (const double y : regime_map.y_values) {
    y_json.push_back(json_number(y));
  }
  Array names_json;
  for (const std::string& name : regime_map.variant_names) {
    names_json.push_back(json_text(name));
  }
  Array cells_json;
  for (const RegimeCellEvaluation& cell : regime_map.cells) {
    Array medians_json;
    for (const double med : cell.variant_median_microseconds) {
      medians_json.push_back(json_number(med));
    }
    cells_json.push_back(JsonValue(Object{
        {"x_index", json_number(static_cast<double>(cell.x_index))},
        {"y_index", json_number(static_cast<double>(cell.y_index))},
        {"x_value", json_number(cell.x_value)},
        {"y_value", json_number(cell.y_value)},
        {"sample_source", json_text(regime_cell_sample_source_name(cell.sample_source))},
        {"round_count", json_number(cell.round_count)},
        {"variant_median_us", JsonValue(std::move(medians_json))},
        {"winning_variant_index", json_number(cell.winning_variant_index)},
        {"winning_variant_name",
         json_text(regime_map.variant_names[cell.winning_variant_index])},
        {"runner_up_variant_index", json_number(cell.runner_up_variant_index)},
        {"is_within_spread", JsonValue(cell.is_within_spread)},
        {"speedup_vs_runner_up", json_number(cell.speedup_vs_runner_up)},
        {"rounds_winner_faster", json_number(cell.rounds_winner_faster)},
        {"sign_test_p_value", json_number(cell.sign_test_p_value)},
        {"max_abs_output_diff", json_number(cell.max_abs_output_difference)}}));
  }
  Array rules_json;
  for (const RegimeDispatchRule& rule : regime_map.dispatch_rules) {
    Array segments_json;
    for (const RegimeDispatchSegment& seg : rule.segments) {
      segments_json.push_back(JsonValue(Object{
          {"y_min", json_number(seg.y_min)},
          {"y_max", json_number(seg.y_max)},
          {"variant_index", json_number(seg.variant_index)},
          {"variant_name", json_text(seg.variant_name)}}));
    }
    rules_json.push_back(JsonValue(Object{
        {"x_min", json_number(rule.x_min)},
        {"x_max", json_number(rule.x_max)},
        {"predicate", json_text(rule.predicate_text)},
        {"segments", JsonValue(std::move(segments_json))}}));
  }
  return JsonValue(Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("regime_map_2d")},
      {"x_parameter_name", json_text(regime_map.x_parameter_name)},
      {"y_parameter_name", json_text(regime_map.y_parameter_name)},
      {"x_values", JsonValue(std::move(x_json))},
      {"y_values", JsonValue(std::move(y_json))},
      {"variant_names", JsonValue(std::move(names_json))},
      {"total_cell_count", json_number(regime_map.total_cell_count)},
      {"evaluated_cell_count", json_number(regime_map.evaluated_cell_count)},
      {"frontier_cell_count", json_number(regime_map.frontier_cell_count)},
      {"interpolated_cell_count", json_number(regime_map.interpolated_cell_count)},
      {"dispatch_rules", JsonValue(std::move(rules_json))},
      {"cells", JsonValue(std::move(cells_json))}});
}

} // namespace mlx_perf
