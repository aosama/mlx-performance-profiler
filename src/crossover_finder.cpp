#include "crossover_finder.h"

#include "measurement_document.h"
#include "report_assets.h"
#include "report_components.h"
#include "text_format.h"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace mlx_perf {
namespace {

const char* verdict_label(ComparisonVerdict verdict) {
  switch (verdict) {
    case ComparisonVerdict::candidate_faster: return "candidate_faster";
    case ComparisonVerdict::candidate_slower: return "candidate_slower";
    case ComparisonVerdict::within_spread: break;
  }
  return "within_spread";
}

double snap_probe_parameter(double value, bool round_to_integer) {
  return round_to_integer ? std::round(value) : value;
}

bool reached_stop_tolerance(double low, double high, const CrossoverOptions& options) {
  const double span = high - low;
  if (options.min_step > 0.0 && span <= options.min_step) {
    return true;
  }
  if (options.round_to_integer && span <= 1.0) {
    return true;
  }
  return high > 0.0 && (span / high) <= options.relative_tolerance;
}

} // namespace

const char* crossover_status_name(CrossoverStatus status) {
  switch (status) {
    case CrossoverStatus::found: return "found";
    case CrossoverStatus::candidate_always_faster: return "candidate_always_faster";
    case CrossoverStatus::candidate_always_slower: return "candidate_always_slower";
    case CrossoverStatus::inconclusive_endpoints: break;
  }
  return "inconclusive_endpoints";
}

CrossoverResult find_crossover_with_probe(
    double range_low,
    double range_high,
    const std::function<CrossoverProbePoint(double)>& probe_fn,
    const CrossoverOptions& options) {
  if (!std::isfinite(range_low) || !std::isfinite(range_high) || range_low >= range_high) {
    throw std::invalid_argument("crossover_finder: require finite range_low < range_high");
  }
  if (options.max_probes < 2) {
    throw std::invalid_argument("crossover_finder: max_probes must be >= 2");
  }
  if (!probe_fn) {
    throw std::invalid_argument("crossover_finder: probe_fn must not be empty");
  }

  CrossoverResult crossover;
  crossover.range_low = range_low;
  crossover.range_high = range_high;

  const CrossoverProbePoint low_probe = probe_fn(range_low);
  crossover.probes.push_back(low_probe);
  const CrossoverProbePoint high_probe = probe_fn(range_high);
  crossover.probes.push_back(high_probe);

  if (low_probe.verdict == ComparisonVerdict::candidate_faster &&
      high_probe.verdict == ComparisonVerdict::candidate_faster) {
    crossover.status = CrossoverStatus::candidate_always_faster;
    return crossover;
  }
  if (low_probe.verdict == ComparisonVerdict::candidate_slower &&
      high_probe.verdict == ComparisonVerdict::candidate_slower) {
    crossover.status = CrossoverStatus::candidate_always_slower;
    return crossover;
  }
  const bool ascending_flip = (low_probe.verdict == ComparisonVerdict::candidate_slower &&
                               high_probe.verdict == ComparisonVerdict::candidate_faster);
  const bool descending_flip = (low_probe.verdict == ComparisonVerdict::candidate_faster &&
                                high_probe.verdict == ComparisonVerdict::candidate_slower);
  if (!ascending_flip && !descending_flip) {
    crossover.status = CrossoverStatus::inconclusive_endpoints;
    return crossover;
  }

  double bracket_low = range_low;
  double bracket_high = range_high;
  while (static_cast<int>(crossover.probes.size()) < options.max_probes &&
         !reached_stop_tolerance(bracket_low, bracket_high, options)) {
    const double mid = snap_probe_parameter(0.5 * (bracket_low + bracket_high),
                                            options.round_to_integer);
    if (mid <= bracket_low || mid >= bracket_high) {
      break;
    }
    const CrossoverProbePoint mid_probe = probe_fn(mid);
    crossover.probes.push_back(mid_probe);
    if (mid_probe.verdict == low_probe.verdict) {
      bracket_low = mid;
    } else if (mid_probe.verdict == high_probe.verdict) {
      bracket_high = mid;
    } else {
      // Inconclusive interior probe marks the noise band around the crossover.
      bracket_low = mid;
      break;
    }
  }

  crossover.status = CrossoverStatus::found;
  crossover.has_bracket = true;
  crossover.last_baseline_win = ascending_flip ? bracket_low : bracket_high;
  crossover.first_candidate_win = ascending_flip ? bracket_high : bracket_low;
  return crossover;
}

JsonValue build_crossover_record(const CrossoverResult& crossover_result,
                                 const std::string& parameter_name) {
  JsonValue::Array probes_json;
  for (const CrossoverProbePoint& probe : crossover_result.probes) {
    probes_json.push_back(JsonValue(JsonValue::Object{
        {"parameter_value", json_number(probe.parameter_value)},
        {"baseline_median_us", json_number(probe.baseline_median_microseconds)},
        {"candidate_median_us", json_number(probe.candidate_median_microseconds)},
        {"verdict", json_text(verdict_label(probe.verdict))}}));
  }
  return JsonValue(JsonValue::Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("crossover")},
      {"parameter_name", json_text(parameter_name)},
      {"status", json_text(crossover_status_name(crossover_result.status))},
      {"range_low", json_number(crossover_result.range_low)},
      {"range_high", json_number(crossover_result.range_high)},
      {"last_baseline_win",
       crossover_result.has_bracket ? json_number(crossover_result.last_baseline_win) : JsonValue()},
      {"first_candidate_win",
       crossover_result.has_bracket ? json_number(crossover_result.first_candidate_win) : JsonValue()},
      {"probes", JsonValue(std::move(probes_json))}});
}

std::string build_crossover_report_document(const CrossoverResult& crossover_result,
                                            const std::string& report_title,
                                            const std::string& parameter_name) {
  std::ostringstream html;
  html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
       << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
       << "<title>" << escape_html_text(report_title) << "</title><style>" << report_stylesheet()
       << "</style></head><body><header><h1>" << escape_html_text(report_title)
       << "</h1><p>Parameter: " << escape_html_text(parameter_name) << " · Status: "
       << escape_html_text(crossover_status_name(crossover_result.status)) << "</p></header>";
  html << "<section id=\"crossover-probes\"><h2>Probed crossover points</h2>"
       << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
       << "<th>" << escape_html_text(parameter_name)
       << "</th><th>Baseline</th><th>Candidate</th><th>Verdict</th></tr></thead><tbody>";
  for (const CrossoverProbePoint& probe : crossover_result.probes) {
    html << "<tr><td>" << probe.parameter_value << "</td>"
         << render_duration_cell(probe.baseline_median_microseconds)
         << render_duration_cell(probe.candidate_median_microseconds) << "<td>"
         << escape_html_text(verdict_label(probe.verdict)) << "</td></tr>";
  }
  html << "</tbody></table></div></section><script>" << report_sort_script()
       << "</script></body></html>\n";
  return html.str();
}

} // namespace mlx_perf
