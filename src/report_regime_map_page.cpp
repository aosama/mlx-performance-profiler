#include "report_regime_map_page.h"

#include "report_assets.h"
#include "report_components.h"
#include "text_format.h"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace mlx_perf {
namespace {

constexpr const char* VARIANT_SWATCHES[] = {
    "#2563eb", "#059669", "#d97706", "#7c3aed", "#db2777", "#0891b2"};

const char* variant_color(int variant_index) {
  constexpr int PALETTE_SIZE =
      static_cast<int>(sizeof(VARIANT_SWATCHES) / sizeof(VARIANT_SWATCHES[0]));
  return VARIANT_SWATCHES[(variant_index >= 0 ? variant_index : 0) % PALETTE_SIZE];
}

std::string format_number_short(double value) {
  if (std::isfinite(value) && std::abs(value - std::round(value)) < 1e-9) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.0f", std::round(value));
    return buf;
  }
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.4g", value);
  return buf;
}

std::string format_speedup_pct(double ratio) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2fx", ratio);
  return buf;
}

std::string render_heatmap_section(const RegimeMapResult& regime_map) {
  const std::size_t width = regime_map.x_values.size();
  const std::size_t height = regime_map.y_values.size();
  std::ostringstream html;
  html << "<section id=\"regime-heatmap\"><h2>2D Regime Heatmap ("
       << escape_html_text(regime_map.x_parameter_name) << " × "
       << escape_html_text(regime_map.y_parameter_name) << ")</h2><p class=\"note\">"
       << regime_map.evaluated_cell_count << " of " << regime_map.total_cell_count
       << " cells probed on GPU (" << regime_map.frontier_cell_count
       << " frontier full-round cells, " << regime_map.interpolated_cell_count
       << " interior cells interpolated from unanimous anchor corners). Legend: ";
  for (std::size_t v = 0; v < regime_map.variant_names.size(); ++v) {
    if (v > 0) {
      html << " · ";
    }
    html << "<span style=\"display:inline-block;width:10px;height:10px;border-radius:2px;"
         << "background:" << variant_color(static_cast<int>(v)) << ";margin-right:4px\"></span>"
         << "<strong>" << escape_html_text(regime_map.variant_names[v]) << "</strong>";
  }
  html << " · <em>grey = within_spread tie band</em>.</p>"
       << "<div class=\"table-wrap\"><table><thead><tr><th>"
       << escape_html_text(regime_map.x_parameter_name) << " \\ "
       << escape_html_text(regime_map.y_parameter_name) << "</th>";
  for (const double y_val : regime_map.y_values) {
    html << "<th class=\"number\">" << escape_html_text(format_number_short(y_val)) << "</th>";
  }
  html << "</tr></thead><tbody>";

  for (std::size_t xi = 0; xi < width; ++xi) {
    html << "<tr><td><strong>" << escape_html_text(format_number_short(regime_map.x_values[xi]))
         << "</strong></td>";
    for (std::size_t yi = 0; yi < height; ++yi) {
      const RegimeCellEvaluation& cell = regime_map.cells[xi * height + yi];
      const std::string& winner_name = regime_map.variant_names[cell.winning_variant_index];
      const double winner_us =
          cell.variant_median_microseconds[cell.winning_variant_index];
      const char* border_color =
          cell.is_within_spread ? "#64748b" : variant_color(cell.winning_variant_index);
      html << "<td style=\"border-left:4px solid " << border_color << ";padding:6px 8px\">"
           << "<strong>" << escape_html_text(cell.is_within_spread ? "within_spread" : winner_name)
           << "</strong><br><small>" << escape_html_text(format_microseconds(winner_us)) << " · "
           << escape_html_text(format_speedup_pct(cell.speedup_vs_runner_up));
      if (cell.sample_source == RegimeCellSampleSource::interpolated) {
        html << " · interp";
      } else {
        html << " · " << cell.rounds_winner_faster << "/" << cell.round_count;
      }
      html << "</small></td>";
    }
    html << "</tr>";
  }
  html << "</tbody></table></div></section>";
  return html.str();
}

std::string render_dispatch_rules_section(const RegimeMapResult& regime_map) {
  std::ostringstream html;
  html << "<section id=\"dispatch-table\"><h2>Synthesized Piecewise Dispatch Table</h2>"
       << "<div class=\"table-wrap\"><table><thead><tr><th>"
       << escape_html_text(regime_map.x_parameter_name)
       << " bucket</th><th>Recommended dispatch rule</th></tr></thead><tbody>";
  for (const RegimeDispatchRule& rule : regime_map.dispatch_rules) {
    const std::string bucket = rule.x_min == rule.x_max
        ? format_number_short(rule.x_min)
        : "[" + format_number_short(rule.x_min) + ", " + format_number_short(rule.x_max) + "]";
    html << "<tr><td><code>" << escape_html_text(bucket) << "</code></td><td><code>"
         << escape_html_text(rule.predicate_text) << "</code></td></tr>";
  }
  html << "</tbody></table></div></section>";
  return html.str();
}

} // namespace

std::string build_regime_map_report_document(const RegimeMapResult& regime_map,
                                             const std::string& report_title) {
  std::ostringstream html;
  html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
       << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
       << "<title>" << escape_html_text(report_title) << "</title><style>" << report_stylesheet()
       << "</style></head><body><header><h1>" << escape_html_text(report_title)
       << "</h1><p>2D adaptive regime map across " << escape_html_text(regime_map.x_parameter_name)
       << " × " << escape_html_text(regime_map.y_parameter_name) << " ("
       << regime_map.variant_names.size() << " variants, " << regime_map.dispatch_rules.size()
       << " piecewise dispatch bucket(s))</p></header>"
       << render_heatmap_section(regime_map)
       << render_dispatch_rules_section(regime_map)
       << "<script>" << report_sort_script() << "</script></body></html>\n";
  return html.str();
}

} // namespace mlx_perf
