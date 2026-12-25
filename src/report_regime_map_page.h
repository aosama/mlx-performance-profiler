#pragma once

// Self-contained HTML report for 2D adaptive regime maps (#130): renders a
// colour-coded 2D winner heatmap, synthesized piecewise dispatch predicate
// table, and sortable probed-cell table.

#include "regime_map_2d.h"

#include <string>

namespace mlx_perf {

std::string build_regime_map_report_document(const RegimeMapResult& regime_map,
                                             const std::string& report_title);

} // namespace mlx_perf
