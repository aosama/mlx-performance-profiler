#pragma once

// Report EXPLAIN ANALYZE section: one concern only — render the collapsible
// relational / SQL execution plan view in the HTML report with a toggle
// between Relational/SQL labels and raw MLX primitive names, plus buttons that
// highlight each logical node's backing positions in the execution graph (#88).

#include "logical_plan.h"
#include "report_inputs.h"

#include <string>

namespace mlx_perf {

std::string render_logical_plan_panel(const LogicalPlan& logical_plan);

std::string render_logical_plan_section(const ReportInputs& report_inputs);

} // namespace mlx_perf
