#pragma once

// Logical Plan JSON record: one concern only — serialize a lifted LogicalPlan
// into the additive `logical_plan` object on the measurement document (#88).

#include "json_value.h"
#include "logical_plan.h"

namespace mlx_perf {

JsonValue build_logical_plan_record(const LogicalPlan& logical_plan);

} // namespace mlx_perf
