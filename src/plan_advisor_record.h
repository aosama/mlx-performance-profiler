#pragma once

// Plan Advisor JSON record: one concern only — serialize AdvisorFinding lists
// into the measurement file's top-level `advisor` object (#75).

#include "json_value.h"
#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

JsonValue build_plan_advisor_record(const std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
