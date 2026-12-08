#pragma once

// Serial GPU bubble and register spill rule (#81): flags (1) low-core-coverage
// kernel families accumulating significant GPU time, and (2) high-coverage
// custom kernels whose achieved bandwidth and arithmetic stay well below
// machine ceilings (suspected thread-local register spills).

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_serial_bubble_and_spill_rule(const PlanAdvisorContext& advisor_context,
                                           std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
