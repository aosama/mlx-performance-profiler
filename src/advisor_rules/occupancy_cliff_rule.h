#pragma once

// Occupancy cliff rule (#80): flags memory-bound or under-saturated kernels
// whose threadgroup SRAM (>= 12 KiB) or low max_threads_per_threadgroup
// (<= 256) collapses waves-per-core occupancy.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_occupancy_cliff_rule(const PlanAdvisorContext& advisor_context,
                                   std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
