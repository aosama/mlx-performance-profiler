#pragma once

// Whole-stage fusion rule: detects chains of 3+ small-intermediate, launch-bound
// or under-occupied operations on one stream that pay repeated kernel launch
// overhead and memory round-trips between heavyweight operations.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_whole_stage_fusion_rule(const PlanAdvisorContext& advisor_context,
                                      std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
