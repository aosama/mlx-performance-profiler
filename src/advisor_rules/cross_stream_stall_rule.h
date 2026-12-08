#pragma once

// Cross-stream stall rule: one concern only — surface significant measured GPU
// idle time spent waiting on non-GPU (CPU stream) producer operations such as
// synchronous weight Loads, attributing the exact blocking producer nodes.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_cross_stream_stall_rule(const PlanAdvisorContext& advisor_context,
                                      std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
