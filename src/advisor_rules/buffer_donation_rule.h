#pragma once

// Buffer donation rule: flags SliceUpdate operations that failed in-place
// buffer donation and copied the full destination tensor instead of updating
// only the target slice (#126).

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_buffer_donation_rule(const PlanAdvisorContext& advisor_context,
                                   std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
