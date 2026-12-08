#pragma once

// Sibling projection fusion rule: detects two or more matrix multiplications on
// the same stream reading the exact same producer activation tensor (e.g. Q/K/V
// or Gate/Up projections) that can be fused into one packed projection.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_sibling_projection_fusion_rule(const PlanAdvisorContext& advisor_context,
                                             std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
