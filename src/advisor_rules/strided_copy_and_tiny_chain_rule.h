#pragma once

// Strided copy and tiny launch-overhead chain rule (#72): detects hidden
// contiguous copies or slowed custom kernels fed non-row-contiguous inputs,
// and sequential chains of small ops where scheduling/queue overhead exceeds
// GPU compute time.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_strided_copy_and_tiny_chain_rule(const PlanAdvisorContext& advisor_context,
                                               std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
