#pragma once

// Top-K over-materialization rule (#85): detects ArgPartition or ArgSort nodes
// whose sole consumer is a narrow Slice keeping K << N indices along the
// partitioned axis, rolling up repeated layer instances into one finding.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_topk_over_materialization_rule(const PlanAdvisorContext& advisor_context,
                                             std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
