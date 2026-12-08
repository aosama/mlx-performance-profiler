#pragma once

// Overlapping slice hoist rule (#86): detects repeated AsType, Transpose,
// RMSNorm, or RoPE transforms over overlapping slices of the same parent
// tensor (sum of sliced bytes > 1.25x parent bytes), as well as redundant
// back-to-back dtype cast chains.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_overlapping_slice_hoist_rule(const PlanAdvisorContext& advisor_context,
                                           std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
