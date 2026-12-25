#pragma once

// Unrolled SliceUpdate and per-row slice/concat rule (#127): flags linear
// chains of sequential SliceUpdate primitives and wide fan-in Slice ->
// Concatenate trees emitted by host-side row/slot loops.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_unrolled_slice_update_rule(const PlanAdvisorContext& advisor_context,
                                         std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
