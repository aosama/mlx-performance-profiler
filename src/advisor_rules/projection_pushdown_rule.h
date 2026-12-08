#pragma once

// Projection pushdown rule: detects stateless row-wise operations over multi-row
// tensors (T > 1) whose output is immediately sliced down to fewer rows (such as
// taking only the last token before LM-head normalization and projection).

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_projection_pushdown_rule(const PlanAdvisorContext& advisor_context,
                                       std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
