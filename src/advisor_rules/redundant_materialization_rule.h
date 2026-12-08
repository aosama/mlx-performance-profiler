#pragma once

// Redundant materialization and conversion rule: detects (1) large materialized
// tensors whose sole consumer is a tiny reduction (e.g. full logits into ArgMax),
// and (2) no-op AsType casts whose output dtype matches their producer's dtype.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_redundant_materialization_rule(const PlanAdvisorContext& advisor_context,
                                             std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
