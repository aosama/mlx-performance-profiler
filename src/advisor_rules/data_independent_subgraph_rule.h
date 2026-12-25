#pragma once

// Data-independent GPU subgraph rule (#128): detects tiny zero-activation
// constant/index/scalar subgraphs executed on the GPU and groups structurally
// identical mask/index subgraphs recomputed across layers in one forward pass.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_data_independent_subgraph_rule(const PlanAdvisorContext& advisor_context,
                                             std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
