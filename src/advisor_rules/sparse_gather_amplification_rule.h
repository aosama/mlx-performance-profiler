#pragma once

// Sparse gather DRAM amplification rule (#83): flags Gather / Take pipelines
// feeding ScaledDotProductAttention or Matmul when reading + writing + reading
// gathered rows exceeds the memory traffic of scanning the source tensor once.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_sparse_gather_amplification_rule(const PlanAdvisorContext& advisor_context,
                                               std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
