#pragma once

// Host stall rule (#78): detects blocking GPU evaluations inside graph
// construction (`mid_graph_sync_during_build`) and host graph-build / I/O
// bottlenecks exceeding 15% of measured GPU compute (`host_graph_build_bottleneck`).

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_host_stall_rule(const PlanAdvisorContext& advisor_context,
                              std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
