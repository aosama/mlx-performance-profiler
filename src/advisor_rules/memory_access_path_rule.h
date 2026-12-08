#pragma once

// Memory access-path and working-set stall rule (#76): classifies dominant
// bandwidth-saturated operator groups as algorithmic-reduction targets, flags
// masked full-scan SDPA past sparse crossover, and surfaces unexplained wall
// gaps correlated with wired-memory ceiling pressure.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_memory_access_path_rule(const PlanAdvisorContext& advisor_context,
                                      std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
