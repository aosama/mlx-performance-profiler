#pragma once

// Async pipelining rule (#82): recommends periodic non-blocking async_eval on
// deep graphs with long un-overlapped host builds (`early_async_eval_pipelining`)
// and warns when mid-build async submissions cause a partial-graph capture
// (`partial_graph_mid_build_submission`).

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_async_pipelining_rule(const PlanAdvisorContext& advisor_context,
                                    std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
