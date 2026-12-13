#pragma once

// Plan Advisor JSON record: one concern only — serialize AdvisorFinding lists
// into the measurement file's top-level `advisor` object (#75).

#include "gpu_timeline.h"
#include "json_value.h"
#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

JsonValue build_plan_advisor_record(const std::vector<AdvisorFinding>& findings,
                                    const GpuTimeline* gpu_timeline = nullptr);

} // namespace mlx_perf
