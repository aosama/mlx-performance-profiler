#pragma once

// C API Plan Advisor bridge: one concern only — store the calling thread's
// latest Plan Advisor findings, invoke optional caller callbacks, and serve
// read-only C views without transferring heap ownership across the C ABI (#103).

#include "gpu_timeline.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "plan_advisor.h"

#include <cstddef>
#include <vector>

namespace mlx_perf {

// Publishes the ranked findings from the latest profile pass on the calling
// thread, updates `summary_out` if non-null, and invokes `finding_callback`
// once per finding if non-null.
void publish_last_advisor_findings(
    const std::vector<AdvisorFinding>& findings,
    const GpuTimeline* gpu_timeline,
    mlx_perf_advisor_summary* summary_out,
    mlx_perf_advisor_finding_fn finding_callback,
    void* finding_callback_payload);

void fill_last_advisor_summary(mlx_perf_advisor_summary& summary_out);

void fill_last_advisor_finding(std::size_t finding_index,
                               mlx_perf_advisor_finding& finding_out);

void clear_last_advisor_findings();

} // namespace mlx_perf
