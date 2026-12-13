#pragma once

// Report Plan Advisor section: one concern only — render cost-based advisor
// findings into the HTML report with clickable links that highlight the
// participating nodes in the embedded execution graph (#75).

#include "advisor_grouping.h"
#include "plan_advisor.h"
#include "report_inputs.h"

#include <cstddef>
#include <string>
#include <vector>

namespace mlx_perf {

std::string render_advisor_section(const ReportInputs& report_inputs);

std::string render_advisor_findings_section(
    const GpuTimeline& gpu_timeline,
    const std::vector<AdvisorFinding>& findings,
    std::size_t max_visible_groups = DEFAULT_MAX_VISIBLE_ADVISOR_GROUPS);

} // namespace mlx_perf
