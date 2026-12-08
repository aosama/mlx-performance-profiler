#pragma once

// Command-buffer fragmentation rule (#71): detects unsplit single-eval runs
// fragmented into multiple command buffers with significant inter-buffer GPU
// gaps or forced commits from MLX's 50 MB bound-input threshold.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_command_buffer_fragmentation_rule(const PlanAdvisorContext& advisor_context,
                                                std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
