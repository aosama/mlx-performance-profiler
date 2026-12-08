#pragma once

// HTML section and standalone report renderer for SpeculativePlanResult (#77).

#include "speculative_plan_simulator.h"

#include <string>

namespace mlx_perf {

std::string render_speculative_plan_section(const SpeculativePlanResult& plan_result);

std::string build_speculative_plan_report_document(const SpeculativePlanResult& plan_result,
                                                   const std::string& report_title);

} // namespace mlx_perf
