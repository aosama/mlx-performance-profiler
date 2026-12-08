#pragma once

// HTML report page for a multi-stage round profile (#73). Pure: no GPU.

#include "round_profiler.h"

#include <string>

namespace mlx_perf {

std::string build_round_report_document(const RoundProfileResult& round_profile,
                                        const std::string& report_title);

} // namespace mlx_perf
