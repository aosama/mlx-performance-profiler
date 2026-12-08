#pragma once

// Self-contained HTML and Markdown renderers for ProfileDiffResult (#74).

#include "profile_diff.h"

#include <string>

namespace mlx_perf {

std::string build_profile_diff_report_document(const ProfileDiffResult& diff_result,
                                               const std::string& report_title);

std::string build_profile_diff_markdown(const ProfileDiffResult& diff_result);

} // namespace mlx_perf
