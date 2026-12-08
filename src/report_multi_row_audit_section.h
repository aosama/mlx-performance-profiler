#pragma once

// Self-contained HTML report renderer for MultiRowScalingAuditResult (#79).

#include "multi_row_scaling_audit.h"

#include <string>

namespace mlx_perf {

std::string build_multi_row_audit_report_document(const MultiRowScalingAuditResult& audit_result,
                                                  const std::string& report_title);

} // namespace mlx_perf
