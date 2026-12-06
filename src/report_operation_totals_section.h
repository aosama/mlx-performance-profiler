#pragma once

// Report operation totals section: one concern only — render the sortable
// "Totals by kernel and shape" table for single-job reports and paired
// comparison pages (#69). Pure HTML formatting; no GPU, no files.

#include "measurement_session.h"
#include "report_writer.h"

#include <string>

namespace mlx_perf {

// Sortable rollup table grouped by (op_name, kernel_name, output_shape,
// output_dtype) with GPU share and aggregate roofline judgement. Empty string
// when the run executed no nodes.
std::string render_operation_totals_section(const ReportInputs& report_inputs);

// Side-by-side rollup table pairing kernel/shape groups across baseline and
// candidate, with per-group time delta and percentage change. Empty string
// when neither variant executed any nodes.
std::string render_comparison_operation_totals_section(
    const VariantMeasurement& baseline, const VariantMeasurement& candidate);

} // namespace mlx_perf
