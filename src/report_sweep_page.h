#pragma once

// Sweep report page: one concern only — render a self-contained HTML scaling
// sweep report (compact SVG scaling chart + sortable summary table with
// vs-baseline and vs-previous marginal deltas and roofline utilization) and
// write `<base>.html` and `<base>.json` (#67).

#include "sweep_measurement.h"

#include <string>

namespace mlx_perf {

std::string build_sweep_document(const std::string& page_title,
                                 const SweepMeasurement& sweep_measurement);

bool write_sweep_report_files(const std::string& page_title,
                              const SweepMeasurement& sweep_measurement,
                              const std::string& output_directory,
                              const std::string& file_base);

} // namespace mlx_perf
