#pragma once

// Sweep record: one concern only — express an N-way interleaved scaling sweep
// (`kind: "sweep"`) as JSON (#67). Pure: no GPU, no files.

#include "json_value.h"
#include "sweep_measurement.h"

namespace mlx_perf {

JsonValue build_sweep_record(const SweepMeasurement& sweep_measurement);

} // namespace mlx_perf
