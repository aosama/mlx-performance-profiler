#pragma once

// Speculative plan record (#77): serialize SpeculativePlanResult to JSON.

#include "json_value.h"
#include "speculative_plan_simulator.h"

namespace mlx_perf {

JsonValue build_speculative_plan_record(const SpeculativePlanResult& plan_result);

} // namespace mlx_perf
