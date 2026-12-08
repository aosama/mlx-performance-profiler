#pragma once

// Round profile JSON record (#73): serializes a RoundProfileResult into a
// schema-version-2 JSON document (`"kind": "round_profile"`). Pure: no GPU.

#include "json_value.h"
#include "round_profiler.h"

namespace mlx_perf {

JsonValue build_round_profile_record(const RoundProfileResult& round_profile);

} // namespace mlx_perf
