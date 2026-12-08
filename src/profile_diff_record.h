#pragma once

// Profile diff record (#74): serialize ProfileDiffResult to schema-compliant JSON.

#include "json_value.h"
#include "profile_diff.h"

namespace mlx_perf {

JsonValue build_profile_diff_record(const ProfileDiffResult& diff_result);

} // namespace mlx_perf
