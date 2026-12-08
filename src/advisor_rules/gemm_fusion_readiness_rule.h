#pragma once

// Native-GEMM / simdgroup_matrix fusion readiness advisor rule (#87):
// identifies Matmul / QuantizedMatmul + lightweight elementwise/reduction
// epilogue chains where the GEMM already achieves >= 60% of hardware ceilings
// and the epilogue is < 15% of chain time, advising keeping MLX's native GEMM
// and fusing only the post-GEMM epilogue.

#include "plan_advisor.h"

#include <vector>

namespace mlx_perf {

void evaluate_gemm_fusion_readiness_rule(const PlanAdvisorContext& advisor_context,
                                         std::vector<AdvisorFinding>& findings);

} // namespace mlx_perf
