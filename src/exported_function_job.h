#pragma once

// Exported function profiling: one concern only — import an MLX exported
// function (`.mlxfn`) and its materialized safetensors inputs into a
// GraphFactory so Python (`mx.export_function`) and other language front-ends
// can profile and compare computations out of process without linking a second
// copy of MLX (#97, #14).

#include "graph_factory.h"
#include "measurement_session.h"
#include "paired_measurement.h"

#include "mlx/export.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_perf {

struct ExportedFunctionInputs {
  mlx::core::Args positional_args;
  mlx::core::Kwargs keyword_args;
};

// Loads positional (`arg_0`, `arg_1`, ...) and keyword (`kw_<name>`) inputs
// from a safetensors file and materializes them once so subsequent profiling
// passes measure only the exported function's computation.
ExportedFunctionInputs load_exported_function_inputs(const std::string& safetensors_path);

// GraphFactory that replays an imported `.mlxfn` function on stored inputs to
// construct a fresh, unevaluated MLX graph for every profiling pass.
class ExportedFunctionGraphFactory final : public GraphFactory {
 public:
  ExportedFunctionGraphFactory(const std::string& mlxfn_path,
                               const std::string& inputs_safetensors_path);

  std::vector<mlx::core::array> build_fresh_graph() const override;

 private:
  mlx::core::ImportedFunction imported_function_;
  ExportedFunctionInputs stored_inputs_;
};

// Measures one exported function and writes `<output_directory>/<file_base>.html`
// and `<file_base>.json`.
VariantMeasurement profile_exported_function_to_report(
    const std::string& mlxfn_path,
    const std::string& inputs_safetensors_path,
    const std::string& variant_name,
    const std::string& report_title,
    const std::string& output_directory,
    const std::string& report_file_base,
    bool is_compact_report = false);

// Measures two exported functions in interleaved paired rounds and writes the
// full comparison report bundle.
PairedMeasurement compare_exported_functions_to_report(
    const std::string& baseline_name,
    const std::string& baseline_mlxfn_path,
    const std::string& baseline_inputs_path,
    const std::string& candidate_name,
    const std::string& candidate_mlxfn_path,
    const std::string& candidate_inputs_path,
    const std::string& report_title,
    const std::string& output_directory,
    const std::string& report_file_base,
    bool allow_different_outputs = false,
    bool is_compact_report = false);

} // namespace mlx_perf
