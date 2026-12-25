// Unit tests for wait_call_site (#125): skipping profiler/driver/MLX internal
// frames, portable module basenames without workstation paths, C++ demangling
// truncation, and stripped-frame fallbacks.

#include "test_harness.h"
#include "wait_call_site.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_select_first_caller_frame_outside_profiler_driver_and_mlx_eval() {
  const std::vector<ResolvedStackFrame> frames = {
      {"mlx_perf::capture_wait_caller_symbol()", "libmlx_perf.a", 0},
      {"-[_MTLSharedEvent waitUntilSignaledValue:timeoutMS:]", "Metal", 0},
      {"mlx::core::Event::wait()", "libmlx.a", 0},
      {"mlx::core::eval(std::vector<mlx::core::array>)", "libmlx.a", 0},
      {"build_single_expert_views(MlxRuntime const&)", "engine_worker", 0},
      {"forward_decoder_layer(int)", "engine_worker", 0},
  };
  const std::string selected = select_caller_symbol_from_frames(frames);
  EXPECT_TRUE(selected == "build_single_expert_views(MlxRuntime const&) (engine_worker)");
}

void should_strip_directory_components_from_module_paths() {
  EXPECT_TRUE(extract_module_basename("/opt/local/build/my_binary") == "my_binary");
  EXPECT_TRUE(extract_module_basename("C:\\build\\runner.exe") == "runner.exe");
  EXPECT_TRUE(extract_module_basename("libmlx.dylib") == "libmlx.dylib");
}

// --- edge / boundary ---

void should_demangle_cpp_symbol_and_truncate_overlong_templates() {
  const std::string demangled = normalize_demangled_symbol("_ZN8mlx_perf18summarize_samplesERKNSt3__16vectorIdNS0_9allocatorIdEEEE");
  EXPECT_TRUE(!demangled.empty());
  const std::string huge_symbol(200, 'a');
  const std::string truncated = normalize_demangled_symbol(huge_symbol);
  EXPECT_TRUE(truncated.size() == 112);
  EXPECT_TRUE(truncated.substr(truncated.size() - 3) == "...");
}

void should_fall_back_to_mlx_entry_when_user_frames_are_stripped_to_main() {
  const std::vector<ResolvedStackFrame> frames = {
      {"mlx_perf::count_blocking_wait()", "mlx_perf", 0},
      {"mlx::core::eval(std::vector<mlx::core::array>)", "libmlx.dylib", 0},
      {"main", "bench_runner", 0},
  };
  const std::string selected = select_caller_symbol_from_frames(frames);
  EXPECT_TRUE(selected == "mlx::core::eval(std::vector<mlx::core::array>) (libmlx.dylib)");
}

// --- negative ---

void should_return_empty_string_when_no_usable_frames_exist() {
  EXPECT_TRUE(select_caller_symbol_from_frames({}).empty());
  const std::vector<ResolvedStackFrame> internal_only = {
      {"mlx_perf::capture_wait_caller_symbol()", "mlx_perf", 0},
      {"", "", 0},
  };
  EXPECT_TRUE(select_caller_symbol_from_frames(internal_only).empty());
  EXPECT_TRUE(normalize_demangled_symbol("").empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_select_first_caller_frame_outside_profiler_driver_and_mlx_eval),
      TEST_CASE(should_strip_directory_components_from_module_paths),
      TEST_CASE(should_demangle_cpp_symbol_and_truncate_overlong_templates),
      TEST_CASE(should_fall_back_to_mlx_entry_when_user_frames_are_stripped_to_main),
      TEST_CASE(should_return_empty_string_when_no_usable_frames_exist),
  });
}
