// Unit tests for host_span_recorder (#78): nested spans, unclosed span safety,
// unmatched end calls, out-of-scope no-op, and C API markers. No GPU.

#include "host_span_recorder.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "test_harness.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_record_nested_host_spans_with_depths_and_durations() {
  HostSpanRecordingScope scope;
  {
    HostSpanScope outer("graph_construction");
    mlx_perf_begin_host_span("storage_read");
    mlx_perf_end_host_span();
  }
  const std::vector<HostSpan> spans = scope.take_spans();
  EXPECT_TRUE(spans.size() == 2);
  EXPECT_TRUE(spans[0].name == "storage_read");
  EXPECT_TRUE(spans[0].depth == 1);
  EXPECT_TRUE(spans[0].duration_microseconds() >= 0.0);
  EXPECT_TRUE(spans[1].name == "graph_construction");
  EXPECT_TRUE(spans[1].depth == 0);
  EXPECT_TRUE(spans[1].duration_microseconds() >= spans[0].duration_microseconds());
}

// --- edge / boundary ---

void should_auto_close_unclosed_spans_on_take() {
  HostSpanRecordingScope scope;
  begin_host_span("unclosed_io");
  const std::vector<HostSpan> spans = scope.take_spans();
  EXPECT_TRUE(spans.size() == 1);
  EXPECT_TRUE(spans[0].name == "unclosed_io");
  EXPECT_TRUE(spans[0].end_microseconds >= spans[0].start_microseconds);
}

// --- negative ---

void should_be_safe_noop_outside_scope_or_on_unmatched_end() {
  begin_host_span("outside");
  end_host_span();
  mlx_perf_begin_host_span(nullptr);
  mlx_perf_begin_host_span("");
  mlx_perf_end_host_span();

  HostSpanRecordingScope scope;
  end_host_span();
  EXPECT_TRUE(scope.take_spans().empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_record_nested_host_spans_with_depths_and_durations),
      TEST_CASE(should_auto_close_unclosed_spans_on_take),
      TEST_CASE(should_be_safe_noop_outside_scope_or_on_unmatched_end),
  });
}
