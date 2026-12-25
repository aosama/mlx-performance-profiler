// Unit tests for host_span_recorder (#78): nested spans, unclosed span safety,
// unmatched end calls, out-of-scope no-op, and C API markers. No GPU.

#include "host_span_recorder.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "test_harness.h"

#include <string>
#include <thread>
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

void should_capture_worker_thread_spans_and_storage_io_annotations_in_whole_process_scope() {
  // Calling outside scope is a no-op.
  mlx_perf_record_host_span_io(4096, 0, 1);

  HostSpanRecordingScope scope(RecordingReach::whole_process);
  mlx_perf_begin_host_span("main_planning");
  mlx_perf_end_host_span();

  std::thread worker([]() {
    mlx_perf_begin_host_span("ssd_expert_read");
    mlx_perf_record_host_span_io(4ULL << 20, 0, 2);
    mlx_perf_record_host_span_io(2ULL << 20, 512ULL << 10, 1);
    mlx_perf_end_host_span();
  });
  worker.join();

  const std::vector<HostSpan> spans = scope.take_spans();
  EXPECT_TRUE(spans.size() == 2);
  EXPECT_TRUE(spans[0].name == "main_planning");
  EXPECT_TRUE(!spans[0].is_worker_thread);
  EXPECT_TRUE(spans[0].bytes_read == 0);

  EXPECT_TRUE(spans[1].name == "ssd_expert_read");
  EXPECT_TRUE(spans[1].is_worker_thread);
  EXPECT_TRUE(spans[1].bytes_read == (6ULL << 20));
  EXPECT_TRUE(spans[1].bytes_written == (512ULL << 10));
  EXPECT_TRUE(spans[1].io_operation_count == 3);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_record_nested_host_spans_with_depths_and_durations),
      TEST_CASE(should_auto_close_unclosed_spans_on_take),
      TEST_CASE(should_be_safe_noop_outside_scope_or_on_unmatched_end),
      TEST_CASE(should_capture_worker_thread_spans_and_storage_io_annotations_in_whole_process_scope),
  });
}
