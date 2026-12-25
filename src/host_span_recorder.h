#pragma once

// Host span recorder: one concern only — capture lightweight scoped host timing
// and storage I/O markers (e.g. storage_read, host_routing, tokenization)
// emitted on the calling thread or across MLX worker threads during graph
// construction, timeline execution, multi-stage rounds, and observed procedure
// passes (#78, #73, #131). Zero cost outside an active HostSpanRecordingScope.

#include "recording_slots.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mlx_perf {

struct HostSpan {
  std::string name;
  // Microseconds since the enclosing HostSpanRecordingScope's origin.
  double start_microseconds = 0.0;
  double end_microseconds = 0.0;
  int depth = 0;
  std::uint64_t bytes_read = 0;
  std::uint64_t bytes_written = 0;
  std::uint32_t io_operation_count = 0;
  bool is_worker_thread = false;

  double duration_microseconds() const {
    return end_microseconds > start_microseconds ? end_microseconds - start_microseconds : 0.0;
  }

  bool has_storage_io() const {
    return bytes_read > 0 || bytes_written > 0 || io_operation_count > 0;
  }
};

// Opens a calling-thread (default) or whole-process host span recording scope.
// Nested scopes of the same reach save and restore the enclosing scope cleanly.
class HostSpanRecordingScope {
 public:
  using Clock = std::chrono::steady_clock;

  explicit HostSpanRecordingScope(RecordingReach recording_reach = RecordingReach::calling_thread,
                                  Clock::time_point origin = Clock::now());
  ~HostSpanRecordingScope();
  HostSpanRecordingScope(const HostSpanRecordingScope&) = delete;
  HostSpanRecordingScope& operator=(const HostSpanRecordingScope&) = delete;

  // Closes any unclosed spans across all threads safely and returns all spans
  // recorded so far, sorted by start_microseconds.
  std::vector<HostSpan> take_spans();

  struct State;

 private:
  std::unique_ptr<State> state_;
  RecordingReach recording_reach_;
  State* enclosing_state_ = nullptr;
};

// Starts and ends a named host span on the calling thread, writing into the
// calling thread's own scope or an active whole-process scope (#131).
void begin_host_span(std::string_view span_name);
void end_host_span();

// Attaches storage I/O byte and syscall counts to the calling thread's active
// host span (or emits an instantaneous "storage_io" span if none is open).
void record_host_span_io(std::uint64_t bytes_read,
                         std::uint64_t bytes_written,
                         std::uint32_t io_operation_count);

// RAII convenience wrapper for C++ callers.
class HostSpanScope {
 public:
  explicit HostSpanScope(std::string_view span_name) { begin_host_span(span_name); }
  ~HostSpanScope() { end_host_span(); }
  HostSpanScope(const HostSpanScope&) = delete;
  HostSpanScope& operator=(const HostSpanScope&) = delete;
};

} // namespace mlx_perf
