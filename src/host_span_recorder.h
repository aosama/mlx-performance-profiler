#pragma once

// Host span recorder: one concern only — capture lightweight, thread-local
// scoped host timing markers (e.g. storage_read, host_routing, tokenization)
// emitted during graph construction or multi-stage rounds (#78, #73).
// Zero cost outside an active HostSpanRecordingScope.

#include <string>
#include <string_view>
#include <vector>

namespace mlx_perf {

struct HostSpan {
  std::string name;
  // Microseconds since the enclosing HostSpanRecordingScope opened.
  double start_microseconds = 0.0;
  double end_microseconds = 0.0;
  int depth = 0;

  double duration_microseconds() const {
    return end_microseconds > start_microseconds ? end_microseconds - start_microseconds : 0.0;
  }
};

// Opens a thread-local host span recording scope. Nested scopes save and
// restore the enclosing scope cleanly.
class HostSpanRecordingScope {
 public:
  HostSpanRecordingScope();
  ~HostSpanRecordingScope();
  HostSpanRecordingScope(const HostSpanRecordingScope&) = delete;
  HostSpanRecordingScope& operator=(const HostSpanRecordingScope&) = delete;

  // Closes any unclosed spans safely and returns all spans recorded so far,
  // resetting the scope's buffer for subsequent captures.
  std::vector<HostSpan> take_spans();

  struct State;

 private:
  State* state_ = nullptr;
  State* enclosing_state_ = nullptr;
};

// Starts and ends a named host span on the calling thread. Safe no-op when no
// HostSpanRecordingScope is active or when end_host_span is called unmatched.
void begin_host_span(std::string_view span_name);
void end_host_span();

// RAII convenience wrapper for C++ callers.
class HostSpanScope {
 public:
  explicit HostSpanScope(std::string_view span_name) { begin_host_span(span_name); }
  ~HostSpanScope() { end_host_span(); }
  HostSpanScope(const HostSpanScope&) = delete;
  HostSpanScope& operator=(const HostSpanScope&) = delete;
};

} // namespace mlx_perf
