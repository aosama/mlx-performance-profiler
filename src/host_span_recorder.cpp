#include "host_span_recorder.h"

#include <chrono>
#include <utility>

namespace mlx_perf {

struct HostSpanRecordingScope::State {
  using Clock = std::chrono::steady_clock;

  Clock::time_point origin = Clock::now();
  std::vector<HostSpan> completed_spans;
  std::vector<HostSpan> active_stack;
};

namespace {

thread_local HostSpanRecordingScope::State* current_thread_host_span_state = nullptr;

double elapsed_microseconds(const HostSpanRecordingScope::State& state) {
  return std::chrono::duration<double, std::micro>(
             HostSpanRecordingScope::State::Clock::now() - state.origin)
      .count();
}

} // namespace

HostSpanRecordingScope::HostSpanRecordingScope()
    : state_(new State{}), enclosing_state_(current_thread_host_span_state) {
  current_thread_host_span_state = state_;
}

HostSpanRecordingScope::~HostSpanRecordingScope() {
  current_thread_host_span_state = enclosing_state_;
  delete state_;
}

std::vector<HostSpan> HostSpanRecordingScope::take_spans() {
  const double now_microseconds = elapsed_microseconds(*state_);
  // Auto-close any unclosed spans in LIFO order so callers never lose timing data.
  while (!state_->active_stack.empty()) {
    HostSpan unclosed_span = std::move(state_->active_stack.back());
    state_->active_stack.pop_back();
    unclosed_span.end_microseconds = now_microseconds;
    state_->completed_spans.push_back(std::move(unclosed_span));
  }
  std::vector<HostSpan> taken_spans = std::move(state_->completed_spans);
  state_->completed_spans.clear();
  state_->origin = State::Clock::now();
  return taken_spans;
}

void begin_host_span(std::string_view span_name) {
  if (current_thread_host_span_state == nullptr || span_name.empty()) {
    return;
  }
  HostSpan span;
  span.name = std::string(span_name);
  span.start_microseconds = elapsed_microseconds(*current_thread_host_span_state);
  span.depth = static_cast<int>(current_thread_host_span_state->active_stack.size());
  current_thread_host_span_state->active_stack.push_back(std::move(span));
}

void end_host_span() {
  if (current_thread_host_span_state == nullptr ||
      current_thread_host_span_state->active_stack.empty()) {
    return;
  }
  HostSpan finished_span = std::move(current_thread_host_span_state->active_stack.back());
  current_thread_host_span_state->active_stack.pop_back();
  finished_span.end_microseconds = elapsed_microseconds(*current_thread_host_span_state);
  current_thread_host_span_state->completed_spans.push_back(std::move(finished_span));
}

} // namespace mlx_perf
