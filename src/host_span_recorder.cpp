#include "host_span_recorder.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

namespace mlx_perf {

struct HostSpanRecordingScope::State {
  Clock::time_point origin = Clock::now();
  std::thread::id owner_thread_id = std::this_thread::get_id();
  std::mutex state_mutex;
  std::vector<HostSpan> completed_spans;
  std::unordered_map<std::thread::id, std::vector<HostSpan>> thread_stacks;
};

namespace {

using State = HostSpanRecordingScope::State;
using HostSpanSlots = RecordingSlots<State>;

double elapsed_microseconds(const State& state) {
  return std::chrono::duration<double, std::micro>(
             HostSpanRecordingScope::Clock::now() - state.origin)
      .count();
}

} // namespace

HostSpanRecordingScope::HostSpanRecordingScope(RecordingReach recording_reach,
                                               Clock::time_point origin)
    : state_(std::make_unique<State>()), recording_reach_(recording_reach) {
  state_->origin = origin;
  state_->owner_thread_id = std::this_thread::get_id();
  enclosing_state_ = HostSpanSlots::swap_open_recording(recording_reach_, state_.get());
}

HostSpanRecordingScope::~HostSpanRecordingScope() {
  HostSpanSlots::swap_open_recording(recording_reach_, enclosing_state_);
}

std::vector<HostSpan> HostSpanRecordingScope::take_spans() {
  HostSpanSlots::swap_open_recording(recording_reach_, nullptr);
  std::vector<HostSpan> taken_spans;
  {
    const std::lock_guard<std::mutex> guard(state_->state_mutex);
    const double now_microseconds = elapsed_microseconds(*state_);
    for (auto& [thread_id, active_stack] : state_->thread_stacks) {
      (void)thread_id;
      while (!active_stack.empty()) {
        HostSpan unclosed_span = std::move(active_stack.back());
        active_stack.pop_back();
        unclosed_span.end_microseconds = std::max(unclosed_span.start_microseconds, now_microseconds);
        state_->completed_spans.push_back(std::move(unclosed_span));
      }
    }
    state_->thread_stacks.clear();
    taken_spans = std::move(state_->completed_spans);
    state_->completed_spans.clear();
    state_->origin = Clock::now();
  }
  HostSpanSlots::swap_open_recording(recording_reach_, state_.get());
  return taken_spans;
}

void begin_host_span(std::string_view span_name) {
  if (span_name.empty()) {
    return;
  }
  const HostSpanSlots::ActiveRecording active;
  State* state = active.recording_state();
  if (state == nullptr) {
    return;
  }
  const std::thread::id caller_thread = std::this_thread::get_id();
  const std::lock_guard<std::mutex> guard(state->state_mutex);
  std::vector<HostSpan>& stack = state->thread_stacks[caller_thread];
  HostSpan span;
  span.name = std::string(span_name);
  span.start_microseconds = elapsed_microseconds(*state);
  span.depth = static_cast<int>(stack.size());
  span.is_worker_thread = (caller_thread != state->owner_thread_id);
  stack.push_back(std::move(span));
}

void end_host_span() {
  const HostSpanSlots::ActiveRecording active;
  State* state = active.recording_state();
  if (state == nullptr) {
    return;
  }
  const std::thread::id caller_thread = std::this_thread::get_id();
  const std::lock_guard<std::mutex> guard(state->state_mutex);
  const auto stack_it = state->thread_stacks.find(caller_thread);
  if (stack_it == state->thread_stacks.end() || stack_it->second.empty()) {
    return;
  }
  HostSpan finished_span = std::move(stack_it->second.back());
  stack_it->second.pop_back();
  finished_span.end_microseconds =
      std::max(finished_span.start_microseconds, elapsed_microseconds(*state));
  state->completed_spans.push_back(std::move(finished_span));
}

void record_host_span_io(std::uint64_t bytes_read,
                         std::uint64_t bytes_written,
                         std::uint32_t io_operation_count) {
  if (bytes_read == 0 && bytes_written == 0 && io_operation_count == 0) {
    return;
  }
  const HostSpanSlots::ActiveRecording active;
  State* state = active.recording_state();
  if (state == nullptr) {
    return;
  }
  const std::uint32_t effective_ops =
      io_operation_count > 0 ? io_operation_count : 1U;
  const std::thread::id caller_thread = std::this_thread::get_id();
  const std::lock_guard<std::mutex> guard(state->state_mutex);
  std::vector<HostSpan>& stack = state->thread_stacks[caller_thread];
  if (!stack.empty()) {
    HostSpan& current_span = stack.back();
    current_span.bytes_read += bytes_read;
    current_span.bytes_written += bytes_written;
    current_span.io_operation_count += effective_ops;
    return;
  }
  const double now_us = elapsed_microseconds(*state);
  HostSpan instant_io;
  instant_io.name = "storage_io";
  instant_io.start_microseconds = now_us;
  instant_io.end_microseconds = now_us;
  instant_io.bytes_read = bytes_read;
  instant_io.bytes_written = bytes_written;
  instant_io.io_operation_count = effective_ops;
  instant_io.is_worker_thread = (caller_thread != state->owner_thread_id);
  state->completed_spans.push_back(std::move(instant_io));
}

} // namespace mlx_perf
