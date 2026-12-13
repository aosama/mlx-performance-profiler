#include "progress_reporter.h"

#include "console_output.h"
#include <utility>

namespace mlx_perf {

double estimate_remaining_seconds(
    double elapsed_seconds, int completed_units, int total_units) {
  if (completed_units <= 0 || completed_units >= total_units) {
    return 0.0;
  }
  return elapsed_seconds * (total_units - completed_units) / completed_units;
}

bool should_print_finish_line(
    double elapsed_seconds,
    bool has_printed_update,
    double min_finish_duration_seconds) {
  if (has_printed_update || min_finish_duration_seconds <= 0.0) {
    return true;
  }
  return elapsed_seconds >= min_finish_duration_seconds;
}

ProgressReporter::ProgressReporter(
    std::string phase_label,
    int total_units,
    double report_interval_seconds,
    double min_finish_duration_seconds)
    : phase_label_(std::move(phase_label)),
      total_units_(total_units),
      report_interval_seconds_(report_interval_seconds),
      min_finish_duration_seconds_(min_finish_duration_seconds),
      started_at_(Clock::now()),
      last_printed_at_(started_at_) {}

void ProgressReporter::update(int completed_units) {
  const Clock::time_point observed_at = Clock::now();
  const double seconds_since_last_print =
      std::chrono::duration<double>(observed_at - last_printed_at_).count();
  if (seconds_since_last_print >= report_interval_seconds_) {
    const double elapsed_seconds =
        std::chrono::duration<double>(observed_at - started_at_).count();
    print_line(completed_units, elapsed_seconds);
    last_printed_at_ = observed_at;
    has_printed_update_ = true;
    last_printed_completed_units_ = completed_units;
  }
}

void ProgressReporter::finish(int completed_units) {
  if (has_printed_update_ && completed_units >= total_units_ &&
      last_printed_completed_units_ == completed_units) {
    return;
  }
  const double elapsed_seconds =
      std::chrono::duration<double>(Clock::now() - started_at_).count();
  if (should_print_finish_line(
          elapsed_seconds, has_printed_update_, min_finish_duration_seconds_)) {
    print_line(completed_units, elapsed_seconds);
  }
}

void ProgressReporter::print_line(int completed_units, double elapsed_seconds) const {
  const double eta_seconds =
      estimate_remaining_seconds(elapsed_seconds, completed_units, total_units_);
  const double percent_complete =
      total_units_ > 0 ? 100.0 * completed_units / total_units_ : 100.0;
  print_progress_line(
      "  %s: %d/%d (%.0f%%)  elapsed %.2fs  eta %.2fs\n",
      phase_label_.c_str(),
      completed_units,
      total_units_,
      percent_complete,
      elapsed_seconds,
      eta_seconds);
}

} // namespace mlx_perf
