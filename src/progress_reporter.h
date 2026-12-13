#pragma once

// Progress reporting: one concern only — periodic "done/total, elapsed, ETA"
// lines for any loop whose length is not known to be trivially short.

#include <chrono>
#include <string>

namespace mlx_perf {

// Five seconds matches the repo convention for live ETA updates during
// long-running passes without flooding short loops.
constexpr double DEFAULT_REPORT_INTERVAL_SECONDS = 5.0;
// Phases finishing faster than one second stay quiet unless an interim update
// was already printed, so fast loops do not flood logs with "elapsed 0.00s"
// completion lines while multi-second phases keep their final summary.
constexpr double DEFAULT_MIN_FINISH_DURATION_SECONDS = 1.0;

// Linear extrapolation from the observed rate: crude, but honest about being
// an estimate, and it needs no model of per-unit cost. Returns 0 before any
// unit completes (no rate yet) and never goes negative, even if a caller
// over-reports completed units.
double estimate_remaining_seconds(
    double elapsed_seconds, int completed_units, int total_units);

// Pure decision for whether finish() should emit a completion line: always
// close out a phase that already printed periodic updates, and otherwise print
// only when the phase met the minimum duration (or suppression is disabled).
bool should_print_finish_line(
    double elapsed_seconds,
    bool has_printed_update,
    double min_finish_duration_seconds);

class ProgressReporter {
 public:
  // Prints at most once per `report_interval_seconds` while running, and once
  // at `finish()` when the phase lasted at least `min_finish_duration_seconds`
  // or already emitted an interim update.
  ProgressReporter(
      std::string phase_label,
      int total_units,
      double report_interval_seconds = DEFAULT_REPORT_INTERVAL_SECONDS,
      double min_finish_duration_seconds = DEFAULT_MIN_FINISH_DURATION_SECONDS);

  void update(int completed_units);
  void finish(int completed_units);

 private:
  using Clock = std::chrono::steady_clock;
  void print_line(int completed_units, double elapsed_seconds) const;

  std::string phase_label_;
  int total_units_;
  double report_interval_seconds_;
  double min_finish_duration_seconds_;
  Clock::time_point started_at_;
  Clock::time_point last_printed_at_;
  bool has_printed_update_ = false;
  int last_printed_completed_units_ = -1;
};

} // namespace mlx_perf
