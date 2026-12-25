#pragma once

// Graph build timer: one concern only — time how long the job's own code
// takes to build each fresh graph, per measurement pass. Graph construction
// is host time a profiler of a short job should show, and it happens between
// the passes' clocks, so no pass measures it otherwise.
//
// A GraphFactory decorator rather than timing inside the passes: the passes
// stay unaware of it, and the same decorator wraps C++ factories and the C
// API's callback alike.

#include "graph_factory.h"
#include "host_span_recorder.h"
#include "submission_recorder.h"

#include <string>
#include <vector>

namespace mlx_perf {

// Each call's duration, in microseconds, for one pass, in call order, plus
// any mid-build GPU submissions, blocking waits, or host spans recorded while
// building the graph (#78, #82).
struct GraphBuildPass {
  std::string pass_name;
  std::vector<double> call_microseconds;
  int mid_build_command_buffer_count = 0;
  int mid_build_blocking_wait_count = 0;
  double mid_build_blocking_wait_microseconds = 0.0;
  // Productive GPU busy time overlapped inside build calls, measured from the
  // union of mid-build command buffer GPU windows. Lets advisor rules separate
  // actual GPU work from CPU/GPU synchronization bubbles.
  double mid_build_gpu_busy_microseconds = 0.0;
  std::vector<HostSpan> host_spans;
  // Detailed wait events captured on untimed passes only (#125).
  std::vector<BlockingWaitEvent> mid_build_wait_events;
};

class TimedGraphFactory final : public GraphFactory {
 public:
  // `timed_factory` must outlive this decorator.
  explicit TimedGraphFactory(const GraphFactory& timed_factory);

  // Files every later call under `pass_name` until the next begin_pass.
  // Calls before the first begin_pass are filed under "unlabelled".
  void begin_pass(const std::string& pass_name);

  std::vector<mlx::core::array> build_fresh_graph() const override;
  std::vector<mlx::core::array> build_fresh_graph_for_round(int round_index) const override;
  StagedGraph build_fresh_staged_graph() const override;

  // Passes in the order they began; a pass with no calls is kept, empty.
  const std::vector<GraphBuildPass>& build_passes() const { return build_passes_; }

 private:
  void record_call(double call_microseconds,
                   double mid_build_gpu_busy_microseconds,
                   const SubmissionRecord& mid_build_submissions,
                   std::vector<HostSpan> call_host_spans) const;

  const GraphFactory& timed_factory_;
  // Mutable: GraphFactory's build methods are const (building a graph does
  // not change the job), but timing them is this decorator's whole purpose.
  mutable std::vector<GraphBuildPass> build_passes_;
};

} // namespace mlx_perf
