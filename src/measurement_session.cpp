#include "measurement_session.h"

#include "cold_memory_sweep.h"
#include "console_output.h"
#include "node_work_estimate.h"
#include "progress_reporter.h"
#include "sample_statistics.h"
#include "stage_timeline.h"
#include "dispatch_recorder.h"
#include "submission_recorder.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace mlx_perf {
namespace {

// MLX's default Metal bound-input commit threshold (50 MB) that triggers
// mid-graph command buffer splits on large stacked parameter arrays (#71).
constexpr std::uint64_t MLX_BOUND_INPUT_COMMIT_THRESHOLD_BYTES = 50ULL * 1024ULL * 1024ULL;

void annotate_forced_command_buffer_commits(SubmissionRecord& submission_record,
                                            const CapturedGraph& timeline_graph) {
  // Multi-stream graphs (e.g. CPU Load stream feeding GPU compute stream)
  // legitimately commit command buffers at cross-stream sync boundaries; only
  // attribute splits to MLX's 50 MiB bound-input threshold on single-stream
  // GPU graphs where cross-stream boundaries are absent.
  if (submission_record.command_buffers.size() <= 1 || timeline_graph.stream_count > 1) {
    return;
  }
  std::uint64_t largest_node_input_bytes = 0;
  std::uint64_t total_graph_read_bytes = 0;
  for (const std::size_t node_index : timeline_graph.topological) {
    const GraphNode& node = timeline_graph.nodes[node_index];
    largest_node_input_bytes = std::max(largest_node_input_bytes, node.work.bytes_read);
    total_graph_read_bytes += node.work.bytes_read;
  }
  if (largest_node_input_bytes < MLX_BOUND_INPUT_COMMIT_THRESHOLD_BYTES &&
      total_graph_read_bytes < MLX_BOUND_INPUT_COMMIT_THRESHOLD_BYTES) {
    return;
  }
  const std::uint64_t per_buffer_bytes =
      total_graph_read_bytes / static_cast<std::uint64_t>(submission_record.command_buffers.size());
  for (std::size_t buffer_index = 0; buffer_index < submission_record.command_buffers.size();
       ++buffer_index) {
    CommandBufferRecord& buffer_record = submission_record.command_buffers[buffer_index];
    buffer_record.bound_input_bytes = std::max(per_buffer_bytes, largest_node_input_bytes);
    if (buffer_index + 1 < submission_record.command_buffers.size() &&
        buffer_record.bound_input_bytes >= MLX_BOUND_INPUT_COMMIT_THRESHOLD_BYTES) {
      buffer_record.forced_commit_reason = "bound_input_bytes_exceeded";
    }
  }
}

// Each sample evaluates its own fresh graph; the median resists the
// occasional slow run without hiding it (min/max are reported too). The final
// round also observes unsplit single-eval command-buffer boundaries (#71).
void sample_job_wall(const GraphFactory& graph_factory, ColdMemorySweeper& cold_memory_sweeper,
                     JobTotals& job_totals, SubmissionRecord& unsplit_submission_record) {
  std::vector<double> job_wall_samples;
  ProgressReporter progress("job wall samples", JOB_WALL_SAMPLE_COUNT);
  const bool observe_submissions = install_submission_recorder();
  for (int sample_index = 0; sample_index < JOB_WALL_SAMPLE_COUNT; ++sample_index) {
    cold_memory_sweeper.sweep();
    const bool capture_unsplit_buffers =
        observe_submissions && (sample_index + 1 == JOB_WALL_SAMPLE_COUNT);
    if (capture_unsplit_buffers) {
      std::vector<mlx::core::array> fresh_outputs =
          graph_factory.build_fresh_graph_for_round(sample_index);
      SubmissionRecordingScope submission_scope;
      job_wall_samples.push_back(run_pipeline_pass(std::move(fresh_outputs)).job_wall_microseconds);
      unsplit_submission_record = submission_scope.finish_and_take_record();
    } else {
      job_wall_samples.push_back(
          sample_job_wall_once_for_round(graph_factory, sample_index).job_wall_microseconds);
    }
    progress.update(sample_index + 1);
  }
  progress.finish(JOB_WALL_SAMPLE_COUNT);
  record_job_wall_samples(job_wall_samples, job_totals);
}

CapturedGraph capture_fresh_graph(const GraphFactory& graph_factory) {
  CapturedGraph fresh_graph = capture_graph(graph_factory.build_fresh_graph());
  print_progress_line(
      "    captured %zu nodes (%zu primitives), %zu edges, %d streams\n",
      fresh_graph.nodes.size(), fresh_graph.topological.size(),
      fresh_graph.edges.size(), fresh_graph.stream_count);
  return fresh_graph;
}

void announce_pass(MeasurementObserver* measurement_observer,
                   const std::string& variant_name,
                   const std::string& pass_description) {
  print_progress_line("[%s] %s...\n", variant_name.c_str(), pass_description.c_str());

  if (measurement_observer != nullptr) {
    measurement_observer->on_pass_started(variant_name, pass_description);
  }
}

} // namespace

std::vector<mlx::core::array> run_warm_up(const GraphFactory& graph_factory) {
  // Before the warm-up compiles the job's kernels, so every pipeline it
  // compiles is named; kernels compiled earlier in the process stay unnamed.
  install_dispatch_recorder();
  std::vector<mlx::core::array> warm_up_outputs = graph_factory.build_fresh_graph();
  // The pass takes its own copy; copies share each array's data, so these
  // outputs are evaluated when it returns.
  run_pipeline_pass(warm_up_outputs);
  return warm_up_outputs;
}

PipelinePassTiming sample_job_wall_once(const GraphFactory& graph_factory) {
  return run_pipeline_pass(graph_factory.build_fresh_graph());
}

PipelinePassTiming sample_job_wall_once_for_round(const GraphFactory& graph_factory,
                                                  int round_index) {
  return run_pipeline_pass(graph_factory.build_fresh_graph_for_round(round_index));
}

double measure_gpu_span_once(
    const GraphFactory& graph_factory,
    const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream) {
  const CapturedGraph whole_job_graph = capture_graph(graph_factory.build_fresh_graph());
  // No stage cuts: the whole job is one stage, one task per stream.
  const GpuTimeline whole_job_timeline =
      capture_stage_timeline(whole_job_graph, stream_index_to_stream, {}, "whole job");
  return whole_job_timeline.measured_gpu_compute_microseconds;
}

double measure_gpu_span_once_for_round(
    const GraphFactory& graph_factory,
    const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream,
    int round_index) {
  const CapturedGraph whole_job_graph =
      capture_graph(graph_factory.build_fresh_graph_for_round(round_index));
  const GpuTimeline whole_job_timeline =
      capture_stage_timeline(whole_job_graph, stream_index_to_stream, {}, "whole job");
  return whole_job_timeline.measured_gpu_compute_microseconds;
}

void record_job_wall_samples(const std::vector<double>& job_wall_samples,
                             JobTotals& job_totals) {
  const SampleSummary job_wall_summary = summarize_samples(job_wall_samples);
  job_totals.job_wall_sample_microseconds = job_wall_samples;
  job_totals.job_wall_microseconds = job_wall_summary.median;
  job_totals.job_wall_min_microseconds = job_wall_summary.minimum;
  job_totals.job_wall_max_microseconds = job_wall_summary.maximum;
  job_totals.job_wall_sample_count = job_wall_summary.sample_count;
}

// Stage cuts are resolved to positions right after capture and the boundary
// handles dropped, so the pass holds no array the plain job would not.
TimelineCapture capture_timeline(
    const GraphFactory& graph_factory,
    const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream,
    const TimelineOptions& timeline_options) {
  TimelineCapture timeline_capture;
  StagedGraph staged_graph = graph_factory.build_fresh_staged_graph();
  timeline_capture.timeline_graph = capture_graph(staged_graph.output_arrays);
  const CapturedGraph& timeline_graph = timeline_capture.timeline_graph;
  const TimelineGranularity granularity = choose_granularity(
      timeline_options.granularity_choice,
      static_cast<int>(staged_graph.stage_boundaries.size()),
      static_cast<int>(timeline_graph.topological.size()));
  const std::vector<StageCut> stage_cuts =
      resolve_stage_cuts(timeline_graph, staged_graph.stage_boundaries);
  const std::string final_stage_name = stage_cuts.empty()
      ? std::string("whole job")
      : staged_graph.final_stage_name;
  staged_graph = {};
  print_progress_line("    captured %zu nodes (%zu primitives), %d streams; timing %s"
              " (%zu job-supplied stage cuts)\n",
              timeline_graph.nodes.size(), timeline_graph.topological.size(),
              timeline_graph.stream_count, granularity_name(granularity).data(),
              stage_cuts.size());
  timeline_capture.gpu_timeline =
      granularity == TimelineGranularity::per_stage
      ? capture_stage_timeline(timeline_graph, stream_index_to_stream, stage_cuts,
                               final_stage_name)
      : capture_gpu_timeline(timeline_graph, stream_index_to_stream);
  // The pass has evaluated every gathered multiply's indices: narrow each
  // one's bytes to the experts it used, then apply any caller-declared custom
  // kernel work overrides (#65).
  resolve_gathered_experts(timeline_capture.timeline_graph);
  resolve_slice_update_donations(timeline_capture.timeline_graph, &graph_factory);
  apply_custom_kernel_work(timeline_capture.timeline_graph, timeline_options.custom_kernel_work);
  return timeline_capture;
}

void run_serial_pass(const GraphFactory& graph_factory,
                     const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream,
                     VariantMeasurement& variant_measurement) {
  variant_measurement.serial_graph = capture_fresh_graph(graph_factory);
  variant_measurement.serial_telemetry = run_attributed_pass(
      variant_measurement.serial_graph, stream_index_to_stream);
  variant_measurement.job_totals.sum_of_stages_microseconds =
      variant_measurement.serial_telemetry.attributed_total_microseconds;
}

VariantMeasurement measure_variant(
    const std::string& variant_name,
    const GraphFactory& graph_factory,
    const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream,
    MeasurementObserver* measurement_observer,
    const TimelineOptions& timeline_options) {
  VariantMeasurement variant_measurement;
  variant_measurement.variant_name = variant_name;
  // Every pass builds through the timer, so graph-construction time is
  // recorded per pass without any pass knowing about it.
  TimedGraphFactory timed_factory(graph_factory);

  // One calibration before the warm-up, so it never shares a pass's clock or
  // its memory readings; the second runs after the serial pass below.
  MachineCeilings before_passes_ceilings = measure_machine_ceilings("before passes");

  announce_pass(measurement_observer, variant_name,
                "pass 0/3: warm-up (compile/JIT; discarded)");
  timed_factory.begin_pass("warm_up");
  run_warm_up(timed_factory);

  ColdMemorySweeper cold_memory_sweeper(timeline_options.cold_memory);

  announce_pass(measurement_observer, variant_name,
                "pass 1/3: pipeline pass (job wall, median of " +
                    std::to_string(JOB_WALL_SAMPLE_COUNT) + ")");
  timed_factory.begin_pass("job_wall");
  sample_job_wall(timed_factory, cold_memory_sweeper, variant_measurement.job_totals,
                  variant_measurement.unsplit_submission_record);

  announce_pass(measurement_observer, variant_name,
                "pass 2/3: timeline pass (overlap kept)");
  timed_factory.begin_pass("timeline");
  cold_memory_sweeper.sweep();
  TimelineCapture timeline_capture =
      capture_timeline(timed_factory, stream_index_to_stream, timeline_options);
  cold_memory_sweeper.release();
  variant_measurement.timeline_graph = std::move(timeline_capture.timeline_graph);
  variant_measurement.gpu_timeline = std::move(timeline_capture.gpu_timeline);
  annotate_forced_command_buffer_commits(
      variant_measurement.unsplit_submission_record, variant_measurement.timeline_graph);

  announce_pass(measurement_observer, variant_name,
                "pass 3/3: serial pass (sum of stages)");
  timed_factory.begin_pass("serial");
  run_serial_pass(timed_factory, stream_index_to_stream, variant_measurement);
  variant_measurement.graph_build_passes = timed_factory.build_passes();
  variant_measurement.machine_ceilings =
      merge_faster_of_two(before_passes_ceilings, measure_machine_ceilings("after passes"));
  return variant_measurement;
}

} // namespace mlx_perf
