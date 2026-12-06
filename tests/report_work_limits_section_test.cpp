// Component tests for report_work_limits_section: the "Data and arithmetic"
// section's ceilings, rows and verdicts, from a synthetic run. No GPU.

#include "report_fixture.h"
#include "report_work_limits_section.h"
#include "test_harness.h"

#include <string>

namespace {

using namespace mlx_perf;

bool contains(const std::string& page_html, const std::string& expected_text) {
  return page_html.find(expected_text) != std::string::npos;
}

std::string render_with(report_fixture::SyntheticRun& synthetic_run, const MachineCeilings& machine_ceilings) {
  const ReportInputs report_inputs{"limits", synthetic_run.timeline_graph, synthetic_run.gpu_timeline,
                                   synthetic_run.serial_telemetry, synthetic_run.job_totals, machine_ceilings};
  return render_work_limits_section(report_inputs);
}

// The producer moved 80,000 bytes (80 µs of its 100 µs at the ceiling).
void give_the_producer_work(report_fixture::SyntheticRun& synthetic_run) {
  synthetic_run.timeline_graph.nodes[0].work.bytes_read = 80'000;
}

const MachineCeilings ROUND_CEILINGS{true, 1e9, 1e12, "bfloat16", {}};

// A measured machine whose two bracketing calibrations moved both ceilings
// enough to matter.
MachineCeilings busy_spread_ceilings() {
  MachineCeilings machine_ceilings = ROUND_CEILINGS;
  machine_ceilings.calibration_spread.is_recorded = true;
  machine_ceilings.calibration_spread.memory_before_bytes_per_second = 196e9;
  machine_ceilings.calibration_spread.memory_after_bytes_per_second = 242e9;
  machine_ceilings.calibration_spread.arithmetic_before_operations_per_second = 18.3e12;
  machine_ceilings.calibration_spread.arithmetic_after_operations_per_second = 25.4e12;
  machine_ceilings.calibration_spread.memory_spread_ratio = 242.0 / 196.0;
  machine_ceilings.calibration_spread.arithmetic_spread_ratio = 25.4 / 18.3;
  machine_ceilings.calibration_spread.was_busy = true;
  return machine_ceilings;
}

// A measured machine whose calibrations barely moved.
MachineCeilings quiet_spread_ceilings() {
  MachineCeilings machine_ceilings = ROUND_CEILINGS;
  machine_ceilings.calibration_spread.is_recorded = true;
  machine_ceilings.calibration_spread.memory_before_bytes_per_second = 240e9;
  machine_ceilings.calibration_spread.memory_after_bytes_per_second = 241e9;
  machine_ceilings.calibration_spread.arithmetic_before_operations_per_second = 25.0e12;
  machine_ceilings.calibration_spread.arithmetic_after_operations_per_second = 25.2e12;
  machine_ceilings.calibration_spread.memory_spread_ratio = 241.0 / 240.0;
  machine_ceilings.calibration_spread.arithmetic_spread_ratio = 25.2 / 25.0;
  machine_ceilings.calibration_spread.was_busy = false;
  return machine_ceilings;
}

// --- positive ---

void should_show_the_ceilings_and_a_row_per_node_that_moved_data() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  const std::string section_html = render_with(synthetic_run, ROUND_CEILINGS);
  EXPECT_TRUE(contains(section_html, "id=\"data-and-arithmetic\""));
  EXPECT_TRUE(contains(section_html, "0.9 GiB/s"));
  EXPECT_TRUE(contains(section_html, "1.0 TFLOP/s"));
  EXPECT_TRUE(contains(section_html, "a bfloat16 matrix multiply"));
  EXPECT_TRUE(contains(section_html, "80%"));
  EXPECT_TRUE(contains(section_html, "limit-badge limit-data"));
}

void should_show_one_row_per_stage_task_in_a_stage_timed_run() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stage_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  const std::string section_html = render_with(synthetic_run, ROUND_CEILINGS);
  EXPECT_TRUE(contains(section_html, "layer 0"));
  EXPECT_TRUE(contains(section_html, "1 node, stream 1"));
  EXPECT_TRUE(!contains(section_html, "layer 1"));
}

// --- edge / boundary ---

void should_say_not_counted_for_arithmetic_it_does_not_count() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  EXPECT_TRUE(contains(render_with(synthetic_run, ROUND_CEILINGS), "not counted"));
}

void should_mark_neither_when_the_gpu_was_not_kept_busy() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  synthetic_run.timeline_graph.nodes[0].work.bytes_read = 10'000;
  EXPECT_TRUE(contains(render_with(synthetic_run, ROUND_CEILINGS), "limit-badge limit-neither"));
}

void should_show_a_share_above_one_hundred_percent_with_a_capped_bar() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  synthetic_run.timeline_graph.nodes[0].work.is_arithmetic_counted = true;
  synthetic_run.timeline_graph.nodes[0].work.arithmetic_operations = 150e6;
  const std::string section_html = render_with(synthetic_run, ROUND_CEILINGS);
  EXPECT_TRUE(contains(section_html, "150%"));
  EXPECT_TRUE(contains(section_html, "need-arithmetic\" style=\"width:100%\""));
  EXPECT_TRUE(contains(section_html, "limit-badge limit-arithmetic"));
}

void should_show_the_busy_note_when_the_machine_was_busy_during_calibration() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  const std::string section_html = render_with(synthetic_run, busy_spread_ceilings());
  EXPECT_TRUE(contains(section_html, "note calibration-busy"));
  EXPECT_TRUE(contains(section_html, "The machine was busy during calibration"));
  EXPECT_TRUE(contains(section_html, "1.23×"));
  EXPECT_TRUE(contains(section_html, "18.3 TFLOP/s"));
  EXPECT_TRUE(contains(section_html, "25.4 TFLOP/s"));
  EXPECT_TRUE(contains(section_html, "1.39×"));
  EXPECT_TRUE(contains(section_html, "may still read high"));
}

void should_not_show_the_busy_note_when_the_spread_is_quiet() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  const std::string section_html = render_with(synthetic_run, quiet_spread_ceilings());
  EXPECT_TRUE(!contains(section_html, "note calibration-busy"));
}

void should_not_show_the_busy_note_when_the_spread_is_unbracketed() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  MachineCeilings machine_ceilings = ROUND_CEILINGS;
  machine_ceilings.calibration_spread.is_recorded = false;
  const std::string section_html = render_with(synthetic_run, machine_ceilings);
  EXPECT_TRUE(!contains(section_html, "note calibration-busy"));
}

// --- negative ---

void should_say_so_when_the_ceilings_were_not_measured() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  MachineCeilings unmeasured_with_busy = busy_spread_ceilings();
  unmeasured_with_busy.is_measured = false;
  const std::string section_html = render_with(synthetic_run, unmeasured_with_busy);
  EXPECT_TRUE(contains(section_html, "were not measured"));
  EXPECT_TRUE(!contains(section_html, "note calibration-busy"));
  EXPECT_TRUE(!contains(section_html, "<table"));
}

void should_show_no_gpu_time_for_a_unit_without_a_gpu_window() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  synthetic_run.gpu_timeline.nodes[0].breakdown.is_compute_measured = false;
  const std::string section_html = render_with(synthetic_run, ROUND_CEILINGS);
  EXPECT_TRUE(contains(section_html, "data-sort-value=\"-1\">—</td>"));
  EXPECT_TRUE(!contains(section_html, "limit-badge"));
}

void should_show_no_gpu_time_for_a_zero_length_window() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  synthetic_run.gpu_timeline.nodes[0].breakdown.compute_microseconds = 0.0;
  const std::string section_html = render_with(synthetic_run, ROUND_CEILINGS);
  EXPECT_TRUE(!contains(section_html, "data-sort-value=\"0\">0.0 µs</td>"));
  EXPECT_TRUE(contains(section_html, "data-sort-value=\"-1\">—</td>"));
  EXPECT_TRUE(!contains(section_html, "limit-badge"));
}

void should_escape_a_custom_kernel_name() {
  report_fixture::SyntheticRun synthetic_run;
  report_fixture::populate_two_stream_run(synthetic_run);
  give_the_producer_work(synthetic_run);
  synthetic_run.timeline_graph.nodes[0].kernel_name = "custom_kernel_<script>";
  const std::string section_html = render_with(synthetic_run, ROUND_CEILINGS);
  EXPECT_TRUE(contains(section_html, "custom_kernel_&lt;script&gt;"));
  EXPECT_TRUE(!contains(section_html, "custom_kernel_<script>"));
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_show_the_ceilings_and_a_row_per_node_that_moved_data),
      TEST_CASE(should_show_one_row_per_stage_task_in_a_stage_timed_run),
      TEST_CASE(should_say_not_counted_for_arithmetic_it_does_not_count),
      TEST_CASE(should_mark_neither_when_the_gpu_was_not_kept_busy),
      TEST_CASE(should_show_a_share_above_one_hundred_percent_with_a_capped_bar),
      TEST_CASE(should_show_the_busy_note_when_the_machine_was_busy_during_calibration),
      TEST_CASE(should_not_show_the_busy_note_when_the_spread_is_quiet),
      TEST_CASE(should_not_show_the_busy_note_when_the_spread_is_unbracketed),
      TEST_CASE(should_say_so_when_the_ceilings_were_not_measured),
      TEST_CASE(should_show_no_gpu_time_for_a_unit_without_a_gpu_window),
      TEST_CASE(should_show_no_gpu_time_for_a_zero_length_window),
      TEST_CASE(should_escape_a_custom_kernel_name),
  });
}
