// Unit and GPU integration tests for buffer_donation_rule and
// resolve_slice_update_donations (#126): retained external handles, multiple
// consumers, non-contiguous destinations, and successful in-place donation.

#include "advisor_fixture.h"
#include "advisor_rules/buffer_donation_rule.h"
#include "graph_factory.h"
#include "graph_model.h"
#include "node_work_estimate.h"
#include "plan_advisor.h"
#include "test_harness.h"

#include "mlx/ops.h"
#include "mlx/transforms.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

std::vector<AdvisorFinding> run_rule(const VariantMeasurement& run) {
  const std::vector<OperationTotal> totals = compute_operation_totals(
      run.gpu_timeline, run.serial_telemetry, run.machine_ceilings);
  const PlanAdvisorContext context = build_plan_advisor_context(
      run.timeline_graph, run.gpu_timeline, run.serial_telemetry, run.job_totals,
      run.machine_ceilings, totals);
  std::vector<AdvisorFinding> findings;
  evaluate_buffer_donation_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_failed_slice_update_donation_with_avoidable_copy_bytes() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"U0", "SliceUpdate", {1024, 1024}, "[1024, 1024]", "float32", 4ULL << 20, 0, {}, 220.0});
  NodeWork& work = run.timeline_graph.nodes[0].work;
  work.is_slice_update = true;
  work.slice_update_destination_bytes = 4ULL << 20;
  work.slice_update_patch_bytes = 4ULL << 10;
  work.bytes_read = (4ULL << 20) + (4ULL << 10);
  work.bytes_written = 4ULL << 20;
  work.donation_status = BufferDonationStatus::failed_retained_input;
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "failed_inplace_buffer_donation");
  EXPECT_TRUE(findings[0].estimated_savings_bytes == 2ULL * ((4ULL << 20) - (4ULL << 10)));
  EXPECT_TRUE(findings[0].evidence.at("donation_status") == "failed_retained_input");
}

class RetainedDestinationFactory final : public GraphFactory {
 public:
  explicit RetainedDestinationFactory(bool retain_external_handle)
      : retain_external_handle_(retain_external_handle) {
    if (retain_external_handle_) {
      retained_destination_ = mlx::core::zeros({512, 256}, mlx::core::float32);
      mlx::core::eval(retained_destination_);
    }
  }

  std::vector<mlx::core::array> build_fresh_graph() const override {
    mlx::core::array destination = retain_external_handle_
        ? retained_destination_
        : [&]() {
            mlx::core::array owned = mlx::core::zeros({512, 256}, mlx::core::float32);
            mlx::core::eval(owned);
            return owned;
          }();
    mlx::core::array patch = mlx::core::ones({1, 256}, mlx::core::float32);
    return {mlx::core::slice_update(destination, patch, {0, 0}, {1, 256})};
  }

 private:
  bool retain_external_handle_ = false;
  mlx::core::array retained_destination_{0.0f};
};

void should_distinguish_retained_copy_from_inplace_donation_on_live_mlx_graph() {
  RetainedDestinationFactory retained_factory(true);
  CapturedGraph retained_graph = capture_graph(retained_factory.build_fresh_graph());
  resolve_slice_update_donations(retained_graph, &retained_factory);
  const GraphNode& retained_update =
      retained_graph.nodes[retained_graph.topological.back()];
  EXPECT_TRUE(retained_update.work.donation_status ==
              BufferDonationStatus::failed_retained_input);
  EXPECT_TRUE(retained_update.work.bytes_written == 512ULL * 256ULL * 4ULL);

  RetainedDestinationFactory donated_factory(false);
  CapturedGraph donated_graph = capture_graph(donated_factory.build_fresh_graph());
  resolve_slice_update_donations(donated_graph, &donated_factory);
  const GraphNode& donated_update =
      donated_graph.nodes[donated_graph.topological.back()];
  EXPECT_TRUE(donated_update.work.donation_status ==
              BufferDonationStatus::donated_in_place);
  // Donated in-place narrows roofline bytes to the 1-row patch (1 KiB read + 1 KiB write).
  EXPECT_TRUE(donated_update.work.bytes_read == 256ULL * 4ULL);
  EXPECT_TRUE(donated_update.work.bytes_written == 256ULL * 4ULL);
}

// --- edge / boundary & negative ---

void should_skip_donated_or_large_patch_slice_updates() {
  VariantMeasurement donated_run;
  advisor_fixture::append_node(
      donated_run, {"U0", "SliceUpdate", {1024, 1024}, "[1024, 1024]", "float32", 4ULL << 20, 0, {}, 10.0});
  donated_run.timeline_graph.nodes[0].work.is_slice_update = true;
  donated_run.timeline_graph.nodes[0].work.slice_update_destination_bytes = 4ULL << 20;
  donated_run.timeline_graph.nodes[0].work.slice_update_patch_bytes = 4ULL << 10;
  donated_run.timeline_graph.nodes[0].work.donation_status = BufferDonationStatus::donated_in_place;
  advisor_fixture::finalize_run(donated_run);
  EXPECT_TRUE(run_rule(donated_run).empty());

  // Half-tensor patch (< 4x destination-to-patch ratio) is not flagged as tiny-slice COW thrash.
  VariantMeasurement wide_patch_run;
  advisor_fixture::append_node(
      wide_patch_run, {"U1", "SliceUpdate", {1024, 1024}, "[1024, 1024]", "float32", 4ULL << 20, 0, {}, 50.0});
  wide_patch_run.timeline_graph.nodes[0].work.is_slice_update = true;
  wide_patch_run.timeline_graph.nodes[0].work.slice_update_destination_bytes = 4ULL << 20;
  wide_patch_run.timeline_graph.nodes[0].work.slice_update_patch_bytes = 2ULL << 20;
  wide_patch_run.timeline_graph.nodes[0].work.donation_status =
      BufferDonationStatus::failed_multi_consumer;
  advisor_fixture::finalize_run(wide_patch_run);
  EXPECT_TRUE(run_rule(wide_patch_run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_failed_slice_update_donation_with_avoidable_copy_bytes),
      TEST_CASE(should_distinguish_retained_copy_from_inplace_donation_on_live_mlx_graph),
      TEST_CASE(should_skip_donated_or_large_patch_slice_updates),
  });
}
