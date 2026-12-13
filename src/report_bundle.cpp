#include "report_bundle.h"

#include "console_output.h"
#include "comparison_record.h"
#include "embedded_graph_document.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "measurement_file.h"
#include "report_comparison_page.h"
#include "report_verdict_section.h"
#include "report_writer.h"
#include "text_format.h"

#include <cstdio>

namespace mlx_perf {
namespace {

std::string variant_file_base(const ReportBundleRequest& bundle_request,
                              const VariantMeasurement& variant_measurement) {
  return bundle_request.file_base + "_" + variant_measurement.variant_name;
}

// Packages a measurement document for single-file HTML embedding, trimming
// non-graph sections and lazy-storing per-node hover payloads (#100).
std::string build_embedded_document_text(const JsonValue& measurement_document,
                                         bool is_compact_report) {
  return write_embedded_graph_document(measurement_document, {is_compact_report});
}

ReportPaths write_variant(const ReportBundleRequest& bundle_request,
                          const VariantMeasurement& variant_measurement,
                          const std::string& measurement_document_json) {
  const ReportInputs report_inputs{
      bundle_request.job_title + " (" + variant_measurement.variant_name + ")",
      variant_measurement.timeline_graph, variant_measurement.gpu_timeline,
      variant_measurement.serial_telemetry, variant_measurement.job_totals,
      variant_measurement.machine_ceilings, variant_measurement.graph_build_passes,
      variant_measurement.unsplit_submission_record};
  const ReportPaths report_paths =
      write_report(report_inputs, measurement_document_json, bundle_request.output_directory,
                   variant_file_base(bundle_request, variant_measurement));
  if (!report_paths.is_written) {
    print_error_line("error: could not write %s\n", report_paths.html_path.c_str());
  } else {
    print_progress_line("report: %s\n", report_paths.html_path.c_str());
  }
  return report_paths;
}

// The same measurement as full schema-v1 data, beside its report, for callers
// that assert on or plot numbers rather than read a page.
bool write_variant_measurements(const ReportBundleRequest& bundle_request,
                                const VariantMeasurement& variant_measurement,
                                const JsonValue& measurement_document) {
  const std::string measurement_path =
      write_json_file(measurement_document, bundle_request.output_directory,
                      variant_file_base(bundle_request, variant_measurement));
  if (measurement_path.empty()) {
    print_error_line("error: could not write the measurements of %s\n",
                 variant_measurement.variant_name.c_str());
    return false;
  }
  print_progress_line("measurements: %s\n", measurement_path.c_str());
  return true;
}

bool write_comparison_page(const ReportBundleRequest& bundle_request,
                           const PairedMeasurement& paired_measurement,
                           const std::string& baseline_document_json,
                           const std::string& candidate_document_json) {
  const VariantMeasurement& baseline = paired_measurement.baseline;
  const VariantMeasurement& candidate = paired_measurement.candidate;
  const ComparedVariant baseline_variant{
      baseline, baseline_document_json, variant_file_base(bundle_request, baseline) + ".html"};
  const ComparedVariant candidate_variant{
      candidate, candidate_document_json,
      variant_file_base(bundle_request, candidate) + ".html"};
  const std::string subtitle =
      paired_measurement.comparison_kind == ComparisonKind::different_work
          ? "Different work, two jobs: " + baseline.variant_name + " vs " + candidate.variant_name
          : "";
  const ComparisonPageText page_text{
      subtitle, render_verdict_section(baseline.variant_name, candidate.variant_name,
                                       compare_pair(paired_measurement),
                                       paired_measurement.output_agreement,
                                       &paired_measurement.baseline_rounds,
                                       &paired_measurement.candidate_rounds,
                                       paired_measurement.comparison_kind)};
  const std::string comparison_path =
      bundle_request.output_directory + "/" + bundle_request.file_base + ".html";
  const bool is_comparison_written = write_text_file(
      comparison_path,
      build_comparison_document(bundle_request.job_title + ": " + baseline.variant_name +
                                    " vs " + candidate.variant_name,
                                baseline_variant, candidate_variant, page_text));
  if (!is_comparison_written) {
    print_error_line("error: could not write %s\n", comparison_path.c_str());
    return false;
  }
  print_progress_line("report: %s (%s vs %s)\n", comparison_path.c_str(),
              baseline.variant_name.c_str(), candidate.variant_name.c_str());
  return true;
}

// The verdict and every round's numbers as data; per-node detail stays in
// each variant's own measurement file, which the record names.
bool write_comparison_record(const ReportBundleRequest& bundle_request,
                             const PairedMeasurement& paired_measurement) {
  const JsonValue comparison_record = build_comparison_record(
      paired_measurement, variant_file_base(bundle_request, paired_measurement.baseline) + ".json",
      variant_file_base(bundle_request, paired_measurement.candidate) + ".json");
  const std::string record_path = write_json_file(
      comparison_record, bundle_request.output_directory, bundle_request.file_base);
  if (record_path.empty()) {
    print_error_line("error: could not write the comparison record %s.json\n",
                 bundle_request.file_base.c_str());
    return false;
  }
  print_progress_line("measurements: %s (comparison)\n", record_path.c_str());
  return true;
}

} // namespace

// Every file is attempted before any result is read: one failed file must
// not stop the others from being written.
bool write_report_bundle(const ReportBundleRequest& bundle_request,
                         const PairedMeasurement& paired_measurement) {
  if (are_equal_ignoring_case(paired_measurement.baseline.variant_name,
                              paired_measurement.candidate.variant_name)) {
    print_error_line("error: both variants are named \"%s\" (ignoring case); their files"
                         " would overwrite each other\n",
                 paired_measurement.candidate.variant_name.c_str());
    return false;
  }
  const JsonValue baseline_document = build_measurement_document(paired_measurement.baseline);
  const JsonValue candidate_document = build_measurement_document(paired_measurement.candidate);
  const std::string baseline_embedded_json =
      build_embedded_document_text(baseline_document, bundle_request.compact_report);
  const std::string candidate_embedded_json =
      build_embedded_document_text(candidate_document, bundle_request.compact_report);
  const ReportPaths baseline_paths =
      write_variant(bundle_request, paired_measurement.baseline, baseline_embedded_json);
  const ReportPaths candidate_paths =
      write_variant(bundle_request, paired_measurement.candidate, candidate_embedded_json);
  const bool is_baseline_measurement_written =
      write_variant_measurements(bundle_request, paired_measurement.baseline, baseline_document);
  const bool is_candidate_measurement_written =
      write_variant_measurements(bundle_request, paired_measurement.candidate, candidate_document);
  const bool is_comparison_written = write_comparison_page(
      bundle_request, paired_measurement, baseline_embedded_json, candidate_embedded_json);
  const bool is_record_written = write_comparison_record(bundle_request, paired_measurement);
  return baseline_paths.is_written && candidate_paths.is_written &&
         is_baseline_measurement_written && is_candidate_measurement_written &&
         is_comparison_written && is_record_written;
}

} // namespace mlx_perf
