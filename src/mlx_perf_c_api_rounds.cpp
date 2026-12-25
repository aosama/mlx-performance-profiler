#include "mlx_perf/mlx_perf_c_api.h"

#include "c_api_support.h"
#include "host_span_recorder.h"
#include "json_writer.h"
#include "report_round_page.h"
#include "report_writer.h"
#include "round_profile_record.h"
#include "round_profiler.h"

#include <stdexcept>
#include <string>

struct mlx_perf_round {
  mlx_perf::RoundProfiler profiler;

  explicit mlx_perf_round(const std::string& round_name) : profiler(round_name) {}
};

extern "C" {

void mlx_perf_begin_host_span(const char* span_name) {
  if (span_name != nullptr && span_name[0] != '\0') {
    mlx_perf::begin_host_span(span_name);
  }
}

void mlx_perf_end_host_span(void) {
  mlx_perf::end_host_span();
}

void mlx_perf_record_host_span_io(uint64_t bytes_read,
                                  uint64_t bytes_written,
                                  uint32_t io_operation_count) {
  mlx_perf::record_host_span_io(bytes_read, bytes_written, io_operation_count);
}

mlx_perf_round* mlx_perf_round_create(const char* round_name) {
  try {
    mlx_perf::clear_last_c_api_error();
    const std::string name =
        (round_name != nullptr && round_name[0] != '\0') ? std::string(round_name) : "round";
    return new mlx_perf_round(name);
  } catch (...) {
    mlx_perf::record_failure_in_flight();
    return nullptr;
  }
}

int mlx_perf_round_begin_stage(mlx_perf_round* round, const char* stage_name) {
  try {
    mlx_perf::clear_last_c_api_error();
    if (round == nullptr) {
      throw std::invalid_argument("mlx_perf_round_begin_stage: round is null");
    }
    mlx_perf::require_strings({stage_name}, "mlx_perf_round_begin_stage");
    round->profiler.begin_stage(stage_name);
    return 0;
  } catch (...) {
    return mlx_perf::record_failure_in_flight();
  }
}

int mlx_perf_round_end_stage(mlx_perf_round* round) {
  try {
    mlx_perf::clear_last_c_api_error();
    if (round == nullptr) {
      throw std::invalid_argument("mlx_perf_round_end_stage: round is null");
    }
    round->profiler.end_stage();
    return 0;
  } catch (...) {
    return mlx_perf::record_failure_in_flight();
  }
}

int mlx_perf_round_finish_to_report(mlx_perf_round* round,
                                    const char* report_title,
                                    const char* output_directory,
                                    const char* report_file_base,
                                    mlx_perf_round_summary* summary_out) {
  try {
    mlx_perf::clear_last_c_api_error();
    if (round == nullptr) {
      throw std::invalid_argument("mlx_perf_round_finish_to_report: round is null");
    }
    mlx_perf::require_strings({output_directory, report_file_base},
                              "mlx_perf_round_finish_to_report");
    const mlx_perf::RoundProfileResult round_profile = round->profiler.finish_round();
    const std::string title =
        (report_title != nullptr && report_title[0] != '\0') ? std::string(report_title)
                                                             : round_profile.round_name;
    const std::string base_path = std::string(output_directory) + "/" + report_file_base;
    const std::string json_text =
        mlx_perf::write_json(mlx_perf::build_round_profile_record(round_profile));
    const std::string html_text = mlx_perf::build_round_report_document(round_profile, title);
    if (!mlx_perf::write_text_file(base_path + ".json", json_text) ||
        !mlx_perf::write_text_file(base_path + ".html", html_text)) {
      throw std::runtime_error("mlx_perf_round_finish_to_report: failed to write report files");
    }
    if (summary_out != nullptr) {
      summary_out->round_wall_us = round_profile.round_wall_microseconds;
      summary_out->total_gpu_busy_us = round_profile.total_gpu_busy_microseconds;
      summary_out->total_gpu_idle_us = round_profile.total_gpu_idle_microseconds;
      summary_out->gpu_utilization_share = round_profile.gpu_utilization_share;
      summary_out->total_blocking_wait_us = round_profile.total_blocking_wait_microseconds;
      summary_out->stage_count = static_cast<int>(round_profile.stages.size());
      summary_out->command_buffer_count = round_profile.total_command_buffer_count;
      summary_out->repeated_projection_count =
          static_cast<int>(round_profile.repeated_projections.size());
    }
    return 0;
  } catch (...) {
    return mlx_perf::record_failure_in_flight();
  }
}

void mlx_perf_round_destroy(mlx_perf_round* round) {
  delete round;
}

} // extern "C"
