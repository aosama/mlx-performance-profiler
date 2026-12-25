cmake_minimum_required(VERSION 3.24)
project(mlx_performance_profiler VERSION 0.10.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Release by default: the prebuilt MLX is a Release build, and the host-side
# cost of this library's own code (issue, sweep, probe) is part of what it
# measures, so an unoptimized build would inflate the numbers it reports.
if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (default Release)" FORCE)
endif()

# Only a top-level build compiles the tools and tests by default, so a
# consumer pulling this in with FetchContent or add_subdirectory builds the
# library alone, in seconds.
option(MLX_PERF_BUILD_TOOLS
       "Build hello_world, mlx_perf_server, qwen35_profile, mlx_perf_diff, mlx_perf_doctor, and mlx_perf_profile_fn"
       ${PROJECT_IS_TOP_LEVEL})
option(MLX_PERF_BUILD_TESTS "Build the test suite" ${PROJECT_IS_TOP_LEVEL})
option(MLX_PERF_INSTALL "Generate install rules and the mlx_perf package" ${PROJECT_IS_TOP_LEVEL})

include(GNUInstallDirs)
include(cmake/mlx_perf_mlx_prefix.cmake)
include(cmake/mlx_perf_project_settings.cmake)

# The prebuilt MLX static library is the only native dependency. MLX_PREFIX
# is REQUIRED on the CMake command line and never read from the environment:
# a hard-coded cached path would silently bind the build to one machine's
# MLX, and an environment variable would hide the dependency from
# `cmake --graphviz` and CI.  cmake -DMLX_PREFIX=/path/to/prefix
set(MLX_PREFIX "" CACHE PATH "Prefix of a prebuilt MLX installation (containing include/ and lib/). Required: pass -DMLX_PREFIX=... on the CMake command line.")
mlx_perf_add_mlx_prefix_target(mlx_perf_mlx "${MLX_PREFIX}" GLOBAL)

configure_file(include/mlx_perf/mlx_perf_version.h.in
               "${PROJECT_BINARY_DIR}/generated/include/mlx_perf/mlx_perf_version.h"
               @ONLY)

# The interactive graph view's JavaScript and CSS, embedded into the library
# so every report stays one self-contained, offline HTML file. Regenerated
# whenever one of the files changes. Function names and files pair by
# position.
set(MLX_PERF_GRAPH_VIEW_ASSET_FUNCTIONS
    graph_view_cytoscape_script graph_view_dagre_layout_script
    graph_view_model_script graph_view_style_script graph_view_panels_script
    graph_view_viewer_script graph_view_stylesheet)
set(MLX_PERF_GRAPH_VIEW_ASSET_FILES
    "${PROJECT_SOURCE_DIR}/third_party/cytoscape/cytoscape.min.js"
    "${PROJECT_SOURCE_DIR}/third_party/cytoscape-dagre/cytoscape-dagre.min.js"
    "${PROJECT_SOURCE_DIR}/src/graph_view/graph_view_model.js"
    "${PROJECT_SOURCE_DIR}/src/graph_view/graph_view_style.js"
    "${PROJECT_SOURCE_DIR}/src/graph_view/graph_view_panels.js"
    "${PROJECT_SOURCE_DIR}/src/graph_view/graph_view.js"
    "${PROJECT_SOURCE_DIR}/src/graph_view/graph_view.css")
set(MLX_PERF_GRAPH_VIEW_ASSETS_SOURCE "${PROJECT_BINARY_DIR}/generated/graph_view_assets.cpp")
# A custom command splits arguments at ';', so the lists travel '|'-joined.
string(REPLACE ";" "|" graph_view_asset_functions_joined "${MLX_PERF_GRAPH_VIEW_ASSET_FUNCTIONS}")
string(REPLACE ";" "|" graph_view_asset_files_joined "${MLX_PERF_GRAPH_VIEW_ASSET_FILES}")
add_custom_command(
    OUTPUT "${MLX_PERF_GRAPH_VIEW_ASSETS_SOURCE}"
    COMMAND "${CMAKE_COMMAND}"
            "-DOUTPUT_FILE=${MLX_PERF_GRAPH_VIEW_ASSETS_SOURCE}"
            "-DHEADER_NAME=graph_view_assets.h"
            "-DASSET_FUNCTIONS=${graph_view_asset_functions_joined}"
            "-DASSET_FILES=${graph_view_asset_files_joined}"
            -P "${PROJECT_SOURCE_DIR}/cmake/mlx_perf_embed_text_assets.cmake"
    DEPENDS ${MLX_PERF_GRAPH_VIEW_ASSET_FILES}
            "${PROJECT_SOURCE_DIR}/cmake/mlx_perf_embed_text_assets.cmake"
    COMMENT "Embedding the graph view's scripts and stylesheet"
    VERBATIM)

# What observes the GPU, for the backend the MLX prefix was built with
# (mlx_perf_detect_gpu_backend): the execution probe, the dispatch and
# submission recorders, the clock their timestamps are on, the device facts
# and the system memory readings. Every other source is portable.
set(MLX_PERF_METAL_BACKEND_SOURCES
    src/metal_command_buffer_probe.cpp
    src/metal_gpu_device_facts.cpp
    src/metal_dispatch_recorder.cpp
    src/metal_object_classes.cpp
    src/metal_host_clock.cpp
    src/metal_submission_recorder.cpp
    src/macos_system_wired_memory.cpp
    src/macos_system_memory_pressure.cpp)
set(MLX_PERF_CUDA_BACKEND_SOURCES
    src/cupti_session.cpp
    src/cuda_execution_probe.cpp
    src/cuda_mlx_streams.cpp
    src/cuda_gpu_synchronization.cpp
    src/cuda_host_hand_off.cpp
    src/cuda_gpu_device_facts.cpp
    src/cuda_dispatch_recorder.cpp
    src/cuda_host_clock.cpp
    src/cuda_submission_recorder.cpp
    src/linux_system_wired_memory.cpp
    src/linux_system_memory_pressure.cpp)
if(MLX_PERF_GPU_BACKEND STREQUAL "cuda")
  set(MLX_PERF_GPU_BACKEND_SOURCES ${MLX_PERF_CUDA_BACKEND_SOURCES})
else()
  set(MLX_PERF_GPU_BACKEND_SOURCES ${MLX_PERF_METAL_BACKEND_SOURCES})
endif()
message(STATUS "mlx_perf: GPU backend ${MLX_PERF_GPU_BACKEND}")

# The profiler: capture, timelines, reports and the C API. The only target
# that is installed; it never depends on the demo, server or model code.
add_library(mlx_perf STATIC
    ${MLX_PERF_GPU_BACKEND_SOURCES}
    src/graph_model.cpp
    src/node_work.cpp
    src/node_work_estimate.cpp
    src/custom_kernel_work.cpp
    src/cold_memory_sweep.cpp
    src/machine_ceilings.cpp
    src/work_limits.cpp
    src/timed_unit_work.cpp
    src/operation_totals.cpp
    src/advisor_foundations.cpp
    src/advisor_grouping.cpp
    src/plan_advisor.cpp
    src/plan_advisor_record.cpp
    src/logical_plan.cpp
    src/logical_plan_record.cpp
    src/advisor_rules/projection_pushdown_rule.cpp
    src/advisor_rules/sibling_projection_fusion_rule.cpp
    src/advisor_rules/whole_stage_fusion_rule.cpp
    src/advisor_rules/redundant_materialization_rule.cpp
    src/advisor_rules/topk_over_materialization_rule.cpp
    src/advisor_rules/sparse_gather_amplification_rule.cpp
    src/advisor_rules/serial_bubble_and_spill_rule.cpp
    src/advisor_rules/overlapping_slice_hoist_rule.cpp
    src/advisor_rules/memory_access_path_rule.cpp
    src/advisor_rules/buffer_donation_rule.cpp
    src/advisor_rules/unrolled_slice_update_rule.cpp
    src/advisor_rules/data_independent_subgraph_rule.cpp
    src/advisor_rules/strided_copy_and_tiny_chain_rule.cpp
    src/advisor_rules/occupancy_cliff_rule.cpp
    src/advisor_rules/host_stall_rule.cpp
    src/advisor_rules/async_pipelining_rule.cpp
    src/advisor_rules/cross_stream_stall_rule.cpp
    src/advisor_rules/command_buffer_fragmentation_rule.cpp
    src/advisor_rules/gemm_fusion_readiness_rule.cpp
    src/work_record.cpp
    src/host_span_recorder.cpp
    src/graph_build_timer.cpp
    src/telemetry.cpp
    src/latency_breakdown.cpp
    src/progress_reporter.cpp
    src/wait_call_site.cpp
    src/blocking_wait_summary.cpp
    src/dispatch_occupancy.cpp
    src/gpu_busy_time.cpp
    src/procedure_step_analysis.cpp
    src/procedure_step_recorder.cpp
    src/procedure_measurement.cpp
    src/round_profiler.cpp
    src/round_profile_record.cpp
    src/report_round_page.cpp
    src/run_memory_meter.cpp
    src/run_memory_record.cpp
    src/buffer_cache_analysis.cpp
    src/wired_memory_sample.cpp
    src/wired_memory_analysis.cpp
    src/wired_memory_sampler.cpp
    src/wired_memory_record.cpp
    src/report_wired_memory_section.cpp
    src/report_memory_verdict.cpp
    src/wire_release_probe.cpp
    src/report_procedure_page.cpp
    src/procedure_comparison_record.cpp
    src/procedure_report_files.cpp
    src/kernel_launch_summary.cpp
    src/gpu_timeline.cpp
    src/storage_io_attribution.cpp
    src/mixed_stream_overlap.cpp
    src/timeline_dependencies.cpp
    src/timed_units.cpp
    src/stage_plan.cpp
    src/stage_timeline.cpp
    src/timeline_console.cpp
    src/text_format.cpp
    src/latency_slices.cpp
    src/dot_writer.cpp
    src/embedded_graph_document.cpp
    src/exported_function_job.cpp
    src/graph_view_section.cpp
    "${MLX_PERF_GRAPH_VIEW_ASSETS_SOURCE}"
    src/report_assets.cpp
    src/report_components.cpp
    src/report_summary_section.cpp
    src/report_advisor_section.cpp
    src/report_logical_plan_section.cpp
    src/report_operation_totals_section.cpp
    src/report_task_table_section.cpp
    src/report_work_limits_section.cpp
    src/report_stage_table_section.cpp
    src/report_gantt_section.cpp
    src/report_comparison_page.cpp
    src/report_launch_comparison_section.cpp
    src/report_verdict_section.cpp
    src/comparison_record.cpp
    src/report_writer.cpp
    src/report_bundle.cpp
    src/sample_statistics.cpp
    src/output_agreement.cpp
    src/measurement_session.cpp
    src/paired_measurement.cpp
    src/sweep_measurement.cpp
    src/sweep_record.cpp
    src/report_sweep_page.cpp
    src/profile_diff.cpp
    src/profile_diff_record.cpp
    src/report_profile_diff_page.cpp
    src/multi_row_scaling_audit.cpp
    src/report_multi_row_audit_section.cpp
    src/speculative_plan_simulator.cpp
    src/speculative_plan_record.cpp
    src/report_speculative_plan_section.cpp
    src/sweep_cliff_analysis.cpp
    src/crossover_finder.cpp
    src/regime_map_2d.cpp
    src/report_regime_map_page.cpp
    src/kernel_variant_sweep.cpp
    src/measurement_document.cpp
    src/measurement_file.cpp
    src/json_value.cpp
    src/json_writer.cpp
    src/console_output.cpp
    src/mlx_c_interop.cpp
    src/mlx_prefix_doctor.cpp
    src/c_api_advisor.cpp
    src/c_api_support.cpp
    src/c_api_graph_bridge.cpp
    src/mlx_perf_c_api.cpp
    src/mlx_perf_c_api_procedures.cpp
    src/mlx_perf_c_api_rounds.cpp
    src/mlx_perf_c_api_sweeps.cpp
    src/mlx_perf_c_api_wave4.cpp
    src/mlx_perf_c_api_wired_memory.cpp)
add_library(mlx_perf::mlx_perf ALIAS mlx_perf)
# Consumers see the C API alone, installed or built from source.
target_include_directories(mlx_perf
    PUBLIC
      "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
      "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/generated/include>"
      "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
# MLX is attached here only for this build tree; the installed package
# attaches it from the consumer's own MLX_PREFIX (see cmake/), so the
# export never carries this machine's paths.
target_link_libraries(mlx_perf PUBLIC "$<BUILD_INTERFACE:mlx_perf_mlx>")
string(JOIN "," MLX_PERF_TESTED_MLX_VERSIONS_CSV ${MLX_PERF_TESTED_MLX_VERSIONS})
target_compile_definitions(mlx_perf PRIVATE
    "MLX_PERF_TESTED_MLX_VERSIONS_CSV=\"${MLX_PERF_TESTED_MLX_VERSIONS_CSV}\"")
mlx_perf_apply_project_settings(mlx_perf)

# Support libraries for the tools and tests; never installed.
if(MLX_PERF_BUILD_TOOLS OR MLX_PERF_BUILD_TESTS)
  # The internal C++ headers in src/, for this repository's own tools and
  # tests only. Kept off mlx_perf's interface so a project that pulls this
  # one in from source does not get ~60 generically named headers
  # (telemetry.h, json_value.h, …) on its include path.
  add_library(mlx_perf_internal INTERFACE)
  target_include_directories(mlx_perf_internal INTERFACE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(mlx_perf_internal INTERFACE mlx_perf)

  # The three-stream demo job (hello_world, the live server, tests).
  add_library(mlx_perf_demo_model STATIC src/demo_model.cpp)
  target_link_libraries(mlx_perf_demo_model PUBLIC mlx_perf_internal)
  mlx_perf_apply_project_settings(mlx_perf_demo_model)

  # The live server: HTTP, the view store and the pages it serves.
  add_library(mlx_perf_live_view STATIC
      src/http_server.cpp
      src/live_view_store.cpp
      src/live_view_renderer.cpp
      src/live_view_page.cpp
      src/live_view_routes.cpp
      src/report_memory_section.cpp
      src/server_options.cpp)
  target_link_libraries(mlx_perf_live_view PUBLIC mlx_perf_internal)
  mlx_perf_apply_project_settings(mlx_perf_live_view)

  # Qwen3.5 rebuilt in C++ from MLX kernels: model-specific, kept apart.
  add_library(mlx_perf_qwen35 STATIC
      src/qwen35/qwen35_config.cpp
      src/qwen35/qwen35_weights.cpp
      src/qwen35/qwen35_decode_step.cpp
      src/qwen35/qwen35_generation.cpp
      src/qwen35/token_text.cpp
      src/qwen35/qwen35_decode_job.cpp
      src/qwen35/qwen35_generation_job.cpp
      src/qwen35/qwen35_layer_stages.cpp)
  target_link_libraries(mlx_perf_qwen35 PUBLIC mlx_perf_internal)
  mlx_perf_apply_project_settings(mlx_perf_qwen35)
endif()

if(MLX_PERF_BUILD_TOOLS)
  add_executable(hello_world src/hello_world.cpp)
  target_link_libraries(hello_world PRIVATE mlx_perf_demo_model)
  mlx_perf_apply_project_settings(hello_world)

  # A real model: ./build/qwen35_profile <dense Qwen3.5 MLX model directory>
  add_executable(qwen35_profile src/qwen35_profile.cpp)
  target_link_libraries(qwen35_profile PRIVATE mlx_perf_qwen35)
  mlx_perf_apply_project_settings(qwen35_profile)

  # The live view: ./build/mlx_perf_server [--port N], then open
  # http://127.0.0.1:N/ (loopback only).
  add_executable(mlx_perf_server src/mlx_perf_server.cpp)
  target_link_libraries(mlx_perf_server PRIVATE mlx_perf_live_view mlx_perf_demo_model)
  mlx_perf_apply_project_settings(mlx_perf_server)

  # Profile diff & multi-row scaling audit CLI (#74, #79).
  add_executable(mlx_perf_diff src/mlx_perf_diff.cpp)
  target_link_libraries(mlx_perf_diff PRIVATE mlx_perf_internal)
  mlx_perf_apply_project_settings(mlx_perf_diff)

  # Setup doctor CLI: discovers local MLX prefixes and prints fix-it hints (#98).
  add_executable(mlx_perf_doctor src/mlx_perf_doctor.cpp)
  target_link_libraries(mlx_perf_doctor PRIVATE mlx_perf_internal)
  mlx_perf_apply_project_settings(mlx_perf_doctor)

  # Out-of-process exported-function profiler CLI for Python and other languages (#97).
  add_executable(mlx_perf_profile_fn src/mlx_perf_profile_fn.cpp)
  target_link_libraries(mlx_perf_profile_fn PRIVATE mlx_perf_internal)
  mlx_perf_apply_project_settings(mlx_perf_profile_fn)
endif()

# Install rules only for a top-level build by default: a project that pulls
# this repository in with FetchContent decides for itself what it installs.
if(MLX_PERF_INSTALL)
  include(cmake/mlx_perf_install.cmake)
endif()

if(MLX_PERF_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
