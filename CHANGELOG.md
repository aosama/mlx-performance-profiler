# Changelog

Versions follow [`VERSIONING.md`](VERSIONING.md). Each release lists the
MLX releases it was built and tested against.

## 0.10.0 (2026-12-18)

Tested MLX releases: 0.32.4, 0.32.5, 0.33.0 (verified on 0.32.5 and 0.33.0,
Metal, macOS Apple silicon; 0.32.4 and Linux CUDA were not re-run for this tag).

A minor release under `VERSIONING.md`: adds MLX 0.33.0 to
`MLX_PERF_TESTED_MLX_VERSIONS` (with zero `#if MLX_VERSION_NUMERIC` branches in
the profiler), fixes `mlx_perf_diff` to read schema-v2 `job.job_wall_us.median`,
integer-array `output_shape`, and top-level `operation_totals[]` roofline
shares, and updates documentation and the README visual showcase. No C API
functions or structs were added, changed, or removed, and JSON files stay at
`schema_version` 2. Consumers pinning `0.9` move to `find_package(mlx_perf 0.10)`.

### Added
- **MLX 0.33.0 support.** Adds `0.33.0` alongside `0.32.4` and `0.32.5` in
  `MLX_PERF_TESTED_MLX_VERSIONS` (`cmake/mlx_perf_mlx_prefix.cmake`) and in the
  non-CMake fallback list in `src/mlx_prefix_doctor.cpp`. The full library and
  test suite compile and pass against MLX 0.33.0 without version-conditional
  code in the profiler.
- **Visual `README.md` showcase (#116, #117).** Refreshes the repository landing
  page with full-width profiler captures, including an animated interactive
  Qwen3.5 walkthrough, occupancy-cliff, operation-totals, and scaling-sweep
  visuals.

### Fixed
- **Read schema-v2 fields in `mlx_perf_diff` (`src/profile_diff.cpp`).**
  Previously read legacy flat `job.job_wall_median_us`, string `output_shape`,
  and nested `data_and_arithmetic` shares on `operation_totals[]`, which caused
  `mlx_perf_diff` to report `0.0 µs` job-wall deltas, blank shapes, and key
  collisions when the same op appeared at different shapes. Now reads
  `job.job_wall_us.median`, formats integer-array `output_shape` values as
  `[d0, d1, ...]`, and reads top-level `data_movement_share` and
  `arithmetic_share` on `operation_totals[]`, falling back to legacy fields only
  when the schema-v2 fields are absent.
- **Fix JSON path in Python guide and Context7 rules.** Updates
  `docs/using-from-python.md` and `context7.json` to reference
  `job.job_wall_us.median` in measurement JSON (instead of the C struct field
  name `job_wall_median_us`).

## 0.9.0 (2026-12-13)

Tested MLX releases: 0.32.4, 0.32.5 (verified on 0.32.5, Metal, macOS; CUDA on
Linux).

A minor release under `VERSIONING.md`: adds 5 C API functions and 3 structs,
appends `compact_report` to the size-versioned profile and compare option
structs, and extends `schema_version` 2 JSON additively with `logical_plan`,
grouped Plan Advisor fields, and `blocking_wait_breakdown`. Consumers pinning
`0.8` move to `find_package(mlx_perf 0.9)`.

### Added
- **SQL `EXPLAIN ANALYZE` logical execution plan (#88, #112, #114).** Lifts
  captured MLX DAGs into a relational operator tree (`ProjectionScan`,
  `SequenceWindowJoin`, `RowMap`, `RowFilter`, `StreamingReduction`,
  `CrossAxisJoin`, and `View`) with workload phase classification, row flow
  (`rows_in`/`rows_out`), GPU time, bytes moved, and inline Plan Advisor
  badges, exported in JSON (`logical_plan`) and rendered as an interactive HTML
  panel.
- **Grouped Plan Advisor findings and C API (#96, #103, #106, #107, #114).**
  Groups repeated findings by rule and normalized kernel family across layers,
  ranks families by combined estimated savings, and exposes results from C via
  `mlx_perf_last_advisor_summary` and `mlx_perf_last_advisor_finding`.
- **Compact single-file HTML reports at large-model scale (#100, #111).**
  Compresses and lazily decodes the interactive graph payload inside the
  self-contained HTML report (shrinking a 4,000-node synthetic MoE decode
  report 6.8× from 7.45 MiB to 1.10 MiB) and adds `compact_report` to
  `mlx_perf_profile_options` and `mlx_perf_compare_options` (0.97 MiB) while
  keeping full detail in JSON.
- **Procedure Metal pipeline resolution and blocking-wait attribution (#102,
  #108).** Resolves Metal pipeline names in `compare_procedures` and records
  `blocking_wait_breakdown` attributing host blocking waits to their preceding
  GPU kernels.
- **Out-of-process Python profiling and exported-function CLI (#97, #113).**
  Adds `mlx_perf_profile_exported_function_to_report`,
  `mlx_perf_compare_exported_functions_to_report`, the `mlx_perf_profile_fn`
  CLI, and the optional `python/mlx_perf` package (`profile_function`,
  `compare_functions`, `profile_exported_file`, `compare_exported_files`) so
  Python callers profile without loading a second `libmlx`.
- **MLX prefix setup diagnostics (#98, #110).** Adds `mlx_perf_doctor` CLI and
  `mlx_perf_doctor` C API to inspect local MLX prefixes against
  `MLX_PERF_TESTED_MLX_VERSIONS` and print concrete configure commands.
- **Whole-generation prefill + decode profiling in `qwen35_profile` (#95,
  #109).** Profiles end-to-end prefill plus multi-step decode loops in one
  session.

### Fixed
- **Exclude predecessor queue wait from `tiny_kernel_fusion_chain` savings
  (#101, #105).** Prevents overstating fusion savings when a chain waits on an
  unrelated predecessor on the same stream.
- **Suppress sub-second progress lines in `ProgressReporter` (#99, #104).**
  Keeps fast profiles and tests quiet unless a run actually lasts multiple
  seconds.
- **Normalize custom Metal kernel names in Advisor grouping and `EXPLAIN`
  logical plans (#114).** Strips parameter-shape suffixes (such as `_r1_b8_...`
  and dtype/tile tags) so sibling layers group cleanly and preserves 4D
  head-transpose rows in `EXPLAIN ANALYZE`.

## 0.8.0 (2026-12-08)

Tested MLX releases: 0.32.4, 0.32.5 (Metal, macOS; CUDA on Linux with
0.32.5).

A minor release under `VERSIONING.md`: adds the deterministic, cost-based
Plan Advisor, first-principles advisor foundations, custom kernel work
declarations, mixed-stream overlap analysis, multi-stage RoundProfiler,
profile diffing, multi-row scaling audit, speculative plan simulator, and
crossover / kernel-variant sweep APIs. Consumers pinning `0.7` move to
`find_package(mlx_perf 0.8)`.

### Added
- **Cost-based Plan Advisor with first-principles foundations (#75, #72, #76, #81, #83, #85, #86, #93).**
  Deterministic analysis rules over captured MLX DAGs grounded in explicit
  operator semantics, statistics completeness (`WorkStatisticsStatus`),
  authoritative GPU-measured cost resolution, physical hardware residency
  constraints, mid-build GPU-busy decomposition (`mid_build_gpu_busy_us`),
  and cross-stream CPU-to-GPU stall attribution (`cross_stream_cpu_stall`).
- **Runtime attribution, host spans & multi-stage RoundProfiler (#71, #73, #78, #80, #82).**
  Unsplit command-buffer attribution, scoped host spans, occupancy bounds,
  regression attribution, and per-stage multi-round profiling.
- **Profile diff, multi-row audit, speculative simulator & sweeps (#74, #77, #79, #84, #87).**
  `mlx_perf_diff`, multi-row scaling audits, speculative plan simulation,
  sweep cliff analysis, crossover finding, kernel-variant sweeps, and
  GEMM fusion readiness advisories.
- **Custom kernel work declarations (#65) and mixed-stream overlap (#68).**
  `mlx_perf_kernel_work_declaration` for custom Metal/CUDA kernel roofline
  accounting, cold memory sweeping, and CPU/GPU stream overlap analysis.

## 0.7.0 (2026-11-27)

Tested MLX releases: 0.32.4, 0.32.5 (Metal, macOS; CUDA on Linux with
0.32.5).

A minor release under `VERSIONING.md`: the C API is unchanged; the JSON
files move to `schema_version` 2 (one field renamed, below) and gain the
data-and-arithmetic fields. Consumers pinning `0.6` move to
`find_package(mlx_perf 0.7)`.

### Added
- **Data movement or arithmetic, per operation (#59).** The profiler
  measures this machine's ceilings once per process with MLX's own kernels
  (`machine_ceilings`: reading unified memory, and a half-precision matrix
  multiply), works out each operation's bytes and arithmetic from the
  captured graph (`node_work_estimate`; a gathered expert multiply counts
  only the experts its indices used), and judges every node, or stage task,
  against them (`work_limits`): how much of its GPU time moving its data and
  doing its arithmetic would each take at the ceilings, and which one held
  it back, or neither. A new report section, **Data and arithmetic**, and
  new fields in the measurement file (`job.machine_ceilings`,
  `nodes[].data_and_arithmetic`, `stages[].data_and_arithmetic`) carry it.
- **Linux with MLX's CUDA backend (#15).** The profiler builds against an
  MLX built with `-DMLX_BUILD_CUDA=ON` and measures NVIDIA GPUs through
  CUPTI, NVIDIA's observation interface: one CUPTI session
  (`cupti_session`) feeds a CUDA execution probe (each timed unit's GPU
  window from the start of its first kernel to the end of its last, over
  every CUDA graph launch it made), a CUDA dispatch recorder (each kernel's
  name, grid, block and shared memory, read as MLX adds it to its CUDA
  graph) and a CUDA submission recorder (graph launches and the host's
  blocking waits). The GPU backend is detected from the MLX prefix at
  configure time; the Metal implementation is unchanged behind the same
  interfaces. Reports and console output name what each backend measures
  (CUDA kernels, thread blocks, streaming multiprocessors, CUPTI
  timestamps). Wired memory and the macOS memory pressure counters have no
  Linux counterpart and read as unavailable.

### Changed
- **`schema_version` 2.** `kernel_dispatches[].metal_function_name` and the
  procedure record's `kernel_launches[].metal_function_name` are renamed
  `kernel_function_name`, since on CUDA they hold a CUDA kernel's name; the
  top-level `backend` is `"metal"` or `"cuda"`. Readers of version 1 files
  need the rename only.
- **Backend-neutral internal headers.** `metal_dispatch_recorder.h`,
  `metal_submission_recorder.h` and `metal_host_clock.h` become
  `dispatch_recorder.h`, `submission_recorder.h` and `gpu_host_clock.h`
  (`current_gpu_host_seconds`), and the timeline passes use
  `GpuExecutionProbe`; each has one implementation per backend.

### Verified
- **Every tested MLX release, on the current code.** The release skill
  gains a step that runs the full suite on each release in
  `MLX_PERF_TESTED_MLX_VERSIONS` before a release, with the skill's
  `find_mlx_prefix.py` checking each prefix's MLX version. Run on the code
  after 0.6.0: all 90 tests pass on MLX 0.32.4 and on MLX 0.32.5. Until now
  0.32.4 had last been run on the 0.3.0 code.

## 0.6.0 (2026-11-26)

Tested MLX releases: 0.32.4, 0.32.5 (Metal, macOS).

A minor release under `VERSIONING.md`: the C API gains a struct and
`mlx_perf_procedure_comparison_summary` gains fields (it grows from 496 to
704 bytes, so code that allocates it must be rebuilt); the JSON files gain
fields under the same `schema_version` 1. Consumers pinning `0.5` move to
`find_package(mlx_perf 0.6)`.

### Added
- **Memory judged like time (#46).** Procedure and graph comparisons judge
  three memory figures on the same paired rounds as their times, with the
  same interval and verdict ("less" or "more"): each run's peak MLX working
  set (MLX's peak active memory less its active memory as the run began),
  what it left behind (MLX active + cache, end less start), and the
  system's wired total at its end. They are read just before and just
  after each run, never during it, so the timing pays nothing for them.
  A note under the timing verdict counts the rounds in which either side
  crossed the wire limit (the kernel refused wire requests over it, or the
  wired total ended over it) or saw the system compress memory, since such
  rounds are slow for a reason outside the code. Every round's figures are
  in the JSON (`rounds[].memory`; the comparison record's `memory`), from
  live sysctl counters (`vm.add_wire_count_over_global_limit`,
  `vm.compressor_input_bytes`, `vm.swapusage`).
- **C API:** `mlx_perf_memory_comparison`, and
  `mlx_perf_procedure_comparison_summary` gains `peak_mlx_active_added`,
  `mlx_held_change`, `system_wired_at_end` and four round counts. The struct
  grows from 496 to 704 bytes: rebuild code that allocates it.
  `mlx_perf_comparison_summary` (graph comparisons) is unchanged, so its
  Rust mirror stays valid; read those figures from the JSON.

## 0.5.0 (2026-11-26)

Tested MLX releases: 0.32.4, 0.32.5 (Metal, macOS).

A minor release under `VERSIONING.md`: the C API gains functions and
structs without changing existing ones, and the measurement file and
procedure comparison record gain fields under the same `schema_version` 1.
Consumers pinning `0.4` move to `find_package(mlx_perf 0.5)`.

### Added
- **Wired memory beside MLX's own (#45).** On Apple silicon the GPU's memory
  is wired and macOS keeps wired memory under `vm.global_user_wire_limit`.
  Reports gain a **Wired memory** lane sampled after every node of the
  serial pass; procedure comparisons gain one per procedure, sampled over
  its observed run (not the judged rounds) after every blocking wait on any
  thread, every millisecond, and after the run until macOS un-wired what it
  released. Each shows the wired total, MLX's active memory and cache, the
  part wired outside MLX, the limit and the room under it, every MLX release
  with how long macOS took to un-wire it, and the samples whose "outside
  MLX" that delay inflated. The JSON carries the same as `job.wired_memory`
  and `baseline` / `candidate.wired_memory` (fields added; schema version 1).
  New C API: `mlx_perf_read_wired_memory` and
  `mlx_perf_measure_wire_release_lag`, with `mlx_perf_wired_memory` and
  `mlx_perf_wire_release_lag`. Measured on one Mac: released memory stays
  wired about 0.2 s; memory MLX still holds is un-wired after about 1.2 s
  without GPU use. The wired total is read through `sysctl
  vm.page_wired_count`, because macOS rate limits `host_statistics64`.
- **Byte sizes of 1 GiB and over read in GiB** on every page (for example
  "37.92 GiB" instead of "38830.6 MiB").

### Fixed
- **Procedures that evaluate on another thread (#44).** A procedure whose
  `run` hands its MLX work to a worker thread (an engine with an owner
  thread for MLX) was reported with no command buffers, no GPU busy time
  and the whole run as GPU idle. Every command buffer, blocking wait and
  kernel launch anywhere in the process while `run` runs is now counted as
  the procedure's: procedures run one at a time, so it is theirs. Graph
  jobs' serial pass still records only the evaluating thread.

## 0.4.0 (2026-11-26)

Tested MLX releases: 0.32.4, 0.32.5 (Metal, macOS).

A minor release under `VERSIONING.md`: the C API gains functions and
structs without changing existing ones, and the measurement file gains
fields under the same `schema_version` 1. Consumers pinning `0.3` move to
`find_package(mlx_perf 0.4)`.

### Verified
- **MLX 0.32.4.** Until now every test run used MLX 0.32.5, though 0.32.4 was
  declared. The 0.3.0 library code now passes the full suite (57 tests,
  including the Metal GPU, packaging and documentation-example tests) on
  MLX 0.32.4, and a Qwen3.5 decode step profiles the same 1,144 nodes in 25
  stages there.

### Added
- **Kernel launch shapes and GPU coverage (#35).** Every kernel launch MLX
  encodes is recorded in the serial pass: the Metal function, the grid and
  threadgroup sizes, the threadgroups formed, the pipeline's limits and its
  threadgroup memory, and the share of GPU cores it can give work to (from
  the GPU's core count). A launch with fewer threadgroups than cores is
  flagged. It appears in the measurement file (`nodes[].kernel_dispatches`,
  `job.gpu`; additive, schema version 1), the task table, the graph view
  (a warning line, a GPU coverage colour mode, hover details) and a new
  "Kernel launches side by side" table on the comparison page. The hooks
  observe MLX's Metal encoder without changing it, and record only while
  the serial pass evaluates a node.
- **Procedure comparisons (#38).** `mlx_perf_compare_procedures_to_report`
  compares two procedures, code that evaluates any number of MLX graphs (a
  token loop, a sampler, a pipeline), each measured whole: a `run` callback
  timed until every command buffer it committed has completed, and an
  optional untimed `prepare` before every run. The same 12 interleaved
  rounds and verdict judge duration, GPU busy time (the union of its
  command buffers' GPU windows) and GPU idle time. Observation-only hooks on
  MLX's Metal command buffers and shared events count each run's command
  buffers and blocking waits. It writes a page (verdict, hand-offs per run,
  kernel launches by Metal function) and a record (`"kind":
  "procedure_comparison"`, schema version 1, with its own JSON Schema).
  New C API: `mlx_perf_procedure`, `mlx_perf_procedure_step_fn`,
  `mlx_perf_procedure_summary`, `mlx_perf_procedure_comparison_summary`.
- **Documentation for people and coding agents.** `docs/` holds task
  guides (getting started, profiling a job, comparing two implementations,
  measuring from code, the measurement file, reading the report, building
  and linking, Rust, troubleshooting) and a C API reference, published to
  Context7 through `context7.json` with rules for agents. Every example is
  a file the test suite builds and runs; JSON Schemas for the measurement
  file and the comparison record are checked against real output; and
  `docs_*` tests fail when the docs drift from the code.

## 0.3.0 (2026-11-26)

Tested MLX releases: 0.32.4, 0.32.5 (Metal, macOS).

A minor release under `VERSIONING.md`: the C API and the measurement file
are unchanged, and reports no longer need Graphviz or write an `.svg`.
Consumers pinning `0.2` move to `find_package(mlx_perf 0.3)`.

### Added
- **Interactive execution graph (#30).** The report's DAG is now an
  explorable graph instead of a static Graphviz drawing: nodes coloured by
  where their time went and brighter the more they cost, hover cards with
  the six-slice breakdown, click to trace upstream and downstream, search,
  the hot path (most expensive dependency chain), colour by cost or stream,
  full screen and PNG download. Stage-timed jobs open on their stages and
  drill into each. Built on Cytoscape.js and dagre (MIT), vendored in
  `third_party/` and compiled into the library, so reports stay one offline
  HTML file. The view reads the measurement document (schema version 1).
- **Release pages open with a picture the profiler drew.** The in-repo
  `release-notes` skill captures it from the release's own build
  (`capture_report_visual.py`); the README opens with a gallery of real
  reports.

### Removed
- **Graphviz.** Reports no longer run `dot` or write an `.svg`; the `.dot`
  file is still written. `ReportPaths` loses `svg_path`,
  `graphviz_available` and `plan_svg` (internal C++ only; the C API is
  unchanged).

## 0.2.0 (2026-11-26)

Tested MLX releases: 0.32.4, 0.32.5 (Metal, macOS).

A minor release under `VERSIONING.md`: the C API only gains functions, and
0.1.0 calls keep their signatures and structs. Consumers pinning `0.1`
move to `find_package(mlx_perf 0.2)`.

### Added
- **Per-node measurements as data (#11).** Every profile writes JSON beside
  its report: one record per node in execution order, and a job record with
  every job-wall sample, graph-build time per pass and the command buffers
  observed. Schema version 1, in
  [`docs/measurement-file.md`](docs/measurement-file.md). The new
  `mlx_perf_profile_to_measurements` writes the file alone.
- **Comparing two implementations of one job (#12).**
  `mlx_perf_compare_to_report` (`measure_pair` in C++):
  - checks the two outputs agree;
  - runs 12 uninstrumented rounds, flipping which variant goes first;
  - judges job duration, GPU span and host submission on the per-round
    differences. A result requires the 96% interval for the median
    difference to exclude zero, i.e. at least 10 of 12 rounds, so two
    identical variants are called different under 4% of the time.
  - The comparison page opens with the verdict; `<base>.json` records it.
- **`mlx_perf_set_console_output` (#24)** silences everything the library
  prints.
- Custom Metal kernels are told apart by name (`kernel_name`).

### Changed
- `mlx_perf_profile_to_report` also writes `<base>.json`.
- `hello_world`, `qwen35_profile` and the live server measure eager against
  compiled as an interleaved pair. The live Job tab opens with the verdict
  (#25).
- Serial-pass peak memory is counted above what was already allocated when
  the pass began.
- Consumers building from source see only the C API's headers, and the
  library is optimised even when they set no build type.
- The release workflow refuses a tag that is not on `main`.

### Fixed
- Graphviz runs without a shell, so report and variant names are never
  interpreted as shell syntax.
- NaN or infinite outputs are reported as unmeasurable agreement, not as
  perfect agreement.
- Two variant names differing only in case are refused instead of
  overwriting each other's files.

## 0.1.0 (2026-11-26)

Tested MLX releases: 0.32.4, 0.32.5 (Metal, macOS).

First versioned release of the library:

- C API `mlx_perf_profile_to_report`, `mlx_perf_last_error` and
  `mlx_perf_version`, in `include/mlx_perf/mlx_perf_c_api.h`.
- An installable `libmlx_perf.a` with a `find_package(mlx_perf)` package
  that links MLX from the consumer's own `MLX_PREFIX`.
- The Spark-style HTML report: job summary, per-stream timeline, task
  table and DAG, per node or per job-supplied stage.
