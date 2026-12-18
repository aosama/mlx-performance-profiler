<div align="center">

# mlx-performance-profiler

### X-Ray Vision for Apple MLX

[![Release](https://img.shields.io/github/v/release/aosama/mlx-performance-profiler?style=for-the-badge&color=f59e0b)](https://github.com/aosama/mlx-performance-profiler/releases/tag/v0.10.0)
[![Backends](https://img.shields.io/badge/Metal_%2B_CUDA_%28CUPTI%29-0ea5e9?style=for-the-badge)](docs/building-and-linking.md#on-linux-with-an-nvidia-gpu)
[![Languages](https://img.shields.io/badge/Python_%C2%B7_Rust_%C2%B7_C_%C2%B7_C%2B%2B20-8b5cf6?style=for-the-badge)](docs/README.md)
[![Docs](https://img.shields.io/badge/Context7-Agent_Ready-10b981?style=for-the-badge)](https://context7.com/aosama/mlx-performance-profiler)
[![License](https://img.shields.io/badge/Apache_2.0-475569?style=for-the-badge)](LICENSE)

**Apache Spark's Web UI + SQL `EXPLAIN ANALYZE` + Cost-Based Plan Advisor + Hardware Roofline + Statistical Verdicts — all inside one offline HTML file.**<br>
Zero changes to MLX semantics. Zero servers needed to read reports. Every microsecond timed by hardware (Metal &amp; CUDA CUPTI).

[Live Visual Tour](#1-sql-explain-analyze--cost-based-plan-advisor) · [Architecture](#how-it-works) · [60-Second Quickstart](#try-it-in-60-seconds) · [Full Arsenal](#full-profiling-arsenal) · [Docs](docs/README.md)

</div>

<p align="center">
  <img src="docs/images/hero-walkthrough.gif" alt="Interactive Qwen3.5-0.8B decode step walkthrough: 25 decoder stages with the LM head glowing gold and core-occupancy warnings, drilling into layer 3, highlighting the hot path in amber, and switching to GPU coverage colouring." width="100%">
</p>

<p align="center">
  <sub><b>Real Qwen3.5-0.8B (4-bit) decode step — 1,144 MLX ops in one offline HTML file.</b><br>
  25 decoder stages (LM head glowing gold at 717 µs) → click any layer to inspect its 33–59 ops → light up the <b>Hot Path</b> in amber → flip to <b>GPU coverage</b>. <i>And at 4,000 nodes, the whole self-contained HTML file is just <b>1.10 MiB</b> (6.8× smaller).</i></sub>
</p>

---

<div align="center">

| **30×** | **9×** | **797 / 798** | **< 4%** | **6.8×** | **~0.2 s** |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Occupancy cliff caught with exact threadgroup &amp; core counts | Sync-in-loop GPU idle tax exposed across 32 blocking waits | Metal pipelines resolved &amp; 24/24 waits attributed on 2B prefill | False-positive verdict rate across 12 interleaved rounds (tested) | Smaller offline HTML at 4,000 nodes (`7.45 → 1.10 MiB`) | macOS un-wire lag caught after MLX frees GPU memory |

</div>

---

## 1. SQL `EXPLAIN ANALYZE` + Cost-Based Plan Advisor

Stop squinting at 4,000 raw tensor ops. Every report **lifts MLX's physical DAG into a relational SQL `EXPLAIN ANALYZE` tree** (`ProjectionScan`, `SequenceWindowJoin`, `RowMap`, `StreamingReduction`, `CrossAxisJoin`, `View`) and runs a **deterministic, cost-based Plan Advisor** that groups repeated findings across 24–40+ layers by `(rule, kernel_family)` and ranks your biggest wins in **µs** and **MiB** saved — clickable straight into the graph and readable directly from C/Rust (`mlx_perf_last_advisor_finding`):

![Plan Advisor and SQL EXPLAIN ANALYZE panel: ranks tiny_kernel_fusion_chain (~73.7 µs, 6.0 MiB) and oversized_reduction_materialization (~60.4 µs, 16.0 MiB) above a 12-operator relational execution plan with row flow, GPU time, memory traffic, and inline advisor badges.](release-notes/media/v0.9.0-explain-plan.png)

---

## 2. Hardware Roofline Per Operation — Bandwidth, FLOPs, or On-Chip Cache?

Calibrates **your own machine's** memory reading bandwidth and TFLOP/s ceilings (bracketed before &amp; after passes — warns if the GPU was busy), computes bytes moved and FLOPs for every op (including active-expert-only MoE `GatherQMM` and custom Metal/CUDA kernels), flags `⚠ on-chip cache` residency, and supports `>SLC` cold-memory sweeps:

![Data and arithmetic hardware roofline section: measured 266.3 GiB/s reading ceiling and 25.4 TFLOP/s arithmetic ceiling, per-operation bytes moved, arithmetic operations, dual need bars, and data movement vs neither badges.](release-notes/media/v0.7.0-data-and-arithmetic.png)

---

## 3. Caught Red-Handed: A 30× GPU Occupancy Cliff

Naive timing says *"my custom kernel is slow."* **`mlx-performance-profiler` proves why:** launching the exact same work as 4 threadgroups vs. 512 leaves 12 of 16 GPU cores dark (`⚠ 4 of 16`) and runs **97.1% slower (`8.86 ms → 267.4 µs`, 12 of 12 rounds)**:

![Occupancy cliff comparison: many_groups is 97.1% faster than four_groups across 12 of 12 rounds (8.86 ms vs 267.4 µs), with the side-by-side kernel launches table flagging 4 threadgroups keeping only 4 of 16 cores busy vs 512 threadgroups filling 16 of 16 cores.](docs/images/occupancy-cliff.png)

---

## 4. Verdicts, Not Vibes — Defeating Thermal Drift on Real LLMs

Back-to-back runs let a `+1 ms` thermal step make `mlx::core::compile` look slower (`4.2 ms` vs. `3.2 ms`). Comparing **12 interleaved, uninstrumented rounds** (order flipped every round) with exact 96% sign-test intervals and pre-timing output verification reveals the real answer: **compiled wins 12 of 12 rounds (`−5.8%`, `−30.2%` host submission)**:

![Statistical verdict panel on a Qwen3.5-0.8B decode step: compiled is 5.8% faster than eager across 12 of 12 rounds with exact 96% confidence intervals on job duration, GPU span, and host submission.](docs/images/verdict.png)

---

## 5. See Exactly What `mlx::core::compile` (or Your Rewrite) Fused

Side-by-side interactive execution graphs collapse **18 eager primitives into 9 fused kernels** on one shared scale — and the paired **Totals by kernel and shape** table pins down every single microsecond gained or traded off:

![Side-by-side execution graphs comparing eager (18 nodes) against compiled (9 nodes), highlighting fused compiled kernels and dashed red cross-stream reads.](docs/images/graph-compare.png)

![Paired Totals by kernel and shape table showing eager vs compiled node counts, GPU compute times, microsecond deltas, and percent changes per operation and shape.](docs/images/operation-totals.png)

---

## 6. Per-Stream Causal Gantt & Cross-Stream Stalls

Every microsecond splits causally into **host issue · queued · stalled · GPU scheduling · compute · result**. Red bars and dependency arrows expose cross-stream stalls straight to their producer; mixed CPU+GPU graphs also separate hidden CPU overlap from critical-path GPU stalls:

![Job summary cards, six-slice stacked bar, per-stream Gantt chart showing stream 0 stalled in red waiting on stream 2 with dependency arrows, and per-stream utilization table.](docs/images/timeline.png)

---

## 7. Whole Decode Loops & Memory Judged Like Time

A token loop or sampler evaluates dozens of graphs, not one. `mlx_perf_compare_procedures_to_report` times whole loops end-to-end, splits **GPU busy** from **GPU idle**, attributes blocking waits to their Metal pipelines, and judges **peak working set, held memory, and system wired memory** on the exact same 12 interleaved rounds:

![Procedure comparison verdict showing both speed and memory on a 32-step loop: eval_once is 88.1% faster with 94.1% less GPU idle time, alongside paired verdicts for peak MLX working set, memory left behind, and system wired memory.](release-notes/media/v0.6.0-memory.png)

---

## 8. Apple Silicon Wired-Memory Microscope

On Apple silicon, GPU memory is wired under `vm.global_user_wire_limit`. The profiler reads `sysctl vm.page_wired_count` at every evaluation boundary — exposing the **~112–200 ms macOS un-wire lag** that tricks engines into thinking memory leaked after a free, and flagging rounds that hit memory compression or the wire limit:

![Wired memory timeline tracking system wired memory, MLX active plus cache, and wired outside MLX during a 1 GiB release, highlighting the 112.69 ms macOS un-wire lag.](release-notes/media/v0.5.0-wired-memory.png)

---

## 9. N-Way Interleaved Scaling Sweeps

Sweep *N* batch sizes, shapes, or precisions in rotated round order so thermal drift spreads evenly across every point — outputting an inline SVG scaling curve with min–max whiskers, GPU-span overlay, baseline ratios, marginal deltas, and roofline limits:

![N-way interleaved batch-size scaling sweep with blue job-wall bars, min-max whiskers, green GPU-span bars, and a sortable scaling summary table.](docs/images/scaling-sweep.png)

---

## How It Works

```mermaid
flowchart LR
    subgraph Callers["4 Languages · 1 Static Library"]
        PY["Python (mlx_perf)<br/>Out-of-process .mlxfn"]
        RS["Rust (mlx-bridge)<br/>C ABI"]
        CC["C / C++20<br/>Graph & Procedure API"]
    end

    subgraph Observer["Observation-Only Core (Zero Semantics Change)"]
        M["Apple Silicon Metal<br/>GPUStartTime/EndTime · Swizzled Encoders · sysctl"]
        C["NVIDIA CUDA (Linux)<br/>CUPTI Session · Graph Launches · SM Occupancy"]
    end

    subgraph Outputs["Zero-Server Outputs"]
        HTML["Single-File Offline HTML<br/>Cytoscape DAG · EXPLAIN · Advisor · Roofline · Gantt"]
        JSON["Schema-v2 JSON<br/>CI Diffs · jq · Context7 Agents"]
        CAPI["Direct C / Rust Structs<br/>Verdicts · Advisor Findings · Wired Memory"]
    end

    PY --> Observer
    RS --> Observer
    CC --> Observer
    Observer --> HTML
    Observer --> JSON
    Observer --> CAPI
```

---

## Try It in 60 Seconds

### C++ / CLI (Includes Built-In Demo & Prefix Doctor)

```sh
cmake -S . -B build -DMLX_PREFIX=/path/to/mlx/prefix   # prebuilt MLX 0.32.4, 0.32.5, or 0.33.0
cmake --build build --parallel
./build/hello_world                                    # open build/hello_world.html & hello_world_eager.html
./build/mlx_perf_server                                # live Spark-style SSE dashboard at http://127.0.0.1:8765
```

Unsure which local MLX prefix matches? Run `./build/mlx_perf_doctor` for ready-to-copy configure commands. Want to profile a real LLM? `./build/qwen35_profile /path/to/Qwen3.5-0.8B-MLX-4bit --context 1024` proves greedy decoding predicts `" Paris"` before timing a single step.

### Python (Out of Process — Zero `libmlx` Runtime Collisions)

```sh
pip install -e ./python
```

```python
import mlx.core as mx
import mlx_perf

x = mx.random.normal((1024, 1024))
w = mx.random.normal((1024, 1024))
mx.eval(x, w)

def matmul_relu(a, b):
    return mx.maximum(a @ b, 0)

# Offline HTML with SQL EXPLAIN, Plan Advisor, Roofline & interactive DAG
result = mlx_perf.profile_function(matmul_relu, x, w, output_dir="profiles", compact_report=True)
print(result.html_path, result.measurements["job"]["job_wall_us"]["median"])

# 12-round statistically rigorous A/B verdict
cmp = mlx_perf.compare_functions(matmul_relu, mx.compile(matmul_relu), x, w, output_dir="profiles")
print(cmp.html_path, cmp.comparison["metrics"]["job_wall_us"]["verdict"])
```

### CMake (`FetchContent` or `find_package`) & Rust (`mlx-bridge`)

```cmake
include(FetchContent)
FetchContent_Declare(mlx_perf
  GIT_REPOSITORY https://github.com/aosama/mlx-performance-profiler.git
  GIT_TAG v0.10.0)
FetchContent_MakeAvailable(mlx_perf)   # pass -DMLX_PREFIX=... on the command line
target_link_libraries(my_target PRIVATE mlx_perf::mlx_perf)
```

Or install once (`-DMLX_PERF_BUILD_TOOLS=OFF -DMLX_PERF_BUILD_TESTS=OFF`) and use `find_package(mlx_perf 0.10 REQUIRED)`. From Rust, link `static=mlx_perf` alongside `mlx-bridge` — see [`rust/mlx_perf_rust_example`](rust/mlx_perf_rust_example) (`cargo profile-job`) and [Using it from Rust](docs/using-from-rust.md).

### C API & Scriptable JSON v2

```c
mlx_perf_variant stock  = {"stock",  build_stock_graph,  &stock_payload};
mlx_perf_variant custom = {"custom", build_custom_graph, &custom_payload};
mlx_perf_comparison_summary summary;
mlx_perf_compare_to_report(&stock, &custom, "My projection", "build", "projection", &summary);

mlx_perf_advisor_summary advisor;
mlx_perf_last_advisor_summary(&advisor);   /* read grouped findings directly in C/Rust */
mlx_perf_set_console_output(0);            /* silent mode for tests & CI */
```

```sh
jq -r '.logical_plan.explain_text' build/hello_world_eager.json
jq '.advisor.findings[] | {rule_id, kernel_family, group_size, estimated_savings_us}' build/hello_world_eager.json
```

---

## Full Profiling Arsenal

<details open>
<summary><b>15 profiling &amp; analysis engines included in <code>libmlx_perf.a</code></b></summary>

| Capability | Highlights | Entry Point / Tool |
|---|---|---|
| **Single-Graph X-Ray** | Hardware GPU timestamps (Metal / CUPTI), 6 causal slices, interactive Cytoscape DAG, hot path, 6.8× compressed offline HTML (`compact_report`) | `mlx_perf_profile_to_report_with_options` · `mlx_perf.profile_function` |
| **SQL `EXPLAIN ANALYZE`** | Relational operator plan, prefill/decode phase classification, row cardinality, inline Plan Advisor badges | Automatic in HTML &amp; `logical_plan` JSON |
| **Cost-Based Plan Advisor** | Cross-layer `(rule, kernel_family)` grouping ranked by estimated µs &amp; MiB saved, clickable in HTML + C/Rust API | `mlx_perf_last_advisor_summary` · `mlx_perf_last_advisor_finding` |
| **Hardware Roofline** | Bracketed before/after ceilings, active-expert MoE accounting, custom kernel FLOP/byte overrides, on-chip cache warnings, `>SLC` cold-memory sweeps | `mlx_perf_kernel_work_declaration` · `cold_memory = 1` · `build_graph_for_round` |
| **Interleaved A/B Verdicts** | 12 alternating rounds, exact 96% sign-test intervals (<4% false positives), output agreement, different-work mode, paired memory verdicts | `mlx_perf_compare_to_report_with_options` · `mlx_perf.compare_functions` |
| **Whole-Loop Procedures** | End-to-end multi-graph timing, GPU busy vs. idle, Metal pipeline resolution, `blocking_wait_breakdown` | `mlx_perf_compare_procedures_to_report` |
| **Mixed CPU+GPU Overlap** | Separates hidden CPU overlap from critical-path GPU stalls | Automatic in Gantt &amp; `job.mixed_stream_overlap` JSON |
| **Multi-Stage Round Profiler** | Live multi-stage instrumentation + scoped host spans (`mlx_perf_begin_host_span`) + repeated-projection detection | `mlx_perf_round_create` · `mlx_perf_round_begin_stage` |
| **N-Way Scaling Sweeps** | Rotated round order across *N* shapes/precisions, SVG curve + marginal deltas | `mlx_perf_measure_sweep_to_report` |
| **Crossover &amp; Variant Sweeps** | Binary search for shape crossovers + template-parameter sweeps with barrier-vs-SRAM analysis | `mlx_perf_find_crossover_to_report` · `mlx_perf_sweep_kernel_variants_to_report` |
| **Speculative &amp; Multi-Row Audits** | Cost-based speculative draft-depth simulator + `M=1` vs. `M=N` weight re-read &amp; vanished-kernel auditor | `mlx_perf_simulate_speculative_plan_to_report` · `mlx_perf_audit_multi_row_scaling` |
| **Profile Diffing** | Compare two schema-v2 JSON runs into HTML, Markdown, and JSON | `mlx_perf_diff` · `mlx_perf_diff_measurement_files` |
| **Apple Silicon Wired Memory** | Live `sysctl` readings, wire-limit headroom, compression alerts, un-wire release-lag probe | `mlx_perf_read_wired_memory` · `mlx_perf_measure_wire_release_lag` |
| **Live Spark-Style Web UI** | Local SSE dashboard (Job, Stages, Tasks, 1 Hz Memory) with one-click **Re-run** | `./build/mlx_perf_server` |
| **Setup Doctor** | Scans local MLX prefixes against tested releases and prints exact CMake commands | `./build/mlx_perf_doctor` · `mlx_perf_doctor` |

</details>

<details>
<summary><b>Stage granularity, build options, tests (139 CTest + 48 JS), and MLX compatibility</b></summary>

#### Stage Granularity on Qwen3.5-0.8B (4-bit, context 1024)
Above 256 primitives, the profiler automatically times stages (one `async_eval` per decoder layer) to keep instrumentation overhead near zero:

| Variant | Uninstrumented job wall | Per-node timeline | Per-stage timeline |
|---|---|---|---|
| **eager** (1,144 nodes, 25 stages) | `3.15 ms` | `24.19 ms` (7.7×) | **`3.61 ms` (1.14×)** |
| **compiled** (766 nodes, 25 stages) | `2.92 ms` | `11.29 ms` (3.8×) | **`3.06 ms` (1.05×)** |

#### Build &amp; Test
Requires macOS on Apple silicon (Metal) or Linux with an NVIDIA GPU (CUDA compute capability ≥ 7.5 via CUPTI), CMake ≥ 3.24, C++20, and `-DMLX_PREFIX=/path/to/mlx/prefix` (never read from the environment).

```sh
ctest --test-dir build --output-on-failure      # 139 tests: unit, GPU, acceptance, packaging, Python, docs-as-tests
node --test tests/graph_view/                   # 48 interactive graph-view JS unit tests
```

#### MLX Compatibility (`0.32.4`, `0.32.5`, `0.33.0`, and locally patched forks)
Beyond MLX's public API, the library relies on six things: (1) Metal `get_command_encoder(stream).get_command_buffer()` / CUDA `get_command_encoder(stream).stream()` + `cuGraphLaunch`, (2) `array::is_available()`, (3) `Primitive::name()` and `Primitive::stream()`, (4) MLX-C's `mlx_array` context layout, (5) `CustomKernel::state()` holding the kernel name first, and (6) matmul / `ScaledDotProductAttention` input ordering for roofline accounting.

#### Previewing inside the Claude desktop app
[`.claude/launch.json`](.claude/launch.json) serves the live UI on `127.0.0.1:8765` (`mlx-perf-live`) and static reports in `build/` on `127.0.0.1:8766` (`mlx-perf-reports`).

</details>

---

<div align="center">

**[Documentation Hub](docs/README.md)** · **[C API Reference](docs/reference/c-api.md)** · **[Python Guide](docs/using-from-python.md)** · **[Rust Guide](docs/using-from-rust.md)** · **[JSON Schemas](docs/measurement-file.md)** · **[Changelog](CHANGELOG.md)** · **[Release Notes](release-notes/v0.10.0.md)** · **[Context7](https://context7.com/aosama/mlx-performance-profiler)**

<sub>All visuals are real offline HTML reports captured directly from this profiler with <a href=".claude/skills/release-notes/scripts/capture_report_visual.py"><code>capture_report_visual.py</code></a> (vendoring MIT <a href="https://js.cytoscape.org/">Cytoscape.js</a> &amp; <code>cytoscape-dagre</code>). Timings reflect single runs on Apple silicon and vary across hardware.<br>
Apache License 2.0 — see <a href="LICENSE"><code>LICENSE</code></a>.</sub>

</div>
