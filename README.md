<div align="center">

# mlx-performance-profiler

### X-ray vision for Apple MLX — Apache Spark's Web UI, SQL `EXPLAIN ANALYZE`, a Cost-Based Plan Advisor, and Statistical Benchmarking in One Offline HTML File

[![Release](https://img.shields.io/github/v/release/aosama/mlx-performance-profiler?style=flat-square&color=f59e0b)](https://github.com/aosama/mlx-performance-profiler/releases/tag/v0.9.0)
[![Backends](https://img.shields.io/badge/GPU_Backends-Apple_Metal_%7C_NVIDIA_CUDA_%28CUPTI%29-0ea5e9?style=flat-square)](docs/building-and-linking.md#on-linux-with-an-nvidia-gpu)
[![Languages](https://img.shields.io/badge/Languages-C_%7C_C%2B%2B20_%7C_Rust_%7C_Python-8b5cf6?style=flat-square)](docs/README.md)
[![Docs](https://img.shields.io/badge/Agent_Docs-Context7_Indexed-10b981?style=flat-square)](https://context7.com/aosama/mlx-performance-profiler)
[![License](https://img.shields.io/badge/License-Apache_2.0-64748b?style=flat-square)](LICENSE)

**See every microsecond the GPU actually spent computing vs. waiting — on Metal and CUDA — and prove statistically which implementation is faster.**<br>
Zero runtime overhead to your MLX semantics. Zero servers required to open reports. Every number backed by hardware timers and exported as schema-validated JSON.

[Get Started in 60s](#try-it-in-60-seconds) · [Visual Tour](#visual-tour) · [Full Arsenal](#the-full-profiling-arsenal) · [Python / Rust / C / C++](#four-languages-one-profiler) · [Docs & Context7](docs/README.md)

</div>

---

![One Qwen3.5 decode step, profiled: 24 decoder layers in one view, coloured by cost. The LM head glows gold: the most expensive stage, at about 5× a median layer.](docs/images/graph-stages.png)

> *One decode step of Qwen3.5-0.8B (4-bit), profiled on Apple silicon. Each tile is a decoder layer timed directly on the GPU; brighter means costlier. The LM head at the end glows gold (`517.5 µs`, ~5× a median `97.1 µs` layer). Click any layer in the offline HTML report to drill into its 33–59 underlying operations, trace the hot path, or export a PNG.*

---

## Stop Guessing. Here's What It Catches in One Run.

MLX is lazy: you write tensor expressions, and MLX decides what fuses, what launches, on which stream, and when it waits. `time.perf_counter()` gives you one blurry number. **`mlx-performance-profiler` gives you the execution plan, the hardware roofline, the exact bottleneck, and a statistically rigorous verdict:**

| Real Bottleneck Caught | What Naive Timing Hides | What `mlx-performance-profiler` Proves |
|---|---|---|
| **Under-occupied Metal dispatch** | "My custom kernel is slow" | Same work ran **30× slower** at 4 threadgroups vs. 512 (`8.96 ms` vs. `0.30 ms`) — flagged `⚠` with exact grid/threadgroup shape and GPU core coverage (4 of 16 cores busy) |
| **Host-GPU sync tax in a token loop** | "Decode is sluggish" | Reading back each step of a 32-step loop took **9× longer** (`5.63 ms` vs. `0.64 ms`) — **4.75 ms of pure GPU idle time** across 32 blocking waits vs. 1 |
| **Blocking-wait attribution on 2B prefill** | "Where did the stalls come from?" | Resolved **797 of 798** Metal pipeline names on a 2,048-token ternary prefill chunk and attributed **all 24** per-layer `eval_event_wait` bubbles to their exact preceding kernels |
| **Thermal drift & noisy A/B tests** | "Compiled was 30% slower back-to-back" | Back-to-back runs let a `+1 ms` thermal step make compiled look slower (`4.2 ms` vs. `3.2 ms`). **12 interleaved paired rounds** flipped the truth: compiled won **12 of 12 rounds** (`-5.6%`) |
| **macOS wired-memory ghost spikes** | "Why did my engine OOM after freeing?" | Exposed that memory MLX releases stays wired in macOS for **~0.2 s** (`112–200 ms` un-wire lag), inflating "wired outside MLX" right after a free |
| **4,000-node model report bloat** | Unusable 7.5 MiB HTML dumps | Compressed lazy-decoded embedded graph shrinks a 4,000-node MoE decode HTML report **6.8×** (`7.45 MiB → 1.10 MiB`, or **`0.97 MiB`** with `compact_report = 1`) — still 100% offline |

---

## New in v0.9.0: SQL `EXPLAIN ANALYZE` + Cost-Based Plan Advisor

Reading a 4,000-node transformer DAG op by op hides the forest for the trees. Every profile now **lifts MLX's physical primitives into a relational SQL `EXPLAIN ANALYZE` execution plan** AND runs a **deterministic, cost-based Plan Advisor** that ranks your biggest wins in microseconds and MiB saved:

![The Plan Advisor and Execution Plan (EXPLAIN ANALYZE) sections of a report: Plan Advisor ranks tiny_kernel_fusion_chain and oversized_reduction_materialization by estimated savings, and Execution Plan lifts 18 physical MLX operations into 12 relational operators with row flow, GPU time, memory traffic, and inline advisor badges.](release-notes/media/v0.9.0-explain-plan.png)

> *Drawn by the profiler itself: **Plan Advisor** flags high-impact `tiny_kernel_fusion_chain` (`~73.7 µs` est. time, `6.0 MiB` traffic) and `oversized_reduction_materialization` (`~60.4 µs`, `16.0 MiB` — an `8.0 MiB` intermediate reduced 2048× immediately) with one-click buttons that highlight the exact nodes in the graph. Below it, **Execution Plan (`EXPLAIN ANALYZE`)** lifts 18 MLX primitives into 12 relational operators (`ProjectionScan`, `SequenceWindowJoin`, `RowMap`, `StreamingReduction`, `CrossAxisJoin`, `View`), classifies the phase (`Batch / Prefill` vs. `Single-Row Decode`), shows `rows_in → rows_out` cardinality, and attaches inline advisor badges.*

- **Zero layer-spam on 24–40+ layer LLMs:** Plan Advisor strips parameterized custom Metal kernel suffixes (`_r1_b8_...`, dtype/tile tags), groups repeated issues across layers by `(rule, kernel_family)`, and ranks families by **combined** estimated GPU time and memory savings.
- **Readable directly from C and Rust:** No JSON parsing required — query `mlx_perf_last_advisor_summary` and `mlx_perf_last_advisor_finding` straight from your tests or CI gates.

---

## Visual Tour

Every screenshot below is an actual **single-file, offline HTML report** generated by `mlx-performance-profiler` — dark/light theme aware, zero CDN requests, zero external viewers.

<table>
<tr>
<td width="50%">
<img src="release-notes/media/v0.7.0-data-and-arithmetic.png" alt="Data and arithmetic roofline section: calibrated memory bandwidth and TFLOP/s ceilings with per-operation bytes moved, arithmetic operations, share bars, and Limited by badges."><br>
<sub><b>Hardware Roofline Per Operation.</b> Calibrates your own machine's memory bandwidth and TFLOP/s ceilings (bracketed before &amp; after passes — warns if the machine was busy), calculates bytes &amp; FLOPs per op (including active-expert-only MoE <code>GatherQMM</code> and custom Metal kernels), and labels every op: <b>data movement</b>, <b>arithmetic</b>, <b>neither</b>, or <code>⚠ on-chip cache</code>.</sub>
</td>
<td width="50%">
<img src="docs/images/verdict.png" alt="The verdict panel: compiled is 5.8% faster than eager on a Qwen3.5 decode step, faster in 12 of 12 rounds, with the interval for the per-round difference."><br>
<sub><b>Verdicts, Not Vibes.</b> 12 interleaved uninstrumented rounds with flipped order every round. Judges per-round differences using exact sign-test intervals (96% coverage, &lt;4% false-positive rate — tested, not assumed) and verifies numerical output agreement before timing.</sub>
</td>
</tr>
<tr>
<td width="50%">
<img src="docs/images/graph-layer.png" alt="Inside decoder layer 3: the attention block's operations, coloured by cost, with the hot path traced in amber."><br>
<sub><b>Interactive Execution Graph + Hot Path.</b> Click any stage to drill inside; hover for six-slice latency; click to light up upstream/downstream; search by op or Metal/CUDA kernel name; flip on the <b>Hot Path</b> (amber) to trace the costliest dependency chain end to end.</sub>
</td>
<td width="50%">
<img src="docs/images/graph-compare.png" alt="Eager and compiled graphs of the demo job side by side: 18 nodes against 9."><br>
<sub><b>Side-by-Side Graph Diffs.</b> See exactly what <code>mlx::core::compile</code> (or your custom kernel rewrite) fused and eliminated — here 18 eager primitives collapsed into 9 compiled nodes on a shared time scale.</sub>
</td>
</tr>
<tr>
<td colspan="2">
<img src="docs/images/timeline.png" alt="Job summary cards and a per-stream timeline in which stream 0 sits stalled, in red, waiting for stream 2's data."><br>
<sub><b>Per-Stream Causal Gantt &amp; Cross-Stream Stalls.</b> Every stream gets its own lane plus the host issue lane. Green = hardware-timed GPU compute, amber = GPU scheduling, red = stalled waiting on another stream (with dependency arrows straight to the producer). Mixed CPU+GPU graphs also surface hidden CPU overlap vs. critical-path GPU stalls.</sub>
</td>
</tr>
<tr>
<td width="50%">
<img src="release-notes/media/v0.6.0-memory.png" alt="Procedure comparison verdict for both speed and memory: 32-step loop duration, GPU busy, GPU idle, peak MLX working set, left behind, and system wired memory judged on the same 12 interleaved rounds."><br>
<sub><b>Whole Loops &amp; Memory Judged Like Time.</b> Profile multi-graph token loops and pipelines whole: splits wall time into <b>GPU busy</b> vs. <b>GPU idle</b>, attributes blocking waits to their Metal kernels, and judges peak MLX working set, held memory, and system wired memory with the same 12-round verdict.</sub>
</td>
<td width="50%">
<img src="release-notes/media/v0.5.0-wired-memory.png" alt="Wired memory timeline showing system wired memory, MLX active plus cache, and wired outside MLX during a 1 GiB release, highlighting the 112.69 ms macOS un-wire lag."><br>
<sub><b>Apple Silicon Wired-Memory Microscope.</b> Tracks <code>vm.page_wired_count</code> vs. <code>vm.global_user_wire_limit</code> alongside MLX active + cache at every evaluation boundary, catching macOS un-wire lag and flagging rounds that hit memory compression or the wire limit.</sub>
</td>
</tr>
</table>

---

## The Full Profiling Arsenal

This isn't a single-purpose timer script — it's a complete GPU performance engineering suite for MLX:

| Capability | What You Get | Entry Point / Tool |
|---|---|---|
| **Single-Graph X-Ray** | Hardware GPU timestamps (`GPUStartTime`/`GPUEndTime` on Metal, CUPTI on CUDA), 6-slice causal latency breakdown, per-stream Gantt, interactive Cytoscape DAG, hot path, and per-kernel/per-shape rollup table | `mlx_perf_profile_to_report` · `mlx_perf.profile_function` |
| **SQL `EXPLAIN ANALYZE`** | Relational operator plan (`ProjectionScan`, `SequenceWindowJoin`, `RowMap`, `StreamingReduction`, `CrossAxisJoin`, `View`), prefill/decode phase detection, row flow, and inline advisor badges | Automatic in every HTML report & `logical_plan` JSON |
| **Cost-Based Plan Advisor** | Deterministic optimization rules grouped across layers by `(rule, kernel_family)`, ranked by estimated µs & MiB saved, clickable in HTML and readable via C/Rust API | `mlx_perf_last_advisor_summary` · `mlx_perf_last_advisor_finding` |
| **Hardware Roofline & Custom Kernels** | Bracketed before/after bandwidth & TFLOP/s calibration, active-expert MoE accounting, custom Metal/CUDA kernel FLOP/byte overrides, on-chip cache warnings, and `>SLC` cold-memory sweeps | `mlx_perf_kernel_work_declaration` · `cold_memory = 1` · `build_graph_for_round` |
| **Interleaved A/B Verdicts** | 12 alternating rounds, exact 96% sign-test confidence intervals (<4% false positives), output-agreement guard, optional different-work mode, and paired memory verdicts | `mlx_perf_compare_to_report_with_options` · `mlx_perf.compare_functions` |
| **Whole-Loop Procedures** | Times multi-graph decode loops & pipelines end-to-end, splits GPU busy vs. GPU idle, resolves Metal pipeline names, and attributes every blocking wait to its triggering kernel | `mlx_perf_compare_procedures_to_report` |
| **Mixed CPU+GPU Overlap** | Separates CPU-stream ops cleanly hidden behind GPU work from critical-path CPU hand-offs that stall the GPU | Automatic in Gantt & `job.mixed_stream_overlap` JSON |
| **Multi-Stage Round Profiler** | Instrument live multi-stage loops (prefill, routing, decode, host spans via `mlx_perf_begin_host_span`) across rounds with GPU utilization & repeated-projection detection | `mlx_perf_round_create` · `mlx_perf_round_begin_stage` |
| **N-Way Scaling Sweeps** | Measure *N* batch sizes, shapes, or precisions in rotated round order to cancel thermal drift, producing scaling curves + marginal deltas | `mlx_perf_measure_sweep_to_report` |
| **Crossover & Kernel-Variant Sweeps** | Bracketed binary search to find exact shape crossover points, plus template-parameter sweeps checking output accuracy and barrier-vs-SRAM tradeoffs | `mlx_perf_find_crossover_to_report` · `mlx_perf_sweep_kernel_variants_to_report` |
| **Speculative Decoding & Multi-Row Audits** | Cost-based speculative draft-depth simulator and `M=1` vs. `M=N` multi-row scaling auditor (detects weight re-reads, vanished custom kernels, and MoE deduplication potential) | `mlx_perf_simulate_speculative_plan_to_report` · `mlx_perf_audit_multi_row_scaling` |
| **CI Profile Diffing** | Compare two schema-v2 JSON measurements with regression/improvement verdicts, resolved/new Advisor findings, and HTML + Markdown + JSON reports | `mlx_perf_diff` CLI · `mlx_perf_diff_measurement_files` |
| **Apple Silicon Wired Memory** | Live `sysctl` wired-memory reads, wire-limit headroom, compression alerts, and macOS release-lag benchmarking | `mlx_perf_read_wired_memory` · `mlx_perf_measure_wire_release_lag` |
| **Live Spark-Style Web UI** | Local HTTP + Server-Sent Events dashboard with Job, Stages, Tasks, and 1 Hz live Memory tabs and one-click **Re-run** | `./build/mlx_perf_server` |
| **Setup Diagnostics** | Scans local MLX prefixes against tested releases and prints exact ready-to-run CMake configure commands | `./build/mlx_perf_doctor` · `mlx_perf_doctor` |

---

## Try It in 60 Seconds

### 1. Build & Run the Demo Report (C++ / CLI)

```sh
cmake -S . -B build -DMLX_PREFIX=/path/to/mlx/prefix   # prebuilt MLX 0.32.4 or 0.32.5
cmake --build build --parallel
./build/hello_world                                    # open build/hello_world.html & hello_world_eager.html
```

Not sure which local MLX prefix to pass? Run the built-in prefix doctor:

```sh
./build/mlx_perf_doctor
```

### 2. Profile Any Python `mlx.core` Function (Out of Process — Zero `libmlx` Collisions!)

Python's `mlx` wheel bundles its own `libmlx`. Loading a second native copy into Python corrupts Metal state — so `python/mlx_perf` exports your function via `.mlxfn` + `.safetensors` and runs `mlx_perf_profile_fn` out of process cleanly:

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

# Single-function profile with SQL EXPLAIN, Plan Advisor, Roofline, and interactive DAG
result = mlx_perf.profile_function(
    matmul_relu, x, w, output_dir="profiles", compact_report=True
)
print(result.html_path, result.measurements["job"]["job_wall_median_us"])

# Statistically rigorous A/B comparison (12 interleaved rounds)
cmp = mlx_perf.compare_functions(
    matmul_relu, mx.compile(matmul_relu), x, w, output_dir="profiles"
)
print(cmp.html_path, cmp.comparison["metrics"]["job_wall_us"]["verdict"])
```

See [Using it from Python](docs/using-from-python.md) for pre-exported `.mlxfn` CLI usage (`mlx_perf_profile_fn`).

### 3. Profile a Real LLM (`Qwen3.5`) — Verified Correct Before Timing

```sh
./build/qwen35_profile /path/to/Qwen3.5-0.8B-MLX-4bit --context 1024
```

Rebuilds Qwen3.5 in C++ from MLX's production kernels (quantized matmul, RMSNorm, RoPE, fused attention, fused Gated DeltaNet), **refuses to profile until greedy decoding of `"The capital of France is"` predicts `" Paris"`**, and profiles decode steps or full prefill + decode generation runs.

---

## Four Languages, One Profiler

The installed artifact is one static library (`libmlx_perf.a`) and one clean, ABI-versioned (`struct_size`) C header ([`include/mlx_perf/mlx_perf_c_api.h`](include/mlx_perf/mlx_perf_c_api.h)). It never bundles MLX — your binary links exactly one MLX from your own `MLX_PREFIX`.

### CMake (`FetchContent` or `find_package`)

```cmake
include(FetchContent)
FetchContent_Declare(mlx_perf
  GIT_REPOSITORY https://github.com/aosama/mlx-performance-profiler.git
  GIT_TAG v0.9.0)
FetchContent_MakeAvailable(mlx_perf)   # pass -DMLX_PREFIX=... on the CMake command line
target_link_libraries(my_target PRIVATE mlx_perf::mlx_perf)
```

Or install once and consume with `find_package`:

```sh
cmake -S . -B build -DMLX_PREFIX=/path/to/mlx/prefix \
      -DMLX_PERF_BUILD_TOOLS=OFF -DMLX_PERF_BUILD_TESTS=OFF
cmake --build build --parallel
cmake --install build --prefix /path/to/install
```

```cmake
# Configure consumer with: -DMLX_PREFIX=... -DCMAKE_PREFIX_PATH=/path/to/install
find_package(mlx_perf 0.9 REQUIRED)
target_link_libraries(my_target PRIVATE mlx_perf::mlx_perf)
```

### C API (Graphs, Procedures, Advisor, Quiet CI Mode)

```c
/* Compare two graph implementations across 12 interleaved rounds */
mlx_perf_variant stock  = {"stock",  build_stock_graph,  &stock_payload};
mlx_perf_variant custom = {"custom", build_custom_graph, &custom_payload};
mlx_perf_comparison_summary summary;
mlx_perf_compare_to_report(&stock, &custom, "My projection", "build", "projection", &summary);

/* Compare two multi-graph loops (decode loops, samplers, pipelines) */
mlx_perf_procedure reading = {"read_every_step", prepare_loop, run_loop, &reading_loop};
mlx_perf_procedure batched = {"eval_once",       prepare_loop, run_loop, &batched_loop};
mlx_perf_procedure_comparison_summary proc_summary;
mlx_perf_compare_procedures_to_report(&reading, &batched, "32-step loop", "build", "loop", &proc_summary);

/* Read grouped Plan Advisor findings directly in C/Rust without parsing JSON */
mlx_perf_advisor_summary advisor;
mlx_perf_last_advisor_summary(&advisor);

/* Silence stdout/stderr for machine-readable test harnesses & CI */
mlx_perf_set_console_output(0);
```

### Rust (`mlx-bridge`)

[`rust/mlx_perf_rust_example`](rust/mlx_perf_rust_example) builds a three-stream MLX job through `mlx-bridge` and profiles it via the C API:

```sh
cmake --build build                      # builds libmlx_perf.a
cd rust/mlx_perf_rust_example
cargo profile-job                        # writes build/rust_example.html and .json
```

Link `static=mlx_perf` in your `build.rs` and let your MLX binding crate link MLX — see [Using it from Rust](docs/using-from-rust.md).

---

## Built for Scale, Scripts, and Coding Agents

### Stage Granularity Keeps Large Models Honest

At ~1,100 primitives per decode step, submitting one command buffer per node inflates a 3.15 ms step to 24.19 ms (7.7×). Above 256 primitives, the profiler automatically switches to **stage granularity** (one `async_eval` per decoder layer, like Apache Spark stages):

| Qwen3.5-0.8B-4bit, context 1024 | Uninstrumented job wall | Per-node timeline | Per-stage timeline |
|---|---|---|---|
| **eager** (1,144 nodes, 25 stages) | `3.15 ms` | `24.19 ms` (7.7×) | **`3.61 ms` (1.14×)** |
| **compiled** (766 nodes, 25 stages) | `2.92 ms` | `11.29 ms` (3.8×) | **`3.06 ms` (1.05×)** |

Pass `--granularity node` (or `stage`, `auto`) to override, and override `GraphFactory::build_fresh_staged_graph` to name stages for any model — the profiler knows nothing model-specific.

### Schema-Validated JSON v2 for Scripts, CI, and Agents

Every report writes its complete dataset beside the HTML as JSON (`schema_version: 2`, with `null` for unmeasured values — never fake zeros), validated against [`docs/schema/`](docs/schema/):

```sh
jq '.advisor.findings[] | {rule_id, kernel_family, group_size, estimated_savings_us}' \
   build/hello_world_eager.json

jq '.nodes[] | {op_name, compute_us, gpu_idle_before_us}' \
   build/hello_world_eager.json
```

### Documentation That Cannot Drift

- Every task guide in [`docs/`](docs/README.md) answers one concrete question.
- Every C, CMake, and Python example is a real file compiled and executed by CTest; `docs_repository_check` fails if any code block, link, anchor, C API declaration, troubleshooting message, version pin, or JSON schema drifts.
- Published on **[Context7](https://context7.com/aosama/mlx-performance-profiler)** with machine-readable agent rules (`context7.json`) so coding agents immediately use the right APIs and statistical methodology.

---

## Anatomy of a Report: The Six Causal Slices

Every timed node or stage decomposes its wall time into six causal slices that always sum exactly to wall:

| Slice | Meaning | Apache Spark Analog |
|---|---|---|
| **host issue** | Host time inside `async_eval` | Scheduler Delay (host) |
| **queued** | Earlier work on the same GPU stream still running | — |
| **stalled** | Input from another stream not ready yet | Shuffle Read `fetchWaitTime` |
| **GPU scheduling** | Committed to queue, GPU not started yet | Scheduler Delay |
| **compute** | Hardware-timed GPU execution (`GPUStartTime`/`GPUEndTime` or CUPTI) | Executor Computing Time |
| **result** | GPU finished → host observed completion | Getting Result Time |

Every HTML report is self-contained (vendoring MIT-licensed [Cytoscape.js](https://js.cytoscape.org/) and `cytoscape-dagre` from [`third_party/`](third_party/README.md) directly inside `libmlx_perf.a`), works offline, and opens with: **Job Summary → Plan Advisor → SQL `EXPLAIN ANALYZE` → Totals by Kernel & Shape → Per-Stream Gantt Timeline → Wired Memory → Sortable Tasks Table → Data & Arithmetic Roofline → Interactive Execution Graph**.

### Live Spark-Style Server

```sh
./build/mlx_perf_server            # open http://127.0.0.1:8765/ (or: --port 9000)
```

Streams **Job**, **Stages**, **Tasks**, and **1 Hz Memory** tabs over Server-Sent Events with a one-click **Re-run** button, bound to `127.0.0.1` only.

---

## Build Options, Compatibility & Testing

Requires **macOS on Apple silicon (Metal)** or **Linux with an NVIDIA GPU (CUDA compute capability ≥ 7.5 via CUPTI)**, CMake ≥ 3.24, a C++20 compiler, and a prebuilt MLX installation prefix passed via `-DMLX_PREFIX=...` (never read from the environment).

| CMake Option | Default (Top-Level / Subproject) | Builds |
|---|---|---|
| `MLX_PERF_BUILD_TOOLS` | `ON` / `OFF` | `hello_world`, `mlx_perf_server`, `qwen35_profile`, `mlx_perf_diff`, `mlx_perf_doctor`, `mlx_perf_profile_fn` |
| `MLX_PERF_BUILD_TESTS` | `ON` / `OFF` | Full CTest suite (139 tests: unit, component, Metal/CUDA GPU integration, acceptance, packaging, Python, docs) |
| `MLX_PERF_INSTALL` | `ON` / `OFF` | Install rules and the `mlx_perf::mlx_perf` CMake package |

```sh
ctest --test-dir build --output-on-failure      # 139 C++ / GPU / packaging / Python / docs tests
node --test tests/graph_view/                   # 48 interactive graph-view JS unit tests
```

<details>
<summary><b>MLX compatibility &amp; internal hooks (0.32.4, 0.32.5, and locally patched MLX forks)</b></summary>

| | |
|---|---|
| **Tested MLX releases** | `0.32.4`, `0.32.5` (configure prints the detected release and warns without failing on untested ones) |
| **GPU Backends** | Metal (macOS Apple silicon); CUDA (Linux, NVIDIA compute capability ≥ 7.5 through CUPTI) |

Beyond MLX's public API, the library relies on six things; any locally patched MLX fork that keeps them works out of the box:

1. **Metal:** `mlx/backend/metal/device.h` — `get_command_encoder(stream).get_command_buffer()`, and every `async_eval` ending by committing the stream's current command buffer. **CUDA:** `mlx/backend/cuda/device.h` — `get_command_encoder(stream).stream()`, and every `async_eval` launching each used stream's CUDA graph (`cuGraphLaunch`).
2. `array::is_available()` as a non-blocking completion check.
3. `Primitive::name()` and `Primitive::stream()`.
4. MLX-C's handle layout: an `mlx_array`'s context is a heap `mlx::core::array` (verified by `mlx_perf_c_api_test`).
5. `mlx::core::fast::CustomKernel`'s `state()` holding the kernel's name first (checked via dynamic type; without it, custom kernels simply get no `kernel_name`).
6. For roofline accounting: matrix-multiply primitives (`Matmul`, `AddMM`, `QuantizedMatmul`, `GatherQMM`, `GatherMM`) taking activations first with the shared dimension last, gathered multiplies placing expert weights between activations and the two index arrays, and `mlx::core::fast::ScaledDotProductAttention`'s `state()` holding causality third.

</details>

<details>
<summary><b>Previewing reports inside the Claude desktop app</b></summary>

[`.claude/launch.json`](.claude/launch.json) configures two localhost-only servers for interactive preview:

| Name | Port | What it serves |
|---|---|---|
| `mlx-perf-live` | `8765` | Live SSE view (`./build/mlx_perf_server`) |
| `mlx-perf-reports` | `8766` | Static HTML reports in `build/` via `python3 -m http.server` |

</details>

---

## Documentation & Project Map

- **[Documentation Hub (`docs/`)](docs/README.md)** — Task-focused guides, [C API Reference](docs/reference/c-api.md), [Measurement File & JSON Schemas](docs/measurement-file.md), [Troubleshooting](docs/troubleshooting.md), and [Context7](https://context7.com/aosama/mlx-performance-profiler)
- **[Changelog](CHANGELOG.md)** & **[Release Notes (`v0.9.0`)](release-notes/v0.9.0.md)** — Full history from `v0.1.0` to `v0.9.0`
- **[Roadmap](PHASED_PLAN.md)** · **[Contributor Guide](AGENTS.md)** · **[Versioning Policy](VERSIONING.md)**

*Formerly named `mlx-visual-plan`; in code it uses the short prefix `mlx_perf`. All visuals above are real reports captured by [`capture_report_visual.py`](.claude/skills/release-notes/scripts/capture_report_visual.py); timings reflect single runs on Apple silicon and vary across hardware and runs.*

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
