// Unit tests for src/graph_view/graph_view_panels.js: the hover card,
// details panel and legend HTML. Pure strings, no browser.
//
// Run: node --test tests/graph_view/

"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

for (const moduleName of ["graph_view_model.js", "graph_view_style.js", "graph_view_panels.js"]) {
  const sourcePath = path.join(__dirname, "..", "..", "src", "graph_view", moduleName);
  vm.runInThisContext(fs.readFileSync(sourcePath, "utf8"), { filename: sourcePath });
}
const graphView = globalThis.mlxPerfGraphView;
const THEME = { "--slice-cpu": "#1", "--slice-queued": "#2", "--slice-stalled": "#3",
                "--slice-scheduling": "#4", "--slice-compute": "#5", "--slice-result": "#6",
                compute: "#5", wait_on_other_stream: "#3" };

function timedNode(overrides) {
  return Object.assign({ position: 0, label: "A", op_name: "MatMul", kernel_name: null, stream_index: 0,
    shape: [2, 2], dtype: "float32", output_bytes: 16, input_positions: [], serial_duration_us: 9,
    classification: "compute", wall_us: 10, compute_us: 8, wait_on_host_us: 2 }, overrides);
}

function describeNode(documentNodes, stages) {
  const graphModel = graphView.buildGraphModel({ nodes: documentNodes, stages: stages || [] });
  return graphView.describeElementHtml(graphModel, THEME, { kind: "node", position: 0 });
}

// --- positive ---

test("should_describe_a_timed_node_with_its_slices_and_wall", () => {
  const cardHtml = describeNode([timedNode()]);
  assert.match(cardHtml, /<h4>MatMul <small>A<\/small><\/h4>/);
  assert.match(cardHtml, /mostly compute/);
  assert.match(cardHtml, /width:80\.00%;background:#5/);
  assert.match(cardHtml, /<td>wall<\/td><td>10\.0 µs<\/td>/);
});

test("should_show_a_stage_timed_node_with_its_stages_breakdown", () => {
  const stageRecord = { stage_position: 0, stage_name: "layer 0", stream_index: 0, node_positions: [0],
                        classification: "wait_on_other_stream", wall_us: 50, wait_on_other_stream_us: 50 };
  const cardHtml = describeNode([timedNode({ wall_us: null, compute_us: null, classification: null })], [stageRecord]);
  assert.match(cardHtml, /mostly stalled on another stream \(its stage\)/);
  assert.match(cardHtml, /Timed as part of its stage/);
  assert.match(cardHtml, /<td>wall<\/td><td>50\.0 µs<\/td>/);
});

test("should_list_every_class_in_the_legend_when_colouring_by_time", () => {
  const legendHtml = graphView.renderLegendHtml(THEME, "time",
    { shownClassifications: ["compute"], streamIndices: [0], isCostRunAlone: false });
  assert.match(legendHtml, /mostly compute/);
  assert.match(legendHtml, /mostly stalled on another stream/);
});

test("should_list_each_launch_and_flag_one_that_leaves_cores_idle", () => {
  const graphModel = graphView.buildGraphModel({ job: { gpu: { core_count: 16 } }, nodes: [timedNode({ kernel_dispatches: [
    { kernel_function_name: "custom_kernel_attention", threadgroup_count: 4, threadgroup_thread_count: 32 },
    { kernel_function_name: "block_softmax_float32", threadgroup_count: 256, threadgroup_thread_count: 64 }] })] });
  const cardHtml = graphView.describeElementHtml(graphModel, THEME, { kind: "node", position: 0 });
  assert.match(cardHtml, /Kernel launches/);
  assert.match(cardHtml, /4 × 32 threads/);
  assert.match(cardHtml, /⚠ 4 of 16 cores/);
  assert.match(cardHtml, />16 of 16 cores</);
});

// --- edge / boundary ---

test("should_show_at_most_six_launches_and_count_the_rest", () => {
  const manyLaunches = Array.from({ length: 9 }, () => ({ kernel_function_name: "k", threadgroup_count: 64, threadgroup_thread_count: 32 }));
  const graphModel = graphView.buildGraphModel({ job: { gpu: { core_count: 16 } }, nodes: [timedNode({ kernel_dispatches: manyLaunches })] });
  const cardHtml = graphView.describeElementHtml(graphModel, THEME, { kind: "node", position: 0 });
  assert.match(cardHtml, /and 3 more launches/);
});

test("should_leave_out_the_slice_bar_when_a_node_has_no_wall_time", () => {
  assert.doesNotMatch(describeNode([timedNode({ wall_us: 0 })]), /gv-slice-bar/);
});

test("should_explain_cost_legend_entries_for_nodes_run_alone", () => {
  const legendHtml = graphView.renderLegendHtml(THEME, "time",
    { shownClassifications: [], streamIndices: [0], isCostRunAlone: true });
  assert.match(legendHtml, /most expensive \(each node run alone\)/);
});

// --- negative ---

test("should_escape_a_launched_kernel_function_name", () => {
  const graphModel = graphView.buildGraphModel({ nodes: [timedNode({ kernel_dispatches: [
    { kernel_function_name: "<img src=x>", threadgroup_count: 4, threadgroup_thread_count: 32 }] })] });
  const cardHtml = graphView.describeElementHtml(graphModel, THEME, { kind: "node", position: 0 });
  assert.doesNotMatch(cardHtml, /<img/);
});

test("should_escape_markup_in_an_author_chosen_kernel_name", () => {
  const cardHtml = describeNode([timedNode({ op_name: "CustomKernel", kernel_name: "<img src=x onerror=alert(1)>" })]);
  assert.doesNotMatch(cardHtml, /<img/);
  assert.match(cardHtml, /&lt;img src=x onerror=alert\(1\)&gt;/);
});

test("should_escape_every_html_special_character", () => {
  assert.equal(graphView.escapeHtml("<a href=\"x\">&'</a>"), "&lt;a href=&quot;x&quot;&gt;&amp;&#39;&lt;/a&gt;");
});

test("should_lazily_expand_embedded_v1_node_details_and_escape_hostile_strings", () => {
  const embeddedDoc = {
    format: "embedded_v1",
    variant_name: "v",
    granularity: "per_node",
    gpu_core_count: 16,
    strings: ["Matmul", "compute", "float16", "<img src=x>"],
    stages: [],
    nodes: [
      [0, "n0", 0, -1, 0, 1024, [], [], 1, 20.0, 1, 18.0, [1, 4, 1, [3]]],
    ],
    node_details: [
      [[1, 512], 2, [25.0, 1.0, 2.0, 0.0, 1.0, 20.0, 1.0], [[3, 4, 32]]],
    ],
  };
  const graphModel = graphView.buildGraphModel(embeddedDoc);
  const cardHtml = graphView.describeElementHtml(graphModel, THEME, { kind: "node", position: 0 });
  assert.match(cardHtml, /\[1, 512\] float16/);
  assert.match(cardHtml, /gv-slice-bar/);
  assert.match(cardHtml, /⚠ 4 of 16 cores/);
  assert.doesNotMatch(cardHtml, /<img/);
});

test("should_note_omitted_hover_payloads_in_compact_embedded_report", () => {
  const compactDoc = {
    format: "embedded_v1",
    variant_name: "compact",
    granularity: "per_node",
    gpu_core_count: 16,
    hover_payloads_omitted: true,
    strings: ["Matmul", "compute"],
    stages: [],
    nodes: [
      [0, "n0", 0, -1, 0, 2048, [], [], 1, 15.0, 1, 12.0, [1, 4, 1, []]],
    ],
  };
  const graphModel = graphView.buildGraphModel(compactDoc);
  const cardHtml = graphView.describeElementHtml(graphModel, THEME, { kind: "node", position: 0 });
  assert.match(cardHtml, /Per-node hover details omitted \(compact report\)/);
  assert.doesNotMatch(cardHtml, /<td>shape<\/td>/);
});

test("should_describe_collapsed_slice_update_chain_with_expand_and_collapse_actions", () => {
  const nodes = [
    timedNode({ position: 0, label: "U0", op_name: "SliceUpdate", output_bytes: 4096, wall_us: 10, compute_us: 8, wait_on_host_us: 2 }),
    timedNode({ position: 1, label: "U1", op_name: "SliceUpdate", output_bytes: 4096, input_positions: [0], wall_us: 10, compute_us: 8, wait_on_host_us: 2 }),
    timedNode({ position: 2, label: "U2", op_name: "SliceUpdate", output_bytes: 4096, input_positions: [1], wall_us: 10, compute_us: 8, wait_on_host_us: 2 }),
    timedNode({ position: 3, label: "U3", op_name: "SliceUpdate", output_bytes: 4096, input_positions: [2], wall_us: 10, compute_us: 8, wait_on_host_us: 2 }),
  ];
  const graphModel = graphView.buildGraphModel({ nodes: nodes });
  const collapsedNode = graphView.buildNodeElements(graphModel, null)[0];
  const collapsedHtml = graphView.describeElementHtml(graphModel, THEME, collapsedNode.data);
  assert.match(collapsedHtml, /SerialSliceUpdateChain ×4/);
  assert.match(collapsedHtml, /U0…U3/);
  assert.match(collapsedHtml, /data-action="expand-chain" data-chain-head="0"/);
  assert.match(collapsedHtml, /<td>wall<\/td><td>40\.0 µs<\/td>/);

  graphModel.expandedChainHeads.add(0);
  graphView.buildNodeElements(graphModel, null);
  const memberHtml = graphView.describeElementHtml(graphModel, THEME, { kind: "node", position: 2 });
  assert.match(memberHtml, /data-action="collapse-chain" data-chain-head="0"/);
});
