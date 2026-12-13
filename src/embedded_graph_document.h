#pragma once

// Embedded graph document packaging: one concern only — transform a
// measurement document into the compact, lazy-expanded store embedded inside a
// single-file HTML report (#100). The on-disk measurement file stays unchanged;
// this only trims non-graph sections, interns repeated names, and separates
// per-node hover payloads so large graphs stay small and offline.

#include "json_value.h"

#include <string>

namespace mlx_perf {

struct EmbeddedGraphOptions {
  // When true, drop the per-node hover payload store (shapes, six-slice
  // breakdowns, kernel launch lists) while keeping the graph skeleton, stages,
  // and occupancy warnings for compact archival reports.
  bool drop_node_hover_payloads = false;
};

// Packages a measurement document into the `embedded_v1`
// representation consumed by src/graph_view/graph_view_model.js.
JsonValue package_embedded_graph_document(const JsonValue& measurement_document,
                                          const EmbeddedGraphOptions& options = {});

// Convenience helper: package and serialise without indentation.
std::string write_embedded_graph_document(const JsonValue& measurement_document,
                                          const EmbeddedGraphOptions& options = {});

} // namespace mlx_perf
