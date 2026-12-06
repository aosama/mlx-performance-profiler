#include "node_work.h"

namespace mlx_perf {

std::string_view work_source_name(WorkSource work_source) {
  return work_source == WorkSource::caller_declared ? "caller_declared" : "inferred";
}

void add_node_work(NodeWork& total, const NodeWork& addend) {
  total.bytes_read += addend.bytes_read;
  total.bytes_written += addend.bytes_written;
  if (addend.is_arithmetic_counted) {
    total.is_arithmetic_counted = true;
    total.arithmetic_operations += addend.arithmetic_operations;
  }
  if (addend.work_source == WorkSource::caller_declared) {
    total.work_source = WorkSource::caller_declared;
  }
}

} // namespace mlx_perf
