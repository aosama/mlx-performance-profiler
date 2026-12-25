#include "wait_call_site.h"

#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace mlx_perf {
namespace {

constexpr int MAX_CAPTURED_STACK_FRAMES = 28;
constexpr std::size_t MAX_DISPLAY_SYMBOL_LENGTH = 112;

bool starts_with(const std::string& text, const char* prefix) {
  return text.rfind(prefix, 0) == 0;
}

bool contains_token(const std::string& text, const char* token) {
  return text.find(token) != std::string::npos;
}

bool is_profiler_or_driver_frame(const ResolvedStackFrame& frame) {
  const std::string& symbol = frame.symbol_name;
  const std::string& module = frame.module_basename;
  if (contains_token(symbol, "mlx_perf::") || starts_with(symbol, "mlx_perf_") ||
      contains_token(symbol, "wait_until_signaled_value_hook") ||
      contains_token(symbol, "wait_until_completed_hook") ||
      contains_token(symbol, "count_blocking_wait") ||
      contains_token(symbol, "capture_wait_caller_symbol")) {
    return true;
  }
  return starts_with(module, "libobjc") || starts_with(module, "Metal") ||
         starts_with(module, "IOGPU") || starts_with(module, "AGX") ||
         starts_with(module, "libcuda") || starts_with(module, "libcupti") ||
         starts_with(symbol, "-[") || starts_with(symbol, "+[") ||
         starts_with(symbol, "MTL::");
}

bool is_mlx_internal_eval_frame(const ResolvedStackFrame& frame) {
  const std::string& symbol = frame.symbol_name;
  return starts_with(symbol, "mlx::core::eval") ||
         starts_with(symbol, "mlx::core::async_eval") ||
         starts_with(symbol, "mlx::core::synchronize") ||
         starts_with(symbol, "mlx::core::gpu::") ||
         starts_with(symbol, "mlx::core::metal::") ||
         starts_with(symbol, "mlx::core::cu::") ||
         starts_with(symbol, "mlx::core::Event::") ||
         starts_with(symbol, "mlx::core::array::eval") ||
         starts_with(symbol, "mlx_array_eval") ||
         starts_with(symbol, "_mlx_");
}

std::string format_resolved_frame(const ResolvedStackFrame& frame) {
  if (!frame.symbol_name.empty()) {
    return frame.module_basename.empty()
               ? frame.symbol_name
               : frame.symbol_name + " (" + frame.module_basename + ")";
  }
  if (!frame.module_basename.empty()) {
    char offset_buffer[32];
    std::snprintf(offset_buffer, sizeof(offset_buffer), "+0x%lx", frame.symbol_offset_bytes);
    return frame.module_basename + offset_buffer;
  }
  return "";
}

ResolvedStackFrame resolve_program_counter(const void* program_counter) {
  static std::mutex cache_mutex;
  static std::unordered_map<const void*, ResolvedStackFrame> address_to_resolved_frame;
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto existing = address_to_resolved_frame.find(program_counter);
    if (existing != address_to_resolved_frame.end()) {
      return existing->second;
    }
  }
  ResolvedStackFrame resolved;
  Dl_info linker_info{};
  if (dladdr(program_counter, &linker_info) != 0) {
    if (linker_info.dli_fname != nullptr) {
      resolved.module_basename = extract_module_basename(linker_info.dli_fname);
    }
    if (linker_info.dli_sname != nullptr) {
      resolved.symbol_name = normalize_demangled_symbol(linker_info.dli_sname);
    } else if (linker_info.dli_fbase != nullptr) {
      resolved.symbol_offset_bytes = static_cast<unsigned long>(
          reinterpret_cast<std::uintptr_t>(program_counter) -
          reinterpret_cast<std::uintptr_t>(linker_info.dli_fbase));
    }
  }
  std::lock_guard<std::mutex> lock(cache_mutex);
  address_to_resolved_frame.emplace(program_counter, resolved);
  return resolved;
}

} // namespace

std::string extract_module_basename(const std::string& raw_module_path) {
  const std::size_t slash_position = raw_module_path.find_last_of("/\\");
  return slash_position == std::string::npos ? raw_module_path
                                             : raw_module_path.substr(slash_position + 1);
}

std::string normalize_demangled_symbol(const std::string& raw_symbol_name) {
  if (raw_symbol_name.empty()) {
    return "";
  }
  int demangle_status = 0;
  char* demangled_buffer =
      abi::__cxa_demangle(raw_symbol_name.c_str(), nullptr, nullptr, &demangle_status);
  std::string normalized =
      (demangle_status == 0 && demangled_buffer != nullptr) ? demangled_buffer : raw_symbol_name;
  std::free(demangled_buffer);
  if (normalized.size() > MAX_DISPLAY_SYMBOL_LENGTH) {
    normalized.resize(MAX_DISPLAY_SYMBOL_LENGTH - 3);
    normalized += "...";
  }
  return normalized;
}

std::string select_caller_symbol_from_frames(const std::vector<ResolvedStackFrame>& frames) {
  std::string fallback_mlx_entry;
  for (const ResolvedStackFrame& frame : frames) {
    if (frame.symbol_name.empty() && frame.module_basename.empty()) {
      continue;
    }
    if (is_profiler_or_driver_frame(frame)) {
      continue;
    }
    if (is_mlx_internal_eval_frame(frame)) {
      fallback_mlx_entry = format_resolved_frame(frame);
      continue;
    }
    // Skip C runtime entry frames if only stripped user frames preceded them.
    if (frame.symbol_name == "main" || frame.symbol_name == "start" ||
        starts_with(frame.symbol_name, "__libc_start")) {
      if (!fallback_mlx_entry.empty()) {
        return fallback_mlx_entry;
      }
    }
    return format_resolved_frame(frame);
  }
  return fallback_mlx_entry;
}

std::string capture_wait_caller_symbol() {
  void* frame_addresses[MAX_CAPTURED_STACK_FRAMES] = {};
  const int captured_count = backtrace(frame_addresses, MAX_CAPTURED_STACK_FRAMES);
  if (captured_count <= 1) {
    return "";
  }
  std::vector<ResolvedStackFrame> resolved_frames;
  resolved_frames.reserve(static_cast<std::size_t>(captured_count - 1));
  for (int frame_index = 1; frame_index < captured_count; ++frame_index) {
    resolved_frames.push_back(resolve_program_counter(frame_addresses[frame_index]));
  }
  return select_caller_symbol_from_frames(resolved_frames);
}

} // namespace mlx_perf
