#include "dispatch_recorder.h"

#include "metal_object_classes.h"
#include "objc_method_hooks.h"
#include "recording_slots.h"

#include "mlx/backend/metal/device.h"

#include <objc/runtime.h>

#include <map>
#include <mutex>
#include <string>
#include <unordered_map>

namespace mlx_perf {

struct DispatchRecordingScope::RecordingState {
  struct EncoderPipeline {
    std::string kernel_function_name;
    std::uint64_t max_threads_per_threadgroup = 0;
    std::uint64_t thread_execution_width = 0;
    std::uint64_t static_threadgroup_memory_bytes = 0;
    // Dynamic threadgroup memory by argument index, set after the pipeline.
    std::map<std::uint64_t, std::uint64_t> index_to_dynamic_memory_bytes;
  };
  std::vector<KernelDispatch> recorded_dispatches;
  std::unordered_map<const void*, EncoderPipeline> encoder_to_pipeline;
};

namespace {

using RecordingState = DispatchRecordingScope::RecordingState;

using DispatchSlots = RecordingSlots<RecordingState>;
using ActiveRecording = DispatchSlots::ActiveRecording;

using DispatchImp = void (*)(id, SEL, MTL::Size, MTL::Size);
using SetPipelineImp = void (*)(id, SEL, id);
using SetThreadgroupMemoryImp = void (*)(id, SEL, NS::UInteger, NS::UInteger);
using NewPipelineWithFunctionImp = id (*)(id, SEL, id, id*);
using NewPipelineWithFunctionOptionsImp = id (*)(id, SEL, id, NS::UInteger, id*, id*);
using NewPipelineWithDescriptorImp = id (*)(id, SEL, id, NS::UInteger, id*, id*);

DispatchImp original_dispatch_threadgroups = nullptr;
DispatchImp original_dispatch_threads = nullptr;
SetPipelineImp original_set_compute_pipeline_state = nullptr;
SetThreadgroupMemoryImp original_set_threadgroup_memory_length = nullptr;
NewPipelineWithFunctionImp original_new_pipeline_with_function = nullptr;
NewPipelineWithFunctionOptionsImp original_new_pipeline_with_function_options = nullptr;
NewPipelineWithDescriptorImp original_new_pipeline_with_descriptor = nullptr;

// Pipelines can be compiled on any thread and are cached by MLX for the
// process's life, so their names are kept process-wide, not per scope, and
// never erased. The address is the key: MLX never frees a cached pipeline,
// so an address names one pipeline for the whole process.
std::mutex pipeline_names_mutex;
std::unordered_map<const void*, std::string>& pipeline_to_function_name() {
  static std::unordered_map<const void*, std::string> pipeline_names;
  return pipeline_names;
}

std::string ns_string_to_utf8(const NS::String* ns_text) {
  if (ns_text == nullptr || ns_text->utf8String() == nullptr) {
    return std::string();
  }
  return ns_text->utf8String();
}

void store_pipeline_name(const void* pipeline_object, const std::string& resolved_name) {
  if (pipeline_object == nullptr || resolved_name.empty()) {
    return;
  }
  const std::lock_guard<std::mutex> names_lock(pipeline_names_mutex);
  pipeline_to_function_name()[pipeline_object] = resolved_name;
}

void remember_pipeline_name(id pipeline_object,
                            const MTL::Function* compiled_function,
                            const MTL::ComputePipelineDescriptor* descriptor = nullptr) {
  if (pipeline_object == nullptr) {
    return;
  }
  std::string resolved_name;
  if (compiled_function != nullptr) {
    resolved_name = ns_string_to_utf8(compiled_function->name());
    if (resolved_name.empty()) {
      resolved_name = ns_string_to_utf8(compiled_function->label());
    }
  }
  if (resolved_name.empty() && descriptor != nullptr) {
    resolved_name = ns_string_to_utf8(descriptor->label());
  }
  if (resolved_name.empty()) {
    const auto* pipeline = reinterpret_cast<const MTL::ComputePipelineState*>(pipeline_object);
    resolved_name = ns_string_to_utf8(pipeline->label());
  }
  store_pipeline_name(pipeline_object, resolved_name);
}

std::string assign_itemized_unnamed_pipeline_label(const void* pipeline_object,
                                                   const MTL::ComputePipelineState* pipeline) {
  const std::lock_guard<std::mutex> names_lock(pipeline_names_mutex);
  auto& names_map = pipeline_to_function_name();
  const auto existing_entry = names_map.find(pipeline_object);
  if (existing_entry != names_map.end()) {
    return existing_entry->second;
  }
  static std::size_t next_unnamed_pipeline_ordinal = 0;
  const std::string itemized_label =
      "(unnamed pipeline #" + std::to_string(++next_unnamed_pipeline_ordinal) +
      ", max_tg=" + std::to_string(pipeline->maxTotalThreadsPerThreadgroup()) +
      ", tg_mem=" + std::to_string(pipeline->staticThreadgroupMemoryLength()) + "B)";
  names_map[pipeline_object] = itemized_label;
  return itemized_label;
}

std::string find_or_resolve_pipeline_name(const void* pipeline_object,
                                          const MTL::ComputePipelineState* pipeline,
                                          const MTL::ComputeCommandEncoder* encoder) {
  {
    const std::lock_guard<std::mutex> names_lock(pipeline_names_mutex);
    const auto name_entry = pipeline_to_function_name().find(pipeline_object);
    if (name_entry != pipeline_to_function_name().end()) {
      return name_entry->second;
    }
  }
  if (pipeline != nullptr) {
    const std::string pipeline_label = ns_string_to_utf8(pipeline->label());
    if (!pipeline_label.empty()) {
      store_pipeline_name(pipeline_object, pipeline_label);
      return pipeline_label;
    }
  }
  if (encoder != nullptr) {
    const std::string encoder_label = ns_string_to_utf8(encoder->label());
    if (!encoder_label.empty()) {
      return encoder_label;
    }
  }
  // Pipelines compiled before install_dispatch_recorder() have no intercepted
  // MTLFunction name; itemize each distinct cached pipeline state by an
  // ordinal and its occupancy limits instead of collapsing unrelated kernels
  // into one "(unnamed pipeline)" bucket (#102).
  if (pipeline_object != nullptr && pipeline != nullptr) {
    return assign_itemized_unnamed_pipeline_label(pipeline_object, pipeline);
  }
  return std::string();
}

GridSize to_grid_size(const MTL::Size& metal_size) {
  return GridSize{metal_size.width, metal_size.height, metal_size.depth};
}

void record_dispatch(RecordingState& recording_state, id encoder, DispatchGridUnit grid_unit,
                     const MTL::Size& grid, const MTL::Size& threads_per_threadgroup) {
  KernelDispatch kernel_dispatch;
  kernel_dispatch.grid_unit = grid_unit;
  kernel_dispatch.grid = to_grid_size(grid);
  kernel_dispatch.threads_per_threadgroup = to_grid_size(threads_per_threadgroup);
  const auto pipeline_entry = recording_state.encoder_to_pipeline.find(encoder);
  if (pipeline_entry != recording_state.encoder_to_pipeline.end()) {
    const RecordingState::EncoderPipeline& encoder_pipeline = pipeline_entry->second;
    kernel_dispatch.kernel_function_name = encoder_pipeline.kernel_function_name;
    kernel_dispatch.max_threads_per_threadgroup = encoder_pipeline.max_threads_per_threadgroup;
    kernel_dispatch.thread_execution_width = encoder_pipeline.thread_execution_width;
    kernel_dispatch.threadgroup_memory_bytes = encoder_pipeline.static_threadgroup_memory_bytes;
    for (const auto& [argument_index, dynamic_bytes] : encoder_pipeline.index_to_dynamic_memory_bytes) {
      kernel_dispatch.threadgroup_memory_bytes += dynamic_bytes;
    }
  }
  recording_state.recorded_dispatches.push_back(std::move(kernel_dispatch));
}

void dispatch_threadgroups_hook(id encoder, SEL selector, MTL::Size grid, MTL::Size group) {
  original_dispatch_threadgroups(encoder, selector, grid, group);
  const ActiveRecording active_recording;
  if (active_recording.recording_state() != nullptr) {
    record_dispatch(*active_recording.recording_state(), encoder, DispatchGridUnit::threadgroups, grid, group);
  }
}

void dispatch_threads_hook(id encoder, SEL selector, MTL::Size grid, MTL::Size group) {
  original_dispatch_threads(encoder, selector, grid, group);
  const ActiveRecording active_recording;
  if (active_recording.recording_state() != nullptr) {
    record_dispatch(*active_recording.recording_state(), encoder, DispatchGridUnit::threads, grid, group);
  }
}

// A new pipeline also clears dynamic threadgroup memory: Metal keeps lengths
// set for an earlier kernel, but MLX sets them after the pipeline for the
// kernel that needs them, so only those count toward this kernel.
void set_compute_pipeline_state_hook(id encoder, SEL selector, id pipeline_object) {
  original_set_compute_pipeline_state(encoder, selector, pipeline_object);
  const ActiveRecording active_recording;
  if (active_recording.recording_state() == nullptr || pipeline_object == nullptr) {
    return;
  }
  const auto* pipeline = reinterpret_cast<MTL::ComputePipelineState*>(pipeline_object);
  const auto* compute_encoder = reinterpret_cast<const MTL::ComputeCommandEncoder*>(encoder);
  RecordingState::EncoderPipeline encoder_pipeline;
  encoder_pipeline.kernel_function_name =
      find_or_resolve_pipeline_name(pipeline_object, pipeline, compute_encoder);
  encoder_pipeline.max_threads_per_threadgroup = pipeline->maxTotalThreadsPerThreadgroup();
  encoder_pipeline.thread_execution_width = pipeline->threadExecutionWidth();
  encoder_pipeline.static_threadgroup_memory_bytes = pipeline->staticThreadgroupMemoryLength();
  active_recording.recording_state()->encoder_to_pipeline[encoder] = std::move(encoder_pipeline);
}

void set_threadgroup_memory_length_hook(id encoder, SEL selector, NS::UInteger length_bytes,
                                        NS::UInteger argument_index) {
  original_set_threadgroup_memory_length(encoder, selector, length_bytes, argument_index);
  const ActiveRecording active_recording;
  if (active_recording.recording_state() != nullptr) {
    active_recording.recording_state()->encoder_to_pipeline[encoder]
        .index_to_dynamic_memory_bytes[argument_index] = length_bytes;
  }
}

// Pipeline creation is rare (MLX caches every pipeline), so naming is
// always on, whether or not a scope is open.
id new_pipeline_with_function_hook(id device, SEL selector, id function_object, id* error_out) {
  const id pipeline_object = original_new_pipeline_with_function(device, selector, function_object, error_out);
  remember_pipeline_name(pipeline_object, reinterpret_cast<const MTL::Function*>(function_object));
  return pipeline_object;
}

id new_pipeline_with_function_options_hook(id device, SEL selector, id function_object,
                                           NS::UInteger options, id* reflection_out, id* error_out) {
  const id pipeline_object = original_new_pipeline_with_function_options(
      device, selector, function_object, options, reflection_out, error_out);
  remember_pipeline_name(pipeline_object, reinterpret_cast<const MTL::Function*>(function_object));
  return pipeline_object;
}

id new_pipeline_with_descriptor_hook(id device, SEL selector, id descriptor_object, NS::UInteger options,
                                     id* reflection_out, id* error_out) {
  const id pipeline_object = original_new_pipeline_with_descriptor(
      device, selector, descriptor_object, options, reflection_out, error_out);
  const auto* descriptor = reinterpret_cast<MTL::ComputePipelineDescriptor*>(descriptor_object);
  remember_pipeline_name(
      pipeline_object, descriptor == nullptr ? nullptr : descriptor->computeFunction(), descriptor);
  return pipeline_object;
}

bool install_hooks() {
  const MetalObjectClasses& metal_object_classes = find_metal_object_classes();
  const Class encoder_class = metal_object_classes.compute_encoder_class;
  const Class device_class = metal_object_classes.device_class;
  if (encoder_class == nullptr || device_class == nullptr) {
    return false;
  }
  bool is_installed = replace_method(encoder_class, "dispatchThreadgroups:threadsPerThreadgroup:",
                                     reinterpret_cast<IMP>(dispatch_threadgroups_hook),
                                     original_dispatch_threadgroups);
  is_installed &= replace_method(encoder_class, "dispatchThreads:threadsPerThreadgroup:",
                                 reinterpret_cast<IMP>(dispatch_threads_hook), original_dispatch_threads);
  is_installed &= replace_method(encoder_class, "setComputePipelineState:",
                                 reinterpret_cast<IMP>(set_compute_pipeline_state_hook),
                                 original_set_compute_pipeline_state);
  is_installed &= replace_method(encoder_class, "setThreadgroupMemoryLength:atIndex:",
                                 reinterpret_cast<IMP>(set_threadgroup_memory_length_hook),
                                 original_set_threadgroup_memory_length);
  // Naming is a bonus: without these hooks launches still record, unnamed.
  replace_method(device_class, "newComputePipelineStateWithFunction:error:",
                 reinterpret_cast<IMP>(new_pipeline_with_function_hook), original_new_pipeline_with_function);
  replace_method(device_class, "newComputePipelineStateWithFunction:options:reflection:error:",
                 reinterpret_cast<IMP>(new_pipeline_with_function_options_hook),
                 original_new_pipeline_with_function_options);
  replace_method(device_class, "newComputePipelineStateWithDescriptor:options:reflection:error:",
                 reinterpret_cast<IMP>(new_pipeline_with_descriptor_hook),
                 original_new_pipeline_with_descriptor);
  return is_installed;
}

} // namespace

bool install_dispatch_recorder() {
  static const bool is_installed = install_hooks();
  return is_installed;
}

std::string latest_recorded_dispatch_kernel_name() {
  const ActiveRecording active_recording;
  if (active_recording.recording_state() == nullptr ||
      active_recording.recording_state()->recorded_dispatches.empty()) {
    return std::string();
  }
  return active_recording.recording_state()->recorded_dispatches.back().kernel_function_name;
}

std::size_t active_recorded_dispatch_count() {
  const ActiveRecording active_recording;
  if (active_recording.recording_state() == nullptr) {
    return 0;
  }
  return active_recording.recording_state()->recorded_dispatches.size();
}

DispatchRecordingScope::DispatchRecordingScope(RecordingReach recording_reach)
    : recording_state_(std::make_unique<RecordingState>()), recording_reach_(recording_reach) {
  enclosing_recording_state_ = DispatchSlots::swap_open_recording(recording_reach_, recording_state_.get());
}

DispatchRecordingScope::~DispatchRecordingScope() {
  DispatchSlots::swap_open_recording(recording_reach_, enclosing_recording_state_);
}

// Paused while the list is taken, so a process-wide hook on another thread
// cannot write into it at the same moment.
std::vector<KernelDispatch> DispatchRecordingScope::take_recorded_dispatches() {
  DispatchSlots::swap_open_recording(recording_reach_, nullptr);
  std::vector<KernelDispatch> recorded_dispatches = std::move(recording_state_->recorded_dispatches);
  recording_state_->recorded_dispatches.clear();
  DispatchSlots::swap_open_recording(recording_reach_, recording_state_.get());
  return recorded_dispatches;
}

} // namespace mlx_perf
