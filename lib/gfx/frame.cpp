#include "frame.hpp"

#include "depth_peek.hpp"
#include "pipeline_cache.hpp"
#include "recording.hpp"
#include "render_worker.hpp"
#include "resource_cache.hpp"
#include "tex_copy_conv.hpp"
#include "tex_palette_conv.hpp"
#include "texture_replacement.hpp"
#include "../gx/fifo.hpp"
#include "../gx/gx.hpp"
#ifdef AURORA_ENABLE_RMLUI
#include "../rmlui/pipeline.hpp"
#endif
#include "../webgpu/gpu.hpp"
#include "../webgpu/gpu_prof.hpp"
#include "../webgpu/gpu_timing.hpp"

#include <aurora/tuning.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tracy/Tracy.hpp>
#include <magic_enum.hpp>

#if defined(AURORA_GFX_DEKO3D)
// aleks2 (deko3d P1, after SwitchWaker patch 0014): with the deko3d renderer the staging slots are deko3d
// memory the FIFO thread writes and the GPU reads in place (lib/deko/dk_encode.cpp), always "mapped"
// and ready once the GPU has finished their frame; three of them (one more than the frame slots), not
// five; the shared WebGPU buffers shrink to 64 KiB (only the Null device's bind groups use them).
#include "dk_encode.hpp"
#include "dk_gfx.hpp"
#include "dk_modgfx.hpp"
#include "dk_runtime.hpp"
#endif

namespace aurora::gfx {
// aleks2 (deko3d P1): frames and draw commands encoded, for the render worker's CPU per draw
std::atomic<uint64_t> g_encodedFrames{0};
std::atomic<uint64_t> g_encodedDraws{0};
using namespace detail;
using webgpu::g_device;
using webgpu::g_instance;
using webgpu::g_queue;

namespace {
constexpr Module Log{"aurora::gfx"};

Resources g_resources;

enum class BufferMapState {
  Unmapped,
  Mapping,
  Mapped,
};

std::array<wgpu::Buffer, StagingBufferCount> g_stagingBuffers;
std::array<std::atomic<BufferMapState>, StagingBufferCount> g_mappingStates;
#if defined(AURORA_GFX_DEKO3D)
constexpr size_t DekoStagingCount = FrameSlotCount + 1;
std::array<dk::StagingMemory, StagingBufferCount> g_dkStaging;
#endif
// aleks2 (720p60 step 2): atomic, since with end_frame_mode async the FIFO worker advances it while game-thread
// code (the mods' gfx service) reads current_frame(). Relaxed: a reader gets this frame or the one before.
std::atomic<uint32_t> g_frameIndex{UINT32_MAX};

std::array<FramePacket, FrameSlotCount> g_framePackets;
uint64_t g_nextFrameId = 1;
render_worker::FrameSlotPool g_frameSlots{FrameSlotCount};
render_worker::FrameSlotPool g_stagingSlots{StagingBufferCount};

struct RuntimeDrawType {
  std::string label;
  DrawCallback draw = nullptr;
  void* userdata = nullptr;
  uint32_t generation = 1;
};

struct RuntimeEncoderTaskType {
  std::string label;
  EncoderTaskCallback callback = nullptr;
  void* userdata = nullptr;
  EncoderTaskCompletionCallback afterSubmit = nullptr;
  uint32_t generation = 1;
};

constexpr uint32_t draw_type_index(DrawTypeId id) { return static_cast<uint32_t>(id & 0xFFFFFFFFu); }
constexpr uint32_t draw_type_generation(DrawTypeId id) { return static_cast<uint32_t>(id >> 32); }
constexpr DrawTypeId make_draw_type_id(uint32_t index, uint32_t generation) {
  return static_cast<DrawTypeId>(generation) << 32 | index;
}

std::vector<RuntimeDrawType> g_runtimeDrawTypes;
std::vector<uint32_t> g_freeDrawTypeSlots;
std::vector<RuntimeEncoderTaskType> g_runtimeEncoderTaskTypes;
std::vector<uint32_t> g_freeEncoderTaskTypeSlots;
std::mutex g_runtimeTypeMutex;

// Requires g_runtimeTypeMutex held.
const RuntimeDrawType* find_runtime_draw_type_locked(DrawTypeId id) {
  const auto idx = draw_type_index(id);
  if (id == InvalidDrawType || idx >= g_runtimeDrawTypes.size()) {
    return nullptr;
  }
  const auto& slot = g_runtimeDrawTypes[idx];
  if (slot.generation != draw_type_generation(id) || slot.draw == nullptr) {
    return nullptr;
  }
  return &slot;
}

// Requires g_runtimeTypeMutex held.
const RuntimeEncoderTaskType* find_runtime_encoder_task_type_locked(EncoderTaskId id) {
  const auto idx = draw_type_index(id);
  if (id == InvalidEncoderTask || idx >= g_runtimeEncoderTaskTypes.size()) {
    return nullptr;
  }
  const auto& slot = g_runtimeEncoderTaskTypes[idx];
  if (slot.generation != draw_type_generation(id) || slot.callback == nullptr) {
    return nullptr;
  }
  return &slot;
}

using PresentClock = std::chrono::steady_clock;
constexpr auto PresentFpsWindow = std::chrono::seconds{1};
std::mutex g_presentStatsMutex;
std::deque<PresentClock::time_point> g_presentTimes;
std::atomic_bool g_processEventsQueued = false;
std::atomic_int64_t g_lastPresentNs = 0;
std::atomic_int64_t g_presentPeriodNs = 0;
std::atomic_int64_t g_cpuFrameTimeNs = 0;
PresentClock::time_point g_cpuFrameStart;
constexpr auto FrameStartSafetyMargin = std::chrono::milliseconds{2};
constexpr auto MaxPacingSample = std::chrono::milliseconds{250};
constexpr uint32_t PacingEmaWeight = 8;

int64_t timestamp_ns(PresentClock::time_point time) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

int64_t duration_ns(PresentClock::duration duration) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
}

void update_ema(std::atomic_int64_t& value, int64_t sample) {
  if (sample <= 0 || sample > duration_ns(MaxPacingSample)) {
    return;
  }

  int64_t current = value.load(std::memory_order_acquire);
  while (true) {
    const int64_t next = current == 0 ? sample : current + (sample - current) / static_cast<int64_t>(PacingEmaWeight);
    if (value.compare_exchange_weak(current, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return;
    }
  }
}

void prune_present_times(PresentClock::time_point now) {
  while (!g_presentTimes.empty() && g_presentTimes.front() + PresentFpsWindow < now) {
    g_presentTimes.pop_front();
  }
}

void process_events() {
  ZoneScopedN("ProcessEvents");
  if (g_instance) {
    g_instance.ProcessEvents();
  }
#ifdef AURORA_GFX_DEKO3D
  if (dk::active()) {
    dk::modgfx_process_events();  // v1.1: mods' MapAsync callbacks (dk_modgfx.cpp)
  }
#endif
}

void enqueue_process_events() {
  if (render_worker::is_worker_thread()) {
    process_events();
    return;
  }

  bool expected = false;
  if (!g_processEventsQueued.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
    return;
  }

  render_worker::enqueue_work([] {
    process_events();
    g_processEventsQueued.store(false, std::memory_order_release);
  });
}

void wait_for_gpu_progress(std::chrono::nanoseconds sleepDuration) {
  if (render_worker::is_idle()) {
    enqueue_process_events();
  }
  std::this_thread::sleep_for(sleepDuration);
}

void pace_frame_start() {
  ZoneScopedN("Frame start pacing");
  if (g_frameSlots.free_count() == FrameSlotCount) {
    return;
  }

  const int64_t lastPresentNs = g_lastPresentNs.load(std::memory_order_acquire);
  const int64_t presentPeriodNs = g_presentPeriodNs.load(std::memory_order_acquire);
  const int64_t cpuFrameTimeNs = g_cpuFrameTimeNs.load(std::memory_order_acquire);
  if (lastPresentNs == 0 || presentPeriodNs == 0 || cpuFrameTimeNs == 0) {
    return;
  }

  const int64_t safetyMarginNs = duration_ns(FrameStartSafetyMargin);
  const int64_t targetStartNs = lastPresentNs + presentPeriodNs - cpuFrameTimeNs - safetyMarginNs;
  int64_t nowNs = timestamp_ns(PresentClock::now());
  if (targetStartNs <= nowNs) {
    return;
  }

  const double initialWaitMs = static_cast<double>(targetStartNs - nowNs) / 1'000'000.0;
  TracyPlot("aurora: frameStartPaceWaitMs", initialWaitMs);
  while (nowNs < targetStartNs) {
    const int64_t remainingNs = targetStartNs - nowNs;
    const auto sleepDuration =
        remainingNs > 1'000'000 ? std::chrono::milliseconds{1} : std::chrono::nanoseconds{remainingNs};
    wait_for_gpu_progress(sleepDuration);
    nowNs = timestamp_ns(PresentClock::now());
  }
}

void map_staging_buffer(size_t slot, bool releaseSlotOnCompletion = false) {
#if defined(AURORA_GFX_DEKO3D)
  if (dk::active()) {
    // deko3d memory is always mapped; wait_for_staging_buffer waits for the GPU instead
    g_mappingStates[slot].store(BufferMapState::Mapped, std::memory_order_release);
    if (releaseSlotOnCompletion) {
      g_stagingSlots.release(slot);
    }
    return;
  }
#endif
  auto expected = BufferMapState::Unmapped;
  if (!g_mappingStates[slot].compare_exchange_strong(expected, BufferMapState::Mapping, std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
    return;
  }

  g_stagingBuffers[slot].MapAsync(
      wgpu::MapMode::Write, 0, StagingBufferSize, wgpu::CallbackMode::AllowSpontaneous,
      [slot, releaseSlotOnCompletion](wgpu::MapAsyncStatus status, wgpu::StringView message) {
        if (status == wgpu::MapAsyncStatus::CallbackCancelled || status == wgpu::MapAsyncStatus::Aborted) {
          Log.warn("Buffer mapping {}: {}", magic_enum::enum_name(status), message);
          g_mappingStates[slot].store(BufferMapState::Unmapped, std::memory_order_release);
          if (releaseSlotOnCompletion) {
            g_stagingSlots.release(slot);
          }
          return;
        }
        AURORA_ASSERT(status == wgpu::MapAsyncStatus::Success, "Buffer mapping failed: {} {}",
                      magic_enum::enum_name(status), message);
        g_mappingStates[slot].store(BufferMapState::Mapped, std::memory_order_release);
        if (releaseSlotOnCompletion) {
          g_stagingSlots.release(slot);
        }
      });
}
} // namespace

namespace detail {

Resources& resources() noexcept { return g_resources; }

const wgpu::Buffer& staging_buffer(size_t slot) { return g_stagingBuffers[slot]; }

std::optional<RegisteredDrawType> find_runtime_draw_type(DrawTypeId id) {
  std::lock_guard lock{g_runtimeTypeMutex};
  const auto* slot = find_runtime_draw_type_locked(id);
  if (slot == nullptr) {
    return std::nullopt;
  }
  return RegisteredDrawType{.draw = slot->draw, .userdata = slot->userdata};
}

std::optional<RegisteredEncoderTaskType> find_runtime_encoder_task_type(EncoderTaskId id) {
  std::lock_guard lock{g_runtimeTypeMutex};
  const auto* slot = find_runtime_encoder_task_type_locked(id);
  if (slot == nullptr) {
    return std::nullopt;
  }
  return RegisteredEncoderTaskType{
      .callback = slot->callback,
      .userdata = slot->userdata,
      .afterSubmit = slot->afterSubmit,
  };
}

} // namespace detail

wgpu::Device device() noexcept { return g_device; }

wgpu::Queue queue() noexcept { return g_queue; }

wgpu::TextureFormat color_format() noexcept { return webgpu::g_graphicsConfig.surfaceConfiguration.format; }

wgpu::TextureFormat depth_format() noexcept { return webgpu::g_graphicsConfig.depthFormat; }

uint32_t sample_count() noexcept { return webgpu::g_graphicsConfig.msaaSamples; }

RenderTargetLayout scene_render_target_layout() noexcept {
  RenderTargetLayout layout{
      .colorAttachmentCount = 1,
      .colorAttachments = {{{
          .semantic = ColorAttachmentSemantic::SceneColor,
          .format = webgpu::g_frameBuffer.format,
          .width = webgpu::g_frameBuffer.size.width,
          .height = webgpu::g_frameBuffer.size.height,
      }}},
      .depthStencilFormat = webgpu::g_graphicsConfig.depthFormat,
      .sampleCount = webgpu::g_graphicsConfig.msaaSamples,
  };
  if (webgpu::g_graphicsConfig.normalBuffer) {
    layout.colorAttachments[layout.colorAttachmentCount++] = {
        .semantic = ColorAttachmentSemantic::Normal,
        .format = webgpu::g_normalBuffer.format,
        .width = webgpu::g_normalBuffer.size.width,
        .height = webgpu::g_normalBuffer.size.height,
    };
  }
  finalize_render_target_layout(layout);
  return layout;
}

bool uses_reversed_z() noexcept { return gx::UseReversedZ; }

DrawTypeId register_draw_type(const DrawTypeDescriptor& desc) {
  if (desc.draw == nullptr) {
    Log.warn("register_draw_type: draw callback is null");
    return InvalidDrawType;
  }

  std::lock_guard lock{g_runtimeTypeMutex};
  uint32_t idx;
  if (!g_freeDrawTypeSlots.empty()) {
    idx = g_freeDrawTypeSlots.back();
    g_freeDrawTypeSlots.pop_back();
  } else {
    idx = static_cast<uint32_t>(g_runtimeDrawTypes.size());
    g_runtimeDrawTypes.emplace_back();
  }
  auto& slot = g_runtimeDrawTypes[idx];
  slot.label = desc.label != nullptr ? desc.label : "";
  slot.draw = desc.draw;
  slot.userdata = desc.userdata;
  return make_draw_type_id(idx, slot.generation);
}

void unregister_draw_type(DrawTypeId type) noexcept {
  std::lock_guard lock{g_runtimeTypeMutex};
  if (find_runtime_draw_type_locked(type) == nullptr) {
    return;
  }
  const auto idx = draw_type_index(type);
  auto& slot = g_runtimeDrawTypes[idx];
  slot.label.clear();
  slot.draw = nullptr;
  slot.userdata = nullptr;
  ++slot.generation;
  g_freeDrawTypeSlots.push_back(idx);
}

EncoderTaskId register_encoder_task_type(const EncoderTaskDescriptor& desc) {
  if (desc.callback == nullptr) {
    Log.warn("register_encoder_task_type: callback is null");
    return InvalidEncoderTask;
  }

  std::lock_guard lock{g_runtimeTypeMutex};
  uint32_t idx;
  if (!g_freeEncoderTaskTypeSlots.empty()) {
    idx = g_freeEncoderTaskTypeSlots.back();
    g_freeEncoderTaskTypeSlots.pop_back();
  } else {
    idx = static_cast<uint32_t>(g_runtimeEncoderTaskTypes.size());
    g_runtimeEncoderTaskTypes.emplace_back();
  }
  auto& slot = g_runtimeEncoderTaskTypes[idx];
  slot.label = desc.label != nullptr ? desc.label : "";
  slot.callback = desc.callback;
  slot.userdata = desc.userdata;
  slot.afterSubmit = desc.afterSubmit;
  return make_draw_type_id(idx, slot.generation);
}

void unregister_encoder_task_type(EncoderTaskId type) noexcept {
  std::lock_guard lock{g_runtimeTypeMutex};
  if (find_runtime_encoder_task_type_locked(type) == nullptr) {
    return;
  }
  const auto idx = draw_type_index(type);
  auto& slot = g_runtimeEncoderTaskTypes[idx];
  slot.label.clear();
  slot.callback = nullptr;
  slot.userdata = nullptr;
  slot.afterSubmit = nullptr;
  ++slot.generation;
  g_freeEncoderTaskTypeSlots.push_back(idx);
}

void initialize() {
  g_frameIndex.store(0, std::memory_order_relaxed);
  g_processEventsQueued.store(false, std::memory_order_release);
  g_lastPresentNs.store(0, std::memory_order_release);
  g_presentPeriodNs.store(0, std::memory_order_release);
  g_cpuFrameTimeNs.store(0, std::memory_order_release);
  g_cpuFrameStart = {};
  {
    std::lock_guard lock{g_presentStatsMutex};
    g_presentTimes.clear();
  }
  render_worker::initialize();
  // This appears to take a while and blocks the render thread for periods of time
  // render_worker::set_event_pump([] {
  //   if (g_instance) {
  //     g_instance.ProcessEvents();
  //   }
  // });
  depth_peek::initialize();
  tex_copy_conv::initialize();
  tex_palette_conv::initialize();

  // For uniform & storage buffer offset alignments
  g_device.GetLimits(&g_resources.limits);

  const auto createBuffer = [](wgpu::Buffer& out, wgpu::BufferUsage usage, uint64_t size, const char* label) {
    if (size <= 0) {
      return;
    }
    const wgpu::BufferDescriptor descriptor{
        .label = label,
        .usage = usage,
        .size = size,
    };
    out = g_device.CreateBuffer(&descriptor);
  };
  bool dekoStaging = false;
#if defined(AURORA_GFX_DEKO3D)
  if (dk::active()) {
    dekoStaging = true;
    constexpr uint64_t NullBufferSize = 64 * 1024;
    createBuffer(g_resources.uniformBuffer, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, NullBufferSize,
                 "Shared Uniform Buffer");
    createBuffer(g_resources.vertexBuffer,
                 wgpu::BufferUsage::Storage | wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, NullBufferSize,
                 "Shared Vertex Buffer");
    createBuffer(g_resources.indexBuffer, wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst, NullBufferSize,
                 "Shared Index Buffer");
    createBuffer(g_resources.storageBuffer, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst, NullBufferSize,
                 "Shared Storage Buffer");
    // slots DekoStagingCount.. stay taken for the whole run: the FIFO thread records one frame while
    // the GPU reads the two before it
    for (size_t i = 0; i < StagingBufferCount; ++i) {
      (void)g_stagingSlots.acquire();
    }
    for (size_t i = 0; i < DekoStagingCount; ++i) {
      g_dkStaging[i] = dk::staging_create(i, StagingBufferSize);
      g_stagingSlots.release(i);
    }
    dk::present_init();
  }
#endif
  if (!dekoStaging) {
    createBuffer(g_resources.uniformBuffer, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst,
                 UniformBufferSize, "Shared Uniform Buffer");
    createBuffer(g_resources.vertexBuffer,
                 wgpu::BufferUsage::Storage | wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst,
                 VertexBufferSize, "Shared Vertex Buffer");
    createBuffer(g_resources.indexBuffer, wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst, IndexBufferSize,
                 "Shared Index Buffer");
    createBuffer(g_resources.storageBuffer, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst,
                 StorageBufferSize, "Shared Storage Buffer");
    for (size_t i = 0; i < g_stagingBuffers.size(); ++i) {
      const auto label = fmt::format("Staging Buffer {}", i);
      createBuffer(g_stagingBuffers[i], wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::CopySrc, StagingBufferSize,
                   label.c_str());
    }
  }
  for (auto& state : g_mappingStates) {
    state.store(BufferMapState::Unmapped, std::memory_order_release);
  }
  for (size_t slot = 0; slot < g_stagingBuffers.size(); ++slot) {
    map_staging_buffer(slot);
  }

  {
    constexpr std::array layoutEntries{
        // Vertex data buffer
        wgpu::BindGroupLayoutEntry{
            .binding = 0,
            .visibility = wgpu::ShaderStage::Vertex,
            .buffer =
                wgpu::BufferBindingLayout{
                    .type = wgpu::BufferBindingType::ReadOnlyStorage,
                },
        },
        // Storage data buffer
        wgpu::BindGroupLayoutEntry{
            .binding = 1,
            .visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment,
            .buffer =
                wgpu::BufferBindingLayout{
                    .type = wgpu::BufferBindingType::ReadOnlyStorage,
                },
        },
    };
    const wgpu::BindGroupLayoutDescriptor layoutDesc{
        .label = "Static bind group layout",
        .entryCount = layoutEntries.size(),
        .entries = layoutEntries.data(),
    };
    g_resources.staticBindGroupLayout = g_device.CreateBindGroupLayout(&layoutDesc);
    const std::array entries{
        wgpu::BindGroupEntry{
            .binding = 0,
            .buffer = g_resources.vertexBuffer,
        },
        wgpu::BindGroupEntry{
            .binding = 1,
            .buffer = g_resources.storageBuffer,
        },
    };
    const wgpu::BindGroupDescriptor bindGroupDescriptor{
        .label = "Static bind group",
        .layout = g_resources.staticBindGroupLayout,
        .entryCount = entries.size(),
        .entries = entries.data(),
    };
    g_resources.staticBindGroup = g_device.CreateBindGroup(&bindGroupDescriptor);
  }

  {
    constexpr std::array layoutEntries{
        // Uniform buffer (dynamic offset)
        wgpu::BindGroupLayoutEntry{
            .binding = 0,
            .visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment,
            .buffer =
                wgpu::BufferBindingLayout{
                    .type = wgpu::BufferBindingType::Uniform,
                    .hasDynamicOffset = true,
                },
        },
    };
    const wgpu::BindGroupLayoutDescriptor layoutDesc{
        .label = "Uniform bind group layout",
        .entryCount = layoutEntries.size(),
        .entries = layoutEntries.data(),
    };
    g_resources.uniformBindGroupLayout = g_device.CreateBindGroupLayout(&layoutDesc);
    const std::array entries{
        wgpu::BindGroupEntry{
            .binding = 0,
            .buffer = g_resources.uniformBuffer,
            .size = gx::MaxUniformSize,
        },
    };
    const wgpu::BindGroupDescriptor bindGroupDescriptor{
        .label = "Uniform bind group",
        .layout = g_resources.uniformBindGroupLayout,
        .entryCount = entries.size(),
        .entries = entries.data(),
    };
    g_resources.uniformBindGroup = g_device.CreateBindGroup(&bindGroupDescriptor);
  }

  gx::initialize();
#ifdef AURORA_ENABLE_RMLUI
  rmlui::initialize_pipeline();
#endif
  initialize_pipeline_cache();
}

void shutdown() {
  render_worker::synchronize();
  render_worker::shutdown();
  g_processEventsQueued.store(false, std::memory_order_release);
  g_lastPresentNs.store(0, std::memory_order_release);
  g_presentPeriodNs.store(0, std::memory_order_release);
  g_cpuFrameTimeNs.store(0, std::memory_order_release);
  g_cpuFrameStart = {};
  {
    std::lock_guard lock{g_presentStatsMutex};
    g_presentTimes.clear();
  }
  shutdown_pipeline_cache();
  depth_peek::shutdown();
  tex_copy_conv::shutdown();
  tex_palette_conv::shutdown();
  texture_replacement::shutdown();
  gx::shutdown();
#ifdef AURORA_ENABLE_RMLUI
  rmlui::shutdown_pipeline();
#endif

  shutdown_resource_cache();
  {
    std::lock_guard lock{g_runtimeTypeMutex};
    g_runtimeDrawTypes.clear();
    g_freeDrawTypeSlots.clear();
    g_runtimeEncoderTaskTypes.clear();
    g_freeEncoderTaskTypeSlots.clear();
  }
  g_resources.vertexBuffer = {};
  g_resources.uniformBuffer = {};
  g_resources.indexBuffer = {};
  g_resources.storageBuffer = {};
  g_stagingBuffers.fill({});
  for (auto& packet : g_framePackets) {
    packet = {};
  }
  shutdown_recording();
  g_resources.staticBindGroup = {};
  g_resources.staticBindGroupLayout = {};
  g_resources.uniformBindGroup = {};
  g_resources.uniformBindGroupLayout = {};
  g_frameIndex.store(UINT32_MAX, std::memory_order_relaxed);
  g_frameSlots.reset();
  g_stagingSlots.reset();
  for (auto& state : g_mappingStates) {
    state.store(BufferMapState::Unmapped, std::memory_order_release);
  }
}

// gpuWaited: set when deko3d had to wait for the GPU here. Its slots are marked Mapped at once
// (map_staging_buffer), so the caller's map-state check alone never sees this wait.
bool wait_for_staging_buffer(size_t slot, bool& gpuWaited) {
  ZoneScopedN("Wait for buffer map");
#if defined(AURORA_GFX_DEKO3D)
  if (dk::active()) {
    // the GPU finished the last frame that read the slot (deko3d's "map")
    while (!dk::staging_ready(slot)) {
      gpuWaited = true;
      wait_for_gpu_progress(std::chrono::microseconds{200});
    }
    return true;
  }
#endif
  map_staging_buffer(slot);
  while (true) {
    const auto mappingState = g_mappingStates[slot].load(std::memory_order_acquire);
    if (mappingState == BufferMapState::Mapped) {
      return true;
    }
    if (mappingState == BufferMapState::Unmapped) {
      return false;
    }
    wait_for_gpu_progress(std::chrono::milliseconds{1});
  }
}

namespace {
// aleks2 (H35): waits in begin_frame, game thread only (single writer, relaxed).
struct WaitCounter {
  std::atomic<uint64_t> acquires{0};
  std::atomic<uint64_t> waits{0};
  std::atomic<uint64_t> waitNs{0};

  void record(PresentClock::duration waited, bool hadToWait) noexcept {
    constexpr auto r = std::memory_order_relaxed;
    acquires.store(acquires.load(r) + 1, r);
    if (hadToWait) {
      waits.store(waits.load(r) + 1, r);
      waitNs.store(waitNs.load(r) +
                       static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count()),
                   r);
    }
  }
};
WaitCounter g_frameSlotWaits;
WaitCounter g_stagingWaits;
// aleks2 (720p60 step 2): the part of the two above waited on the FIFO worker (begin_frame(true)), and those frames.
WaitCounter g_frameSlotWaitsWorker;
WaitCounter g_stagingWaitsWorker;
std::atomic<uint64_t> g_asyncFrames{0};
bool g_beginOnWorker = false;  // set by begin_frame for the two acquires below; begin_frame never runs on two threads
} // namespace

size_t acquire_frame_slot() {
  ZoneScopedN("Acquire frame slot");
  const auto waitStart = PresentClock::now();
  bool waited = false;
  while (true) {
    if (const auto slot = g_frameSlots.try_acquire()) {
      const auto waitDuration = PresentClock::now() - waitStart;
      const double waitMs = std::chrono::duration<double, std::milli>{waitDuration}.count();
      TracyPlot("aurora: frameSlotWaitMs", waitMs);
      g_frameSlotWaits.record(waitDuration, waited);
      if (g_beginOnWorker) {
        g_frameSlotWaitsWorker.record(waitDuration, waited);
      }
      return *slot;
    }
    waited = true;
    wait_for_gpu_progress(std::chrono::microseconds{100});
  }
}

std::optional<size_t> acquire_mapped_staging_buffer() {
  ZoneScopedN("Acquire mapped staging buffer");
  const auto waitStart = PresentClock::now();
  bool waited = false;
  while (true) {
    if (auto slot = g_stagingSlots.try_acquire()) {
      // Mapped already unless the GPU still holds it: that wait counts too.
      waited = waited || g_mappingStates[*slot].load(std::memory_order_acquire) != BufferMapState::Mapped;
      const bool mapped = wait_for_staging_buffer(*slot, waited);
      const auto stagingWait = PresentClock::now() - waitStart;
      g_stagingWaits.record(stagingWait, waited);
      if (g_beginOnWorker) {
        g_stagingWaitsWorker.record(stagingWait, waited);
      }
      if (mapped) {
        return *slot;
      }
      g_stagingSlots.release(*slot);
      return std::nullopt;
    }
    waited = true;
    wait_for_gpu_progress(std::chrono::microseconds{100});
  }
}

bool begin_frame(bool onWorker) {
  ZoneScoped;
  // pace_frame_start();
  g_beginOnWorker = onWorker;
  if (onWorker) {
    g_asyncFrames.fetch_add(1, std::memory_order_relaxed);
  }
  const size_t frameSlot = acquire_frame_slot();
  const auto stagingSlot = acquire_mapped_staging_buffer();
  if (!stagingSlot) {
    g_frameSlots.release(frameSlot);
    return false;
  }

  auto& frame = g_framePackets[frameSlot];
  frame = {};
  frame.frameId = g_nextFrameId++;
  frame.frameIndex = g_frameIndex.load(std::memory_order_relaxed);
  frame.stagingBuffer = *stagingSlot;
  size_t bufferOffset = 0;
  const auto& stagingBuf = g_stagingBuffers[*stagingSlot];
#if defined(AURORA_GFX_DEKO3D)
  u8* const dekoCpu = dk::active() ? g_dkStaging[*stagingSlot].cpu : nullptr;
#else
  u8* const dekoCpu = nullptr;
#endif
  const auto mapBuffer = [&](ByteBuffer& buf, uint64_t size) {
    if (size <= 0) {
      return;
    }
    if (dekoCpu != nullptr) {
      buf = ByteBuffer{dekoCpu + bufferOffset, static_cast<size_t>(size)};
    } else {
      buf = ByteBuffer{static_cast<u8*>(stagingBuf.GetMappedRange(bufferOffset, size)), static_cast<size_t>(size)};
    }
    bufferOffset += size;
  };
  mapBuffer(frame.verts, VertexBufferSize);
  mapBuffer(frame.uniforms, UniformBufferSize);
  mapBuffer(frame.indices, IndexBufferSize);
  mapBuffer(frame.storage, StorageBufferSize);
  if constexpr (UseTextureBuffer) {
    mapBuffer(frame.textureUpload, TextureUploadSize);
  }

  begin_recording(frame, frameSlot);
  begin_pipeline_frame();
  render_worker::enqueue_begin_frame(frame.frameId, [frameSlot] {
#if defined(AURORA_GFX_DEKO3D)
    if (dk::active()) {
      // the frame is recorded into deko3d's command buffer (lib/deko)
      dk::frame_begin(g_framePackets[frameSlot]);
      return;
    }
#endif
    constexpr wgpu::CommandEncoderDescriptor EncoderDescriptor{.label = "Redraw encoder"};
    g_framePackets[frameSlot].encoder = g_device.CreateCommandEncoder(&EncoderDescriptor);
    webgpu::gpu_prof::frame_begin(g_framePackets[frameSlot].encoder);
    webgpu::gpu_timing::frame_begin(g_framePackets[frameSlot].encoder);
  });
  g_cpuFrameStart = PresentClock::now();
  return true;
}

void end_frame(EndFrameCallback callback) {
  ZoneScoped;
  if (g_cpuFrameStart.time_since_epoch().count() != 0) {
    const auto cpuFrameTime = PresentClock::now() - g_cpuFrameStart;
    update_ema(g_cpuFrameTimeNs, duration_ns(cpuFrameTime));
    const double cpuFrameTimeMs = std::chrono::duration<double, std::milli>{cpuFrameTime}.count();
    TracyPlot("aurora: cpuFrameTimeMs", cpuFrameTimeMs);
  }
  const auto recorded = end_recording();
  auto& frame = *recorded.packet;
  const size_t frameSlot = recorded.frameSlot;
  const uint64_t frameId = frame.frameId;
  end_pipeline_frame();
  g_frameIndex.fetch_add(1, std::memory_order_relaxed);

  const size_t stagingSlot = frame.stagingBuffer;
  render_worker::enqueue_end_frame(frameId, [frameSlot, stagingSlot, callback = std::move(callback)]() mutable {
    auto& packet = g_framePackets[frameSlot];
#if defined(AURORA_GFX_DEKO3D)
    const bool deko3d = dk::active();
#else
    constexpr bool deko3d = false;
#endif
    if (!deko3d) {
      g_stagingBuffers[stagingSlot].Unmap();
      g_mappingStates[stagingSlot].store(BufferMapState::Unmapped, std::memory_order_release);
    }
    auto encoder = std::move(packet.encoder);
    const auto stats = packet.stats;
    auto afterSubmitCallbacks = std::move(packet.afterSubmitCallbacks);
    packet = {};
    g_resources.stats.drawCallCount = stats.drawCallCount;
    g_encodedFrames.fetch_add(1, std::memory_order_relaxed);
    g_encodedDraws.fetch_add(stats.drawCallCount, std::memory_order_relaxed);
    g_resources.stats.mergedDrawCallCount = stats.mergedDrawCallCount;
    g_resources.stats.bindGroupRebuilds = stats.bindGroupRebuilds;
    g_resources.stats.pipelineRebuilds = stats.pipelineRebuilds;
    g_resources.stats.uniformRebuilds = stats.uniformRebuilds;
    g_resources.stats.mergeBlockedFmt = stats.mergeBlockedFmt;
    g_resources.stats.mergeBlockedPipeline = stats.mergeBlockedPipeline;
    g_resources.stats.mergeBlockedTextures = stats.mergeBlockedTextures;
    g_resources.stats.mergeBlockedUniformOnly = stats.mergeBlockedUniformOnly;
    g_resources.stats.lastVertSize = stats.lastVertSize;
    g_resources.stats.lastUniformSize = stats.lastUniformSize;
    g_resources.stats.lastIndexSize = stats.lastIndexSize;
    g_resources.stats.lastStorageSize = stats.lastStorageSize;
    g_resources.stats.lastTextureUploadSize = stats.lastTextureUploadSize;
    if (callback) {
      callback(encoder, std::move(afterSubmitCallbacks));
    }
    g_frameSlots.release(frameSlot);
    expire_cached_bind_groups();
#if defined(AURORA_GFX_DEKO3D)
    if (deko3d) {
      dk::frame_presented(stagingSlot);  // (the present ran in the callback: the slot's frame)
    }
#endif
    map_staging_buffer(stagingSlot, true);
    process_events();
  });
}

uint32_t current_frame() noexcept { return g_frameIndex.load(std::memory_order_relaxed); }

void after_submit() noexcept { depth_peek::after_submit(); }

void gpu_synchronize() { render_worker::synchronize(); }

void synchronize() { render_worker::synchronize(); }

// aleks2 (V1): input -> present probe, observability only (it changes nothing the game or the renderer does). The
// first PADRead of a frame (pad.cpp) to that frame's present, as a 30 s summary line in the log; so late input and
// a display-locked limiter (V1.1, after ChanseyIsTheBest/renut_nx c319b29, used with his permission) can be decided
// with data. AURORA_LATENCY_PROBE=0 (perf-lab latency_probe=0) turns the line off.
namespace {
std::atomic<int64_t> g_latencyFirstInputNs{0};
std::mutex g_latencyMutex;
struct LatencyWindow {
  int64_t startNs = 0;
  uint64_t frames = 0;
  int64_t sumNs = 0;
  int64_t maxNs = 0;
  std::array<uint32_t, 201> histogramMs{};  // 0..199 ms, 200 = more
} g_latency;

bool latency_probe_on() noexcept {
  static const bool on = [] {
    const char* e = std::getenv("AURORA_LATENCY_PROBE");
    return e == nullptr || *e == '\0' || *e != '0';
  }();
  return on;
}
} // namespace

// pad.cpp's PADRead: the first read since the last end_frame keeps its time
extern "C" void aurora_latency_note_input(void) noexcept {
  int64_t expected = 0;
  g_latencyFirstInputNs.compare_exchange_strong(expected, timestamp_ns(PresentClock::now()), std::memory_order_acq_rel);
}

int64_t latency_take_input() noexcept { return g_latencyFirstInputNs.exchange(0, std::memory_order_acq_rel); }

void latency_note_presented(int64_t inputNs) noexcept {
  if (inputNs == 0 || !latency_probe_on()) {
    return;
  }
  const int64_t nowNs = timestamp_ns(PresentClock::now());
  const int64_t d = nowNs - inputNs;
  if (d < 0) {
    return;
  }
  std::lock_guard lock{g_latencyMutex};
  auto& w = g_latency;
  if (w.startNs == 0) {
    w.startNs = nowNs;
  }
  w.frames++;
  w.sumNs += d;
  w.maxNs = std::max(w.maxNs, d);
  w.histogramMs[std::min<int64_t>(d / 1'000'000, 200)]++;
  if (nowNs - w.startNs >= 30'000'000'000LL) {
    const uint64_t p95Rank = (w.frames * 95 + 99) / 100;
    uint64_t seen = 0;
    int p95 = 200;
    for (int i = 0; i <= 200; ++i) {
      seen += w.histogramMs[i];
      if (seen >= p95Rank) {
        p95 = i;
        break;
      }
    }
    Log.info("latency: first controller read of a frame -> its present: mean {:.1f} ms, p95 {}{} ms, max {:.1f} ms "
             "({} frames, {:.0f} s)",
             static_cast<double>(w.sumNs) / static_cast<double>(w.frames) / 1e6, p95 >= 200 ? ">=" : "", p95,
             static_cast<double>(w.maxNs) / 1e6, w.frames, static_cast<double>(nowNs - w.startNs) / 1e9);
    w = LatencyWindow{};
  }
}

void after_present() noexcept {
  const auto now = PresentClock::now();
  const int64_t nowNs = timestamp_ns(now);
  const int64_t previousPresentNs = g_lastPresentNs.exchange(nowNs, std::memory_order_acq_rel);
  if (previousPresentNs != 0) {
    update_ema(g_presentPeriodNs, nowNs - previousPresentNs);
    const double presentPeriodMs = static_cast<double>(g_presentPeriodNs.load(std::memory_order_acquire)) / 1'000'000.0;
    TracyPlot("aurora: presentPeriodMs", presentPeriodMs);
  }
  std::lock_guard lock{g_presentStatsMutex};
  g_presentTimes.push_back(now);
  prune_present_times(now);
}

float calculate_fps() noexcept {
  const auto now = PresentClock::now();
  std::lock_guard lock{g_presentStatsMutex};
  prune_present_times(now);
  if (g_presentTimes.size() < 2) {
    return 0.f;
  }

  const auto elapsed = std::chrono::duration<float>(g_presentTimes.back() - g_presentTimes.front()).count();
  if (elapsed <= 0.f) {
    return 0.f;
  }
  return static_cast<float>(g_presentTimes.size() - 1) / elapsed;
}
} // namespace aurora::gfx

const AuroraStats* aurora_get_stats() { return &aurora::gfx::detail::resources().stats; }

void aurora_gfx_frame_wait_stats(AuroraFrameWaitStats* out) {
  if (out == nullptr) {
    return;
  }
  constexpr auto r = std::memory_order_relaxed;
  using namespace aurora::gfx;
  *out = {
      .frame_slot_acquires = g_frameSlotWaits.acquires.load(r),
      .frame_slot_waits = g_frameSlotWaits.waits.load(r),
      .frame_slot_wait_ns = g_frameSlotWaits.waitNs.load(r),
      .staging_acquires = g_stagingWaits.acquires.load(r),
      .staging_waits = g_stagingWaits.waits.load(r),
      .staging_wait_ns = g_stagingWaits.waitNs.load(r),
      .render_items = render_worker::items_run(),
      .render_work_ns = render_worker::work_ns(),
      .frame_slot_wait_ns_worker = g_frameSlotWaitsWorker.waitNs.load(r),
      .staging_wait_ns_worker = g_stagingWaitsWorker.waitNs.load(r),
      .async_frames = g_asyncFrames.load(r),
  };
}
float aurora_get_fps() { return aurora::gfx::calculate_fps(); }

void aurora_gfx_render_cpu_stats(AuroraRenderCpuStats* out) {
  if (out == nullptr) {
    return;
  }
  using namespace aurora::gfx;
  *out = {
      .thread_cpu_ns = render_worker::thread_cpu_ns(),
      .frames = g_encodedFrames.load(std::memory_order_relaxed),
      .draws = g_encodedDraws.load(std::memory_order_relaxed),
      .gpu_ns = 0,
      .gpu_frames = 0,
      .deko3d = false,
  };
#if defined(AURORA_GFX_DEKO3D)
  if (aurora::gfx::dk::active()) {
    const auto& s = aurora::gfx::dk::encode_stats();
    out->gpu_ns = s.gpuTotalNs;
    out->gpu_frames = s.gpuFrames;
    out->deko3d = true;
  }
#endif
}

#if !defined(AURORA_GFX_DEKO3D)
// aleks2 (720p60 step 7): GPU groups are deko3d's (lib/deko/dk_encode.cpp); other renderers have none.
extern "C" size_t aurora_gfx_gpu_groups(AuroraGpuGroup*, size_t, uint64_t* frames) {
  if (frames != nullptr) *frames = 0;
  return 0;
}
#endif
