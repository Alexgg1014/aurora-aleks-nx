// aleks2 (1.2.2): the game thread's side of ordered.hpp, and the worker's copy of streamed data.
#include "ordered.hpp"

#include "resources.hpp"
#include "../dolphin/gx/__gx.h"
#include "../gx/fifo.hpp"

#include <aurora/gfx.hpp>
#include <aurora/tuning.h>
#include <dolphin/gx/GXAurora.h>

#if defined(AURORA_GFX_DEKO3D)
#include "dk_runtime.hpp"
#endif

namespace aurora::gfx {
namespace {
std::array<ordered::TailAllocator, ordered::BufferCount> g_tails;
bool g_enabled = false;
} // namespace

namespace ordered {
void begin_frame() noexcept {
  g_tails[static_cast<size_t>(Buffer::Verts)].reset(VertexBufferSize);
  g_tails[static_cast<size_t>(Buffer::Indices)].reset(IndexBufferSize);
  g_tails[static_cast<size_t>(Buffer::Uniform)].reset(UniformBufferSize);
  g_tails[static_cast<size_t>(Buffer::Storage)].reset(StorageBufferSize);
}

static bool push(Buffer buffer, const uint8_t* data, size_t size, size_t alignment, Range& out) {
  if (!ordered_available()) {
    return false;
  }
  const auto offset = g_tails[static_cast<size_t>(buffer)].allocate(size, alignment);
  if (!offset) {
    return false;
  }
  GX_WRITE_AURORA(GX_AURORA_STREAM_DATA);
  GX_WRITE_U8(static_cast<uint8_t>(buffer));
  GX_WRITE_U32(*offset);
  GX_WRITE_U32(size);
  GX_WRITE_DATA(data, static_cast<uint32_t>(size));
  out = {.offset = *offset, .size = static_cast<uint32_t>(size)};
  return true;
}

static void push_typed(uint16_t command, uint64_t type, const void* payload, size_t payloadSize) {
  // The state GX still holds back goes first, as the draining path does (AuroraGXSync).
  GXFlush();
  GX_WRITE_AURORA(command);
  GX_WRITE_U64(type);
  GX_WRITE_U32(payloadSize);
  if (payloadSize > 0) {
    GX_WRITE_DATA(payload, static_cast<uint32_t>(payloadSize));
  }
  gx::fifo::finish_draw();
}
} // namespace ordered

bool ordered_available() noexcept {
#if defined(AURORA_GFX_DEKO3D)
  return g_enabled && dk::active() && gx::fifo::accepts_ordered();
#else
  return false;
#endif
}

bool offscreen_at_write_point() noexcept { return ordered::g_offscreenAtWritePoint; }

bool scene_layout_settled() noexcept { return !ordered::g_normalBufferPending.load(std::memory_order_acquire); }

bool push_verts_ordered(const uint8_t* data, size_t length, size_t alignment, Range& out) {
  return ordered::push(ordered::Buffer::Verts, data, length, alignment, out);
}
bool push_indices_ordered(const uint8_t* data, size_t length, size_t alignment, Range& out) {
  return ordered::push(ordered::Buffer::Indices, data, length, alignment, out);
}
bool push_uniform_ordered(const uint8_t* data, size_t length, Range& out) {
  return ordered::push(ordered::Buffer::Uniform, data, length,
                       detail::resources().limits.minUniformBufferOffsetAlignment, out);
}
bool push_storage_ordered(const uint8_t* data, size_t length, Range& out) {
  return ordered::push(ordered::Buffer::Storage, data, length,
                       detail::resources().limits.minStorageBufferOffsetAlignment, out);
}

bool push_custom_draw_ordered(DrawTypeId type, const void* payload, size_t payloadSize) {
  if (!ordered_available() || type == InvalidDrawType || payloadSize > InlineDrawPayloadSize ||
      (payloadSize > 0 && payload == nullptr)) {
    return false;
  }
  ordered::push_typed(GX_AURORA_CUSTOM_DRAW, type, payload, payloadSize);
  return true;
}

bool push_encoder_task_ordered(EncoderTaskId type, const void* payload, size_t payloadSize) {
  if (!ordered_available() || type == InvalidEncoderTask || payloadSize > InlineDrawPayloadSize ||
      (payloadSize > 0 && payload == nullptr) || ordered::g_offscreenAtWritePoint) {
    return false;
  }
  ordered::push_typed(GX_AURORA_ENCODER_TASK, type, payload, payloadSize);
  return true;
}
} // namespace aurora::gfx

extern "C" void aurora_gfx_set_ordered(bool on) { aurora::gfx::g_enabled = on; }
