#pragma once
// aleks2 (1.2.2): mod graphics in stream order, without waiting for the FIFO worker.
//
// The mods' gfx service records from the game thread, while the FIFO worker owns the recorder. Until now every call
// drained the FIFO first (AuroraGXSync), 33 times a frame with a big mod. Here the game thread writes the request
// into the command stream instead, and the worker carries it out when it reaches it, after every GX command written
// before and before any written after:
//   * streamed data (vertices, indices, uniforms, storage): the caller needs the offset at once, so the game thread
//     hands out offsets itself, from the END of the frame's buffer downwards; the worker appends from the start, and
//     copies the bytes in place when it decodes them (GX_AURORA_STREAM_DATA);
//   * a custom draw or an encoder task: type and inline payload (GX_AURORA_CUSTOM_DRAW, GX_AURORA_ENCODER_TASK).
// Only with deko3d, whose GPU reads the staging slot in place at any offset (Dawn copies each buffer up to a
// high-water mark, so nothing past it would reach the GPU). Everything else keeps the draining path.
//
// This header has no dependency on the renderer: platforms/switch/tools/ordered_streams_test.cpp tests it as it is.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace aurora::gfx::ordered {

enum class Buffer : uint8_t { Verts, Indices, Uniform, Storage, Count };
inline constexpr size_t BufferCount = static_cast<size_t>(Buffer::Count);

/// Offsets from the end of a buffer of `capacity` bytes downwards; game thread only.
/// At most a quarter of the buffer: past that the caller takes the draining path.
class TailAllocator {
public:
  void reset(uint32_t capacity) noexcept {
    m_capacity = capacity;
    m_cursor = capacity;
  }
  /// `alignment` need not be a power of two (a vertex stride is not). At least 16 bytes when that allows it: what
  /// the worker appends always starts at a multiple of 4, and callers may rely on it without asking.
  std::optional<uint32_t> allocate(size_t size, size_t alignment) noexcept {
    if (size == 0 || size > m_cursor) {
      return std::nullopt;
    }
    if (alignment == 0 || 16 % alignment == 0) {
      alignment = 16;
    }
    uint32_t offset = m_cursor - static_cast<uint32_t>(size);
    offset = static_cast<uint32_t>(offset - offset % alignment);
    if (offset < m_capacity - m_capacity / 4) {
      return std::nullopt;
    }
    m_cursor = offset;
    return offset;
  }
  [[nodiscard]] uint32_t used() const noexcept { return m_capacity - m_cursor; }

private:
  uint32_t m_capacity = 0;
  uint32_t m_cursor = 0;
};

/// Game thread, when a frame begins there: every buffer's tail is free again.
void begin_frame() noexcept;

/// The worker's side: may `size` bytes go to `offset` of a buffer it has appended `appended` bytes to?
constexpr bool tail_fits(size_t appended, size_t capacity, uint32_t offset, size_t size) noexcept {
  return offset >= appended && size <= capacity && offset <= capacity - size;
}

/// Is an offscreen pass open at the point of the stream the game thread is at? (The recorder's own flag says where
/// the worker is.) Game thread only: GXCreateFrameBuffer / GXRestoreFrameBuffer and create_pass / resolve_pass set it.
inline bool g_offscreenAtWritePoint = false;

/// A resolve asked for the normal buffer, which the worker adds to the scene target when it begins the next frame.
/// While set, the scene target layout may change under the game thread; clear, only the game thread changes it.
inline std::atomic<bool> g_normalBufferPending{false};

} // namespace aurora::gfx::ordered
