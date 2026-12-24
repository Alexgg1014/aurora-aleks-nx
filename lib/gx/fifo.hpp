#pragma once

#include "../internal.hpp"
#include "fifo_stats.hpp"

#include <cstring>
#include <functional>

namespace aurora::gx::fifo {

namespace detail {
extern uint8_t* sBufferData;
extern uint32_t sBufferSize;
extern uint32_t sBufferCapacity;
extern bool sInDisplayList;
extern uint8_t* sDlBuffer;
extern uint32_t sDlSize;
extern uint32_t sDlWritePos;
} // namespace detail

enum class ProcessingMode : uint8_t {
  // Process FIFO synchronously at drain()
  Drain,
  // Process FIFO synchronously at publish() (useful for profiling)
  Inline,
  // Process FIFO asynchronously on a worker thread; drain() synchronizes
  Thread
};
ProcessingMode processing_mode() noexcept;

void init();
void shutdown();

void begin_frame() noexcept;
void end_frame() noexcept;

// Out-of-line slow path: grows internal buffer then appends data
void write_data_grow(const void* data, uint32_t length);

inline void write_data(const void* data, const uint32_t length) {
  if (!detail::sInDisplayList)
    LIKELY {
      if (length <= detail::sBufferCapacity - detail::sBufferSize)
        LIKELY {
          std::memcpy(detail::sBufferData + detail::sBufferSize, data, length);
          detail::sBufferSize += length;
          return;
        }
      write_data_grow(data, length);
    }
  else if (length <= detail::sDlSize - detail::sDlWritePos) {
    std::memcpy(detail::sDlBuffer + detail::sDlWritePos, data, length);
    detail::sDlWritePos += length;
  }
}

inline void write_u8(const uint8_t val) {
  if (!detail::sInDisplayList)
    LIKELY {
      if (detail::sBufferSize < detail::sBufferCapacity)
        LIKELY {
          detail::sBufferData[detail::sBufferSize++] = val;
          return;
        }
      write_data_grow(&val, 1);
    }
  else if (detail::sDlWritePos < detail::sDlSize) {
    detail::sDlBuffer[detail::sDlWritePos++] = val;
  }
}

inline void write_u16(const uint16_t val) {
  const auto out = bswap(val);
  write_data(&out, sizeof(out));
}

inline void write_u32(const uint32_t val) {
  const auto out = bswap(val);
  write_data(&out, sizeof(out));
}

inline void write_u64(const uint64_t val) {
  const auto out = bswap(val);
  write_data(&out, sizeof(out));
}

inline void write_f32(const float val) {
  const auto out = bswap(val);
  write_data(&out, sizeof(out));
}

// Overwrites an unpublished u32 previously written at the given offset.
void patch_u32(uint32_t offset, uint32_t val);

// Marks a complete draw and publishes when the configured draw batch is full.
void finish_draw() noexcept;

// Makes commands written so far available to the FIFO processor.
void publish() noexcept;

using DrawDoneCallback = void (*)();
DrawDoneCallback set_draw_done_callback(DrawDoneCallback callback) noexcept;

// Display list recording
void begin_display_list(uint8_t* buf, uint32_t size);
uint32_t end_display_list();
bool in_display_list();

// aleks2 (1.2.2): a command written now is decoded by the worker, in this frame (lib/gfx/ordered.cpp).
bool accepts_ordered() noexcept;

// aleks2 (1.2.2, dl_ref): puts a display list in the stream by address. False: not done, the caller copies it.
bool write_dl_ref(const void* data, uint32_t length);
// The list the next GXCallDisplayList may pass by address (aurora_gx_mark_display_list). Game thread only.
extern const void* sMarkedDisplayList;

// Ensure all buffered commands have been processed. `site` only says which caller
// the wait is counted under (H35 telemetry; a caller tag takes precedence).
void drain(DrainSite site = DrainSite::Other);

// aleks2 (720p60 step 2): jobs the FIFO worker runs at a point of the command stream
// (docs/investigaciones/720p60-async-end-frame.md). A job queued now runs after every command written so far and
// before any command written after it, on the worker thread, in queue order. drain() also waits for every queued job,
// so a caller that drained may touch the worker's state (the gfx recorder) as before. Game thread only.
using StreamJob = std::function<void()>;
// end_frame_mode 2 (async) and the FIFO runs on its worker thread: the caller may hand frames to the worker.
bool async_frames_enabled() noexcept;
// Queues `job` at the current end of the stream. Returns its sequence number (1, 2, ...).
uint64_t queue_job(StreamJob job);
// Queues a frame's begin job where the last frame ended, so before the commands the game wrote since (step 2b).
uint64_t queue_begin_job(StreamJob job);
// The end of an async frame: waits until the worker has begun the frame (its begin job ran) and is done with the
// previous frame's commands -- one frame of slack --, hands the frame's commands to the worker in a retired buffer,
// queues `endJob` after them and ends the frame on the game thread (no publish until the next begin). The wait is
// counted as the EndFrame drain. `beginJob` is the sequence number queue_job returned for this frame's begin.
void hand_over_frame(uint64_t beginJob, StreamJob endJob);
// Waits for every queued job (and the commands before them); for a synchronous frame after an async one.
void wait_for_jobs();
// The worker's part of end_frame(): the command processor's draw cache.
void end_frame_on_worker() noexcept;



// Internal buffer inspection
const uint8_t* get_buffer_data();
uint32_t get_buffer_size();
void clear_buffer();

} // namespace aurora::gx::fifo
