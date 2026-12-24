#pragma once
// aleks2 (replay phases 0-1): measures the FramePacket replay (replay_core.hpp) on a running game. It never changes what
// Aurora draws. Off unless aurora_gx_set_replay_mode asks. Everything but the mode belongs to the thread that decodes
// the stream (the FIFO worker).
#include "replay_core.hpp"

#include <atomic>

namespace aurora::gx::replay {
extern std::atomic<uint8_t> g_mode; // AuroraReplayMode

inline bool probe_enabled() noexcept { return g_mode.load(std::memory_order_relaxed) != 0; }

// The table for a layout hash, or null when it was never registered.
const SectionTable* find_table(uint64_t layoutHash) noexcept;
const SectionTable* add_table(uint64_t layoutHash, const SectionTable& table) noexcept;
// One GX uniform block of the current frame (bytes in ordinary memory, never staging).
void probe_block(uint64_t layoutHash, const SectionTable& table, const uint8_t* data, size_t size) noexcept;
// A draw reused the previous block without filling one (uniform reuse On): counted, not compared.
void probe_reused_block() noexcept;
// GX_AURORA_REPLAY_NOTE: what the frame being decoded shows; before its first draw.
void probe_note_frame(uint8_t ticks, uint8_t flags, float step) noexcept;
// The tick has a custom draw or an encoder task: its payload may only be valid this frame.
void probe_opaque_command() noexcept;
// begin_recording: the previous frame is complete.
void probe_frame_boundary() noexcept;
} // namespace aurora::gx::replay
