#include "replay_probe.hpp"

#include "../dolphin/gx/__gx.h"
#include "../gfx/recording.hpp"

#include <aurora/tuning.h>
#include <dolphin/gx/GXAurora.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <string>
#include <unordered_map>

// See replay_probe.hpp. What it answers, every 30 s in the log, before anything is drawn from a replayed packet:
// - PROBE: how many uniform bytes a tick has; how many blocks find their partner in the tick before by (layout, pass,
//   ordinal); how many would snap; what the shadow, the lookup and the blend cost on the FIFO thread; and how many
//   ticks could not be replayed at all, and why (custom draws, encoder tasks, two ticks in a frame, a cut, overflow).
// - VERIFY: also how good the blend is. The game draws tick frames at the tick itself (step 1) and interpolated frames
//   as always; each block of an interpolated frame is the right answer for the blend of the last two ticks at the same
//   step. The picture judders while it is on (a tick frame shows the newest tick): it is a measurement, not a mode to
//   play in.

namespace aurora::gx::replay {
namespace {
constexpr Module Log{"aurora::gx::replay"};

constexpr auto kLogPeriod = std::chrono::seconds(30);
constexpr std::array<const char*, SectionCount> kSectionNames{
    "viewport", "line_point", "projection", "pos_mtx", "tex_mtx", "nrm_mtx", "tev_regs", "lights",
    "channel_colors", "kcolors", "pt_tex_mtx", "fog", "texcoord_scales", "ind_tex_mtx", "texture_sizes",
};
// position_error: about one and four pixels at 720p.
constexpr float kFine = 0.001f, kCoarse = 0.004f;

struct Window {
  uint64_t frames = 0, tickFrames = 0, interpFrames = 0, unnoted = 0;
  uint64_t blocks = 0, reused = 0, bytes = 0;
  size_t maxBlocks = 0, maxBytes = 0;
  // Tick against the tick before.
  uint64_t tickBlocks = 0, paired = 0;
  uint64_t snapBlocks = 0, snapProjection = 0, snapBasis = 0, snapJump = 0, snapTexStep = 0;
  // Ticks (with the reasons) that a replay could not have presented.
  uint64_t vetoTicks = 0, vetoCustom = 0, vetoGap = 0, vetoCut = 0, vetoOverflow = 0, vetoPairing = 0;
  uint64_t shadowNs = 0, blendNs = 0, maxFrameNs = 0;
  // VERIFY: interpolated blocks against the blend; "held" is the same error with no blend (the newest tick shown).
  uint64_t checked = 0, missing = 0, fine = 0, coarse = 0, bad = 0, heldFine = 0, heldCoarse = 0, heldBad = 0;
  float worst = 0.f;
  uint64_t worstLayout = 0;
  std::array<uint64_t, SectionCount> sectionOff{};
  std::array<float, SectionCount> sectionWorst{};
};

std::unordered_map<uint64_t, SectionTable> g_tables; // node-based: the addresses handed out stay valid
TickShadow g_ticks[2];
int g_cur = 0;
FrameKeys g_keys;
std::vector<uint8_t> g_blended;
Window g_win;

struct Frame {
  bool noted = false, tick = false, compare = false;
  float step = 1.f;
  uint64_t blocks = 0, paired = 0, ns = 0;
};
Frame g_frame;
bool g_pairUsable = false; // the last two ticks may be blended (no cut between them, one tick apart, no overflow)
bool g_tickOpaque = false; // the current tick has a draw or a task whose payload a replay cannot repeat
std::chrono::steady_clock::time_point g_lastLog{};
bool g_wasEnabled = false;

using Clock = std::chrono::steady_clock;
uint64_t ns_between(Clock::time_point a, Clock::time_point b) noexcept {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

double pct(uint64_t part, uint64_t whole) noexcept { return whole == 0 ? 0.0 : 100.0 * part / whole; }

void verify_block(uint64_t layout, const SectionTable& table, const uint8_t* older, const uint8_t* newer,
                  const uint8_t* drawn) noexcept {
  blend_block(table, older, newer, g_frame.step, g_blended.data());
  ++g_win.checked;
  for (uint8_t i = 0; i < table.count; ++i) {
    const Span& s = table.spans[i];
    if (std::memcmp(g_blended.data() + s.offset, drawn + s.offset, s.size) == 0 && s.section != Section::PosMtx) {
      continue;
    }
    const auto index = static_cast<size_t>(s.section);
    if (s.section == Section::PosMtx) {
      // Slot 0, the one every rigid shape uses; the others may hold what an earlier draw left.
      const float e = position_error(g_blended.data() + s.offset, drawn + s.offset);
      const float held = position_error(newer + s.offset, drawn + s.offset);
      ++(e <= kFine ? g_win.fine : e <= kCoarse ? g_win.coarse : g_win.bad);
      ++(held <= kFine ? g_win.heldFine : held <= kCoarse ? g_win.heldCoarse : g_win.heldBad);
      if (e > g_win.worst) {
        g_win.worst = e;
        g_win.worstLayout = layout;
      }
      g_win.sectionOff[index] += e > kFine ? 1 : 0;
      g_win.sectionWorst[index] = std::max(g_win.sectionWorst[index], e);
    } else {
      const float e = section_error(g_blended.data() + s.offset, drawn + s.offset, s.size);
      g_win.sectionOff[index] += e > 0.01f ? 1 : 0;
      g_win.sectionWorst[index] = std::max(g_win.sectionWorst[index], e);
    }
  }
}

void close_tick() noexcept {
  const TickShadow& cur = g_ticks[g_cur];
  const bool pairing = g_frame.blocks != 0 && g_frame.paired * 10 < g_frame.blocks * 9;
  if (cur.overflow()) {
    g_pairUsable = false;
    ++g_win.vetoOverflow;
  }
  g_win.vetoCustom += g_tickOpaque ? 1 : 0;
  g_win.vetoPairing += g_pairUsable && pairing ? 1 : 0;
  g_win.vetoTicks += !g_pairUsable || g_tickOpaque || pairing ? 1 : 0;
  g_win.bytes += cur.bytes();
  g_win.maxBytes = std::max(g_win.maxBytes, cur.bytes());
  g_win.maxBlocks = std::max(g_win.maxBlocks, cur.blocks());
}

void log_window() noexcept {
  const auto& w = g_win;
  const uint64_t ticks = std::max<uint64_t>(w.tickFrames, 1);
  Log.warn("replay {}: {} frames ({} with a tick, {} interpolated, {} not noted); per tick {:.0f} uniform blocks (max "
           "{}), {:.0f} KiB (max {:.0f}); {} draws reused a block",
           w.checked + w.missing != 0 ? "verify" : "probe", w.frames, w.tickFrames,
           w.interpFrames, w.unnoted, double(w.tickBlocks) / ticks, w.maxBlocks, w.bytes / 1024.0 / ticks,
           w.maxBytes / 1024.0, w.reused);
  Log.warn("replay: {:.1f} % of a tick's blocks have their partner in the tick before; {:.2f} % keep something at the "
           "newer tick (projection {}, turned {}, jumped {}, texture step {}); cost per tick frame: shadow and lookup "
           "{:.2f} ms, blend {:.2f} ms, worst frame {:.2f} ms",
           pct(w.paired, w.tickBlocks), pct(w.snapBlocks, w.paired), w.snapProjection, w.snapBasis, w.snapJump,
           w.snapTexStep, w.shadowNs / 1e6 / ticks, w.blendNs / 1e6 / ticks, w.maxFrameNs / 1e6);
  Log.warn("replay: {:.1f} % of the ticks could not be replayed (custom draws or encoder tasks {}, more than one tick "
           "in a frame {}, a cut {}, shadow full {}, under 90 % paired {})",
           pct(w.vetoTicks, w.tickFrames), w.vetoCustom, w.vetoGap, w.vetoCut, w.vetoOverflow, w.vetoPairing);
  if (w.checked + w.missing != 0) {
    Log.warn("replay verify: {} interpolated blocks checked, {:.1f} % without a partner; position within ~1 px {:.2f} %, "
             "~4 px {:.2f} %, worse {:.2f} % (worst {:.4f}, layout {:x}); without blending: {:.2f} / {:.2f} / {:.2f} %",
             w.checked, pct(w.missing, w.checked + w.missing), pct(w.fine, w.checked), pct(w.coarse, w.checked),
             pct(w.bad, w.checked), w.worst, w.worstLayout, pct(w.heldFine, w.checked), pct(w.heldCoarse, w.checked),
             pct(w.heldBad, w.checked));
    std::string sections;
    for (size_t i = 0; i < SectionCount; ++i) {
      if (w.sectionOff[i] != 0) {
        sections += fmt::format("{}{}={:.2f}% (worst {:.3g})", sections.empty() ? "" : ", ", kSectionNames[i],
                                pct(w.sectionOff[i], w.checked), w.sectionWorst[i]);
      }
    }
    Log.warn("replay verify: sections off: {}", sections.empty() ? "none" : sections);
  }
}
} // namespace

std::atomic<uint8_t> g_mode{AURORA_REPLAY_OFF};

const SectionTable* find_table(uint64_t layoutHash) noexcept {
  const auto it = g_tables.find(layoutHash);
  return it == g_tables.end() ? nullptr : &it->second;
}

const SectionTable* add_table(uint64_t layoutHash, const SectionTable& table) noexcept {
  return &g_tables.try_emplace(layoutHash, table).first->second;
}

void probe_note_frame(uint8_t ticks, uint8_t flags, float step) noexcept {
  if (!g_wasEnabled) {
    return; // turned on in the middle of this frame: from the next one
  }
  g_frame.noted = true;
  g_frame.tick = ticks != 0;
  // A presentation the game itself holds at the tick has the tick as its right answer.
  g_frame.step = (flags & AURORA_REPLAY_NOTE_HELD) != 0 ? 1.f : step;
  g_frame.compare = false;
  if (g_frame.tick) {
    const bool first = g_ticks[g_cur].blocks() == 0;
    g_cur ^= 1;
    g_ticks[g_cur].clear();
    g_tickOpaque = false;
    g_pairUsable = !first && ticks == 1 && (flags & AURORA_REPLAY_NOTE_CUT) == 0;
    g_win.vetoGap += ticks > 1 ? 1 : 0;
    g_win.vetoCut += (flags & AURORA_REPLAY_NOTE_CUT) != 0 ? 1 : 0;
  } else {
    if ((flags & AURORA_REPLAY_NOTE_CUT) != 0) {
      g_pairUsable = false;
    }
    g_frame.compare = g_pairUsable && g_mode.load(std::memory_order_relaxed) == AURORA_REPLAY_VERIFY;
  }
}

void probe_block(uint64_t layoutHash, const SectionTable& table, const uint8_t* data, size_t size) noexcept {
  if (!g_frame.noted || size != table.size) {
    return;
  }
  const auto start = Clock::now();
  const uint64_t key = g_keys.next(layoutHash, gfx::current_render_pass_index());
  ++g_frame.blocks;
  if (g_blended.size() < size) {
    g_blended.resize(size);
  }
  TickShadow& cur = g_ticks[g_cur];
  const TickShadow& prev = g_ticks[g_cur ^ 1];
  if (g_frame.tick) {
    cur.add(key, table, data);
    ++g_win.tickBlocks;
    const uint8_t* older = g_pairUsable ? prev.find(key, table) : nullptr;
    const auto looked = Clock::now();
    g_win.shadowNs += ns_between(start, looked);
    if (older != nullptr) {
      ++g_win.paired;
      ++g_frame.paired;
      // What a tick frame would do: the blend at its own step (VERIFY draws it at 1; half a tick costs the same).
      const uint32_t bits = blend_block(table, older, data, g_frame.step < 1.f ? g_frame.step : 0.5f, g_blended.data());
      g_win.snapBlocks += bits != 0 ? 1 : 0;
      g_win.snapProjection += (bits & SnapProjection) != 0 ? 1 : 0;
      g_win.snapBasis += (bits & SnapBasis) != 0 ? 1 : 0;
      g_win.snapJump += (bits & SnapJump) != 0 ? 1 : 0;
      g_win.snapTexStep += (bits & SnapTexStep) != 0 ? 1 : 0;
      g_win.blendNs += ns_between(looked, Clock::now());
    }
  } else if (g_frame.compare) {
    const uint8_t* newer = cur.find(key, table);
    if (newer == nullptr) {
      ++g_win.missing; // the interpolated frame draws something the tick did not
    } else {
      const uint8_t* older = prev.find(key, table);
      verify_block(layoutHash, table, older != nullptr ? older : newer, newer, data);
    }
  }
  g_frame.ns += ns_between(start, Clock::now());
}

void probe_reused_block() noexcept { ++g_win.reused; }

void probe_opaque_command() noexcept { g_tickOpaque = g_tickOpaque || g_frame.tick; }

void probe_frame_boundary() noexcept {
  const bool enabled = probe_enabled();
  if (!enabled && !g_wasEnabled) {
    return;
  }
  if (g_wasEnabled) {
    if (g_frame.noted) {
      ++g_win.frames;
      ++(g_frame.tick ? g_win.tickFrames : g_win.interpFrames);
      if (g_frame.tick) {
        close_tick();
        g_win.maxFrameNs = std::max(g_win.maxFrameNs, g_frame.ns);
      }
    } else {
      ++g_win.unnoted; // the game drew without interpolation: the ticks kept no longer follow each other
      g_ticks[g_cur].clear();
      g_pairUsable = false;
    }
  }
  g_frame = {};
  g_keys.clear();
  const auto now = Clock::now();
  if (!g_wasEnabled) {
    g_ticks[0].clear();
    g_ticks[1].clear();
    g_pairUsable = false;
    g_tickOpaque = false;
    g_win = {};
    g_lastLog = now;
  } else if (now - g_lastLog >= kLogPeriod || (!enabled && g_win.frames != 0)) {
    log_window();
    g_win = {};
    g_lastLog = now;
  }
  g_wasEnabled = enabled;
}
} // namespace aurora::gx::replay

extern "C" void aurora_gx_set_replay_mode(AuroraReplayMode mode) {
  aurora::gx::replay::g_mode.store(
      mode == AURORA_REPLAY_PROBE || mode == AURORA_REPLAY_VERIFY ? static_cast<uint8_t>(mode) : AURORA_REPLAY_OFF,
      std::memory_order_relaxed);
}

extern "C" AuroraReplayMode aurora_gx_get_replay_mode(void) {
  return static_cast<AuroraReplayMode>(aurora::gx::replay::g_mode.load(std::memory_order_relaxed));
}

extern "C" void aurora_gx_replay_note_frame(int ticks, unsigned flags, float step) {
  // In the stream, not a variable: with an asynchronous end of frame the worker may still be on the frame before.
  if (!aurora::gx::replay::probe_enabled() || aurora::gx::fifo::in_display_list()) {
    return;
  }
  GX_WRITE_AURORA(GX_AURORA_REPLAY_NOTE);
  GX_WRITE_U8(ticks > 255 ? 255 : ticks < 0 ? 0 : ticks);
  GX_WRITE_U8(flags);
  GX_WRITE_F32(step);
}
