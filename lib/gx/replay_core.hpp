#pragma once
// aleks2 (replay phase 1): the core of the FramePacket replay (docs/investigaciones/replay-framepacket-diseno.md of the
// game repository, §3-§6): the uniform blocks of the last two simulation ticks kept in ordinary memory, how a block of
// one finds its partner in the other, and the blend of the two at a presentation step, with the rules that keep a
// block (or one matrix of it) at the newer tick when blending would be wrong.
//
// Ideas, not code: RT64 pairs the draws of two frames and blends their matrices; lm-nx has the rule for jumps.
// No dependency on the renderer: platforms/switch/tools/replay_core_test.cpp tests it as it is. Nothing here draws.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace aurora::gx::replay {
// Which part of the block a byte belongs to; the order and meaning of shader_info.cpp's UniformSection.
enum class Section : uint8_t {
  Viewport,
  LinePoint,
  Projection,
  PosMtx,
  TexMtx,
  NrmMtx,
  TevRegs,
  Lights,
  ChannelColors,
  KColors,
  PtTexMtx,
  Fog,
  TexCoordScales,
  IndTexMtx,
  TextureSizes,
  Count,
};
inline constexpr size_t SectionCount = static_cast<size_t>(Section::Count);

struct Span {
  uint16_t offset = 0;
  uint16_t size = 0;
  Section section = Section::Viewport;
};

// Where each section of one uniform layout sits; computed once per layout.
struct SectionTable {
  uint32_t size = 0;
  uint8_t count = 0;
  Span spans[SectionCount];
};

// Why (part of) a block stayed at the newer tick.
enum SnapBits : uint32_t {
  SnapProjection = 1u << 0, // perspective <-> orthographic
  SnapBasis = 1u << 1,      // a matrix's axis turned more than 90 degrees
  SnapJump = 1u << 2,       // it moved more than half its distance to the camera
  SnapTexStep = 1u << 3,    // a texture matrix moved in steps (an animation of discrete frames)
};

inline constexpr size_t Mtx34Size = 48; // 3 rows of 4 floats, the translation last in each row
inline constexpr size_t LightMaskSize = 16;

namespace detail {
inline float load(const uint8_t* p) noexcept {
  float v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
inline void store(uint8_t* p, float v) noexcept { std::memcpy(p, &v, sizeof(v)); }

inline void lerp_floats(uint8_t* out, const uint8_t* a, const uint8_t* b, size_t size, float t) noexcept {
  for (size_t i = 0; i + 4 <= size; i += 4) {
    const float x = load(a + i), y = load(b + i);
    // Equal values stay bit for bit what they were (x + (y - x) * t is exact for them, but not for infinities).
    store(out + i, x == y ? y : x + (y - x) * t);
  }
}

// The rules of the design for one position matrix (view space: the translation is measured from the camera).
inline uint32_t position_snap(const uint8_t* a, const uint8_t* b) noexcept {
  uint32_t bits = 0;
  for (size_t col = 0; col < 3; ++col) {
    float dot = 0.f;
    for (size_t row = 0; row < 3; ++row) {
      dot += load(a + row * 16 + col * 4) * load(b + row * 16 + col * 4);
    }
    if (dot < 0.f) {
      bits |= SnapBasis;
    }
  }
  float dist = 0.f, moved = 0.f;
  for (size_t row = 0; row < 3; ++row) {
    const float ta = load(a + row * 16 + 12), tb = load(b + row * 16 + 12);
    dist += ta * ta;
    moved += (tb - ta) * (tb - ta);
  }
  if (dist > 1e-6f && moved > 0.25f * dist) {
    bits |= SnapJump;
  }
  return bits;
}

// Texture matrices scroll: a translation that wrapped (jumped by about a whole texture) takes the short way round; one
// that moved by a visible fraction of the texture in a single tick is an animation in steps and is not blended.
inline uint32_t blend_texture_matrix(uint8_t* out, const uint8_t* a, const uint8_t* b, float t) noexcept {
  float unwrap[2]{};
  for (size_t row = 0; row < 2; ++row) {
    const float d = load(b + row * 16 + 12) - load(a + row * 16 + 12);
    const float whole = std::round(d);
    if (std::fabs(d) > 0.5f && std::fabs(whole) <= 1.f) {
      unwrap[row] = whole;
    }
    if (!(std::fabs(d - unwrap[row]) <= 0.125f)) {
      std::memcpy(out, b, Mtx34Size);
      return SnapTexStep;
    }
  }
  lerp_floats(out, a, b, Mtx34Size, t);
  for (size_t row = 0; row < 2; ++row) {
    if (unwrap[row] != 0.f) {
      // Towards b's value: at t = 1 this is b exactly.
      const float from = load(a + row * 16 + 12) + unwrap[row], to = load(b + row * 16 + 12);
      store(out + row * 16 + 12, t >= 1.f ? to : from + (to - from) * t);
    }
  }
  return 0;
}
} // namespace detail

// out = the block at step t between tick a (older) and tick b, both of `table`'s layout and size. t >= 1 is b, byte for
// byte. Returns SnapBits. `out` must not overlap a or b; it is written in order, once (it may be staging memory).
inline uint32_t blend_block(const SectionTable& table, const uint8_t* a, const uint8_t* b, float t,
                            uint8_t* out) noexcept {
  if (!(t < 1.f) || std::memcmp(a, b, table.size) == 0) {
    std::memcpy(out, b, table.size);
    return 0;
  }
  uint32_t bits = 0;
  // A camera that changes projection type is another picture: nothing of the block is blended.
  for (uint8_t i = 0; i < table.count; ++i) {
    const Span& s = table.spans[i];
    if (s.section == Section::Projection && s.size >= 64 &&
        (detail::load(a + s.offset + 60) > 0.5f) != (detail::load(b + s.offset + 60) > 0.5f)) {
      std::memcpy(out, b, table.size);
      return SnapProjection;
    }
  }
  uint32_t snappedMatrices = 0; // by slot: the normal matrix of a snapped position matrix stays with it
  size_t done = 0;
  for (uint8_t i = 0; i < table.count; ++i) {
    const Span& s = table.spans[i];
    const uint8_t* pa = a + s.offset;
    const uint8_t* pb = b + s.offset;
    uint8_t* po = out + s.offset;
    if (s.offset > done) {
      std::memcpy(out + done, b + done, s.offset - done); // padding no section covers
    }
    done = static_cast<size_t>(s.offset) + s.size;
    if (std::memcmp(pa, pb, s.size) == 0) {
      std::memcpy(po, pb, s.size);
      continue;
    }
    switch (s.section) {
    case Section::Viewport:
    case Section::LinePoint:
    case Section::TexCoordScales:
    case Section::TextureSizes:
    case Section::Count:
      std::memcpy(po, pb, s.size);
      break;
    case Section::PosMtx:
    case Section::NrmMtx:
    case Section::TexMtx:
    case Section::PtTexMtx: {
      size_t m = 0;
      for (; m + Mtx34Size <= s.size; m += Mtx34Size) {
        const auto slot = 1u << (m / Mtx34Size);
        if (std::memcmp(pa + m, pb + m, Mtx34Size) == 0) {
          std::memcpy(po + m, pb + m, Mtx34Size);
        } else if (s.section == Section::TexMtx || s.section == Section::PtTexMtx) {
          bits |= detail::blend_texture_matrix(po + m, pa + m, pb + m, t);
        } else {
          if (s.section == Section::PosMtx) {
            if (const uint32_t snap = detail::position_snap(pa + m, pb + m)) {
              bits |= snap;
              snappedMatrices |= slot;
            }
          }
          if ((snappedMatrices & slot) != 0) {
            std::memcpy(po + m, pb + m, Mtx34Size);
          } else {
            detail::lerp_floats(po + m, pa + m, pb + m, Mtx34Size, t);
          }
        }
      }
      std::memcpy(po + m, pb + m, s.size - m);
      break;
    }
    case Section::Lights: {
      const size_t floats = s.size > LightMaskSize ? s.size - LightMaskSize : 0;
      detail::lerp_floats(po, pa, pb, floats, t);
      std::memcpy(po + floats, pb + floats, s.size - floats); // the masks are integers
      break;
    }
    default:
      detail::lerp_floats(po, pa, pb, s.size, t);
      break;
    }
  }
  if (done < table.size) {
    std::memcpy(out + done, b + done, table.size - done);
  }
  return bits;
}

inline uint64_t mix(uint64_t h, uint64_t v) noexcept {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  h ^= h >> 31;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  return h;
}

// 64-bit key -> 32-bit value, open addressing; cleared every tick without giving its memory back.
class KeyMap {
public:
  void clear() noexcept {
    ++m_generation;
    m_size = 0;
    if (m_generation == 0) { // wrapped
      for (auto& s : m_slots) {
        s.generation = 0;
      }
      m_generation = 1;
    }
  }
  [[nodiscard]] const uint32_t* find(uint64_t key) const noexcept {
    if (m_slots.empty()) {
      return nullptr;
    }
    for (size_t i = key & (m_slots.size() - 1);; i = (i + 1) & (m_slots.size() - 1)) {
      const Slot& s = m_slots[i];
      if (s.generation != m_generation) {
        return nullptr;
      }
      if (s.key == key) {
        return &s.value;
      }
    }
  }
  // The value of `key`, 0 when it was not there.
  uint32_t& operator[](uint64_t key) {
    if ((m_size + 1) * 2 > m_slots.size()) {
      grow();
    }
    Slot& s = slot_for(key);
    if (s.generation != m_generation) {
      s = {key, 0, m_generation};
      ++m_size;
    }
    return s.value;
  }
  [[nodiscard]] size_t size() const noexcept { return m_size; }

private:
  struct Slot {
    uint64_t key = 0;
    uint32_t value = 0;
    uint32_t generation = 0;
  };
  Slot& slot_for(uint64_t key) noexcept {
    size_t i = key & (m_slots.size() - 1);
    while (m_slots[i].generation == m_generation && m_slots[i].key != key) {
      i = (i + 1) & (m_slots.size() - 1);
    }
    return m_slots[i];
  }
  void grow() {
    std::vector<Slot> old(m_slots.empty() ? 1024 : m_slots.size() * 2);
    old.swap(m_slots);
    for (const Slot& s : old) {
      if (s.generation == m_generation) {
        slot_for(s.key) = s;
      }
    }
  }
  std::vector<Slot> m_slots;
  size_t m_size = 0;
  uint32_t m_generation = 1;
};

// The key of each block of a frame, in the order they are built: (layout, render pass, how many of those before it).
class FrameKeys {
public:
  void clear() noexcept { m_counts.clear(); }
  uint64_t next(uint64_t layout, uint32_t pass) {
    const uint64_t base = mix(layout, pass);
    return mix(base, m_counts[base]++);
  }

private:
  KeyMap m_counts;
};

inline constexpr size_t ShadowCap = 4u << 20;

// One tick's uniform blocks.
class TickShadow {
public:
  struct Block {
    uint32_t offset = 0;
    const SectionTable* table = nullptr;
  };
  void clear() noexcept {
    m_bytes.clear();
    m_blocks.clear();
    m_index.clear();
    m_overflow = false;
  }
  // false: over the cap, this tick cannot be replayed.
  bool add(uint64_t key, const SectionTable& table, const uint8_t* data) {
    if (m_bytes.size() + table.size > ShadowCap) {
      m_overflow = true;
      return false;
    }
    m_index[key] = static_cast<uint32_t>(m_blocks.size());
    m_blocks.push_back({static_cast<uint32_t>(m_bytes.size()), &table});
    m_bytes.insert(m_bytes.end(), data, data + table.size);
    return true;
  }
  // The block with this key and this very layout, or null.
  [[nodiscard]] const uint8_t* find(uint64_t key, const SectionTable& table) const noexcept {
    const uint32_t* i = m_index.find(key);
    if (i == nullptr || m_blocks[*i].table != &table) {
      return nullptr;
    }
    return m_bytes.data() + m_blocks[*i].offset;
  }
  [[nodiscard]] size_t bytes() const noexcept { return m_bytes.size(); }
  [[nodiscard]] size_t blocks() const noexcept { return m_blocks.size(); }
  [[nodiscard]] bool overflow() const noexcept { return m_overflow; }

private:
  std::vector<uint8_t> m_bytes;
  std::vector<Block> m_blocks;
  KeyMap m_index;
  bool m_overflow = false;
};

// How far a position matrix is from the right one, as a fraction of the distance to the camera (about 0.001 = one pixel
// at 720p): how much the origin and the ends of the three axes move, against how far the origin is.
inline float position_error(const uint8_t* got, const uint8_t* want) noexcept {
  float dist = 0.f, worst = 0.f;
  for (size_t row = 0; row < 3; ++row) {
    const float t = detail::load(want + row * 16 + 12);
    dist += t * t;
  }
  for (size_t col = 0; col < 4; ++col) {
    float e = 0.f;
    for (size_t row = 0; row < 3; ++row) {
      const float d = detail::load(got + row * 16 + col * 4) - detail::load(want + row * 16 + col * 4);
      e += d * d;
    }
    worst = e > worst ? e : worst;
  }
  const float distance = std::sqrt(dist);
  return std::sqrt(worst) / (distance > 1.f ? distance : 1.f);
}

// The largest difference between two float sections, element by element.
inline float section_error(const uint8_t* got, const uint8_t* want, size_t size) noexcept {
  float worst = 0.f;
  for (size_t i = 0; i + 4 <= size; i += 4) {
    const float d = std::fabs(detail::load(got + i) - detail::load(want + i));
    worst = d > worst ? d : worst;
  }
  return worst;
}
} // namespace aurora::gx::replay
