#pragma once

#include "texture.hpp"
#include <aurora/texture.hpp>
#include <cstdint>
#include <optional>
#include <vector>

namespace aurora::gfx::texture_replacement {
struct ReplacementResult {
  TextureHandle handle;
  uint64_t id = 0;
};

struct StreamingStats {
  uint64_t pendingLoads = 0;
  uint64_t publishes = 0;
  uint64_t publishBytes = 0;
};

void shutdown() noexcept;
StreamingStats process_streaming() noexcept;
// aleks2 (1.2.1, issue 21): the replacements the GX texture cache drew since the last call, so the cache's LRU
// follows what is on screen. Called by gx::texture::end_frame.
void touch_used(const std::vector<uint64_t>& ids) noexcept;
struct InUseStats {
  uint64_t held = 0;       // evictions put off: the entry was on screen
  uint64_t forced = 0;     // on-screen entries evicted anyway, over budget + 25 %
  uint64_t cacheBytes = 0; // replacement cache now
};
InUseStats in_use_stats() noexcept;
std::optional<ReplacementResult> find_pointer_replacement(const GXTexObj_& obj) noexcept;
std::optional<ReplacementResult> find_source_replacement(const GXTexObj_& obj,
                                                         const texture::TextureSourceKey& sourceKey) noexcept;
bool should_build_source_key() noexcept;
bool has_replacement(const GXTexObj_& obj) noexcept;
bool has_replacement(const GXTexObj_& obj, const GXTlutObj_& tlut) noexcept;
std::string build_texture_replacement_name(const GXTexObj_& obj) noexcept;
std::string build_texture_replacement_name(const texture::TextureSourceKey& sourceKey) noexcept;

namespace testing {
void set_workers_paused(bool paused) noexcept;
void set_worker_count(uint32_t count) noexcept;
bool wait_for_completions(uint64_t id, uint32_t count, uint32_t timeoutMs) noexcept;
} // namespace testing
} // namespace aurora::gfx::texture_replacement
