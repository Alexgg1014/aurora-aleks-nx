#pragma once

#include "texture_convert.hpp"

#include <filesystem>
#include <optional>

namespace aurora::gfx::dds {
struct MipTail {
  ConvertedTexture texture;
  bool includesBase = false;
};

// aleks2 (1.2.2, issue 22): what a load had to do to fit in memory.
struct LoadReport {
  uint64_t fullBytes = 0;    // the whole mip chain, as the file has it
  uint32_t droppedMips = 0;  // largest levels left out
  bool outOfMemory = false;  // an allocation failed (the load may still have succeeded with fewer levels)
};

// maxBytes (0 = no limit): the largest levels are left out until the rest fits. The same happens, one level at a time,
// when the memory for the texture can't be had; without a smaller level the load fails and the original is drawn.
std::optional<ConvertedTexture> parse_dds_bytes(ArrayRef<uint8_t> bytes, uint64_t maxBytes = 0,
                                                LoadReport* report = nullptr) noexcept;
std::optional<ConvertedTexture> load_dds_file(const std::filesystem::path& path, uint64_t maxBytes = 0,
                                              LoadReport* report = nullptr) noexcept;
std::optional<MipTail> parse_dds_mip_tail(ArrayRef<uint8_t> bytes, uint32_t maxDimension) noexcept;
std::optional<MipTail> load_dds_mip_tail(const std::filesystem::path& path, uint32_t maxDimension) noexcept;
ByteBuffer encode_rgba8_dds(uint32_t width, uint32_t height, ArrayRef<uint8_t> pixels);
bool write_rgba8_dds(const std::filesystem::path& path, uint32_t width, uint32_t height, ArrayRef<u8> pixels) noexcept;

} // namespace aurora::gfx::dds
