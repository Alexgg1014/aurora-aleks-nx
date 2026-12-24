#pragma once
// aleks2 (1.2.2, dl_ref): the display lists the command stream points at instead of holding a copy
// (GX_AURORA_CALL_DL_REF), and which of them the FIFO worker may still have to read. Memory they live in must not be
// freed before the worker is past them: overlap() says up to which stream position to wait. No dependencies: tested on
// the host (platforms/switch/tools/dl_refs_test.cpp). The caller locks.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace aurora::gx::fifo {

class DlRefs {
public:
  static constexpr uint32_t kCapacity = 8192; // a heavy frame calls about 1500; two frames can be in flight

  // Room for one more, after forgetting what the worker is past.
  bool make_room(uint64_t processed) {
    while (mCount != 0 && mRefs[mHead].pos <= processed) {
      const Ref& ref = mRefs[mHead];
      count_pages(ref.begin, ref.end, -1);
      mHead = (mHead + 1) % kCapacity;
      --mCount;
    }
    return mCount < kCapacity;
  }

  // [data, data + size) is read by the command that ends at stream position `pos`. Positions never go back. Only after
  // make_room() said yes.
  void add(uintptr_t data, uint32_t size, uint64_t pos) {
    mRefs[(mHead + mCount) % kCapacity] = {data, data + size, pos};
    ++mCount;
    count_pages(data, data + size, 1);
  }

  // The stream position the worker must reach before [data, data + size) may be reused; 0 when no list is in it.
  uint64_t overlap(uintptr_t data, size_t size, uint64_t processed) const {
    if (mCount == 0 || size == 0) {
      return 0;
    }
    const uintptr_t end = data + size;
    const uintptr_t first = data >> kPageShift;
    const uintptr_t last = (end - 1) >> kPageShift;
    if (last - first < kPages) {
      bool any = false;
      for (uintptr_t page = first; page <= last && !any; ++page) {
        any = mPages[page % kPages] != 0;
      }
      if (!any) {
        return 0;
      }
    }
    for (uint32_t i = mCount; i-- > 0;) { // the newest first: its position covers the others
      const Ref& ref = mRefs[(mHead + i) % kCapacity];
      if (ref.pos <= processed) {
        return 0;
      }
      if (ref.begin < end && data < ref.end) {
        return ref.pos;
      }
    }
    return 0;
  }

  uint32_t pending() const { return mCount; }

private:
  static constexpr uint32_t kPageShift = 14;
  static constexpr uintptr_t kPages = 4096;

  struct Ref {
    uintptr_t begin;
    uintptr_t end;
    uint64_t pos;
  };

  void count_pages(uintptr_t begin, uintptr_t end, int by) {
    for (uintptr_t page = begin >> kPageShift; page <= (end - 1) >> kPageShift; ++page) {
      mPages[page % kPages] = static_cast<uint32_t>(static_cast<int>(mPages[page % kPages]) + by);
    }
  }

  std::unique_ptr<Ref[]> mRefs = std::make_unique<Ref[]>(kCapacity);
  std::array<uint32_t, kPages> mPages{};
  uint32_t mHead = 0;
  uint32_t mCount = 0;
};

} // namespace aurora::gx::fifo
