#include "fifo.hpp"

#include "../thread.hpp"
#include "command_processor.hpp"
#include "dl_refs.hpp"
#include "fifo_stats.hpp"

#include <aurora/tuning.h>
#include <dolphin/gx/GXAurora.h>
#include <dolphin/gx/GXCommandList.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>

#include <tracy/Tracy.hpp>

#if defined(__SWITCH__)
#include <switch.h>
#endif

// aleks2 (v1.1-perf-lab): the worker's kernel handle, for the game's sampling profiler (aurora_gx_fifo_thread_handle).
static std::atomic<uint32_t> sWorkerHandle{0};

namespace aurora::gx::fifo {
namespace detail {
uint8_t* sBufferData = nullptr;
uint32_t sBufferSize = 0;
uint32_t sBufferCapacity = 0;
bool sInDisplayList = false;
uint8_t* sDlBuffer = nullptr;
uint32_t sDlSize = 0;
uint32_t sDlWritePos = 0;
} // namespace detail

namespace {
constexpr Module Log{"aurora::gx::fifo"};
constexpr auto kProcessingMode = ProcessingMode::Thread;
constexpr uint32_t kDrawBatchSize = 16;

bool sFrameActive = false;
uint32_t sPendingDraws = 0;
std::atomic<uint64_t> sPublished{0};
std::atomic<uint64_t> sProcessed{0};
uint64_t sStreamBase = 0;
std::mutex sBufferMutex;
std::atomic<uint32_t> sWorkerWake{0};
thread::Thread sWorkerThread;
std::atomic<DrawDoneCallback> sDrawDoneCallback{nullptr};
// aleks2 (H35): telemetry only; see fifo_stats.hpp.
stats::Counters sStats;
// aleks2 (v1.1-perf-lab-3): fifo_quiet (aurora_gx_set_fifo_quiet). A thread about to sleep on sWorkerWake or
// sProcessed says so first; the other side notifies only then. Each side stores, fences, then loads the other's flag
// or position (Dekker), so a wake-up is never lost; the waits compare a value, so a late notify only costs a spurious
// return.
std::atomic<bool> sQuiet{true};  // aleks2 (v1.1-beta2): on by default
std::atomic<bool> sWorkerSleeping{false};
std::atomic<uint32_t> sDrainWaiters{0};
DrainSite sDrainTag = kUntagged; // game thread only

// aleks2 (720p60 step 1): the end of frame's stream buffer swap (aurora_gx_set_end_frame_mode; docs/investigaciones/
// 720p60-async-end-frame.md). 0 = sync: one buffer, reset after the drain (as before). 1 = double: the end-of-frame
// drain retires the game thread's buffer and gives it a second one *before* waiting, so the worker reads the retired
// buffer while the game thread could already write the next frame; the wait itself is unchanged (still synchronous).
// Read once per end-of-frame drain.
// 720p60 step 6: async (2) by default; aurora.cpp only takes the async path with deko3d (elsewhere: sync).
std::atomic<uint32_t> sEndFrameMode{2};
constexpr uint32_t kInitialCapacity = 64 * 1024;
// The buffer the worker may still read after a swap: absolute stream positions [base, base + size). Guarded by
// sBufferMutex; data == nullptr when there is none.
struct RetiredBuffer {
  uint8_t* data = nullptr;
  uint64_t base = 0;
  uint32_t size = 0;
  uint32_t capacity = 0;
};
// 720p60 step 10: up to two, oldest first -- two frames of slack (aurora_gx_set_frame_slack): the game thread may end
// a frame while the worker is still on the frame before. Entries and count guarded by sBufferMutex (the game thread,
// their only writer, reads them without it).
constexpr uint32_t kMaxRetired = 2;
std::array<RetiredBuffer, kMaxRetired> sRetired;
uint32_t sRetiredCount = 0;
// The buffers not in use (game thread only). Each keeps the capacity it grew to.
struct SpareBuffer {
  uint8_t* data = nullptr;
  uint32_t capacity = 0;
};
std::array<SpareBuffer, kMaxRetired> sSpares;
uint32_t sSpareCount = 0;
// 720p60 step 13: the worker translates the game thread's live buffer outside sBufferMutex too (it held the mutex for
// the whole translation, and the game thread's end of frame -- reclaim_retired, retire_buffer -- waited 1.5-2.8 ms a
// frame on it; profile 720p60-18). What the worker reads is published, so the game thread never writes it (it only
// appends past it; patch_u32 asserts the same), and a swap keeps it as a retired buffer, freed only once sProcessed is
// past it. The one thing that moves it is write_data_grow's realloc: the worker says it is reading (sLiveReading, set
// under the mutex), and a grow, holding the mutex so no new read starts, waits until that read is over. Dekker on
// sGrowWaiting, as fifo_quiet: the worker notifies only when a grow waits (growing is rare: buffers keep their size).
std::atomic<bool> sLiveReading{false};
std::atomic<bool> sGrowWaiting{false};
// 720p60 step 10: the slack of the next async hand-over, 1 or 2 (aurora_gx_set_frame_slack; read once per hand-over).
std::atomic<uint32_t> sFrameSlack{1};
uint64_t sPrevBeginJob = 0;  // (game thread) the begin job of the frame handed over last

// aleks2 (720p60 step 2): stream jobs (queue_job). end_frame_mode 2 (async) queues the gfx end of frame N and the begin
// of frame N+1 as jobs, so the game thread goes on with frame N+1 while the worker finishes frame N. A ring: the game
// thread fills a free slot and then publishes sJobsQueued (release); the worker reaches the job's stream position, takes
// the function out of the slot, runs it and then publishes sJobsDone (release), which frees the slot.
constexpr uint64_t kJobRing = 8;
struct QueuedJob {
  uint64_t pos = 0;
  StreamJob fn;
};
std::array<QueuedJob, kJobRing> sJobs;
std::atomic<uint64_t> sJobsQueued{0};
std::atomic<uint64_t> sJobsDone{0};
// 720p60 step 2b (game thread): where the last frame ended in the stream (hand_over_frame, or end_frame after the
// synchronous drain). The game writes GX commands between aurora_end_frame and aurora_begin_frame too; they belong to
// the next frame, so its begin job goes here, before them (720p60-4 crashed at boot: the worker translated them with no
// frame begun, in set_logical_viewport -> get_render_target_size).
uint64_t sFrameEndPos = 0;
uint64_t sLastJobPos = 0;  // (game thread) jobs run in stream order: positions never go back

uint64_t now_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

void dispatch_draw_done() noexcept {
  if (const auto callback = sDrawDoneCallback.load(std::memory_order_acquire); callback != nullptr) {
    callback();
  }
}

void wake_worker() noexcept {
  stats::add(sStats.producer.wakeRequests, 1);
  sWorkerWake.fetch_add(1, std::memory_order_release);
  if (sQuiet.load(std::memory_order_relaxed)) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!sWorkerSleeping.load(std::memory_order_relaxed)) {
      return;
    }
  }
  sWorkerWake.notify_all();
}

void notify_processed() noexcept {
  if (sQuiet.load(std::memory_order_relaxed)) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (sDrainWaiters.load(std::memory_order_relaxed) == 0) {
      return;
    }
  }
  sProcessed.notify_all();
}

// 720p60 step 2: as notify_processed, for sJobsDone (same waiter count, same Dekker rule).
void notify_jobs() noexcept {
  if (sQuiet.load(std::memory_order_relaxed)) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (sDrainWaiters.load(std::memory_order_relaxed) == 0) {
      return;
    }
  }
  sJobsDone.notify_all();
}

// 720p60 step 2 (game thread): waits until the worker translated the stream up to `target` and ran the first `jobs`
// jobs. Returns whether it had to wait; waitNs is then how long.
bool wait_worker(uint64_t target, uint64_t jobs, uint64_t& waitNs) noexcept {
  waitNs = 0;
  if (sProcessed.load(std::memory_order_acquire) >= target && sJobsDone.load(std::memory_order_acquire) >= jobs) {
    return false;
  }
  const uint64_t start = now_ns();
  sDrainWaiters.fetch_add(1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  for (uint64_t processed = sProcessed.load(std::memory_order_acquire); processed < target;
       processed = sProcessed.load(std::memory_order_acquire)) {
    sProcessed.wait(processed, std::memory_order_acquire);
  }
  for (uint64_t done = sJobsDone.load(std::memory_order_acquire); done < jobs;
       done = sJobsDone.load(std::memory_order_acquire)) {
    sJobsDone.wait(done, std::memory_order_acquire);
  }
  sDrainWaiters.fetch_sub(1, std::memory_order_relaxed);
  waitNs = now_ns() - start;
  return true;
}

void process_to(uint64_t target, std::memory_order order) noexcept {
  uint64_t processed = sProcessed.load(std::memory_order_relaxed);
  while (processed < target) {
    ProcessResult result{};
    uint32_t size = 0;
    const uint64_t busyStart = now_ns();
    const uint8_t* retired = nullptr;
    const uint8_t* live = nullptr;
    {
      std::lock_guard lock{sBufferMutex};
      // 720p60 step 10: the oldest retired buffer the worker is not past yet (they are in stream order).
      const RetiredBuffer* r = nullptr;
      for (uint32_t i = 0; i < sRetiredCount; ++i) {
        if (processed < sRetired[i].base + sRetired[i].size) {
          r = &sRetired[i];
          break;
        }
      }
      if (r != nullptr) {
        // 720p60 step 1: the part of the stream the game thread wrote before an end-of-frame swap. A swap
        // happens between two commands, so a command never spans two buffers.
        AURORA_ASSERT(processed >= r->base, "FIFO processing position {} is below the retired buffer [{}, {})",
                      processed, r->base, r->base + r->size);
        const uint64_t end = std::min<uint64_t>(target, r->base + r->size);
        size = static_cast<uint32_t>(end - processed);
        retired = r->data + (processed - r->base);
      } else {
        AURORA_ASSERT(processed >= sStreamBase && target <= sStreamBase + detail::sBufferSize,
                      "FIFO processing range [{}, {}) is outside buffered range [{}, {})", processed, target,
                      sStreamBase, sStreamBase + detail::sBufferSize);
        const auto start = static_cast<uint32_t>(processed - sStreamBase);
        size = static_cast<uint32_t>(target - processed);
        live = detail::sBufferData + start;
        sLiveReading.store(true, std::memory_order_relaxed);  // 720p60 step 13 (under the mutex: a grow waits for it)
      }
    }
    if (retired != nullptr) {
      // 720p60 step 2: translated outside the lock (720p60-3 measured the game thread blocked on it at the swap). The
      // game thread never writes, grows or frees a retired buffer; it takes it back only once sProcessed (stored
      // below, after this call) is past its end.
      result = process(retired, size);
    } else {
      // 720p60 step 13: the live buffer, outside the lock as well (see sLiveReading). Cleared before sProcessed moves,
      // so whoever sees sProcessed past this range also sees the read over.
      result = process(live, size);
      sLiveReading.store(false, std::memory_order_seq_cst);
      if (sGrowWaiting.load(std::memory_order_seq_cst)) {
        sLiveReading.notify_all();
      }
    }
    stats::record_process(sStats.worker, result.bytesProcessed, now_ns() - busyStart);
    AURORA_ASSERT(result.bytesProcessed > 0 && result.bytesProcessed <= size,
                  "FIFO processor made invalid progress: processed {} of {} remaining bytes", result.bytesProcessed,
                  size);
    if (result.drawDone) {
      dispatch_draw_done();
    }
    processed += result.bytesProcessed;
    sProcessed.store(processed, order);
    notify_processed();
  }
}

// 720p60 step 2 (worker, or the caller without one): runs job number done + 1, whose stream position is reached.
void run_job(uint64_t done) noexcept {
  ZoneScopedN("FIFO stream job");
  auto& slot = sJobs[done % kJobRing];
  StreamJob fn = std::move(slot.fn);
  slot.fn = nullptr;
  const uint64_t start = now_ns();
  if (fn) {
    fn();
  }
  stats::add(sStats.worker.jobs, 1);
  stats::add(sStats.worker.jobNs, now_ns() - start);
  sJobsDone.store(done + 1, std::memory_order_release);
  notify_jobs();
}

void worker_main(std::stop_token token) noexcept {
  std::stop_callback wakeOnStop{token, wake_worker};
#if defined(__SWITCH__)
  sWorkerHandle.store(threadGetCurHandle(), std::memory_order_release);
#endif
  uint32_t placementSeen = 0;  // aleks2 (renut-lab): thread::set_placement_override
  while (true) {
    thread::repin_if_changed(thread::Affinity::Fifo, placementSeen);
    const uint32_t event = sWorkerWake.load(std::memory_order_acquire);
    const uint64_t processed = sProcessed.load(std::memory_order_relaxed);
    const uint64_t published = sPublished.load(std::memory_order_acquire);
    // 720p60 step 2: loaded after `published`. A job is queued before any command written after it is published, so
    // when `published` is past a job's position, that job is visible here and runs first.
    const uint64_t done = sJobsDone.load(std::memory_order_relaxed);
    if (done < sJobsQueued.load(std::memory_order_acquire)) {
      const uint64_t pos = sJobs[done % kJobRing].pos;
      if (processed < pos) {
        process_to(pos, std::memory_order_release);  // (queue_job published pos before queuing the job)
      }
      run_job(done);
      continue;
    }
    if (published != processed) {
      process_to(published, std::memory_order_release);
      continue;
    }

    if (token.stop_requested()) {
      break;
    }
    stats::add(sStats.worker.sleeps, 1);
    sWorkerSleeping.store(true, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (sWorkerWake.load(std::memory_order_relaxed) == event &&
        sPublished.load(std::memory_order_relaxed) == processed &&
        sJobsQueued.load(std::memory_order_relaxed) == done && !token.stop_requested()) {
      sWorkerWake.wait(event, std::memory_order_acquire);
    }
    sWorkerSleeping.store(false, std::memory_order_relaxed);
  }
}

void start_worker() {
  if (kProcessingMode != ProcessingMode::Thread || sWorkerThread.joinable()) {
    return;
  }
  sWorkerThread = thread::Thread{{
                                     .name = "Aurora FIFO processor",
#if defined(__SWITCH__)
                                     .affinity = thread::Affinity::Fifo,
#else
                                     .affinity = thread::Affinity::SharedCache,
#endif
                                 },
                                 worker_main};
}

void stop_worker() {
  if (!sWorkerThread.joinable()) {
    return;
  }
  sWorkerThread.request_stop();
  sWorkerThread.join();
}
} // namespace

ProcessingMode processing_mode() noexcept { return kProcessingMode; }

static void reset_dl_refs();

void init() {
  stop_worker();
  reset_dl_refs();

  constexpr uint32_t initialCapacity = kInitialCapacity;
  free(detail::sBufferData);
  detail::sBufferData = static_cast<uint8_t*>(malloc(initialCapacity));
  AURORA_ASSERT(detail::sBufferData != nullptr, "fifo::init: failed to allocate {} bytes", initialCapacity);
  detail::sBufferSize = 0;
  detail::sBufferCapacity = initialCapacity;
  // 720p60 step 1: the second buffer is made on the first swap.
  for (uint32_t i = 0; i < sRetiredCount; ++i) {
    free(sRetired[i].data);
  }
  sRetired = {};
  sRetiredCount = 0;
  for (uint32_t i = 0; i < sSpareCount; ++i) {
    free(sSpares[i].data);
  }
  sSpares = {};
  sSpareCount = 0;
  sPrevBeginJob = 0;
  detail::sInDisplayList = false;
  detail::sDlBuffer = nullptr;
  detail::sDlSize = 0;
  detail::sDlWritePos = 0;

  sFrameActive = false;
  sPendingDraws = 0;
  sStreamBase = 0;
  sPublished.store(0, std::memory_order_relaxed);
  sProcessed.store(0, std::memory_order_relaxed);
  sWorkerWake.store(0, std::memory_order_relaxed);
  // 720p60 step 2: no job survives a re-init (the worker is stopped above).
  for (auto& job : sJobs) {
    job = {};
  }
  sJobsQueued.store(0, std::memory_order_relaxed);
  sJobsDone.store(0, std::memory_order_relaxed);
  sFrameEndPos = 0;
  sLastJobPos = 0;

  start_worker();
}

void shutdown() {
  // 720p60 step 2: a frame handed to the worker is ended (presented) before the worker stops.
  if (sWorkerThread.joinable()) {
    wait_for_jobs();
  }
  stop_worker();
}

void begin_frame() noexcept { sFrameActive = true; }

void end_frame() noexcept {
  sFrameActive = false;
  clear_draw_cache(); // command_processor
  sFrameEndPos = sStreamBase + detail::sBufferSize;  // 720p60 step 2b (after the drain: the buffer is empty)
}

void end_frame_on_worker() noexcept { clear_draw_cache(); }

void write_data_grow(const void* data, uint32_t length) {
  const uint64_t needed64 = static_cast<uint64_t>(detail::sBufferSize) + length;
  AURORA_ASSERT(needed64 <= std::numeric_limits<uint32_t>::max(), "fifo::write_data: buffer size overflow");
  const auto needed = static_cast<uint32_t>(needed64);
  const auto doubledCapacity = static_cast<uint64_t>(detail::sBufferCapacity) * 2;
  const auto newCapacity = static_cast<uint32_t>(
      std::min<uint64_t>(std::max(doubledCapacity, needed64), std::numeric_limits<uint32_t>::max()));
  const auto grow = [newCapacity] {
    auto* resized = static_cast<uint8_t*>(realloc(detail::sBufferData, newCapacity));
    AURORA_ASSERT(resized != nullptr, "fifo::write_data: failed to allocate {} bytes", newCapacity);
    detail::sBufferData = resized;
  };
  if (sWorkerThread.joinable()) {
    std::lock_guard lock{sBufferMutex};
    // 720p60 step 13: the worker may be translating this buffer outside the mutex; no new read starts while it is
    // held, so wait for the current one to end before moving the buffer.
    sGrowWaiting.store(true, std::memory_order_seq_cst);
    while (sLiveReading.load(std::memory_order_seq_cst)) {
      sLiveReading.wait(true, std::memory_order_seq_cst);
    }
    sGrowWaiting.store(false, std::memory_order_relaxed);
    grow();
  } else {
    grow();
  }
  std::memcpy(detail::sBufferData + detail::sBufferSize, data, length);
  detail::sBufferSize = needed;
  detail::sBufferCapacity = newCapacity;
}

void publish() noexcept {
  if (!sFrameActive || kProcessingMode == ProcessingMode::Drain || detail::sInDisplayList) {
    return;
  }

  const uint64_t target = sStreamBase + detail::sBufferSize;
  if (target > sPublished.load(std::memory_order_relaxed)) {
    sPendingDraws = 0;
    stats::add(sStats.producer.publishes, 1);
    sPublished.store(target, std::memory_order_release);
    if (kProcessingMode == ProcessingMode::Thread) {
      wake_worker();
    } else {
      process_to(target, std::memory_order_relaxed);
    }
  }
}

bool accepts_ordered() noexcept {
  return sFrameActive && kProcessingMode == ProcessingMode::Thread && !detail::sInDisplayList;
}

const void* sMarkedDisplayList = nullptr;

namespace {
std::atomic<bool> sDlRefOn{true};
std::mutex sDlRefMutex;
DlRefs sDlRefs;                          // under sDlRefMutex
std::atomic<uint32_t> sDlRefPending{0};  // sDlRefs.pending(), read without the lock
std::atomic<uint64_t> sDlRefCalls{0}, sDlRefBytes{0}, sDlRefWaits{0}, sDlRefWaitNs{0};
constexpr uint32_t kDlRefMinBytes = 96;  // below this the copy is as cheap as the command
} // namespace

static void reset_dl_refs() {
  std::lock_guard lock{sDlRefMutex};
  sDlRefs = DlRefs{};  // the stream positions start again
  sDlRefPending.store(0, std::memory_order_release);
}

bool write_dl_ref(const void* data, uint32_t length) {
  if (length < kDlRefMinBytes || !sDlRefOn.load(std::memory_order_relaxed) || !accepts_ordered()) {
    return false;
  }
  std::lock_guard lock{sDlRefMutex};
  if (!sDlRefs.make_room(sProcessed.load(std::memory_order_acquire))) {
    return false;
  }
  write_u8(GX_AURORA);
  write_u16(GX_AURORA_CALL_DL_REF);
  write_u64(reinterpret_cast<uintptr_t>(data));
  write_u32(length);
  // Known before it is published, so whoever frees the memory from now on sees it.
  sDlRefs.add(reinterpret_cast<uintptr_t>(data), length, sStreamBase + detail::sBufferSize);
  sDlRefPending.store(sDlRefs.pending(), std::memory_order_release);
  sDlRefCalls.fetch_add(1, std::memory_order_relaxed);
  sDlRefBytes.fetch_add(length, std::memory_order_relaxed);
  return true;
}

// Every reference is published by the GXCallDisplayList that wrote it, in an active frame, so the worker gets to it
// without the game thread: waiting here cannot deadlock whichever thread frees.
static void release_memory(const void* data, size_t size) {
  if (sDlRefPending.load(std::memory_order_acquire) == 0) {
    return;
  }
  uint64_t target;
  {
    std::lock_guard lock{sDlRefMutex};
    target = sDlRefs.overlap(reinterpret_cast<uintptr_t>(data), size, sProcessed.load(std::memory_order_acquire));
  }
  if (target == 0 || std::this_thread::get_id() == sWorkerThread.get_id()) {
    return;  // the worker itself (a mod's callback) cannot wait for the worker
  }
  const uint64_t start = now_ns();
  while (sProcessed.load(std::memory_order_acquire) < target) {
    if (now_ns() - start > 2'000'000'000ull) {
      Log.error("dl_ref: the FIFO worker did not reach {} in 2 s (at {})", target,
                sProcessed.load(std::memory_order_relaxed));
      break;
    }
    std::this_thread::sleep_for(std::chrono::microseconds{50});
  }
  sDlRefWaits.fetch_add(1, std::memory_order_relaxed);
  sDlRefWaitNs.fetch_add(now_ns() - start, std::memory_order_relaxed);
}

DrawDoneCallback set_draw_done_callback(DrawDoneCallback callback) noexcept {
  return sDrawDoneCallback.exchange(callback, std::memory_order_acq_rel);
}

void finish_draw() noexcept {
  if (!sFrameActive || kProcessingMode == ProcessingMode::Drain || detail::sInDisplayList) {
    return;
  }
  if (++sPendingDraws >= kDrawBatchSize) {
    publish();
  }
}

void patch_u32(uint32_t offset, uint32_t val) {
  AURORA_ASSERT(!detail::sInDisplayList && offset <= detail::sBufferSize &&
                    sizeof(uint32_t) <= detail::sBufferSize - offset,
                "fifo::patch_u32: invalid patch offset {} (buffer size {})", offset, detail::sBufferSize);
  AURORA_ASSERT(sStreamBase + offset >= sPublished.load(std::memory_order_relaxed),
                "fifo::patch_u32: offset {} is below the published watermark", offset);
  const auto out = bswap(val);
  std::memcpy(detail::sBufferData + offset, &out, sizeof(out));
}

void begin_display_list(uint8_t* buf, uint32_t size) {
  detail::sInDisplayList = true;
  detail::sDlBuffer = buf;
  detail::sDlSize = size;
  detail::sDlWritePos = 0;
}

uint32_t end_display_list() {
  detail::sInDisplayList = false;
  const uint32_t bytesWritten = detail::sDlWritePos;
  const uint32_t padded = (bytesWritten + 31) & ~31u;
  while (detail::sDlWritePos < padded && detail::sDlWritePos < detail::sDlSize) {
    detail::sDlBuffer[detail::sDlWritePos++] = 0;
  }
  detail::sDlBuffer = nullptr;
  detail::sDlSize = 0;
  detail::sDlWritePos = 0;
  return padded;
}

bool in_display_list() { return detail::sInDisplayList; }

namespace {
// 720p60 step 1 (game thread): the stream up to `target` stays readable by the worker as the retired buffer, and the game
// thread goes on in the spare one, which starts at `target`. The previous retired buffer must be reclaimed first: there
// is never more than one. Step 2: hand_over_frame retires too; the next hand-over or drain takes it back.
void retire_buffer(uint64_t target) {
  SpareBuffer spare;
  if (sSpareCount > 0) {
    spare = sSpares[--sSpareCount];
    sSpares[sSpareCount] = {};
  } else {
    spare.data = static_cast<uint8_t*>(malloc(kInitialCapacity));
    AURORA_ASSERT(spare.data != nullptr, "fifo: failed to allocate another stream buffer ({} bytes)", kInitialCapacity);
    spare.capacity = kInitialCapacity;
  }
  std::lock_guard lock{sBufferMutex};
  AURORA_ASSERT(sRetiredCount < kMaxRetired, "fifo: {} retired stream buffers already in use", sRetiredCount);
  AURORA_ASSERT(target == sStreamBase + detail::sBufferSize, "fifo: retiring at {} but the buffer ends at {}", target,
                sStreamBase + detail::sBufferSize);
  sRetired[sRetiredCount++] = {
      .data = detail::sBufferData,
      .base = sStreamBase,
      .size = detail::sBufferSize,
      .capacity = detail::sBufferCapacity,
  };
  detail::sBufferData = spare.data;
  detail::sBufferCapacity = spare.capacity;
  detail::sBufferSize = 0;
  sStreamBase = target;
}

// 720p60 step 2 (game thread): every retired buffer the worker is past becomes a spare (step 10: oldest first; the
// others stay retired).
void reclaim_retired() {
  const uint64_t processed = sProcessed.load(std::memory_order_acquire);
  std::lock_guard lock{sBufferMutex};
  uint32_t done = 0;
  while (done < sRetiredCount && processed >= sRetired[done].base + sRetired[done].size) {
    AURORA_ASSERT(sSpareCount < kMaxRetired, "fifo: {} spare stream buffers already", sSpareCount);
    sSpares[sSpareCount++] = {.data = sRetired[done].data, .capacity = sRetired[done].capacity};
    ++done;
  }
  for (uint32_t i = done; i < sRetiredCount; ++i) {
    sRetired[i - done] = sRetired[i];
  }
  for (uint32_t i = sRetiredCount - done; i < sRetiredCount; ++i) {
    sRetired[i] = {};
  }
  sRetiredCount -= done;
}

uint64_t retired_end(uint32_t i) { return sRetired[i].base + sRetired[i].size; }
} // namespace

void drain(DrainSite site) {
  const DrainSite countedAs = stats::resolve_site(site, sDrainTag);
  // 720p60 step 2: with stream jobs an empty buffer is not enough to return at once: a job (the end of the previous
  // frame, the begin of this one) or a retired buffer may still be ahead of the worker.
  const uint64_t jobs = sJobsQueued.load(std::memory_order_relaxed);  // (game thread: the only writer)
  if (detail::sBufferSize == 0 && sJobsDone.load(std::memory_order_acquire) >= jobs &&
      sProcessed.load(std::memory_order_acquire) >= sStreamBase) {
    stats::record_drain(sStats.producer, countedAs, false, 0);
    return;
  }

  ZoneScoped;
  const uint64_t target = sStreamBase + detail::sBufferSize;
  if (target > sPublished.load(std::memory_order_relaxed)) {
    stats::add(sStats.producer.publishes, 1);
  }

  bool waited = false;
  uint64_t waitNs = 0;
  // 720p60 step 1: the end of frame retires this buffer before waiting (end_frame_mode double); see sEndFrameMode.
  const bool swap = kProcessingMode == ProcessingMode::Thread && site == DrainSite::EndFrame &&
                    sEndFrameMode.load(std::memory_order_relaxed) == 1 && detail::sBufferSize > 0;
  if (swap) {
    if (sRetiredCount > 0) {
      // Left by an async hand-over just before a switch to double: the worker must be past them first.
      uint64_t ignored = 0;
      wait_worker(retired_end(sRetiredCount - 1), 0, ignored);
      reclaim_retired();
    }
    retire_buffer(target);
  }
  switch (kProcessingMode) {
  case ProcessingMode::Drain:
  case ProcessingMode::Inline: {
    // The caller translates the rest itself: that is its wait.
    const uint64_t start = now_ns();
    sPublished.store(target, std::memory_order_relaxed);
    waited = sProcessed.load(std::memory_order_relaxed) < target;
    process_to(target, std::memory_order_relaxed);
    waitNs = waited ? now_ns() - start : 0;
    break;
  }
  case ProcessingMode::Thread: {
    if (target > sPublished.load(std::memory_order_relaxed)) {
      sPublished.store(target, std::memory_order_release);
    }
    wake_worker();
    // 720p60 step 2: and every job queued so far (queue_job): the worker is then idle and its state the caller's.
    waited = wait_worker(target, jobs, waitNs);
    break;
  }
  }
  stats::record_drain(sStats.producer, countedAs, waited, waitNs);

  // The worker has passed `target`, so the end of any retired buffer: they become spares.
  reclaim_retired();
  AURORA_ASSERT(sRetiredCount == 0 || swap, "fifo: a retired stream buffer left after a drain");
  if (!swap) {
    std::lock_guard lock{sBufferMutex};
    sStreamBase = target;
    detail::sBufferSize = 0;
  }
  sPendingDraws = 0;
}

bool async_frames_enabled() noexcept {
  return kProcessingMode == ProcessingMode::Thread && sEndFrameMode.load(std::memory_order_relaxed) == 2;
}

namespace {
// `pos`: a stream position no job queued before is past, and no further than what is written.
uint64_t queue_job_at(uint64_t pos, StreamJob job) {
  const uint64_t queued = sJobsQueued.load(std::memory_order_relaxed);  // (game thread: the only writer)
  AURORA_ASSERT(pos <= sStreamBase + detail::sBufferSize, "fifo: job position {} is past the stream end {}", pos,
                sStreamBase + detail::sBufferSize);
  AURORA_ASSERT(pos >= sLastJobPos, "fifo: job position {} is before the previous job's {}", pos, sLastJobPos);
  sLastJobPos = pos;
  if (kProcessingMode != ProcessingMode::Thread) {
    // No worker: the caller is the worker. Translate up to here, then run it.
    sPublished.store(pos, std::memory_order_relaxed);
    process_to(pos, std::memory_order_relaxed);
    sJobs[queued % kJobRing] = {.pos = pos, .fn = std::move(job)};
    sJobsQueued.store(queued + 1, std::memory_order_relaxed);
    run_job(queued);
    return queued + 1;
  }
  if (queued - sJobsDone.load(std::memory_order_acquire) >= kJobRing) {
    uint64_t ignored = 0;
    wait_worker(0, queued - kJobRing + 1, ignored);  // the ring is full: its oldest job frees a slot
  }
  sJobs[queued % kJobRing] = {.pos = pos, .fn = std::move(job)};
  if (pos > sPublished.load(std::memory_order_relaxed)) {
    stats::add(sStats.producer.publishes, 1);
    sPublished.store(pos, std::memory_order_release);  // before the job: see worker_main
  }
  sPendingDraws = 0;
  sJobsQueued.store(queued + 1, std::memory_order_release);
  wake_worker();
  return queued + 1;
}
} // namespace

uint64_t queue_job(StreamJob job) { return queue_job_at(sStreamBase + detail::sBufferSize, std::move(job)); }

uint64_t queue_begin_job(StreamJob job) {
  // Before the commands written since the last frame ended (sFrameEndPos), unless some are published already: those
  // were translated outside a frame (as in the synchronous path), so the job cannot go before them.
  const uint64_t pos = std::max(sFrameEndPos, sPublished.load(std::memory_order_relaxed));
  return queue_job_at(pos, std::move(job));
}

void hand_over_frame(uint64_t beginJob, StreamJob endJob) {
  ZoneScoped;
  const DrainSite countedAs = stats::resolve_site(DrainSite::EndFrame, sDrainTag);
  // One frame of slack: this frame was begun on the worker (its begin job ran: the gfx frame slot and staging buffer
  // are acquired), which also puts the worker past the previous frame's commands, so the retired buffer is free.
  // 720p60 step 10: two frames of slack (aurora_gx_set_frame_slack 2): only the previous frame must have begun, and
  // the worker be past the frame before it; the previous frame's commands may still be in their retired buffer.
  const bool two = sFrameSlack.load(std::memory_order_relaxed) >= 2 && sPrevBeginJob != 0;
  uint64_t target = 0;
  uint64_t jobs = beginJob;
  if (two) {
    target = sRetiredCount >= 2 ? retired_end(sRetiredCount - 2) : 0;
    jobs = sPrevBeginJob;
  } else if (sRetiredCount > 0) {
    target = retired_end(sRetiredCount - 1);
  }
  uint64_t waitNs = 0;
  const bool waited = wait_worker(target, jobs, waitNs);
  stats::record_drain(sStats.producer, countedAs, waited, waitNs);
  reclaim_retired();
  AURORA_ASSERT(sRetiredCount < kMaxRetired, "fifo: {} retired stream buffers after the hand-over wait",
                sRetiredCount);
  sPrevBeginJob = beginJob;
  if (detail::sBufferSize > 0) {
    retire_buffer(sStreamBase + detail::sBufferSize);
  }
  queue_job(std::move(endJob));
  sFrameActive = false;
  sFrameEndPos = sStreamBase;  // 720p60 step 2b: the retired buffer's end
}

void wait_for_jobs() {
  // 720p60 step 2b: up to what is published only. Commands written between frames are not published (publish needs a
  // begun frame); waiting for them hung (the host test found it after the 720p60-4 crash).
  uint64_t ignored = 0;
  wait_worker(sPublished.load(std::memory_order_relaxed), sJobsQueued.load(std::memory_order_relaxed), ignored);
}

stats::Counters& counters() noexcept { return sStats; }

} // namespace aurora::gx::fifo

extern "C" void aurora_gx_set_dl_ref(bool on) {
  aurora::gx::fifo::sDlRefOn.store(on, std::memory_order_relaxed);
}

extern "C" void aurora_gx_mark_display_list(const void* list) { aurora::gx::fifo::sMarkedDisplayList = list; }

extern "C" void aurora_gx_release_memory(const void* data, size_t size) {
  aurora::gx::fifo::release_memory(data, size);
}

extern "C" void aurora_gx_dl_ref_stats(AuroraDlRefStats* out) {
  using namespace aurora::gx::fifo;
  if (out != nullptr) {
    *out = {sDlRefCalls.load(std::memory_order_relaxed), sDlRefBytes.load(std::memory_order_relaxed),
            sDlRefWaits.load(std::memory_order_relaxed), sDlRefWaitNs.load(std::memory_order_relaxed)};
  }
}

extern "C" void aurora_gx_set_fifo_quiet(bool on) {
  aurora::gx::fifo::sQuiet.store(on, std::memory_order_relaxed);
  // Whoever may be asleep under the old rule is woken once under the new one.
  aurora::gx::fifo::sWorkerWake.fetch_add(1, std::memory_order_release);
  aurora::gx::fifo::sWorkerWake.notify_all();
  aurora::gx::fifo::sProcessed.notify_all();
}

namespace aurora::gx::fifo {

DrainSite set_drain_tag(DrainSite tag) noexcept {
  const DrainSite previous = sDrainTag;
  sDrainTag = static_cast<size_t>(tag) < kDrainSiteCount ? tag : kUntagged;
  return previous;
}

const uint8_t* get_buffer_data() { return detail::sBufferData; }
uint32_t get_buffer_size() { return detail::sBufferSize; }

void clear_buffer() {
  const uint64_t processed = sProcessed.load(std::memory_order_acquire);
  AURORA_ASSERT(sPublished.load(std::memory_order_acquire) == processed,
                "fifo::clear_buffer: published commands are still pending");
  std::lock_guard lock{sBufferMutex};
  sStreamBase = processed;
  detail::sBufferSize = 0;
  sPendingDraws = 0;
}

} // namespace aurora::gx::fifo

extern "C" void aurora_gx_set_frame_slack(uint32_t frames) {
  aurora::gx::fifo::sFrameSlack.store(frames >= 2 ? 2u : 1u, std::memory_order_relaxed);  // 720p60 step 10
}

extern "C" uint32_t aurora_gx_get_frame_slack(void) {
  return aurora::gx::fifo::sFrameSlack.load(std::memory_order_relaxed);
}

extern "C" void aurora_gx_set_end_frame_mode(uint32_t mode) {
  aurora::gx::fifo::sEndFrameMode.store(mode <= 2 ? mode : 0, std::memory_order_relaxed);  // 720p60 step 2: 2 = async
}

extern "C" uint32_t aurora_gx_get_end_frame_mode(void) {
  return aurora::gx::fifo::sEndFrameMode.load(std::memory_order_relaxed);
}

extern "C" AuroraFifoDrainSite aurora_gx_fifo_set_drain_tag(AuroraFifoDrainSite tag) {
  using aurora::gx::fifo::DrainSite;
  const auto value = static_cast<unsigned>(tag);
  const DrainSite next = value < aurora::gx::fifo::kDrainSiteCount ? static_cast<DrainSite>(value)
                                                                   : aurora::gx::fifo::kUntagged;
  return static_cast<AuroraFifoDrainSite>(aurora::gx::fifo::set_drain_tag(next));
}

extern "C" uint32_t aurora_gx_fifo_thread_handle(void) {
  return sWorkerHandle.load(std::memory_order_acquire);
}

extern "C" void aurora_gx_fifo_stats(AuroraFifoStats* out) {
  if (out == nullptr) {
    return;
  }
  using aurora::gx::fifo::stats::get;
  const auto& c = aurora::gx::fifo::counters();
  *out = {};
  out->busy_ns = get(c.worker.busyNs);
  out->processed_bytes = get(c.worker.processedBytes);
  out->process_calls = get(c.worker.processCalls);
  out->worker_sleeps = get(c.worker.sleeps);
  out->publishes = get(c.producer.publishes);
  out->wake_requests = get(c.producer.wakeRequests);
  out->drains = {get(c.producer.total.calls), get(c.producer.total.waits), get(c.producer.total.waitNs)};
  static_assert(aurora::gx::fifo::kDrainSiteCount == AURORA_FIFO_DRAIN_SITE_COUNT);
  for (size_t i = 0; i < aurora::gx::fifo::kDrainSiteCount; ++i) {
    const auto& site = c.producer.sites[i];
    out->drain_sites[i] = {get(site.calls), get(site.waits), get(site.waitNs)};
  }
  out->processing_mode = static_cast<uint32_t>(aurora::gx::fifo::processing_mode());
  out->jobs = get(c.worker.jobs);  // 720p60 step 2
  out->job_ns = get(c.worker.jobNs);
}
