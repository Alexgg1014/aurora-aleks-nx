#include "render_worker.hpp"

#include "../thread.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>

#include <tracy/Tracy.hpp>
#ifdef __SWITCH__
#include <switch.h>
#endif

namespace aurora::gfx::render_worker {
namespace {
constexpr size_t QueueCapacity = 256;
constexpr auto IdlePumpInterval = std::chrono::milliseconds{1};

BoundedQueue g_queue{QueueCapacity};
thread::Thread g_thread;
std::atomic_bool g_running = false;
std::atomic_size_t g_pendingItems = 0;
std::thread::id g_workerThreadId;
// aleks2 (H35): written by the worker only, read by anyone.
std::atomic<uint64_t> g_itemsRun{0};
std::atomic<uint64_t> g_workNs{0};
// aleks2 (deko3d P1): the worker thread's own CPU time (kernel tick count), sampled after each end of frame
std::atomic<uint64_t> g_threadCpuNs{0};

void sample_thread_cpu() noexcept {
#ifdef __SWITCH__
  u64 ticks = 0;
  if (R_SUCCEEDED(svcGetInfo(&ticks, InfoType_ThreadTickCount, CUR_THREAD_HANDLE, UINT64_MAX))) {
    g_threadCpuNs.store(armTicksToNs(ticks), std::memory_order_relaxed);
  }
#endif
}

uint64_t steady_ns() noexcept {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

void complete_sync(const std::shared_ptr<SyncState>& sync) {
  if (!sync) {
    return;
  }
  ZoneScoped;
  {
    std::lock_guard lock{sync->mutex};
    sync->complete = true;
  }
  sync->cv.notify_all();
}

void worker_main(std::stop_token token) {
  g_workerThreadId = std::this_thread::get_id();

  while (true) {
    bool closed = false;
    auto item = g_queue.pop_for(IdlePumpInterval, closed);
    if (!item) {
      if (closed || token.stop_requested()) {
        break;
      }
      continue;
    }

    if (item->work) {
      ZoneScopedN("QueueItem work");
      const uint64_t start = steady_ns();
      item->work();
      g_workNs.store(g_workNs.load(std::memory_order_relaxed) + (steady_ns() - start), std::memory_order_relaxed);
    }
    g_itemsRun.store(g_itemsRun.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    if (item->type == ItemType::EndFrame) {
      sample_thread_cpu();
    }
    complete_sync(item->sync);
    g_pendingItems.fetch_sub(1, std::memory_order_acq_rel);
    if (item->type == ItemType::Shutdown) {
      break;
    }
  }

  g_workerThreadId = {};
}

void enqueue(QueueItem item) {
  ZoneScoped;
  if (is_worker_thread()) {
    if (item.work) {
      item.work();
    }
    complete_sync(item.sync);
    return;
  }

  if (!g_running.load(std::memory_order_acquire)) {
    if (item.work) {
      item.work();
    }
    complete_sync(item.sync);
    return;
  }

  g_pendingItems.fetch_add(1, std::memory_order_acq_rel);
  if (!g_queue.push(std::move(item))) {
    g_pendingItems.fetch_sub(1, std::memory_order_acq_rel);
  }
}
} // namespace

// aleks2 (H35): declared in render_worker.hpp, so they live here, outside the anonymous
// namespace -- inside it they were different, internal functions and nothing else could link
// to these. The counters they read stay private above.
uint64_t items_run() noexcept { return g_itemsRun.load(std::memory_order_relaxed); }
uint64_t work_ns() noexcept { return g_workNs.load(std::memory_order_relaxed); }
uint64_t thread_cpu_ns() noexcept { return g_threadCpuNs.load(std::memory_order_relaxed); }

BoundedQueue::BoundedQueue(size_t capacity) : m_capacity(capacity) {}

bool BoundedQueue::push(QueueItem item) {
  ZoneScoped;
  {
    std::unique_lock lock{m_mutex};
    if (!m_closed && m_items.size() >= m_capacity) {
      ++m_fullWaiters;
      m_notFull.wait(lock, [&] { return m_closed || m_items.size() < m_capacity; });
      --m_fullWaiters;
    }
    if (m_closed) {
      return false;
    }
    m_items.emplace_back(std::move(item));
  }
  m_seq.fetch_add(1, std::memory_order_seq_cst);
  wake_consumer();
  return true;
}

// Called after m_seq moved. Pairs with pop_for: the consumer stores m_sleeping then loads m_seq, the producer adds to
// m_seq then exchanges m_sleeping (all seq_cst), so either the consumer sees the new m_seq and does not sleep, or the
// producer sees it asleep. Taking m_wakeMutex before notifying means the consumer is already waiting on m_wake (it
// holds m_wakeMutex from storing m_sleeping until the wait releases it).
void BoundedQueue::wake_consumer() {
  if (!m_sleeping.exchange(false, std::memory_order_seq_cst)) {
    return;
  }
  { std::lock_guard lock{m_wakeMutex}; }
  m_wake.notify_one();
}

std::optional<QueueItem> BoundedQueue::pop_for(std::chrono::milliseconds timeout, bool& closed) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (true) {
    const uint64_t seen = m_seq.load(std::memory_order_seq_cst);
    {
      std::unique_lock lock{m_mutex};
      closed = m_closed && m_items.empty();
      if (!m_items.empty()) {
        auto item = std::move(m_items.front());
        m_items.pop_front();
        const bool producerWaiting = m_fullWaiters != 0;
        lock.unlock();
        if (producerWaiting) {
          m_notFull.notify_one();
        }
        return item;
      }
      if (m_closed) {
        return std::nullopt;
      }
    }
    std::unique_lock wakeLock{m_wakeMutex};
    m_sleeping.store(true, std::memory_order_seq_cst);
    if (m_seq.load(std::memory_order_seq_cst) == seen) {
      m_wake.wait_until(wakeLock, deadline, [&] { return m_seq.load(std::memory_order_seq_cst) != seen; });
    }
    m_sleeping.store(false, std::memory_order_relaxed);
    if (m_seq.load(std::memory_order_seq_cst) == seen) {
      return std::nullopt; // timed out with nothing pushed
    }
  }
}

void BoundedQueue::close() {
  {
    std::lock_guard lock{m_mutex};
    m_closed = true;
  }
  m_notFull.notify_all();
  m_seq.fetch_add(1, std::memory_order_seq_cst);
  wake_consumer();
}

void BoundedQueue::reset() {
  {
    std::lock_guard lock{m_mutex};
    m_items.clear();
    m_closed = false;
  }
  m_notFull.notify_all();
}

size_t BoundedQueue::size() const {
  std::lock_guard lock{m_mutex};
  return m_items.size();
}

FrameSlotPool::FrameSlotPool(size_t slotCount) : m_freeSlots(slotCount, true) {}

size_t FrameSlotPool::acquire() {
  std::unique_lock lock{m_mutex};
  m_cv.wait(lock, [&] {
    for (const bool free : m_freeSlots) {
      if (free) {
        return true;
      }
    }
    return false;
  });
  for (size_t i = 0; i < m_freeSlots.size(); ++i) {
    if (m_freeSlots[i]) {
      m_freeSlots[i] = false;
      return i;
    }
  }
  return 0;
}

std::optional<size_t> FrameSlotPool::try_acquire() {
  std::lock_guard lock{m_mutex};
  for (size_t i = 0; i < m_freeSlots.size(); ++i) {
    if (m_freeSlots[i]) {
      m_freeSlots[i] = false;
      return i;
    }
  }
  return std::nullopt;
}

void FrameSlotPool::release(size_t slot) {
  {
    std::lock_guard lock{m_mutex};
    if (slot < m_freeSlots.size()) {
      m_freeSlots[slot] = true;
    }
  }
  m_cv.notify_one();
}

void FrameSlotPool::reset() {
  {
    std::lock_guard lock{m_mutex};
    std::fill(m_freeSlots.begin(), m_freeSlots.end(), true);
  }
  m_cv.notify_all();
}

size_t FrameSlotPool::free_count() const {
  std::lock_guard lock{m_mutex};
  return static_cast<size_t>(std::ranges::count(m_freeSlots, true));
}

void initialize() {
  if (g_running.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  g_queue.reset();
  g_pendingItems.store(0, std::memory_order_release);
  g_thread = thread::Thread{{
                                .name = "Aurora render worker",
                                .affinity = thread::Affinity::Render,
                            },
                            worker_main};
}

void shutdown() {
  if (!g_running.load(std::memory_order_acquire)) {
    return;
  }
  enqueue({
      .type = ItemType::Shutdown,
  });
  if (g_thread.joinable()) {
    g_thread.join();
  }
  g_running.store(false, std::memory_order_release);
  g_queue.close();
  g_queue.reset();
  g_pendingItems.store(0, std::memory_order_release);
}

void enqueue_begin_frame(uint64_t frameId, WorkCallback work) {
  enqueue({
      .type = ItemType::BeginFrame,
      .frameId = frameId,
      .work = std::move(work),
  });
}

void enqueue_encode_pass(uint64_t frameId, uint32_t passIndex, WorkCallback work) {
  enqueue({
      .type = ItemType::EncodePass,
      .frameId = frameId,
      .passIndex = passIndex,
      .work = std::move(work),
  });
}

void enqueue_end_frame(uint64_t frameId, WorkCallback work) {
  enqueue({
      .type = ItemType::EndFrame,
      .frameId = frameId,
      .work = std::move(work),
  });
}

void enqueue_work(WorkCallback work) {
  enqueue({
      .type = ItemType::Sync,
      .work = std::move(work),
  });
}

void synchronize() {
  if (is_worker_thread()) {
    return;
  }

  ZoneScoped;
  auto sync = std::make_shared<SyncState>();
  enqueue({
      .type = ItemType::Sync,
      .sync = sync,
  });
  std::unique_lock lock{sync->mutex};
  sync->cv.wait(lock, [&] { return sync->complete; });
}

bool is_worker_thread() noexcept { return g_workerThreadId == std::this_thread::get_id(); }

bool is_idle() noexcept { return g_pendingItems.load(std::memory_order_acquire) == 0; }

} // namespace aurora::gfx::render_worker
