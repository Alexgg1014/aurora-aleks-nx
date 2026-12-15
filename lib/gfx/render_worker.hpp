#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace aurora::gfx::render_worker {

enum class ItemType : uint8_t {
  BeginFrame,
  EncodePass,
  EndFrame,
  Sync,
  Shutdown,
};

using WorkCallback = std::function<void()>;

struct SyncState {
  std::mutex mutex;
  std::condition_variable cv;
  bool complete = false;
};

struct QueueItem {
  ItemType type = ItemType::Sync;
  uint64_t frameId = 0;
  uint32_t passIndex = 0;
  WorkCallback work;
  std::shared_ptr<SyncState> sync;
};

class BoundedQueue {
public:
  explicit BoundedQueue(size_t capacity);

  bool push(QueueItem item);
  std::optional<QueueItem> pop_for(std::chrono::milliseconds timeout, bool& closed);
  void close();
  void reset();
  [[nodiscard]] size_t size() const;

private:
  size_t m_capacity = 0;
  mutable std::mutex m_mutex;
  std::condition_variable m_notFull;
  size_t m_fullWaiters = 0; // producers waiting on m_notFull (under m_mutex): a pop notifies only when there are some
  std::deque<QueueItem> m_items;
  bool m_closed = false;
  // aleks2 (720p60 step 15): the consumer sleeps on its own mutex and condition variable, not on m_mutex. On Horizon
  // a woken condvar waiter is handed its mutex before it runs, so with one shared mutex the producer's next push
  // blocked (svcArbitrateLock) until the render worker was scheduled: 2.4 % of the FIFO worker's time at Hyrule
  // Field. m_seq counts pushes and closes; a producer wakes the consumer only when it is asleep (m_sleeping), and only
  // the first such producer takes m_wakeMutex.
  std::atomic<uint64_t> m_seq{0};
  std::atomic<bool> m_sleeping{false};
  std::mutex m_wakeMutex;
  std::condition_variable m_wake;
  void wake_consumer();
};

class FrameSlotPool {
public:
  explicit FrameSlotPool(size_t slotCount);

  size_t acquire();
  std::optional<size_t> try_acquire();
  void release(size_t slot);
  void reset();
  [[nodiscard]] size_t free_count() const;

private:
  mutable std::mutex m_mutex;
  std::condition_variable m_cv;
  std::vector<bool> m_freeSlots;
};

void initialize();
void shutdown();

void enqueue_begin_frame(uint64_t frameId, WorkCallback work);
void enqueue_encode_pass(uint64_t frameId, uint32_t passIndex, WorkCallback work);
void enqueue_end_frame(uint64_t frameId, WorkCallback work);
void enqueue_work(WorkCallback work);
void synchronize();

bool is_worker_thread() noexcept;
// aleks2 (H35): items run on the worker and the time spent running them, since launch.
uint64_t items_run() noexcept;
uint64_t work_ns() noexcept;
// aleks2 (deko3d P1): the worker thread's CPU time (thread ticks; 0 off the Switch), sampled at each end of frame
uint64_t thread_cpu_ns() noexcept;
bool is_idle() noexcept;

} // namespace aurora::gfx::render_worker
