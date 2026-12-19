#include <atomic>
#include "thread.hpp"

#include <SDL3/SDL_thread.h>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(__SWITCH__)
#include <pthread.h>
#include <switch.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#elif defined(__APPLE__)
#include <pthread.h>
#endif

namespace aurora::thread {
namespace {
struct Processor {
  uint16_t group = 0;
  uint32_t number = 0;
};

struct CacheDomain {
  std::vector<Processor> processors;
  uint8_t cacheLevel = 0;
};

std::mutex sDomainMutex;
std::optional<CacheDomain> sDomain;
bool sDomainConfigured = false;

#if defined(__linux__)
bool get_current_thread_affinity(cpu_set_t& set) noexcept {
#if defined(__ANDROID__)
  return sched_getaffinity(pid_t{0}, sizeof(set), &set) == 0;
#else
  return pthread_getaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#endif
}

bool set_current_thread_affinity(const cpu_set_t& set) noexcept {
#if defined(__ANDROID__)
  return sched_setaffinity(pid_t{0}, sizeof(set), &set) == 0;
#else
  return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#endif
}

std::optional<std::string> read_line(const std::string& path) {
  std::ifstream input{path};
  std::string value;
  if (!std::getline(input, value) || value.empty()) {
    return std::nullopt;
  }
  return value;
}

std::vector<uint32_t> parse_cpu_list(const std::string& list) {
  std::vector<uint32_t> cpus;
  size_t tokenStart = 0;
  while (tokenStart < list.size()) {
    const size_t tokenEnd = list.find(',', tokenStart);
    const size_t end = tokenEnd == std::string::npos ? list.size() : tokenEnd;
    const size_t dash = list.find('-', tokenStart);

    uint32_t first = 0;
    const char* firstBegin = list.data() + tokenStart;
    const char* firstEnd = list.data() + (dash < end ? dash : end);
    if (std::from_chars(firstBegin, firstEnd, first).ec != std::errc{}) {
      return {};
    }

    uint32_t last = first;
    if (dash < end) {
      const char* lastBegin = list.data() + dash + 1;
      const char* lastEnd = list.data() + end;
      if (std::from_chars(lastBegin, lastEnd, last).ec != std::errc{} || last < first) {
        return {};
      }
    }

    for (uint32_t cpu = first; cpu <= last; ++cpu) {
      cpus.push_back(cpu);
      if (cpu == UINT32_MAX) {
        break;
      }
    }
    tokenStart = end + 1;
  }
  return cpus;
}

std::optional<CacheDomain> find_cache_domain() {
  const int currentCpu = sched_getcpu();
  if (currentCpu < 0) {
    return std::nullopt;
  }

  CacheDomain best;
  const std::string cacheRoot = "/sys/devices/system/cpu/cpu" + std::to_string(currentCpu) + "/cache";
  for (uint32_t index = 0; index < 32; ++index) {
    const std::string indexRoot = cacheRoot + "/index" + std::to_string(index);
    const auto levelText = read_line(indexRoot + "/level");
    const auto type = read_line(indexRoot + "/type");
    const auto cpuList = read_line(indexRoot + "/shared_cpu_list");
    if (!levelText || !type || !cpuList || (*type != "Unified" && *type != "Data")) {
      continue;
    }

    uint32_t level = 0;
    if (std::from_chars(levelText->data(), levelText->data() + levelText->size(), level).ec != std::errc{} ||
        level <= best.cacheLevel) {
      continue;
    }

    const auto cpus = parse_cpu_list(*cpuList);
    if (std::find(cpus.begin(), cpus.end(), static_cast<uint32_t>(currentCpu)) == cpus.end()) {
      continue;
    }

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (!get_current_thread_affinity(allowed)) {
      continue;
    }

    CacheDomain candidate;
    candidate.cacheLevel = static_cast<uint8_t>(level);
    for (const uint32_t cpu : cpus) {
      if (cpu < CPU_SETSIZE && CPU_ISSET(static_cast<int>(cpu), &allowed)) {
        candidate.processors.push_back({.number = cpu});
      }
    }
    if (!candidate.processors.empty()) {
      best = std::move(candidate);
    }
  }

  if (best.processors.empty()) {
    return std::nullopt;
  }
  return best;
}

bool apply_cache_domain(const CacheDomain& domain) noexcept {
  cpu_set_t set;
  CPU_ZERO(&set);
  for (const auto& processor : domain.processors) {
    if (processor.number < CPU_SETSIZE) {
      CPU_SET(static_cast<int>(processor.number), &set);
    }
  }
  return set_current_thread_affinity(set);
}
#elif defined(_WIN32)
std::optional<CacheDomain> find_cache_domain() {
  PROCESSOR_NUMBER currentProcessor{};
  GetCurrentProcessorNumberEx(&currentProcessor);

  DWORD bufferSize = 0;
  GetLogicalProcessorInformationEx(RelationCache, nullptr, &bufferSize);
  if (bufferSize == 0 || GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
    return std::nullopt;
  }

  std::vector<uint8_t> buffer(bufferSize);
  auto* first = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
  if (!GetLogicalProcessorInformationEx(RelationCache, first, &bufferSize)) {
    return std::nullopt;
  }

  CacheDomain best;
  size_t offset = 0;
  while (offset < bufferSize) {
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);
    const auto& cache = info->Cache;
    const KAFFINITY currentMask = KAFFINITY{1} << currentProcessor.Number;
    if ((cache.Type == CacheUnified || cache.Type == CacheData) && cache.Level > best.cacheLevel &&
        cache.GroupMask.Group == currentProcessor.Group && (cache.GroupMask.Mask & currentMask) != 0) {
      GROUP_AFFINITY allowed{};
      KAFFINITY mask = cache.GroupMask.Mask;
      if (GetThreadGroupAffinity(GetCurrentThread(), &allowed) && allowed.Group == cache.GroupMask.Group) {
        mask &= allowed.Mask;
      }

      CacheDomain candidate;
      candidate.cacheLevel = cache.Level;
      constexpr uint32_t bits = sizeof(KAFFINITY) * 8;
      for (uint32_t number = 0; number < bits; ++number) {
        if ((mask & (KAFFINITY{1} << number)) != 0) {
          candidate.processors.push_back({.group = cache.GroupMask.Group, .number = number});
        }
      }
      if (!candidate.processors.empty()) {
        best = std::move(candidate);
      }
    }
    if (info->Size == 0) {
      break;
    }
    offset += info->Size;
  }

  if (best.processors.empty()) {
    return std::nullopt;
  }
  return best;
}

bool apply_cache_domain(const CacheDomain& domain) noexcept {
  GROUP_AFFINITY affinity{};
  affinity.Group = domain.processors.front().group;
  for (const auto& processor : domain.processors) {
    if (processor.group == affinity.Group && processor.number < sizeof(KAFFINITY) * 8) {
      affinity.Mask |= KAFFINITY{1} << processor.number;
    }
  }
  return SetThreadGroupAffinity(GetCurrentThread(), &affinity, nullptr) != 0;
}
#else
std::optional<CacheDomain> find_cache_domain() { return std::nullopt; }
bool apply_cache_domain(const CacheDomain&) noexcept { return false; }
#endif

#if defined(__SWITCH__)
// Horizon gives an application cores 0, 1 and 2 and keeps core 3 for the system. Each
// kind of thread gets a set of cores it may run on and the one it starts on:
//
//   Logic    cores 0-1, starts on 0   the game thread
//   Fifo     core 1                   GX to WebGPU translation. The game thread
//                                     blocks on this worker every frame, so
//                                     whatever shares its core is taken out of
//                                     the frame.
//   Render   core 2                   only submits command buffers, mostly idle
//   Compile  core 2                   shader compilation, at low priority so it
//                                     fills the gaps on the render core. It must
//                                     never share the FIFO core: a compile there
//                                     would cost the frame twice, once for the
//                                     compile and once for the translation it
//                                     displaced.
struct CorePlacement {
  uint32_t allowed;  // bit n set: may run on core n
  int32_t start;
};

// aleks2 (renut-lab): overrides per affinity, read by switch_placement; bumping the generation makes the threads
// that watch it (repin_if_changed) apply the new placement.
std::atomic<uint32_t> sOverrideMask[8]{};
std::atomic<int32_t> sOverrideStart[8]{};
std::atomic<uint32_t> sOverrideGeneration{0};

std::optional<CorePlacement> switch_placement(Affinity affinity) noexcept {
  const auto index = static_cast<size_t>(affinity);
  if (index < 8) {
    if (const uint32_t mask = sOverrideMask[index].load(std::memory_order_acquire); mask != 0) {
      return CorePlacement{mask, sOverrideStart[index].load(std::memory_order_relaxed)};
    }
  }
  switch (affinity) {
  case Affinity::Logic:
    return CorePlacement{0b011, 0};
  case Affinity::Fifo:
    return CorePlacement{0b010, 1};
  case Affinity::Render:
  case Affinity::Compile:
    return CorePlacement{0b100, 2};
  default:
    return std::nullopt;
  }
}
#endif

void pin_shared_cache() noexcept {
  std::lock_guard lock{sDomainMutex};
  if (!sDomainConfigured) {
    auto domain = find_cache_domain();
    if (domain && apply_cache_domain(*domain)) {
      sDomain = std::move(domain);
    }
    sDomainConfigured = true;
    return;
  }
  if (sDomain) {
    apply_cache_domain(*sDomain);
  }
}

SDL_ThreadPriority to_sdl_priority(Priority priority) noexcept {
  switch (priority) {
  case Priority::Low:
    return SDL_THREAD_PRIORITY_LOW;
  case Priority::Normal:
    return SDL_THREAD_PRIORITY_NORMAL;
  case Priority::High:
    return SDL_THREAD_PRIORITY_HIGH;
  }
  return SDL_THREAD_PRIORITY_NORMAL;
}

void set_thread_name(const std::string& name) noexcept {
#if defined(_WIN32)
  const int length = MultiByteToWideChar(CP_UTF8, 0, name.data(), static_cast<int>(name.size()), nullptr, 0);
  if (length <= 0) {
    return;
  }
  std::wstring wideName;
  wideName.resize(static_cast<size_t>(length));
  MultiByteToWideChar(CP_UTF8, 0, name.data(), static_cast<int>(name.size()), wideName.data(), length);
  SetThreadDescription(GetCurrentThread(), wideName.c_str());
#elif defined(__APPLE__)
  const std::string truncated = name.substr(0, 63);
  pthread_setname_np(truncated.c_str());
#elif defined(__linux__)
  const std::string truncated = name.substr(0, 15);
  pthread_setname_np(pthread_self(), truncated.c_str());
#endif
}
} // namespace

void set_placement_override(Affinity affinity, uint32_t start, uint32_t mask) noexcept {
#if defined(__SWITCH__)
  const auto index = static_cast<size_t>(affinity);
  if (index >= 8) {
    return;
  }
  sOverrideStart[index].store(static_cast<int32_t>(start), std::memory_order_relaxed);
  sOverrideMask[index].store(mask, std::memory_order_release);
  sOverrideGeneration.fetch_add(1, std::memory_order_release);
#else
  (void)affinity;
  (void)start;
  (void)mask;
#endif
}

void repin_if_changed(Affinity affinity, uint32_t& seenGeneration) noexcept {
#if defined(__SWITCH__)
  const uint32_t generation = sOverrideGeneration.load(std::memory_order_acquire);
  if (generation == seenGeneration) {
    return;
  }
  seenGeneration = generation;
  if (const auto placement = switch_placement(affinity)) {
    ::svcSetThreadCoreMask(::threadGetCurHandle(), placement->start, placement->allowed);
  }
#else
  (void)affinity;
  (void)seenGeneration;
#endif
}

void set_current(const Options& options) noexcept {
  if (!options.name.empty()) {
    set_thread_name(options.name);
#ifdef TRACY_ENABLE
    tracy::SetThreadName(options.name.c_str());
#endif
  }

  SDL_SetCurrentThreadPriority(to_sdl_priority(options.priority));
#if defined(__SWITCH__)
  if (const auto placement = switch_placement(options.affinity)) {
    // The kernel refuses a mask that reaches outside the cores this process owns.
    // That is not fatal: an unpinned thread still runs, wherever it is put.
    ::svcSetThreadCoreMask(::threadGetCurHandle(), placement->start, placement->allowed);
  } else if (options.affinity == Affinity::SharedCache) {
    pin_shared_cache();
  }
#else
  if (options.affinity == Affinity::SharedCache) {
    pin_shared_cache();
  }
#endif
}

#if defined(__SWITCH__)
struct LargeStackThread::Impl {
  pthread_t handle{};
  std::function<void()> body;
};

bool LargeStackThread::start(size_t stackBytes, std::function<void()> body) {
  if (mImpl != nullptr) {
    return false;
  }
  auto impl = std::make_unique<Impl>();
  impl->body = std::move(body);

  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setstacksize(&attributes, stackBytes);
  const int created = pthread_create(
      &impl->handle, &attributes,
      [](void* self) -> void* {
        static_cast<Impl*>(self)->body();
        return nullptr;
      },
      impl.get());
  pthread_attr_destroy(&attributes);
  if (created != 0) {
    return false;
  }
  mImpl = impl.release();
  return true;
}

void LargeStackThread::join() noexcept {
  if (mImpl == nullptr) {
    return;
  }
  pthread_join(mImpl->handle, nullptr);
  delete mImpl;
  mImpl = nullptr;
}
#endif

} // namespace aurora::thread

// aleks2 (renut-lab): for the game (perf-lab.ini fifo_core): the FIFO worker's cores, applied by the worker itself.
extern "C" void aurora_thread_set_fifo_placement(unsigned start, unsigned mask) {
  aurora::thread::set_placement_override(aurora::thread::Affinity::Fifo, start, mask);
}
