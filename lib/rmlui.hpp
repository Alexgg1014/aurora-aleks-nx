#pragma once

#include "aurora/aurora.h"
#include "webgpu/gpu.hpp"

#include <SDL3/SDL_events.h>
#include <aurora/rmlui.hpp>
#include <dawn/webgpu_cpp.h>

namespace aurora::rmlui {

struct RecordedFrame {
  wgpu::BindGroup bindGroup;
  bool overlay = false;
};

void initialize(const AuroraWindowSize& size) noexcept;
void handle_event(SDL_Event& event) noexcept;
RecordedFrame record_frame(const webgpu::Viewport& presentViewport) noexcept;
// aleks2 (720p60 step 2): a document is showing, so record_frame would draw (game thread). An async frame
// (end_frame_mode 2) cannot record RmlUi on the worker and ends synchronously then.
bool is_showing() noexcept;
void shutdown() noexcept;

} // namespace aurora::rmlui
