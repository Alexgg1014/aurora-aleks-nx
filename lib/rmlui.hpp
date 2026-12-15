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
// aleks2 (720p60 step 12): the layer record_frame made last, if it can stand for this frame as it is: one document
// visible, an overlay layer, recorded at this viewport's size. Game thread.
bool reusable_layer(const webgpu::Viewport& presentViewport, RecordedFrame& out) noexcept;
void shutdown() noexcept;

} // namespace aurora::rmlui
