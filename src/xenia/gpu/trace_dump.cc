/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/trace_dump.h"

#include "third_party/stb/stb_image_write.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/base/profiling.h"
#include "xenia/base/string.h"
#include "xenia/base/threading.h"
#include "xenia/gpu/command_processor.h"
#include "xenia/gpu/graphics_system.h"
#include "xenia/memory.h"
#include "xenia/ui/file_picker.h"
#include "xenia/ui/presenter.h"
#include "xenia/ui/window.h"
#include "xenia/xbox.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#undef _CRT_SECURE_NO_WARNINGS
#undef _CRT_NONSTDC_NO_DEPRECATE
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "third_party/stb/stb_image_write.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif

DEFINE_path(target_trace_file, "", "Specifies the trace file to load.", "GPU");
DEFINE_path(trace_dump_path, "", "Output path for dumped files.", "GPU");
DEFINE_string(trace_dump_memory_ranges, "",
              "Comma-separated addr:length hex pairs of guest physical memory "
              "to dump to .bin files after playback (diagnostic).",
              "GPU");
DECLARE_bool(offscreen_presenter);

DEFINE_int32(trace_dump_playback_passes, 1,
             "Number of times to play the frame back. Passes after the first "
             "keep all caches, reproducing steady-state behavior of a running "
             "title (diagnostic).",
             "GPU");

namespace xe {
namespace gpu {

using namespace xe::gpu::xenos;

TraceDump::TraceDump() = default;

TraceDump::~TraceDump() = default;

int TraceDump::Main(const std::vector<std::string>& args) {
  // Grab path from the flag or unnamed argument.
  std::filesystem::path path;
  std::filesystem::path output_path;
  if (!cvars::target_trace_file.empty()) {
    // Passed as a named argument.
    // TODO(benvanik): find something better than gflags that supports
    // unicode.
    path = cvars::target_trace_file;
  } else if (args.size() >= 2) {
    // Passed as an unnamed argument.
    path = xe::to_path(args[1]);

    if (args.size() >= 3) {
      output_path = xe::to_path(args[2]);
    }
  }

  if (path.empty()) {
    XELOGE("No trace file specified");
    return 5;
  }

  // Normalize the path and make absolute.
  auto abs_path = std::filesystem::absolute(path);
  XELOGI("Loading trace file {}...", abs_path);

  if (!Setup()) {
    XELOGE("Unable to setup trace dump tool");
    return 4;
  }
  if (!Load(std::move(abs_path))) {
    XELOGE("Unable to load trace file; not found?");
    return 5;
  }

  // Root file name for outputs.
  if (output_path.empty()) {
    base_output_path_ = cvars::trace_dump_path;
    auto output_name = path.filename().replace_extension();

    base_output_path_ = base_output_path_ / output_name;
  } else {
    base_output_path_ = output_path;
  }

  // Ensure output path exists.
  xe::filesystem::CreateParentFolder(base_output_path_);

  return Run();
}

bool TraceDump::Setup() {
  // No window here, but the guest output still has to be captured to a PNG.
  cvars::offscreen_presenter = true;
  // Create the emulator but don't initialize so we can setup the window.
  emulator_ = std::make_unique<Emulator>("", "", "", "");
  X_STATUS result = emulator_->Setup(
      nullptr, nullptr, false, nullptr,
      [this]() { return CreateGraphicsSystem(); }, nullptr);
  if (XFAILED(result)) {
    XELOGE("Failed to setup emulator: {:08X}", result);
    return false;
  }
  graphics_system_ = emulator_->graphics_system();
  player_ = std::make_unique<TracePlayer>(graphics_system_);
  return true;
}

bool TraceDump::Load(const std::filesystem::path& trace_file_path) {
  trace_file_path_ = trace_file_path;

  if (!player_->Open(xe::path_to_utf8(trace_file_path_))) {
    XELOGE("Could not load trace file");
    return false;
  }

  return true;
}

int TraceDump::Run() {
  BeginHostCapture();
  player_->SeekFrame(0);
  player_->SeekCommand(
      static_cast<int>(player_->current_frame()->commands.size() - 1));
  player_->WaitOnPlayback();
  for (int32_t pass = 1; pass < cvars::trace_dump_playback_passes; ++pass) {
    XELOGI("=== Playback pass {} (caches kept) ===", pass + 1);
    player_->ReplayCurrentFrame(false);
    player_->WaitOnPlayback();
  }
  EndHostCapture();

  // Diagnostic: dump requested guest physical memory ranges after playback.
  if (!cvars::trace_dump_memory_ranges.empty()) {
    std::string ranges = cvars::trace_dump_memory_ranges;
    size_t pos = 0;
    while (pos < ranges.size()) {
      size_t comma = ranges.find(',', pos);
      if (comma == std::string::npos) {
        comma = ranges.size();
      }
      std::string entry = ranges.substr(pos, comma - pos);
      pos = comma + 1;
      size_t colon = entry.find(':');
      if (colon == std::string::npos) {
        continue;
      }
      uint32_t address = uint32_t(strtoul(entry.substr(0, colon).c_str(),
                                          nullptr, 16));
      uint32_t length = uint32_t(strtoul(entry.substr(colon + 1).c_str(),
                                         nullptr, 16));
      if (!length) {
        continue;
      }
      const uint8_t* guest_data =
          emulator_->memory()->TranslatePhysical<const uint8_t*>(address);
      auto bin_path = base_output_path_;
      bin_path += fmt::format("_{:08X}.bin", address);
      auto bin_file = filesystem::OpenFile(bin_path, "wb");
      if (bin_file) {
        fwrite(guest_data, 1, length, bin_file);
        fclose(bin_file);
        XELOGI("Dumped guest memory {:08X}..{:08X} to {}", address,
               address + length, xe::path_to_utf8(bin_path));
      }
    }
  }

  // Capture.
  int result = 0;
  ui::Presenter* presenter = graphics_system_->presenter();
  ui::RawImage raw_image;
  if (presenter && presenter->CaptureGuestOutput(raw_image)) {
    // Save framebuffer png.
    auto png_path = base_output_path_.replace_extension(".png");
    auto handle = filesystem::OpenFile(png_path, "wb");
    auto callback = [](void* context, void* data, int size) {
      fwrite(data, 1, size, (FILE*)context);
    };
    stbi_write_png_to_func(callback, handle, static_cast<int>(raw_image.width),
                           static_cast<int>(raw_image.height), 4,
                           raw_image.data.data(),
                           static_cast<int>(raw_image.stride));
    fclose(handle);
  } else {
    result = 1;
  }

  player_.reset();
  emulator_.reset();
  return result;
}

}  //  namespace gpu
}  //  namespace xe
