/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2023 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <ranges>
#include <thread>

#include "xenia/emulator.h"

#include "config.h"
#include "third_party/fmt/include/fmt/format.h"
#include "third_party/tabulate/single_include/tabulate/tabulate.hpp"
#include "third_party/zarchive/include/zarchive/zarchivecommon.h"
#include "third_party/zarchive/include/zarchive/zarchivewriter.h"
#include "third_party/zarchive/src/sha_256.h"
#include "xenia/apu/audio_system.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_order.h"
#include "xenia/base/byte_stream.h"
#include "xenia/base/string_buffer.h"
#include "xenia/cpu/ppc/ppc_opcode_info.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/debugging.h"
#include "xenia/base/exception_handler.h"
#include "xenia/base/literals.h"
#include "xenia/base/logging.h"
#include "xenia/base/mapped_memory.h"
#include "xenia/base/platform.h"
#include "xenia/base/string.h"
#include "xenia/base/system.h"
#include "xenia/cpu/backend/code_cache.h"
#include "xenia/cpu/backend/null_backend.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/cpu_flags.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/stack_walker.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/gpu/command_processor.h"
#include "xenia/gpu/graphics_system.h"
#include "xenia/hid/input_driver.h"
#include "xenia/hid/input_system.h"
#include "xenia/kernel/kernel_flags.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/title_id_utils.h"
#include "xenia/kernel/user_module.h"
#include "xenia/kernel/xam/achievement_manager.h"
#include "xenia/kernel/xam/xam_module.h"
#include "xenia/kernel/xam/xdbf/spa_info.h"
#include "xenia/kernel/xbdm/xbdm_module.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_module.h"
#include "xenia/memory.h"
#include "xenia/ui/file_picker.h"
#include "xenia/ui/imgui_dialog.h"
#include "xenia/ui/imgui_drawer.h"
#include "xenia/ui/imgui_host_notification.h"
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app_context.h"
#include "xenia/vfs/device.h"
#include "xenia/vfs/devices/disc_image_device.h"
#include "xenia/vfs/devices/disc_zarchive_device.h"
#include "xenia/vfs/devices/host_path_device.h"
#include "xenia/vfs/devices/null_device.h"
#include "xenia/vfs/devices/xcontent_container_device.h"
#include "xenia/vfs/virtual_file_system.h"

#if XE_ARCH_AMD64
#include "xenia/cpu/backend/x64/x64_backend.h"
#elif XE_ARCH_ARM64
#include "xenia/cpu/backend/a64/a64_backend.h"
#endif  // XE_ARCH

DEFINE_double(time_scalar, 1.0,
              "Scalar used to speed or slow time (1x, 2x, 1/2x, etc).",
              "General");

DEFINE_string(
    launch_module, "",
    "Executable to launch from the .iso or the package instead of default.xex "
    "or the module specified by the game. Leave blank to launch the default "
    "module.",
    "General");

DEFINE_bool(allow_game_relative_writes, false,
            "Not useful to non-developers. Allows code to write to paths "
            "relative to game://. Used for "
            "generating test data to compare with original hardware. ",
            "General");

DEFINE_bool(offscreen_presenter, false,
            "Create a presenter even when running without a window, so the "
            "guest output image can be captured. Used by the GPU trace dump "
            "tool.",
            "GPU");

DECLARE_bool(allow_plugins);

DEFINE_int32(priority_class, 0,
             "Forces Xenia to use different process priority than default one. "
             "It might affect performance and cause unexpected bugs. Possible "
             "values: 0 - Normal, 1 - Above normal, 2 - High",
             "General");

DEFINE_int32(guest_stack_sample_ms, 0,
             "Diagnostic: every N milliseconds, suspend each guest thread and "
             "log its guest (PPC) call stack. Use to find where a title is "
             "spinning when it hangs at boot. 0 disables.",
             "CPU");

DEFINE_int32(guest_stack_sample_depth, 12,
             "Diagnostic: how many guest stack frames guest_stack_sample_ms "
             "logs per thread.",
             "CPU");

namespace xe {
using namespace xe::literals;

namespace kernel {
namespace xam {
uint32_t GetEngagedNuiTrackingId();
uint32_t GetNuiTrackedSkeletonCount();
uint32_t GetNuiInjectionState();
bool WriteNuiSkeletonFrameToGuest(uint32_t frame_ptr);
bool WriteNuiSkeletonFrameToGuest(uint32_t frame_ptr, uint32_t wait_ms);
uint32_t ConfigureNuiSkeletonTracking(uint32_t event_handle, uint32_t flags);
uint32_t ConfigureNuiTrackedSkeletons(uint32_t tracking_ids_ptr);
uint32_t ConfigureNuiFrameEndEvent(uint32_t event_handle, uint32_t flags);
void SetNuiSkeletonFrameEvent(uint32_t event_handle);
void ResetNuiSkeletonFrameEvent();
void SetNuiImageFrameEvent(uint32_t event_handle);
void SetNuiColorFrameEvent(uint32_t event_handle);
void ResetNuiFrameEvent(uint32_t event_handle);
void ResetNuiGuestEventRegistrations();
uint32_t GetNuiImageFrameNodeGuestAddress();
uint32_t GetNuiImageFrameNodeGuestAddress(uint32_t image_type,
                                          uint32_t resolution);
uint32_t GetNuiImageFrameNumberForType(uint32_t image_type);
bool IsNuiImageFrameNodeGuestAddressForType(uint32_t frame,
                                            uint32_t image_type);
bool IsNuiImageTextureGuestAddress(uint32_t texture);
bool LockNuiImageTextureToGuest(uint32_t texture, uint32_t level,
                                uint32_t locked_rect, uint32_t rect,
                                uint32_t flags);
bool MapNuiDepthPixelToColor(int32_t depth_x, int32_t depth_y,
                             uint16_t packed_depth, int32_t* color_x,
                             int32_t* color_y);
}  // namespace xam
}  // namespace kernel

namespace {
constexpr uint32_t kNuiFaultingLoadWord = 0x80000000u;
constexpr uint32_t kNuiFrameNoData = 0x83010001u;
constexpr uint32_t kNuiEmulatedStreamHandleBase = 0xD0010000u;
constexpr uint32_t kNuiEmulatedStreamCapacity = 32;
constexpr uint32_t kNuiImageTypeDepthAndPlayerIndex = 0;
constexpr uint32_t kNuiImageTypeColor = 1;
constexpr uint32_t kNuiImageTypeColorYuv = 2;
constexpr uint32_t kNuiImageTypeDepth = 3;
constexpr uint32_t kNuiImageTypeDepthAndPlayerIndexInColorSpace = 4;
constexpr uint32_t kNuiImageTypeDepthInColorSpace = 5;
constexpr uint32_t kNuiImageTypeColorInDepthSpace = 6;
constexpr uint32_t kNuiImageTypeDepthAndPlayerIndex80x60 = 7;
constexpr uint32_t kNuiImageTypeDepth80x60 = 8;
constexpr uint32_t kNuiImageResolution80x60 = 0;
constexpr uint32_t kNuiImageResolution320x240 = 1;
constexpr uint32_t kNuiImageResolution640x480 = 2;
constexpr uint32_t kNuiImageStreamFlagSuppressNoFrameData = 0x00010000u;
constexpr uint32_t kNuiImageStreamFrameLimitMaximum = 48;
constexpr uint32_t kNuiMaximumWaitMilliseconds = 8000;
constexpr uint32_t kNuiSkeletonFrameSize = 2736;

struct NuiCodeRange {
  uint32_t begin = 0;
  uint32_t end = 0;

  bool valid() const { return begin < end; }

  bool Contains(uint32_t address, uint32_t size = sizeof(uint32_t)) const {
    return valid() && size && address >= begin && address < end &&
           size <= end - address;
  }
};

NuiCodeRange MakeNuiCodeRange(uint32_t low_address, uint32_t high_address) {
  if (low_address >= high_address) {
    return {};
  }
  return {low_address, high_address};
}

std::atomic<uint32_t> g_nui_next_stream_slot{0};
std::array<std::atomic<uint32_t>, kNuiEmulatedStreamCapacity>
    g_nui_stream_handles{};
std::array<std::atomic<uint32_t>, kNuiEmulatedStreamCapacity>
    g_nui_stream_image_types{};
std::array<std::atomic<uint32_t>, kNuiEmulatedStreamCapacity>
    g_nui_stream_resolutions{};
std::array<std::atomic<uint32_t>, kNuiEmulatedStreamCapacity>
    g_nui_stream_frame_flags{};
std::array<std::atomic<uint32_t>, kNuiEmulatedStreamCapacity>
    g_nui_stream_frame_limits{};
std::array<std::atomic<uint32_t>, kNuiEmulatedStreamCapacity>
    g_nui_stream_events{};
std::array<std::atomic<uint32_t>, kNuiEmulatedStreamCapacity>
    g_nui_stream_last_frame_numbers{};

std::atomic<uint32_t> g_nui_skeleton_get_next_frame_hook{0};
std::atomic<uint32_t> g_nui_skeleton_tracking_enable_hook{0};
std::atomic<uint32_t> g_nui_skeleton_set_tracked_hook{0};
std::atomic<uint32_t> g_nui_set_frame_end_event_hook{0};
std::atomic<uint32_t> g_nui_image_stream_open_hook{0};
std::atomic<uint32_t> g_nui_image_stream_get_next_frame_hook{0};
std::atomic<uint32_t> g_nui_image_stream_release_frame_hook{0};
std::atomic<uint32_t> g_nui_image_color_coords_hook{0};
constexpr size_t kNuiTextureRouteCapacity = 64;
std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>
    g_nui_d3d_texture_lock_calls{};
std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>
    g_nui_d3d_texture_lock_targets{};
std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>
    g_nui_d3d_texture_unlock_calls{};
std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>
    g_nui_d3d_texture_unlock_targets{};

void NuiSkeletonGetNextFrameTrampoline(cpu::ppc::PPCContext* context,
                                       kernel::KernelState* kernel_state);
void NuiSkeletonTrackingEnableTrampoline(cpu::ppc::PPCContext* context,
                                         kernel::KernelState* kernel_state);
void NuiSkeletonSetTrackedSkeletonsTrampoline(
    cpu::ppc::PPCContext* context, kernel::KernelState* kernel_state);
void NuiSetFrameEndEventTrampoline(cpu::ppc::PPCContext* context,
                                   kernel::KernelState* kernel_state);
void NuiImageStreamOpenTrampoline(cpu::ppc::PPCContext* context,
                                  kernel::KernelState* kernel_state);
void NuiImageStreamGetNextFrameTrampoline(cpu::ppc::PPCContext* context,
                                          kernel::KernelState* kernel_state);
void NuiImageStreamReleaseFrameTrampoline(cpu::ppc::PPCContext* context,
                                          kernel::KernelState* kernel_state);
void NuiImageColorCoordsTrampoline(cpu::ppc::PPCContext* context,
                                   kernel::KernelState* kernel_state);
void Jd4GetTrackingStateTrampoline(cpu::ppc::PPCContext* context,
                                   kernel::KernelState* kernel_state);
void Jd4IsPlayerTrackedTrampoline(cpu::ppc::PPCContext* context,
                                  kernel::KernelState* kernel_state);
void Jd4GetTrackingIdTrampoline(cpu::ppc::PPCContext* context,
                                kernel::KernelState* kernel_state);
void Jd4HandJoinTrampoline(cpu::ppc::PPCContext* context,
                           kernel::KernelState* kernel_state);
void Jd4HandEvictTrampoline(cpu::ppc::PPCContext* context,
                            kernel::KernelState* kernel_state);
void Jd4DancerToPlayerTrampoline(cpu::ppc::PPCContext* context,
                                 kernel::KernelState* kernel_state);
void Jd4CanTrackTrampoline(cpu::ppc::PPCContext* context,
                           kernel::KernelState* kernel_state);
void Jd4GetPrimaryIdTrampoline(cpu::ppc::PPCContext* context,
                               kernel::KernelState* kernel_state);
void Jd4SetPrimaryIdTrampoline(cpu::ppc::PPCContext* context,
                               kernel::KernelState* kernel_state);
void Jd4GetPolicyTrampoline(cpu::ppc::PPCContext* context,
                            kernel::KernelState* kernel_state);
void Jd4SetPolicyTrampoline(cpu::ppc::PPCContext* context,
                            kernel::KernelState* kernel_state);

bool NuiScanRangeReadable(Memory* memory, uint32_t address, uint32_t size) {
  if (!memory || !size || address > UINT32_MAX - (size - 1)) {
    return false;
  }
  auto* heap = memory->LookupHeap(address);
  if (!heap || heap != memory->LookupHeap(address + size - 1)) {
    return false;
  }
  const auto access = heap->QueryRangeAccess(address, address + size - 1);
  return access == xe::memory::PageAccess::kReadOnly ||
         access == xe::memory::PageAccess::kReadWrite ||
         access == xe::memory::PageAccess::kExecuteReadOnly ||
         access == xe::memory::PageAccess::kExecuteReadWrite;
}

bool NuiScanRangeWritable(Memory* memory, uint32_t address, uint32_t size) {
  if (!memory || !address || !size || address > UINT32_MAX - (size - 1)) {
    return false;
  }
  auto* heap = memory->LookupHeap(address);
  if (!heap || heap != memory->LookupHeap(address + size - 1)) {
    return false;
  }
  const auto access = heap->QueryRangeAccess(address, address + size - 1);
  return access == xe::memory::PageAccess::kReadWrite ||
         access == xe::memory::PageAccess::kExecuteReadWrite;
}

bool NuiBytesMatch(Memory* memory, uint32_t address, const uint8_t* expect,
                   uint32_t len) {
  if (!NuiScanRangeReadable(memory, address, len)) {
    return false;
  }
  const auto* p = memory->TranslateVirtual<const uint8_t*>(address);
  return p && std::memcmp(p, expect, len) == 0;
}

// Reads a single big-endian PowerPC instruction word from guest memory.
bool NuiReadInstr(Memory* memory, uint32_t address, uint32_t* out) {
  if (!NuiScanRangeReadable(memory, address, sizeof(uint32_t))) {
    return false;
  }
  const auto* p = memory->TranslateVirtual<const uint8_t*>(address);
  if (!p) {
    return false;
  }
  *out = xe::load_and_swap<uint32_t>(p);
  return true;
}

// Locates NuiSkeletonGetNextFrame inside the statically-linked nuiapi.lib,
// independent of title and XDK version. Stack-frame sizes and prologue layouts
// vary between XDK builds, so fixed-offset byte signatures are insufficient.
//
// Instead of matching exact offsets we anchor on the function's parameter
// null-check, whose shape is stable across every XDK because it comes straight
// from the SDK source `if (!pSkeletonFrame) return E_INVALIDARG;`:
//
//   mflr   r12                 <- function entry (what we hook)
//   [bl    <profiler>]         <- present in some builds, absent in others
//   stwu   r1,-FRAME(r1)       <- establishes the stack frame
//   ...
//   cmplwi/cmpwi  rX,0         <- null-check the out param
//   bne    <body>
//   lis    r3,0x8007           <- E_INVALIDARG (the anchor)
//   ori    r3,r3,0x0057
//   addi   r1,r1,FRAME         <- early return UNWINDS the same frame
//   b      <epilogue>
//
// The "E_INVALIDARG immediately followed by `addi r1,r1,FRAME; b`, with a
// matching `stwu r1,-FRAME(r1)` and `mflr r12` above it" pattern is specific
// enough to avoid the many other E_INVALIDARG constants in a title image.
uint32_t FindNuiSkeletonGetNextFrame(Memory* memory,
                                     const NuiCodeRange& scan_range) {
  static const uint8_t kAnchor[8] = {0x3C, 0x60, 0x80, 0x07,
                                     0x60, 0x63, 0x00, 0x57};
  constexpr uint32_t kMflrR12 = 0x7D8802A6u;
  for (uint32_t page = scan_range.begin; page < scan_range.end;
       page += 0x1000u) {
    if (!NuiScanRangeReadable(memory, page, 0x1000u)) {
      continue;
    }
    const auto* base = memory->TranslateVirtual<const uint8_t*>(page);
    if (!base) {
      continue;
    }
    for (uint32_t off = 0; off + sizeof(kAnchor) <= 0x1000u; off += 4) {
      if (std::memcmp(base + off, kAnchor, sizeof(kAnchor)) != 0) {
        continue;
      }
      const uint32_t anchor = page + off;

      // The two instructions after the E_INVALIDARG load must be the
      // frame-unwinding early return: `addi r1,r1,FRAME` then unconditional `b`.
      uint32_t unwind = 0;
      uint32_t branch = 0;
      if (!NuiReadInstr(memory, anchor + 0x08u, &unwind) ||
          !NuiReadInstr(memory, anchor + 0x0Cu, &branch)) {
        continue;
      }
      if ((unwind >> 16) != 0x3821u) {  // addi r1,r1,imm
        continue;
      }
      const int32_t frame = static_cast<int16_t>(unwind & 0xFFFFu);
      if (frame <= 0 || frame > 0x4000) {
        continue;
      }
      if ((branch >> 26) != 18u || (branch & 1u) != 0u) {  // unconditional b
        continue;
      }

      // The two instructions before the anchor must be a pointer null-check:
      // `cmplwi/cmpwi rX,0` then a conditional branch (`bne`).
      uint32_t cmp = 0;
      uint32_t cond = 0;
      if (!NuiReadInstr(memory, anchor - 0x08u, &cmp) ||
          !NuiReadInstr(memory, anchor - 0x04u, &cond)) {
        continue;
      }
      const uint32_t cmp_op = cmp >> 26;
      if ((cmp_op != 10u && cmp_op != 11u) || (cmp & 0xFFFFu) != 0u) {
        continue;  // not a compare-immediate against 0
      }
      if ((cond >> 26) != 16u) {  // bc (the bne to the body)
        continue;
      }

      // Walk back to the matching `stwu r1,-FRAME(r1)` and the `mflr r12`
      // entry right above it (allowing an optional profiler `bl` in between).
      const uint16_t stwu_imm = static_cast<uint16_t>(-frame);
      uint32_t entry = 0;
      for (uint32_t back = 1; back <= 40 && entry == 0; ++back) {
        uint32_t insn = 0;
        if (!NuiReadInstr(memory, anchor - back * 4u, &insn)) {
          break;
        }
        if ((insn >> 16) != 0x9421u ||
            static_cast<uint16_t>(insn & 0xFFFFu) != stwu_imm) {
          continue;
        }
        const uint32_t stwu_addr = anchor - back * 4u;
        for (uint32_t up = 1; up <= 3; ++up) {
          uint32_t maybe_mflr = 0;
          if (NuiReadInstr(memory, stwu_addr - up * 4u, &maybe_mflr) &&
              maybe_mflr == kMflrR12) {
            entry = stwu_addr - up * 4u;
            break;
          }
        }
        break;
      }
      if (entry == 0) {
        continue;
      }

      // Many functions validate a pointer parameter and early-return
      // E_INVALIDARG, so the prologue match above is not enough on its own.
      // Confirm this is really NuiSkeletonGetNextFrame by the unique
      // dwMillisecondsToWait clamp `cmplwi r3,0x1F40` (8000ms) that only this
      // function's timeout logic contains - verified to appear exactly once in
      // the title image, and present across XDK versions.
      //
      // The scan MUST stop at the next function's entry (the following
      // `mflr r12`) so it cannot spill past this function's epilogue into a
      // neighbour's body and match its constant.
      bool confirmed = false;
      for (uint32_t scan = 4; scan <= 0x400u; scan += 4u) {
        uint32_t word = 0;
        if (!NuiReadInstr(memory, entry + scan, &word)) {
          break;
        }
        if (word == kMflrR12) {
          break;  // reached the next function - fingerprint not in this one
        }
        if (word == 0x2B031F40u) {
          confirmed = true;
          break;
        }
      }
      if (!confirmed) {
        continue;
      }

      XELOGI(
          "NUI skeleton injector: NuiSkeletonGetNextFrame found at {:08X} "
          "(frame=0x{:X}, anchor={:08X})",
          entry, frame, anchor);
      return entry;
    }
  }
  return 0;
}

// Locates NuiSkeletonTrackingEnable independent of XDK version. We hook it only
// to capture the title's hNextFrameEvent (r3) so Xenia can signal it when a host
// skeleton frame is ready - otherwise an event-driven title would block in
// WaitForSingleObject and never call the getter.
//
// The stable, near-unique fingerprint is its two back-to-back early returns,
// both unwinding the same stack frame straight from the SDK source:
//
//   ... device-not-ready check ...
//   lis  r3,0x8301           <- 0x83010005 (E_NUI_DEVICE_NOT_GENUINE/not ready)
//   ori  r3,r3,0x0005        (the anchor)
//   addi r1,r1,FRAME
//   b    <epilogue>
//   ... dwFlags validation ...
//   lis  r3,0x8007           <- E_INVALIDARG, within a few instructions
//   ori  r3,r3,0x0057
//   addi r1,r1,FRAME
//   b    <epilogue>
uint32_t FindNuiSkeletonTrackingEnable(Memory* memory,
                                       const NuiCodeRange& scan_range) {
  static const uint8_t kAnchor[8] = {0x3C, 0x60, 0x83, 0x01,
                                     0x60, 0x63, 0x00, 0x05};
  static const uint8_t kInvalidArg[8] = {0x3C, 0x60, 0x80, 0x07,
                                         0x60, 0x63, 0x00, 0x57};
  constexpr uint32_t kMflrR12 = 0x7D8802A6u;
  for (uint32_t page = scan_range.begin; page < scan_range.end;
       page += 0x1000u) {
    if (!NuiScanRangeReadable(memory, page, 0x1000u)) {
      continue;
    }
    const auto* base = memory->TranslateVirtual<const uint8_t*>(page);
    if (!base) {
      continue;
    }
    for (uint32_t off = 0; off + sizeof(kAnchor) <= 0x1000u; off += 4) {
      if (std::memcmp(base + off, kAnchor, sizeof(kAnchor)) != 0) {
        continue;
      }
      const uint32_t anchor = page + off;

      // 0x83010005 must be a frame-unwinding early return.
      uint32_t unwind = 0;
      uint32_t branch = 0;
      if (!NuiReadInstr(memory, anchor + 0x08u, &unwind) ||
          !NuiReadInstr(memory, anchor + 0x0Cu, &branch)) {
        continue;
      }
      if ((unwind >> 16) != 0x3821u) {  // addi r1,r1,imm
        continue;
      }
      const int32_t frame = static_cast<int16_t>(unwind & 0xFFFFu);
      if (frame <= 0 || frame > 0x4000) {
        continue;
      }
      if ((branch >> 26) != 18u || (branch & 1u) != 0u) {  // unconditional b
        continue;
      }

      // Walk back to the matching stwu/mflr prologue (the function entry).
      const uint16_t stwu_imm = static_cast<uint16_t>(-frame);
      uint32_t entry = 0;
      for (uint32_t back = 1; back <= 64 && entry == 0; ++back) {
        uint32_t insn = 0;
        if (!NuiReadInstr(memory, anchor - back * 4u, &insn)) {
          break;
        }
        if ((insn >> 16) != 0x9421u ||
            static_cast<uint16_t>(insn & 0xFFFFu) != stwu_imm) {
          continue;
        }
        const uint32_t stwu_addr = anchor - back * 4u;
        for (uint32_t up = 1; up <= 3; ++up) {
          uint32_t maybe_mflr = 0;
          if (NuiReadInstr(memory, stwu_addr - up * 4u, &maybe_mflr) &&
              maybe_mflr == kMflrR12) {
            entry = stwu_addr - up * 4u;
            break;
          }
        }
        break;
      }
      if (entry == 0) {
        continue;
      }

      // The function must ALSO carry an E_INVALIDARG early return (the dwFlags
      // validation) - this tells TrackingEnable apart from other NUI functions
      // that early-return 0x83010005. The two error returns can appear in either
      // order depending on the compiler, so scan the whole prologue body between
      // the entry and just past the 0x83010005 anchor.
      bool has_invalid_arg = false;
      for (uint32_t addr = entry; addr <= anchor + 0x20u; addr += 4u) {
        if (NuiBytesMatch(memory, addr, kInvalidArg, sizeof(kInvalidArg))) {
          has_invalid_arg = true;
          break;
        }
      }
      if (!has_invalid_arg) {
        continue;
      }

      XELOGI(
          "NUI skeleton injector: NuiSkeletonTrackingEnable found at "
          "{:08X} (frame=0x{:X}, anchor={:08X})",
          entry, frame, anchor);
      return entry;
    }
  }
  return 0;
}

bool NuiLooksLikeFunctionEntry(Memory* memory, uint32_t entry) {
  static const uint8_t kEntry[4] = {0x7D, 0x88, 0x02, 0xA6};
  return NuiBytesMatch(memory, entry, kEntry, sizeof(kEntry));
}

bool NuiFunctionContainsSequence(Memory* memory, uint32_t entry,
                                 const uint32_t* sequence,
                                 size_t sequence_length,
                                 uint32_t maximum_size = 0x500u) {
  constexpr uint32_t kMflrR12 = 0x7D8802A6u;
  if (!memory || !entry || !sequence || !sequence_length) {
    return false;
  }
  for (uint32_t offset = 4; offset < maximum_size; offset += 4) {
    uint32_t word = 0;
    if (!NuiReadInstr(memory, entry + offset, &word)) {
      return false;
    }
    if (word == kMflrR12) {
      return false;
    }
    if (word != sequence[0]) {
      continue;
    }
    bool matches = true;
    for (size_t i = 1; i < sequence_length; ++i) {
      uint32_t next = 0;
      if (!NuiReadInstr(memory,
                        entry + offset + static_cast<uint32_t>(i * 4),
                        &next) ||
          next != sequence[i]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      return true;
    }
  }
  return false;
}

uint32_t FindNuiSkeletonSetTrackedSkeletons(Memory* memory,
                                            const NuiCodeRange& scan_range) {
  static constexpr uint32_t kInvalidArg[] = {0x3C608007u, 0x60630057u};
  static constexpr uint32_t kStreamNotEnabled[] = {0x3C608301u, 0x60630002u};
  static constexpr uint32_t kFeatureNotInitialized[] = {0x3C608301u,
                                                         0x60630005u};
  constexpr uint32_t kMflrR12 = 0x7D8802A6u;
  for (uint32_t page = scan_range.begin; page < scan_range.end;
       page += 0x1000u) {
    if (!NuiScanRangeReadable(memory, page, 0x1000u)) {
      continue;
    }
    const auto* base = memory->TranslateVirtual<const uint8_t*>(page);
    if (!base) {
      continue;
    }
    for (uint32_t offset = 0; offset < 0x1000u; offset += 4) {
      if (xe::load_and_swap<uint32_t>(base + offset) != kMflrR12) {
        continue;
      }
      const uint32_t address = page + offset;
      if (NuiFunctionContainsSequence(memory, address, kInvalidArg,
                                      std::size(kInvalidArg)) &&
          NuiFunctionContainsSequence(memory, address, kStreamNotEnabled,
                                      std::size(kStreamNotEnabled)) &&
          NuiFunctionContainsSequence(memory, address, kFeatureNotInitialized,
                                      std::size(kFeatureNotInitialized))) {
        XELOGI("NUI NuiSkeletonSetTrackedSkeletons found at {:08X}", address);
        return address;
      }
    }
  }
  return 0;
}

uint32_t FindNuiSetFrameEndEvent(Memory* memory,
                                 const NuiCodeRange& scan_range) {
  static constexpr uint32_t kInvalidArg[] = {0x3C608007u, 0x60630057u};
  static constexpr uint32_t kFlagsMask = 0x57CB07FEu;
  constexpr uint32_t kMflrR12 = 0x7D8802A6u;
  constexpr uint32_t kSync = 0x7C0004ACu;
  for (uint32_t page = scan_range.begin; page < scan_range.end;
       page += 0x1000u) {
    if (!NuiScanRangeReadable(memory, page, 0x1000u)) {
      continue;
    }
    const auto* base = memory->TranslateVirtual<const uint8_t*>(page);
    if (!base) {
      continue;
    }
    for (uint32_t page_offset = 0; page_offset < 0x1000u; page_offset += 4) {
      if (xe::load_and_swap<uint32_t>(base + page_offset) != kMflrR12) {
        continue;
      }
      const uint32_t address = page + page_offset;
      if (!NuiFunctionContainsSequence(memory, address, kInvalidArg,
                                       std::size(kInvalidArg), 0x200u) ||
          !NuiFunctionContainsSequence(memory, address, &kFlagsMask, 1,
                                       0x200u)) {
        continue;
      }
      uint32_t sync_count = 0;
      for (uint32_t offset = 4; offset < 0x200u; offset += 4) {
        uint32_t word = 0;
        if (!NuiReadInstr(memory, address + offset, &word) ||
            word == kMflrR12) {
          break;
        }
        sync_count += word == kSync ? 1u : 0u;
      }
      if (sync_count >= 2) {
        XELOGI("NUI NuiSetFrameEndEvent found at {:08X}", address);
        return address;
      }
    }
  }
  return 0;
}

// nuiapi.lib's internal NuipImageGetColorPixelCoordinatesFromDepthPixel - the
// depth->colour registration every title's face-follow / colour-space mapping
// funnels through. Identified by its opening coordinate math, verified
// instruction-identical between the XDK sep13 nuiapi.lib (symbol-named) and
// Just Dance 4's shipped image:
//   slwi   r11, r5, 1        ; depth_x * 2          (54AB083C)
//   slwi   r29, r6, 1        ; depth_y * 2          (54DD083C)
//   subfic r30, r11, 0x27F   ; 639 - depth_x*2      (23CB027F)
// The 639-minus-mirror into exactly these registers appears nowhere else in
// the image. The function entry is the nearest preceding `mflr r12`.
uint32_t FindNuiImageColorCoordsFunction(Memory* memory,
                                         const NuiCodeRange& scan_range) {
  static constexpr uint32_t kSignature[] = {0x54AB083Cu, 0x54DD083Cu,
                                            0x23CB027Fu};
  constexpr uint32_t kMflrR12 = 0x7D8802A6u;
  for (uint32_t page = scan_range.begin; page < scan_range.end;
       page += 0x1000u) {
    if (!NuiScanRangeReadable(memory, page, 0x1000u)) {
      continue;
    }
    for (uint32_t page_offset = 0; page_offset < 0x1000u; page_offset += 4) {
      const uint32_t address = page + page_offset;
      uint32_t word = 0;
      if (!NuiReadInstr(memory, address, &word) || word != kSignature[0]) {
        continue;
      }
      bool matches = true;
      for (size_t i = 1; i < std::size(kSignature); ++i) {
        uint32_t next = 0;
        if (!NuiReadInstr(memory,
                          address + static_cast<uint32_t>(i * 4), &next) ||
            next != kSignature[i]) {
          matches = false;
          break;
        }
      }
      if (!matches) {
        continue;
      }
      // Walk back to the entry; in the shipped lib the signature sits 0x5C
      // bytes in, leave headroom for other builds.
      for (uint32_t back = 4; back <= 0x100u; back += 4) {
        uint32_t entry_word = 0;
        if (!NuiReadInstr(memory, address - back, &entry_word)) {
          break;
        }
        if (entry_word == kMflrR12) {
          const uint32_t entry = address - back;
          XELOGI(
              "NUI NuipImageGetColorPixelCoordinatesFromDepthPixel found at "
              "{:08X} (signature at {:08X})",
              entry, address);
          return entry;
        }
      }
    }
  }
  return 0;
}

bool FindNuiImageStreamLayout(Memory* memory, uint32_t skeleton_getter,
                              const NuiCodeRange& scan_range,
                              uint32_t* open_out, uint32_t* get_out,
                              uint32_t* release_out) {
  if (!memory || !skeleton_getter || !open_out || !get_out || !release_out) {
    return false;
  }

  struct NuiImageLayout {
    int32_t open_offset;
    int32_t get_offset;
    int32_t release_offset;
    // Optional extra proof that `open` really is NuiImageStreamOpen: each word
    // must appear somewhere in the candidate's body. Used by layouts added
    // after the originals so a new offset triple can never false-match a title
    // that would otherwise have been left alone.
    const uint32_t* open_signature;
    size_t open_signature_length;
  };
  // NuiImageStreamOpen bounds its frame limit to 1..0x30 and its image type to
  // < 9 (`cmplwi cr6, r6, 0x30` / `cmplwi cr6, r3, 9`). Both survive a rebuild
  // of the surrounding function because they are argument checks on fixed
  // registers, unlike the branch displacements around them.
  static constexpr uint32_t kJd4OpenSignature[] = {0x2B060030u, 0x2B030009u};
  // Known Xbox 360 SDK nuiapi.lib layouts, anchored from the signature-matched
  // NuiSkeletonGetNextFrame entry. Every candidate is validated by the expected
  // PPC function entry before use, so this remains independent of title IDs and
  // absolute addresses.
  static constexpr NuiImageLayout kLayouts[] = {
      {0x00010450, 0x0000F8B0, 0x0000FBD8, nullptr, 0},
      {-0x00002680, -0x000032C0, -0x00002F98, nullptr, 0},
      // Additional debug nuiapi.lib layout.
      {0x00006BA0, 0x00005F60, 0x00006288, nullptr, 0},
      // Dance Central 2 (373307D2) and any title on the same nuiapi.lib build.
      // Located by matching all three against the debug library, which the
      // symbol map names: the entries are instruction-for-instruction identical
      // down to frame size and register allocation. Open validates its
      // arguments distinctively (handle != 0, 0 < frame limit <= 0x30, image
      // type < 9), and both getter and release open with the same argument
      // shuffle and early E_INVALIDARG return.
      {0x000048B8, 0x00003D28, 0x00004050, nullptr, 0},
      // Dance Central (545607D3). Same argument shapes on an older nuiapi.lib:
      // Open still bounds the frame limit to 1..0x30, but dispatches per image
      // type instead of range-checking it, and the getter/release frames are
      // 0x90/0x80 rather than 0xa0/0x80. Confirmed against the game's own call
      // site at 0x824C9874, which opens colour 640x480 and depth 320x240 with
      // the same six arguments this shim expects.
      {-0x000013A8, -0x00002EA0, -0x00002B90, nullptr, 0},
      // Just Dance 4 (555308B5, TU2). Same nuiapi.lib build as the second entry
      // above - open == get + 0xC40 and release == get + 0x328 there too - but
      // the library is linked far ahead of NuiSkeletonGetNextFrame instead of
      // behind it, so none of the existing triples reach it and JD4 logged
      // "SDK layout not found" while its own driver happily called the real,
      // unimplemented SDK. That mattered: JD4 opens five image streams at
      // 0x8288CD0C..0x8288CFAC and its per-frame driver 0x8288CBB8 only sets
      // NTL+0x6FC (its "camera frame arrived" flag) when
      // NuiImageStreamGetNextFrame succeeds. With that flag clear the engine
      // skips the per-player motion pass 0x826D1840, so every Kinect player
      // record keeps the 1.0 the binder wrote at 0x826D13F0 instead of decaying
      // it, the promotion 0x826D1C60 never sees it drop under 0.65, the record
      // stays in state 1, KinectPlayerMapping refuses to give it a coach and
      // Evaluator_KinectGesture skips every move - i.e. a fully tracked player
      // that the game never scores.
      {-0x00008640, -0x00009280, -0x00008F58, kJd4OpenSignature,
       std::size(kJd4OpenSignature)},
      // Just Dance 2014 (555308C1) and Just Dance 2015 (555308CD). The very
      // same nuiapi.lib build as Just Dance 4 above - Open/Get/Release are
      // instruction-identical and keep the same spacing (get = open - 0xC40,
      // release = open - 0x918) - but the link order puts the library just
      // ahead of the skeleton getter instead of ~0x9000 before it. Verified
      // in both titles' basefiles: JD14 getter 82A7A590 / open 82A797D0,
      // JD15 getter 82AE49C0 / open 82AE3C00.
      {-0x00000DC0, -0x00001A00, -0x000016D8, kJd4OpenSignature,
       std::size(kJd4OpenSignature)},
      // Just Dance 3 (55530888, Scimitar engine). Same nuiapi.lib build again
      // (open = get + 0xC40, release = get + 0x328, bodies identical to Just
      // Dance 4's modulo relocations), linked at yet another distance from the
      // skeleton getter. Verified in the basefile: getter 82D6E918, open
      // 82D6DC28, get 82D6CFE8, release 82D6D310.
      {-0x00000CF0, -0x00001930, -0x00001608, kJd4OpenSignature,
       std::size(kJd4OpenSignature)},
      // Just Dance Kids 2014 (555308C7). Same nuiapi.lib build yet again
      // (open = get + 0xC40, release = get + 0x328; both bodies 20/26 words
      // identical to Just Dance 4's, the rest relocations), but this time the
      // library is linked AFTER the skeleton getter. Verified in the
      // basefile: getter 82496638, open 82498780, get 82497B40,
      // release 82497E68.
      {0x00002148, 0x00001508, 0x00001830, kJd4OpenSignature,
       std::size(kJd4OpenSignature)},
      // Dance Central 3 (373307D9), the retail proton-dance3 build. Measured
      // from the game's own basefile: the only NuiImageStreamOpen in the image
      // (the sole function carrying both argument checks) is at 0x8280D328
      // with the skeleton getter at 0x82806990, and open == get + 0xC40 /
      // release == get + 0x328 like the rest of this nuiapi.lib generation.
      // Note this triple is the "additional debug nuiapi.lib" one minus 0x208
      // on ALL THREE entries - the same library linked 0x208 earlier relative
      // to the skeleton getter, which is why a different DC3 build matched
      // before and this one silently did not.
      {0x00006998, 0x00005D58, 0x00006080, kJd4OpenSignature,
       std::size(kJd4OpenSignature)},
  };
  for (const auto& layout : kLayouts) {
    const uint32_t open = skeleton_getter + layout.open_offset;
    const uint32_t get = skeleton_getter + layout.get_offset;
    const uint32_t release = skeleton_getter + layout.release_offset;
    if (!scan_range.Contains(open) || !scan_range.Contains(get) ||
        !scan_range.Contains(release) ||
        !NuiLooksLikeFunctionEntry(memory, open) ||
        !NuiLooksLikeFunctionEntry(memory, get) ||
        !NuiLooksLikeFunctionEntry(memory, release)) {
      continue;
    }
    bool signature_ok = true;
    for (size_t i = 0; i < layout.open_signature_length; ++i) {
      if (!NuiFunctionContainsSequence(memory, open,
                                       &layout.open_signature[i], 1)) {
        signature_ok = false;
        break;
      }
    }
    if (!signature_ok) {
      continue;
    }
    *open_out = open;
    *get_out = get;
    *release_out = release;
    XELOGI(
        "NUI image stream SDK layout matched: skeleton={:08X} open={:08X} "
        "get={:08X} release={:08X}",
        skeleton_getter, open, get, release);
    return true;
  }

  // Nothing in the table fits. Rather than give up - which costs the title its
  // entire camera and silhouette while the skeleton keeps working, so it looks
  // like a tracking bug and not a missing hook - find NuiImageStreamOpen by
  // its own argument checks and derive the other two from it.
  //
  // This is what makes the table optional. Every triple in it was measured by
  // hand from one build, and a title that relinks the same nuiapi.lib a few
  // hundred bytes further along (Dance Central 3's retail build sits exactly
  // 0x208 off the entry above it) silently falls through all of them. The two
  // checks below are argument validation on fixed registers, so they survive
  // relinking, and in every image measured so far exactly ONE function carries
  // both.
  constexpr uint32_t kOpenFrameLimitCheck = 0x2B060030u;  // cmplwi cr6, r6, 0x30
  constexpr uint32_t kOpenImageTypeCheck = 0x2B030009u;   // cmplwi cr6, r3, 9
  // open == get + this, seen across every build of this library; release is
  // always get + 0x328.
  constexpr uint32_t kOpenAboveGet[] = {0x00000C40u, 0x00000B90u};
  constexpr uint32_t kReleaseAboveGet = 0x00000328u;
  for (uint32_t address = scan_range.begin;
       scan_range.Contains(address); address += 4) {
    uint32_t word = 0;
    if (!NuiReadInstr(memory, address, &word) ||
        word != kOpenFrameLimitCheck) {
      continue;
    }
    // Walk back to the function entry that owns this check.
    uint32_t open = 0;
    for (uint32_t back = 0; back <= 0x400u && back <= address; back += 4) {
      if (NuiLooksLikeFunctionEntry(memory, address - back)) {
        open = address - back;
        break;
      }
    }
    if (!open || !NuiFunctionContainsSequence(memory, open,
                                              &kOpenImageTypeCheck, 1)) {
      continue;
    }
    for (uint32_t delta : kOpenAboveGet) {
      if (delta > open) {
        continue;
      }
      const uint32_t get = open - delta;
      const uint32_t release = get + kReleaseAboveGet;
      if (!scan_range.Contains(get) || !scan_range.Contains(release) ||
          !NuiLooksLikeFunctionEntry(memory, get) ||
          !NuiLooksLikeFunctionEntry(memory, release)) {
        continue;
      }
      *open_out = open;
      *get_out = get;
      *release_out = release;
      XELOGI(
          "NUI image stream SDK layout found by signature: skeleton={:08X} "
          "open={:08X} get={:08X} release={:08X} (offsets {:+d} {:+d} {:+d})",
          skeleton_getter, open, get, release,
          int32_t(open - skeleton_getter), int32_t(get - skeleton_getter),
          int32_t(release - skeleton_getter));
      return true;
    }
  }
  return false;
}

bool PatchNuiFaultingHookEntry(Memory* memory, uint32_t entry,
                               const char* what) {
  auto* heap = memory->LookupHeap(entry);
  if (!heap) {
    return false;
  }
  const uint32_t page_size = heap->page_size();
  const uint32_t page = entry & ~(page_size - 1);
  uint32_t old_protect = kMemoryProtectRead;
  if (!heap->Protect(page, page_size,
                     kMemoryProtectRead | kMemoryProtectWrite, &old_protect)) {
    XELOGW("NUI {}: cannot make {:08X} writable; skipped", what, entry);
    return false;
  }
  auto* code = memory->TranslateVirtual<uint8_t*>(entry);
  const uint32_t original = xe::load_and_swap<uint32_t>(code);
  if (original != 0x7D8802A6u) {
    heap->Protect(page, page_size, old_protect);
    XELOGW("NUI {}: unexpected first instr {:08X} @ {:08X}; skipped", what,
           original, entry);
    return false;
  }
  xe::store_and_swap<uint32_t>(code, kNuiFaultingLoadWord);
  heap->Protect(page, page_size, old_protect);
  XELOGW("NUI {} fault hook installed @ {:08X}", what, entry);
  return true;
}

uint32_t NuiPpcLis(uint32_t reg, uint32_t value) {
  return 0x3C000000u | ((reg & 31u) << 21) | ((value >> 16) & 0xFFFFu);
}

uint32_t NuiPpcOri(uint32_t ra, uint32_t rs, uint32_t value) {
  return 0x60000000u | ((rs & 31u) << 21) | ((ra & 31u) << 16) |
         (value & 0xFFFFu);
}

bool PatchNuiHookEntryExpecting(Memory* memory, uint32_t entry,
                                uint32_t trampoline, const char* what,
                                uint32_t expected_first) {
  auto* heap = memory->LookupHeap(entry);
  if (!heap || !trampoline) {
    return false;
  }
  const uint32_t page_size = heap->page_size();
  constexpr uint32_t kPatchSize = 4 * sizeof(uint32_t);
  if ((entry & (page_size - 1)) > page_size - kPatchSize) {
    XELOGW("NUI {}: {:08X} crosses a page; skipped", what, entry);
    return false;
  }
  const uint32_t page = entry & ~(page_size - 1);
  uint32_t old_protect = kMemoryProtectRead;
  if (!heap->Protect(page, page_size,
                     kMemoryProtectRead | kMemoryProtectWrite, &old_protect)) {
    XELOGW("NUI {}: cannot make {:08X} writable; skipped", what, entry);
    return false;
  }

  auto* code = memory->TranslateVirtual<uint8_t*>(entry);
  const uint32_t original = xe::load_and_swap<uint32_t>(code);
  if (original != expected_first) {
    heap->Protect(page, page_size, old_protect);
    XELOGW("NUI {}: unexpected first instr {:08X} @ {:08X}; skipped", what,
           original, entry);
    return false;
  }

  xe::store_and_swap<uint32_t>(code + 0x00, NuiPpcLis(12, trampoline));
  xe::store_and_swap<uint32_t>(code + 0x04, NuiPpcOri(12, 12, trampoline));
  xe::store_and_swap<uint32_t>(code + 0x08, 0x7D8903A6u);  // mtctr r12
  xe::store_and_swap<uint32_t>(code + 0x0C, 0x4E800420u);  // bctr
  heap->Protect(page, page_size, old_protect);
  XELOGW("NUI {} trampoline installed @ {:08X} -> {:08X}", what, entry,
         trampoline);
  return true;
}

bool PatchNuiHookEntry(Memory* memory, uint32_t entry, uint32_t trampoline,
                       const char* what) {
  return PatchNuiHookEntryExpecting(memory, entry, trampoline, what,
                                    0x7D8802A6u);
}

uint32_t GenerateNuiStaticTrampoline(
    Emulator* emulator, const char* name,
    cpu::GuestFunction::ExternHandler handler) {
  if (!emulator || !emulator->kernel_state()) {
    return 0;
  }
  auto xam =
      emulator->kernel_state()->GetKernelModule<kernel::xam::XamModule>(
          "xam.xex");
  if (!xam) {
    XELOGW("NUI {}: xam.xex unavailable for trampoline generation", name);
    return 0;
  }
  const uint32_t trampoline =
      xam->GenerateStaticTrampoline(fmt::format("NUI_{}", name), handler);
  if (!trampoline) {
    XELOGW("NUI {}: trampoline generation failed", name);
  }
  return trampoline;
}

bool PatchNuiSdkFunction(Emulator* emulator, Memory* memory, uint32_t entry,
                         const char* name,
                         cpu::GuestFunction::ExternHandler handler,
                         const char* what) {
  const uint32_t trampoline =
      GenerateNuiStaticTrampoline(emulator, name, handler);
  if (trampoline && PatchNuiHookEntry(memory, entry, trampoline, what)) {
    return true;
  }
  return PatchNuiFaultingHookEntry(memory, entry, what);
}

uint32_t NuiDirectBranchTarget(uint32_t address, uint32_t instruction) {
  if ((instruction >> 26) != 18 || !(instruction & 1)) {
    return 0;
  }
  int32_t displacement = static_cast<int32_t>(instruction & 0x03FFFFFC);
  if (displacement & 0x02000000) {
    displacement |= static_cast<int32_t>(0xFC000000);
  }
  return (instruction & 2) ? static_cast<uint32_t>(displacement)
                           : address + static_cast<uint32_t>(displacement);
}

bool PatchNuiCallSite(Memory* memory, uint32_t call_site, uint32_t target,
                      const char* what);

void FindAndPatchNuiD3DTextureRoutes(Memory* memory, uint32_t consumer,
                                     const NuiCodeRange& scan_range) {
  // Match Xbox 360 SDK texture calls prepared from
  // NUI_IMAGE_FRAME::pFrameTexture at offset 0x14. A prepared r5 identifies
  // LockRect; level=0 without r5 identifies UnlockRect.
  //
  // The match is deliberately narrow: the texture pointer has to be loaded
  // straight into r3 within the window. That is not merely a style preference -
  // it is what makes the interception readable at all. Patching the `bl` with a
  // faulting load removes the call barrier from the block, so Xenia's optimizer
  // is free to delete the argument setup whose only consumer was that call.
  // Just Dance 4's consumer 0x8288C6F0 does `lwz r28, 0x14(r10)` + `mr r3, r28`
  // and then overwrites r3/r4/r5/r7 further down the same block; patching its
  // call site made every one of those writes dead, so the handler saw the
  // CALLER's registers (proven by a crash dump: r3 was the NTL object and r5
  // the driver's frame pointer), failed to recognise the texture and took the
  // forward path - which is how JD4 started hanging at boot. A `lwz` into r3 is
  // a context store the optimizer keeps, which is why the titles matched here
  // work. Do not relax this without a mechanism that keeps the call barrier.
  constexpr uint32_t kLwzR3FrameTextureMask = 0xFFE0FFFFu;
  constexpr uint32_t kLwzR3FrameTexture = 0x80600014u;
  constexpr uint32_t kLiR4Zero = 0x38800000u;
  constexpr uint32_t kSetR5Mask = 0xFFE00000u;
  constexpr uint32_t kAddiR5 = 0x38A00000u;
  size_t lock_count = 0;
  size_t unlock_count = 0;
  for (uint32_t i = 1; i < 256; ++i) {
    const uint32_t call_address = consumer + i * sizeof(uint32_t);
    if (!scan_range.Contains(call_address)) {
      break;
    }
    const auto* call_p = memory->TranslateVirtual<const uint8_t*>(call_address);
    if (!call_p) {
      break;
    }
    const uint32_t instruction = xe::load_and_swap<uint32_t>(call_p);
    if (instruction == 0x7D8802A6u) {
      break;  // next function's prologue; stop before scanning a stranger
    }
    const uint32_t target = NuiDirectBranchTarget(call_address, instruction);
    if (!target || !NuiScanRangeReadable(memory, target, sizeof(uint32_t))) {
      continue;
    }

    bool loads_frame_texture = false;
    bool sets_level_zero = false;
    bool sets_locked_rect = false;
    for (uint32_t j = 1; j <= 8 && j <= i; ++j) {
      const auto* setup_p = memory->TranslateVirtual<const uint8_t*>(
          call_address - j * sizeof(uint32_t));
      if (!setup_p) {
        break;
      }
      const uint32_t setup = xe::load_and_swap<uint32_t>(setup_p);
      loads_frame_texture |=
          (setup & kLwzR3FrameTextureMask) == kLwzR3FrameTexture;
      sets_level_zero |= setup == kLiR4Zero;
      sets_locked_rect |= (setup & kSetR5Mask) == kAddiR5;
    }
    if (!loads_frame_texture || !sets_level_zero) {
      continue;
    }

    auto& calls = sets_locked_rect ? g_nui_d3d_texture_lock_calls
                                   : g_nui_d3d_texture_unlock_calls;
    auto& targets = sets_locked_rect ? g_nui_d3d_texture_lock_targets
                                     : g_nui_d3d_texture_unlock_targets;
    size_t& count = sets_locked_rect ? lock_count : unlock_count;
    size_t route_index = kNuiTextureRouteCapacity;
    for (size_t route = 0; route < calls.size(); ++route) {
      const uint32_t existing = calls[route].load(std::memory_order_relaxed);
      if (existing == call_address) {
        route_index = kNuiTextureRouteCapacity;
        break;
      }
      if (!existing && route_index == kNuiTextureRouteCapacity) {
        route_index = route;
      }
    }
    if (route_index == kNuiTextureRouteCapacity) {
      continue;
    }
    const char* what = sets_locked_rect ? "static D3DTexture_LockRect call"
                                        : "static D3DTexture_UnlockRect call";
    if (PatchNuiCallSite(memory, call_address, target, what)) {
      targets[route_index].store(target, std::memory_order_relaxed);
      calls[route_index].store(call_address, std::memory_order_relaxed);
      ++count;
    }
  }
  XELOGI("NUI texture routes installed: lock={} unlock={}", lock_count,
         unlock_count);
}

void FindAndPatchStaticNuiD3DTextureRoutes(Memory* memory, uint32_t image_getter,
                                           const NuiCodeRange& scan_range) {
  if (!memory || !image_getter || !scan_range.valid()) {
    return;
  }
  std::array<uint32_t, kNuiTextureRouteCapacity> consumers{};
  size_t consumer_count = 0;
  for (uint32_t page = scan_range.begin; page < scan_range.end;
       page += 0x1000u) {
    if (!NuiScanRangeReadable(memory, page, 0x1000u)) {
      continue;
    }
    for (uint32_t offset = 0; offset < 0x1000u; offset += 4) {
      const uint32_t call_address = page + offset;
      uint32_t instruction = 0;
      if (!NuiReadInstr(memory, call_address, &instruction) ||
          NuiDirectBranchTarget(call_address, instruction) != image_getter) {
        continue;
      }
      for (uint32_t next = 1; next <= 32; ++next) {
        const uint32_t next_address = call_address + next * sizeof(uint32_t);
        if (!scan_range.Contains(next_address)) {
          break;
        }
        uint32_t next_instruction = 0;
        if (!NuiReadInstr(memory, next_address, &next_instruction)) {
          break;
        }
        const uint32_t consumer =
            NuiDirectBranchTarget(next_address, next_instruction);
        if (!consumer || !scan_range.Contains(consumer)) {
          continue;
        }
        if (std::find(consumers.begin(), consumers.begin() + consumer_count,
                      consumer) == consumers.begin() + consumer_count &&
            consumer_count < consumers.size()) {
          consumers[consumer_count++] = consumer;
          FindAndPatchNuiD3DTextureRoutes(memory, consumer, scan_range);
        }
        break;
      }
    }
  }
  XELOGI("NUI static image consumers discovered: {}", consumer_count);
}

bool FindNuiTextureRoute(
    uint32_t guest_pc,
    const std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>& calls,
    const std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>& targets,
    uint32_t* target_out) {
  for (size_t i = 0; i < calls.size(); ++i) {
    if (calls[i].load(std::memory_order_relaxed) == guest_pc) {
      if (target_out) {
        *target_out = targets[i].load(std::memory_order_relaxed);
      }
      return true;
    }
  }
  return false;
}

bool PatchNuiCallSite(Memory* memory, uint32_t call_site, uint32_t target,
                      const char* what) {
  auto* heap = memory->LookupHeap(call_site);
  if (!heap || !target) {
    return false;
  }
  const uint32_t page_size = heap->page_size();
  const uint32_t page = call_site & ~(page_size - 1);
  if (!heap->Protect(page, page_size,
                     kMemoryProtectRead | kMemoryProtectWrite)) {
    XELOGW("NUI {}: cannot make {:08X} writable; skipped", what, call_site);
    return false;
  }
  auto* code = memory->TranslateVirtual<uint8_t*>(call_site);
  const uint32_t original = xe::load_and_swap<uint32_t>(code);
  if (NuiDirectBranchTarget(call_site, original) != target) {
    heap->Protect(page, page_size, kMemoryProtectRead);
    XELOGW("NUI {}: unexpected call {:08X} @ {:08X}; skipped", what, original,
           call_site);
    return false;
  }
  xe::store_and_swap<uint32_t>(code, kNuiFaultingLoadWord);
  heap->Protect(page, page_size, kMemoryProtectRead);
  XELOGW("NUI {} installed @ {:08X} -> {:08X}", what, call_site, target);
  return true;
}

void ResetNuiStaticInjectorState() {
  g_nui_skeleton_get_next_frame_hook.store(0, std::memory_order_relaxed);
  g_nui_skeleton_tracking_enable_hook.store(0, std::memory_order_relaxed);
  g_nui_skeleton_set_tracked_hook.store(0, std::memory_order_relaxed);
  g_nui_set_frame_end_event_hook.store(0, std::memory_order_relaxed);
  g_nui_image_stream_open_hook.store(0, std::memory_order_relaxed);
  g_nui_image_stream_get_next_frame_hook.store(0, std::memory_order_relaxed);
  g_nui_image_stream_release_frame_hook.store(0, std::memory_order_relaxed);
  g_nui_image_color_coords_hook.store(0, std::memory_order_relaxed);
  g_nui_next_stream_slot.store(0, std::memory_order_relaxed);
  kernel::xam::ResetNuiGuestEventRegistrations();
  for (auto& handle : g_nui_stream_handles) {
    handle.store(0, std::memory_order_relaxed);
  }
  for (auto& frame_number : g_nui_stream_last_frame_numbers) {
    frame_number.store(0, std::memory_order_relaxed);
  }
  for (auto& call : g_nui_d3d_texture_lock_calls) {
    call.store(0, std::memory_order_relaxed);
  }
  for (auto& target : g_nui_d3d_texture_lock_targets) {
    target.store(0, std::memory_order_relaxed);
  }
  for (auto& call : g_nui_d3d_texture_unlock_calls) {
    call.store(0, std::memory_order_relaxed);
  }
  for (auto& target : g_nui_d3d_texture_unlock_targets) {
    target.store(0, std::memory_order_relaxed);
  }
}

// JD4's front-end module JD4_f.xex is loaded later, by the title itself
// (XexLoadImage), so its hooks cannot be installed with the rest. Keep the
// emulator around and install lazily once its code is actually mapped.
std::atomic<Emulator*> g_nui_emulator{nullptr};

// JD4_f.xex is LyN's SCR2CPP output: the game's scripts compiled to PPC code.
// Every engine call it makes goes through one binding table at 0x883126C8 -
// e.g. `lwz r11, 0x3224(r30); bctrl` is IsPlayerTracked, 0x3150/0x3154/0x3158
// are the joint getters. Dumping that table once turns every remaining `+0xNNNN`
// in the module from an unknown into an address in default.xex that can simply
// be disassembled, which is the difference between reading this module and
// guessing at it. One shot, only after the module is confirmed loaded.
void Jd4DumpScriptBindingTable(Memory* memory) {
  constexpr uint32_t kTableBase = 0x883126C8u;
  // The first dump (+0x2000..+0x3400) validated the anchors but did not reach
  // the scoring API, and the slot values show the table spans far more pages
  // than that, so cover the whole plausible extent.
  constexpr uint32_t kFirst = 0x0000u;
  constexpr uint32_t kLast = 0x8000u;
  XELOGI("=== JD4 script binding table @{:08X} (+{:04X}..+{:04X}) ===",
         kTableBase, kFirst, kLast);
  StringBuffer row;
  uint32_t in_row = 0;
  uint32_t row_start = kFirst;
  for (uint32_t offset = kFirst; offset < kLast; offset += 4) {
    uint32_t value = 0;
    if (const auto* p =
            memory->TranslateVirtual<const uint8_t*>(kTableBase + offset)) {
      value = xe::load_and_swap<uint32_t>(p);
    }
    if (in_row == 0) {
      row_start = offset;
      row.Reset();
    }
    row.AppendFormat("{:08X} ", value);
    if (++in_row == 8) {
      XELOGI("  +{:04X}: {}", row_start, row.to_string_view());
      in_row = 0;
    }
  }
  if (in_row) {
    XELOGI("  +{:04X}: {}", row_start, row.to_string_view());
  }
  XELOGI("=== end JD4 script binding table ===");
}

void Jd4InstallHandJoinHook(Memory* memory) {
  if (!cvars::xam_nui_jd4_hand_join_assist) {
    return;
  }
  static std::atomic_bool installed{false};
  if (installed.load(std::memory_order_acquire)) {
    return;
  }
  static std::atomic<uint32_t> attempts{0};
  // Only retry occasionally, and give up after a while rather than probe
  // forever if the module never appears.
  const uint32_t attempt = attempts.fetch_add(1, std::memory_order_relaxed);
  if ((attempt % 60) != 0 || attempt > 60 * 600) {
    return;
  }
  Emulator* emulator = g_nui_emulator.load(std::memory_order_acquire);
  if (!emulator) {
    return;
  }
  // Verify each function's exact prologue before patching anything, so a module
  // that isn't (yet) JD4_f can never be hit. Both halves of the same gesture
  // machine are replaced together: acquiring the player (0x881FF528) and
  // dropping them again (0x881FF338). Fixing only the first one promotes the
  // player and then loses them the moment their arms come down.
  struct {
    uint32_t entry;
    uint32_t prologue[3];
    cpu::GuestFunction::ExternHandler handler;
    const char* name;
  } hooks[] = {
      {0x881FF528u,
       {0x7D8802A6u, 0x9181FFF8u, 0xFBC1FFE8u},
       Jd4HandJoinTrampoline,
       "JD4 hand-join gesture"},
      {0x881FF338u,
       {0x7D8802A6u, 0x4BE46B31u, 0x9421FF80u},
       Jd4HandEvictTrampoline,
       "JD4 hand-hold check"},
      {0x8826C430u,
       {0x7D8802A6u, 0x4BDD9A39u, 0x9421FF80u},
       Jd4DancerToPlayerTrampoline,
       "JD4 coach->player lookup"},
  };
  // The lobby (MenuPage_Lobby_X360) is the ONLY caller of SetPlayerForCoach
  // (0x8826C280) and picks the coach index with a running allocator:
  //   coach = min(max(loopIndex, previousCoach + 1), ceiling)
  // Measured result here: the song polls coaches 0..3 (its four dancer slots,
  // blue/red/green/purple) and every one answers -1, while the single
  // assignment lands on coach 4 - one past the last valid slot, which is
  // exactly the "player slot that doesn't exist" the player sees. The index is
  // handed over by one instruction, `mr r5, r31` at 0x8806AF64, so for a solo
  // player it can be pinned to the first slot. Deliberately narrow: one
  // instruction, one call site, and it would need revisiting for local
  // multiplayer (every player would land on coach 0).
  if (cvars::xam_nui_jd4_force_coach0) {
    static std::atomic_bool coach_patched{false};
    if (!coach_patched.load(std::memory_order_acquire)) {
      constexpr uint32_t kSite = 0x8806AF64u;
      constexpr uint32_t kOriginal = 0x7FE5FB78u;  // mr r5, r31
      constexpr uint32_t kReplacement = 0x38A00000u;  // li r5, 0
      uint32_t instr = 0;
      if (NuiReadInstr(memory, kSite, &instr) && instr == kOriginal) {
        if (auto* heap = memory->LookupHeap(kSite)) {
          const uint32_t page_size = heap->page_size();
          const uint32_t page = kSite & ~(page_size - 1);
          uint32_t old_protect = kMemoryProtectRead;
          if (heap->Protect(page, page_size,
                            kMemoryProtectRead | kMemoryProtectWrite,
                            &old_protect)) {
            if (auto* code = memory->TranslateVirtual<uint8_t*>(kSite)) {
              xe::store_and_swap<uint32_t>(code, kReplacement);
              coach_patched.store(true, std::memory_order_release);
              XELOGI(
                  "NUI JD4 lobby coach assignment pinned to slot 0 @ {:08X} "
                  "(was landing on coach 4, outside the song's 0..3)",
                  kSite);
            }
            heap->Protect(page, page_size, old_protect);
          }
        }
      }
    }
  }

  uint32_t patched = 0;
  for (auto& hook : hooks) {
    bool matches = true;
    for (uint32_t i = 0; i < 3 && matches; ++i) {
      uint32_t instr = 0;
      matches = NuiReadInstr(memory, hook.entry + i * 4, &instr) &&
                instr == hook.prologue[i];
    }
    if (!matches) {
      continue;
    }
    const uint32_t trampoline =
        GenerateNuiStaticTrampoline(emulator, hook.name, hook.handler);
    if (trampoline &&
        PatchNuiHookEntry(memory, hook.entry, trampoline, hook.name)) {
      ++patched;
      XELOGI("NUI {} hook installed @ {:08X} (JD4_f.xex)", hook.name,
             hook.entry);
    }
  }
  if (patched == 3) {
    installed.store(true, std::memory_order_release);
    XELOGI(
        "NUI JD4 player gesture hooks complete: raise/lower a hand is now "
        "judged against the player's own body instead of a fixed height above "
        "the sensor");
    Jd4DumpScriptBindingTable(memory);
  }
}

void InstallNuiStaticSdkHooks(Emulator* emulator) {
  g_nui_emulator.store(emulator, std::memory_order_release);
  Memory* memory = emulator ? emulator->memory() : nullptr;
  if (!memory) {
    return;
  }
  ResetNuiStaticInjectorState();

  const NuiCodeRange scan_range = MakeNuiCodeRange(0x82000000u, 0x83000000u);
  XELOGI("NUI static SDK scan: code={:08X}-{:08X}", scan_range.begin,
         scan_range.end);

  const uint32_t getter = FindNuiSkeletonGetNextFrame(memory, scan_range);
  if (!getter) {
    XELOGW("NUI skeleton injector: NuiSkeletonGetNextFrame signature not found");
    return;
  }
  if (PatchNuiSdkFunction(emulator, memory, getter, "NuiSkeletonGetNextFrame",
                          NuiSkeletonGetNextFrameTrampoline,
                          "skeleton injector")) {
    g_nui_skeleton_get_next_frame_hook.store(getter,
                                             std::memory_order_relaxed);
  }

  uint32_t image_open = 0;
  uint32_t image_get = 0;
  uint32_t image_release = 0;
  if (FindNuiImageStreamLayout(memory, getter, scan_range, &image_open,
                               &image_get, &image_release)) {
    if (PatchNuiSdkFunction(emulator, memory, image_open,
                            "NuiImageStreamOpen",
                            NuiImageStreamOpenTrampoline,
                            "image stream open (NuiImageStreamOpen)")) {
      g_nui_image_stream_open_hook.store(image_open,
                                         std::memory_order_relaxed);
    }
    if (PatchNuiSdkFunction(
            emulator, memory, image_get, "NuiImageStreamGetNextFrame",
            NuiImageStreamGetNextFrameTrampoline,
            "image stream getter (NuiImageStreamGetNextFrame)")) {
      g_nui_image_stream_get_next_frame_hook.store(
          image_get, std::memory_order_relaxed);
      FindAndPatchStaticNuiD3DTextureRoutes(memory, image_get, scan_range);
    }
    if (PatchNuiSdkFunction(
            emulator, memory, image_release, "NuiImageStreamReleaseFrame",
            NuiImageStreamReleaseFrameTrampoline,
            "image stream release (NuiImageStreamReleaseFrame)")) {
      g_nui_image_stream_release_frame_hook.store(
          image_release, std::memory_order_relaxed);
    }
  } else {
    XELOGW("NUI image stream injector: SDK layout not found");
  }

  const uint32_t tracking_enable =
      FindNuiSkeletonTrackingEnable(memory, scan_range);
  if (!tracking_enable) {
    XELOGW(
        "NUI skeleton injector: NuiSkeletonTrackingEnable signature not found "
        "(event-driven titles may fall back to the getter's wait timeout)");
  } else if (PatchNuiSdkFunction(emulator, memory, tracking_enable,
                                 "NuiSkeletonTrackingEnable",
                                 NuiSkeletonTrackingEnableTrampoline,
                                 "skeleton event capture")) {
    g_nui_skeleton_tracking_enable_hook.store(tracking_enable,
                                              std::memory_order_relaxed);
  }

  const uint32_t set_tracked =
      FindNuiSkeletonSetTrackedSkeletons(memory, scan_range);
  if (!set_tracked) {
    XELOGW("NUI NuiSkeletonSetTrackedSkeletons signature not found");
  } else if (PatchNuiSdkFunction(emulator, memory, set_tracked,
                                 "NuiSkeletonSetTrackedSkeletons",
                                 NuiSkeletonSetTrackedSkeletonsTrampoline,
                                 "title skeleton selection")) {
    g_nui_skeleton_set_tracked_hook.store(set_tracked,
                                          std::memory_order_relaxed);
  }

  const uint32_t frame_end_event =
      FindNuiSetFrameEndEvent(memory, scan_range);
  if (!frame_end_event) {
    XELOGW("NUI NuiSetFrameEndEvent signature not found");
  } else if (PatchNuiSdkFunction(emulator, memory, frame_end_event,
                                 "NuiSetFrameEndEvent",
                                 NuiSetFrameEndEventTrampoline,
                                 "frame-end event capture")) {
    g_nui_set_frame_end_event_hook.store(frame_end_event,
                                         std::memory_order_relaxed);
  }

  // The depth->colour registration every skeleton->colour projection funnels
  // through. Without this hook the guest body errors out on never-loaded
  // sensor-flash calibration and titles' face-follow crops land wrong.
  const uint32_t color_coords =
      FindNuiImageColorCoordsFunction(memory, scan_range);
  if (!color_coords) {
    XELOGW(
        "NUI depth->colour registration: "
        "NuipImageGetColorPixelCoordinatesFromDepthPixel signature not found");
  } else if (PatchNuiSdkFunction(
                 emulator, memory, color_coords,
                 "NuipImageGetColorPixelCoordinatesFromDepthPixel",
                 NuiImageColorCoordsTrampoline,
                 "depth->colour registration")) {
    g_nui_image_color_coords_hook.store(color_coords,
                                        std::memory_order_relaxed);
  }

  // JD4 script-accessor observation via REPLACEMENT trampolines (NOT faulting
  // hooks - those froze the title). Identify each accessor by signature
  // (entry `mflr r12` + the global-NTL load `lwz r3,-0x62BC(r11)` = 0x806B9D44
  // in its prologue) rather than title_id (still 0 this early). Install ONLY
  // the clean trampoline path; do NOT fall back to the faulting hook.
  {
    struct {
      uint32_t address;
      cpu::GuestFunction::ExternHandler handler;
      const char* name;
    } accessors[] = {
        {0x828B9238u, Jd4GetTrackingStateTrampoline,
         "JD4 NTL_GetPlayerTrackingState"},
        {0x828B9288u, Jd4IsPlayerTrackedTrampoline, "JD4 NTL_IsPlayerTracked"},
        {0x828B91E8u, Jd4GetTrackingIdTrampoline,
         "JD4 NTL_GetPlayerTrackingID"},
    };
    for (auto& accessor : accessors) {
      uint32_t entry_instr = 0;
      bool has_global_load = false;
      for (uint32_t i = 1; i < 16; ++i) {
        uint32_t instr = 0;
        if (NuiReadInstr(memory, accessor.address + i * 4, &instr) &&
            instr == 0x806B9D44u) {
          has_global_load = true;
          break;
        }
      }
      if (!(NuiReadInstr(memory, accessor.address, &entry_instr) &&
            entry_instr == 0x7D8802A6u && has_global_load)) {
        continue;
      }
      const uint32_t trampoline =
          GenerateNuiStaticTrampoline(emulator, accessor.name, accessor.handler);
      if (trampoline &&
          PatchNuiHookEntry(memory, accessor.address, trampoline,
                            accessor.name)) {
        XELOGI("NUI {} trampoline observation installed @ {:08X}",
               accessor.name, accessor.address);
      }
    }
  }

  // The NTL *multiplexing* accessors are 4-instruction leaves (no `mflr r12`),
  // all starting `lis r11,0x82DF; lwz r11,-0x62BC(r11)` = the global NTL. The
  // replacement trampoline returns to LR, which is exactly a leaf's own return
  // path, so it reproduces them faithfully. Verify the third instruction (the
  // unique field access) so a wrong image can never be patched blindly.
  {
    struct {
      uint32_t address;
      uint32_t third_instr;
      cpu::GuestFunction::ExternHandler handler;
      const char* name;
    } leaves[] = {
        {0x828B90E8u, 0x816B9D44u, Jd4CanTrackTrampoline,
         "JD4 NTL_CanTrackPlayerWithTrackingID"},
        {0x828B9138u, 0x806B1190u, Jd4GetPrimaryIdTrampoline,
         "JD4 NTL_GetPrimaryTrackingID"},
        {0x828B9148u, 0x906B1190u, Jd4SetPrimaryIdTrampoline,
         "JD4 NTL_SetPrimaryTrackingID"},
        {0x828B9158u, 0x806B1174u, Jd4GetPolicyTrampoline,
         "JD4 NTL_GetMultiplexingPolicy"},
        {0x828B9168u, 0x906B1174u, Jd4SetPolicyTrampoline,
         "JD4 NTL_SetMultiplexingPolicy"},
    };
    for (auto& leaf : leaves) {
      uint32_t first = 0, third = 0;
      if (!(NuiReadInstr(memory, leaf.address, &first) &&
            first == 0x3D6082DFu &&
            NuiReadInstr(memory, leaf.address + 8, &third) &&
            third == leaf.third_instr)) {
        continue;
      }
      const uint32_t trampoline =
          GenerateNuiStaticTrampoline(emulator, leaf.name, leaf.handler);
      if (trampoline &&
          PatchNuiHookEntryExpecting(memory, leaf.address, trampoline,
                                     leaf.name, 0x3D6082DFu)) {
        XELOGI("NUI {} leaf trampoline observation installed @ {:08X}",
               leaf.name, leaf.address);
      }
    }
  }
}

bool NuiIsColorImageType(uint32_t image_type) {
  return image_type == kNuiImageTypeColor ||
         image_type == kNuiImageTypeColorYuv ||
         image_type == kNuiImageTypeColorInDepthSpace;
}

bool NuiIsSupportedImageStream(uint32_t image_type, uint32_t resolution) {
  switch (image_type) {
    case kNuiImageTypeDepthAndPlayerIndex:
    case kNuiImageTypeDepth:
    case kNuiImageTypeDepthAndPlayerIndexInColorSpace:
    case kNuiImageTypeDepthInColorSpace:
      return resolution == kNuiImageResolution320x240;
    case kNuiImageTypeColor:
    case kNuiImageTypeColorYuv:
    case kNuiImageTypeColorInDepthSpace:
      return resolution == kNuiImageResolution640x480;
    case kNuiImageTypeDepthAndPlayerIndex80x60:
    case kNuiImageTypeDepth80x60:
      return resolution == kNuiImageResolution80x60;
    default:
      return false;
  }
}

uint32_t NuiRegisterEmulatedImageStream(uint32_t image_type,
                                        uint32_t resolution,
                                        uint32_t frame_flags,
                                        uint32_t frame_limit,
                                        uint32_t event_handle) {
  const uint32_t sequence =
      g_nui_next_stream_slot.fetch_add(1, std::memory_order_relaxed);
  const uint32_t slot = sequence % kNuiEmulatedStreamCapacity;
  const uint32_t generation = (sequence % 0xFFFFu) + 1;
  const uint32_t handle = kNuiEmulatedStreamHandleBase | generation;
  g_nui_stream_image_types[slot].store(image_type, std::memory_order_relaxed);
  g_nui_stream_resolutions[slot].store(resolution, std::memory_order_relaxed);
  g_nui_stream_frame_flags[slot].store(frame_flags, std::memory_order_relaxed);
  g_nui_stream_frame_limits[slot].store(frame_limit, std::memory_order_relaxed);
  g_nui_stream_events[slot].store(event_handle, std::memory_order_relaxed);
  g_nui_stream_last_frame_numbers[slot].store(0, std::memory_order_relaxed);
  g_nui_stream_handles[slot].store(handle, std::memory_order_release);
  return handle;
}

bool NuiLookupEmulatedImageStream(uint32_t handle, uint32_t* image_type,
                                  uint32_t* resolution,
                                  uint32_t* event_handle) {
  if ((handle & 0xFFFF0000u) != kNuiEmulatedStreamHandleBase) {
    return false;
  }
  for (uint32_t i = 0; i < kNuiEmulatedStreamCapacity; ++i) {
    if (g_nui_stream_handles[i].load(std::memory_order_acquire) != handle) {
      continue;
    }
    if (image_type) {
      *image_type =
          g_nui_stream_image_types[i].load(std::memory_order_relaxed);
    }
    if (resolution) {
      *resolution =
          g_nui_stream_resolutions[i].load(std::memory_order_relaxed);
    }
    if (event_handle) {
      *event_handle = g_nui_stream_events[i].load(std::memory_order_relaxed);
    }
    return true;
  }
  return false;
}

bool NuiConsumeEmulatedImageFrame(uint32_t handle, uint32_t frame_number) {
  if (!frame_number) {
    return false;
  }
  for (uint32_t i = 0; i < kNuiEmulatedStreamCapacity; ++i) {
    if (g_nui_stream_handles[i].load(std::memory_order_acquire) != handle) {
      continue;
    }
    return g_nui_stream_last_frame_numbers[i].exchange(
               frame_number, std::memory_order_acq_rel) != frame_number;
  }
  return false;
}

bool NuiWaitForEmulatedImageFrame(uint32_t handle, uint32_t image_type,
                                  uint32_t wait_ms) {
  const auto try_consume = [handle, image_type]() {
    return NuiConsumeEmulatedImageFrame(
        handle, kernel::xam::GetNuiImageFrameNumberForType(image_type));
  };
  if (try_consume()) {
    return true;
  }
  if (wait_ms == 0) {
    return false;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
  do {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (try_consume()) {
      return true;
    }
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

Memory* NuiKernelMemory(kernel::KernelState* kernel_state) {
  return kernel_state ? kernel_state->memory() : nullptr;
}

void NuiBackoffHotSkeletonNoDataPoll(cpu::ppc::PPCContext* context,
                                     uint32_t wait_ms, uint32_t frame_ptr,
                                     uint32_t result) {
  thread_local uint32_t no_data_streak = 0;

  if (!context || wait_ms != 0 || result != kNuiFrameNoData) {
    // A real frame (or a blocking poll, which throttles itself) ends the spin.
    no_data_streak = 0;
    return;
  }
  if (!cvars::xam_nui_skeleton_poll_backoff) {
    return;
  }

  // Deliberately NOT keyed on the return address or the frame pointer. The
  // previous version restarted the streak whenever either changed, so a title
  // polling the getter from more than one call site never reached the
  // threshold and was never throttled at all - a measured Dance Central
  // session sat at 31337 calls/s against a 30 Hz sensor with this backoff
  // "active". Consecutive no-data results on one guest thread are the signal,
  // wherever they come from.
  //
  // The streak is reset by the next real frame, so at 30 Hz it only ever has
  // one sensor period to build up: the threshold has to be well inside that
  // period to bite. A handful of free polls keeps titles that legitimately
  // check a few times per frame completely untouched.
  constexpr uint32_t kNoDataSpinThreshold = 16;
  if (++no_data_streak < kNoDataSpinThreshold) {
    return;
  }
  // Then pace, escalating with the streak. A flat 1 ms left Dance Central 2 at
  // 2558 calls/s (85 per delivered frame: 64 free spins plus ~33 one-ms naps
  // inside every 33 ms sensor period) - the backoff was working exactly as
  // designed, the design was just loose. Escalating to 4 ms once a thread has
  // clearly settled into a spin cuts that to roughly 24 calls per frame while
  // staying far inside one sensor period, so a frame is never delayed by more
  // than a few ms and no title's own timing shifts.
  const uint32_t over_threshold = no_data_streak - kNoDataSpinThreshold;
  const uint32_t sleep_ms =
      over_threshold < 8 ? 1u : (over_threshold < 24 ? 2u : 4u);
  std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
}

// Diagnostic: disassemble a guest code range with Xenia's own PPC decoder and
// log it. Capstone cannot decode the Xbox 360 VMX128 extensions that the Just
// Dance 4 NTL candidate predicate is built from, but Xenia's decoder can.
void NuiDumpGuestDisasm(Memory* memory, uint32_t begin, uint32_t end,
                        const char* description) {
  if (!memory) {
    return;
  }
  XELOGI("=== guest disasm {} ({:08X}..{:08X}) ===", description, begin, end);
  StringBuffer line;
  for (uint32_t address = begin; address < end; address += 4) {
    // Read straight through the translation: guest code pages can fail the
    // conservative QueryRangeAccess check used elsewhere.
    const auto* p = memory->TranslateVirtual<const uint8_t*>(address);
    if (!p) {
      XELOGI("{:08X}  <unreadable>", address);
      break;
    }
    uint32_t code = xe::load_and_swap<uint32_t>(p);
    line.Reset();
    if (!cpu::ppc::DisasmPPC(address, code, &line)) {
      XELOGI("{:08X}  {:08X}  <invalid>", address, code);
      continue;
    }
    XELOGI("{:08X}  {:08X}  {}", address, code, line.to_string_view());
  }
  XELOGI("=== end guest disasm {} ===", description);
}

// === Just Dance 4 (555308B5) dancer-binding trace ==========================
//
// Everything upstream of this point is proven good: JD4's own scripts poll
// NTL_IsPlayerTracked(0) and are told "yes, tracked" every frame. What never
// happens is the next step - turning that tracked body into a *scored dancer*.
// That step is fn 0x8295E808 (TU2 addresses), called every frame from
// 0x829BB9AC, decoded from the TU basefile as:
//
//   frame = NTL->poGetSkeletonFrame()          // NTL global @0x82DE9D44
//   if (!frame) return;                                       // gate 1
//   if (!NTL->vtable[0xC8]()) return;   // gate 2: flags(+0x764) & 0x08000000
//   dt = (frame->liTimeStamp - mgr->last_ts) * 0.001f          // params+0x1EC
//   mgr->last_ts = frame->liTimeStamp        // <- only written past gate 2
//   if (dt < 0.02f) return;                     // gate 3: params+0x8C = 20 ms
//   slot = mgr->player[0].skeleton_slot
//   valid = slot < 6 && frame->skeleton[slot].eTrackingState == 2   // gate 4
//   if (mgr->player[0].analyzer_id == -1 && valid)
//       mgr->player[0].analyzer_id = pool_pop()   // 6-entry pool @mgr+0x2D94,
//                                                 // count @mgr+0x2DAC
//   if (mgr->player[0].analyzer_id == -1) return;              // gate 5
//   feed_movement_analyzer(analyzer_id, &frame->skeleton[slot], dt)  // 826C5838
//
// The manager is a global @0x82DE9B38 holding 10 player records of 0x228
// bytes from +0x1804; within a record: +0x214 = id passed to AddPlayer
// (0x8295E390), +0x218 = skeleton slot, +0x21C = analyzer id, +0x224 = in use.
//
// Every input is reachable from those two globals, so shadow-evaluate the
// whole thing here and report which gate rejects us. mgr+0x2DB0 doubles as
// proof of how far the real function actually got: it is only written after
// gate 2 passes, so a timestamp that tracks the frame clock means gates 1-2
// really are being cleared in-game.
void Jd4TraceBinding(Memory* memory) {
  if (!memory) {
    return;
  }
  auto read32 = [&](uint32_t address) -> uint32_t {
    if (!address) {
      return 0;
    }
    const auto* p = memory->TranslateVirtual<const uint8_t*>(address);
    return p ? xe::load_and_swap<uint32_t>(p) : 0;
  };
  auto read64 = [&](uint32_t address) -> int64_t {
    if (!address) {
      return 0;
    }
    const auto* p = memory->TranslateVirtual<const uint8_t*>(address);
    return p ? static_cast<int64_t>(xe::load_and_swap<uint64_t>(p)) : 0;
  };

  const uint32_t mgr = read32(0x82DE9B38u);
  const uint32_t ntl = read32(0x82DE9D44u);
  const uint32_t frame = ntl ? read32(ntl + 0x6F4u) : 0;
  const uint32_t flags = ntl ? read32(ntl + 0x764u) : 0;

  const int64_t frame_ts = frame ? read64(frame) : 0;
  const int64_t last_ts = mgr ? read64(mgr + 0x2DB0u) : 0;
  const float dt = static_cast<float>(frame_ts - last_ts) * 0.001f;

  const uint32_t mode_flag = mgr ? (read32(mgr + 0x2DE8u) >> 24) : 0;
  const uint32_t pool_count = mgr ? read32(mgr + 0x2DACu) : 0;

  // NTL multiplexing state: policy (+0x1174), primary tracking id (+0x1190,
  // script-settable) and the engaged tracking id (+0x1194, latched by the
  // engage fn once a slot's hysteresis timer reaches 0.2s).
  // Proof that the pushed camera frames are actually being PROCESSED, not just
  // handed over: JD4's own stream callbacks increment a counter in their camera
  // object (0x82D2C790) as their first act - +0x2FB4 for the depth callback
  // 0x8267F968, +0x2FC8 for the colour one 0x8267FD10. If these climb, the
  // title ran the delivery to completion; if they stay put, our call never
  // reached the callback body.
  const uint32_t camera_depth_frames = read32(0x82D2C790u + 0x2FB4u);
  const uint32_t camera_color_frames = read32(0x82D2C790u + 0x2FC8u);

  const uint32_t policy = ntl ? read32(ntl + 0x1174u) : 0;
  const uint32_t primary_id = ntl ? read32(ntl + 0x1190u) : 0;
  const uint32_t engaged_id = ntl ? read32(ntl + 0x1194u) : 0;
  float engage_timer = 0.0f;
  if (ntl) {
    const uint32_t raw = read32(ntl + 0x1178u);
    std::memcpy(&engage_timer, &raw, sizeof(engage_timer));
  }

  // Per-player records: slot / analyzer id / in-use, as AddPlayer leaves them.
  StringBuffer players;
  uint32_t player0_slot = 0xFFFFFFFFu;
  uint32_t player0_analyzer = 0xFFFFFFFFu;
  uint32_t player0_slot_state = 0;
  uint32_t live_players = 0;
  if (mgr) {
    for (uint32_t i = 0; i < 10; ++i) {
      const uint32_t record = mgr + 0x1804u + i * 0x228u;
      const uint32_t slot = read32(record + 0x218u);
      const uint32_t analyzer = read32(record + 0x21Cu);
      const uint32_t in_use = read32(record + 0x224u);
      if (in_use) {
        ++live_players;
      }
      players.AppendFormat("p{}={}/{}/{} ", i, static_cast<int32_t>(slot),
                           static_cast<int32_t>(analyzer), in_use);
      if (i == 0) {
        player0_slot = slot;
        player0_analyzer = analyzer;
      }
    }
  }
  // How player[0]'s stored value is turned into a skeleton slot depends on the
  // manager's mode byte: 0 = the value IS the slot index (validated by
  // 0x8295E6D8: slot < 6 and eTrackingState == 2), non-zero = the value is a
  // Kinect tracking ID that 0x826CE150 resolves against the current frame.
  uint32_t player0_resolved_slot = 0xFFFFFFFFu;
  if (frame) {
    if (mode_flag == 0) {
      if (player0_slot < 6) {
        player0_resolved_slot = player0_slot;
      }
    } else {
      for (uint32_t i = 0; i < 6; ++i) {
        if (read32(frame + 0x30u + i * 0x1C0u + 0x04u) == player0_slot) {
          player0_resolved_slot = i;
          break;
        }
      }
    }
  }
  if (frame && player0_resolved_slot < 6) {
    player0_slot_state = read32(frame + 0x30u + player0_resolved_slot * 0x1C0u);
  }

  // The manager's dancer/coach descriptor table: AddPlayer's `id` argument
  // indexes it as mgr + id*0xC, and the scoring block validates the entry
  // (+0x04 != -1, +0x08 bit 0x2). It occupies mgr+0x0000..0x1800 - exactly up
  // to the first player record at +0x1804, and the factory zeroes 0x200
  // entries of 0xC bytes, which confirms the stride. Dump the populated ones:
  // if the game has created dancers, their ids are here and "which id would
  // AddPlayer be called with" stops being a guess; if the table is empty, the
  // game never created a dancer entity at all.
  StringBuffer descriptors;
  uint32_t descriptor_count = 0;
  if (mgr) {
    for (uint32_t i = 0; i < 0x200u; ++i) {
      const uint32_t entry = mgr + i * 0xCu;
      const uint32_t w0 = read32(entry);
      const uint32_t w1 = read32(entry + 4u);
      const uint32_t w2 = read32(entry + 8u);
      if (!w0 && !w1 && !w2) {
        continue;
      }
      ++descriptor_count;
      if (descriptor_count <= 8) {
        descriptors.AppendFormat("[{}]={:08X},{:08X},{:08X} ", i, w0, w1, w2);
      }
    }
  }

  // What the title is actually measuring for player 0. The per-frame update
  // writes the current measurement to record+0x204, running min to +0x208, max
  // to +0x20C, the score (from the analyzer fn 0x826C5B98) to +0x210, and the
  // sample counter to +0x200 - which stops the record at 0x80 samples. If these
  // move while dancing, the body is genuinely being scored.
  auto read_float = [&](uint32_t address) {
    const uint32_t raw = read32(address);
    float value;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
  };
  const uint32_t p0_record = mgr ? mgr + 0x1804u : 0;
  const uint32_t p0_samples = p0_record ? read32(p0_record + 0x200u) : 0;
  const float p0_last = p0_record ? read_float(p0_record + 0x204u) : 0.0f;
  const float p0_min = p0_record ? read_float(p0_record + 0x208u) : 0.0f;
  const float p0_max = p0_record ? read_float(p0_record + 0x20Cu) : 0.0f;
  const float p0_score = p0_record ? read_float(p0_record + 0x210u) : 0.0f;

  // JD4's REAL "become a player" gate, decoded from the front-end module
  // JD4_f.xex (loaded at 0x88000000), which is what actually polls
  // IsPlayerTracked (caller 0x881FFCCC). For every tracked slot it reads all 20
  // joints, then requires predicate 0x881FF960 = 0x881FF688 && 0x881FF528 to
  // hold for **7 consecutive frames** before promoting that body to the active
  // player. 0x881FF528 is a HAND POSE test on joint 7 (HAND_LEFT) and joint 11
  // (HAND_RIGHT), against constants at 0x8801E810:
  //
  //   if (left.x > -0.15 && right.x < 0.15)  -> reject (hands kept at the body)
  //   pass if (left.y  > 0.20 && -left.z  > 0.20)
  //        || (right.y > 0.20 && -right.z > 0.20)
  //        ||  left.y  > 0.40  ||  right.y > 0.40
  //
  // i.e. a raised hand. Replay it here on the joints we publish so the numbers
  // behind a pass or a fail are visible instead of guessed.
  float hand_left[3] = {0.0f, 0.0f, 0.0f};
  float hand_right[3] = {0.0f, 0.0f, 0.0f};
  bool hand_gate = false;
  bool hand_reject = false;
  if (frame) {
    auto read_joint = [&](uint32_t joint, float* out) {
      const uint32_t base = frame + 0x30u + 0x20u + joint * 16u;
      for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t raw = read32(base + i * 4u);
        std::memcpy(&out[i], &raw, sizeof(float));
      }
    };
    read_joint(7, hand_left);
    read_joint(11, hand_right);
    hand_reject = hand_left[0] > -0.15f && hand_right[0] < 0.15f;
    hand_gate =
        !hand_reject && ((hand_left[1] > 0.20f && -hand_left[2] > 0.20f) ||
                         (hand_right[1] > 0.20f && -hand_right[2] > 0.20f) ||
                         hand_left[1] > 0.40f || hand_right[1] > 0.40f);
  }

  // THE central player<->skeleton binding, resolved from JD4's script binding
  // table (dumped at 0x883126C8): the scripts' "player -> skeleton" lookup
  // (slot +0x32F0) is 0x828B7C98 -> 0x826CE150, which reads
  //   player[i] = 0x82D78CD0 + i*0x220,  field +0x00 = assigned skeleton (-1 = none)
  // and the scripts' "is this player assigned?" (slot +0x32C4) is 0x826CDF78 =
  // `player[i].+0x00 != -1`. Everything downstream - including whether a player
  // is scored - hangs off that one field. It is written at 0x826D12C4 inside
  // fn 0x826D10E8. Dump it: if every entry is -1, nothing is bound and that is
  // exactly why nothing scores.
  //
  // `state` (+0x64) is the one that decides whether the player ever dances.
  // The binder (0x826D13CC) creates a record in state 1; the promotion pass
  // 0x826D1C60 lifts it to 2, but only once the record's "settle" float at
  // -0x2C has fallen under 0.65. That float is written to 1.0 exactly once, at
  // bind time, and is decayed x0.9 (floor 0.004) only by the per-player motion
  // pass 0x826D1840 - which the driver at 0x8283FD40 runs only while
  // NTL+0x6FC says a camera image frame arrived. Nothing downstream moves
  // while the record is stuck in state 1: KinectPlayerMapping's assignment
  // loop (0x8826B45C) explicitly skips state==1 players, so no coach is filled
  // and Evaluator_KinectGesture scores nothing. Print the float next to the
  // state so "is the image-stream feed reaching the engine?" is answerable
  // from one line.
  StringBuffer bindings;
  uint32_t bound_players = 0;
  for (uint32_t i = 0; i < 6; ++i) {
    const uint32_t record = 0x82D78CD0u + i * 0x220u;
    const uint32_t skeleton = read32(record + 0x00u);
    const uint32_t field4 = read32(record + 0x04u);
    const uint32_t state = read32(record + 0x64u);
    const uint32_t settle_bits = read32(record - 0x2Cu);
    float settle = 0.0f;
    std::memcpy(&settle, &settle_bits, sizeof(settle));
    if (skeleton != 0xFFFFFFFFu) {
      ++bound_players;
    }
    bindings.AppendFormat("k{}={}/{}/state{}/settle{:.3f} ", i,
                          static_cast<int32_t>(skeleton),
                          static_cast<int32_t>(field4),
                          static_cast<int32_t>(state), settle);
  }

  // Does the title itself ever start a move evaluation? Evaluator_KinectGesture
  // is the only caller of both the start (binding +0x336C -> 0x8295E390) and
  // the read (+0x3370 -> reads record+0x1A0C then clears +0x1A28). So a 0->1
  // transition of any record's in-use flag that we did not cause is the title
  // scoring a move. Sticky counter: the window is short and self-clearing, so a
  // sampled value alone would miss it.
  static std::atomic<uint32_t> move_evals{0};
  static std::atomic<uint32_t> last_in_use_mask{0};
  if (mgr) {
    uint32_t mask = 0;
    for (uint32_t i = 0; i < 10; ++i) {
      if (read32(mgr + 0x1804u + i * 0x228u + 0x224u)) {
        mask |= 1u << i;
      }
    }
    const uint32_t previous =
        last_in_use_mask.exchange(mask, std::memory_order_relaxed);
    const uint32_t rising = mask & ~previous;
    if (rising) {
      const uint32_t n = move_evals.fetch_add(1, std::memory_order_relaxed) + 1;
      XELOGI(
          "JD4 move evaluation STARTED (#{}) for player mask {:03X} - the "
          "title's own Evaluator_KinectGesture is scoring a move",
          n, rising);
    }
  }

  const char* verdict = "would BIND (all gates pass)";
  if (!mgr) {
    verdict = "manager @82DE9B38 is NULL - no Kinect player manager exists yet";
  } else if (!ntl || !frame) {
    verdict = "gate1: NTL/skeleton frame NULL";
  } else if (!(flags & 0x08000000u)) {
    verdict = "gate2: NTL flags bit 0x08000000 clear -> binding skipped";
  } else if (!live_players) {
    verdict = "no player records: AddPlayer(0x8295E390) never ran";
  } else if (dt < 0.02f) {
    verdict = "gate3: frame timestamp delta < 20 ms";
  } else if (player0_resolved_slot >= 6) {
    verdict = mode_flag ? "gate4: player[0]'s tracking id matches no skeleton"
                        : "gate4: player[0] skeleton slot unset (-1)";
  } else if (player0_slot_state != 2) {
    verdict = "gate4: player[0]'s skeleton slot is not TRACKED";
  } else if (player0_analyzer == 0xFFFFFFFFu && pool_count >= 6) {
    verdict = "gate5: analyzer pool exhausted";
  }

  // Log on any change of the interesting state, and periodically regardless.
  static std::atomic<uint64_t> last_signature{~0ull};
  static std::atomic<uint32_t> ticks{0};
  const uint64_t signature =
      (static_cast<uint64_t>(flags & 0x88000000u) << 32) ^
      (static_cast<uint64_t>(mgr ? 1 : 0) << 40) ^
      (static_cast<uint64_t>(live_players) << 44) ^
      (static_cast<uint64_t>(player0_slot & 0xFFu) << 16) ^
      (static_cast<uint64_t>(player0_resolved_slot & 0xFFu) << 52) ^
      (static_cast<uint64_t>(player0_analyzer & 0xFFu) << 24) ^
      (static_cast<uint64_t>(player0_slot_state) << 8) ^
      static_cast<uint64_t>(pool_count) ^
      (static_cast<uint64_t>(engaged_id != 0 ? 1 : 0) << 56) ^
      (static_cast<uint64_t>(primary_id != 0 ? 1 : 0) << 57) ^
      (static_cast<uint64_t>(policy) << 58) ^
      (static_cast<uint64_t>(camera_depth_frames != 0 ? 1 : 0) << 60) ^
      (static_cast<uint64_t>(camera_color_frames != 0 ? 1 : 0) << 61) ^
      (static_cast<uint64_t>(descriptor_count & 0xFFu) << 32) ^
      (static_cast<uint64_t>(p0_samples & 0xFFu) << 4) ^
      (static_cast<uint64_t>(bound_players & 0xFu) << 20) ^
      (static_cast<uint64_t>(hand_gate ? 1 : 0) << 62) ^
      (static_cast<uint64_t>(hand_reject ? 1 : 0) << 63) ^
      (static_cast<uint64_t>(last_ts != 0 ? 1 : 0) << 48);
  const uint32_t tick = ticks.fetch_add(1, std::memory_order_relaxed);
  if (last_signature.exchange(signature, std::memory_order_relaxed) !=
          signature ||
      (tick % 900) == 0) {
    XELOGI(
        "JD4 bind trace: mgr={:08X} ntl={:08X} frame={:08X} flags={:08X} "
        "bind_gate={} fn_ran(last_ts)={} dt={:.4f}s mode_flag={} "
        "policy={} primary_id={:08X} engaged_id={:08X} timer0={:.2f} "
        "camera_frames[depth={} color={}] "
        "analyzer_pool_used={}/6 in_use={} p0_resolved_slot={} state={} "
        "handpose[L=({:+.2f},{:+.2f},{:+.2f}) R=({:+.2f},{:+.2f},{:+.2f}) "
        "reject={} PASS={}] "
        "p0_measure[samples={}/128 last={:.3f} min={:.3f} max={:.3f} "
        "score={:.3f}] move_evals={} kinect_players[bound={} {}] dancers={} {}"
        "[slot/analyzer/in_use] {}-> {}",
        mgr, ntl, frame, flags, (flags & 0x08000000u) ? 1 : 0,
        last_ts != 0 ? 1 : 0, dt, mode_flag, policy, primary_id, engaged_id,
        engage_timer, camera_depth_frames, camera_color_frames, pool_count,
        live_players,
        static_cast<int32_t>(player0_resolved_slot), player0_slot_state,
        hand_left[0], hand_left[1], hand_left[2], hand_right[0], hand_right[1],
        hand_right[2], hand_reject ? 1 : 0, hand_gate ? 1 : 0, p0_samples,
        p0_last, p0_min, p0_max, p0_score,
        move_evals.load(std::memory_order_relaxed), bound_players,
        bindings.to_string_view(), descriptor_count,
        descriptors.to_string_view(), players.to_string_view(), verdict);
  }
}

// EXPERIMENT (cvar xam_nui_jd4_force_engage): JD4's NTL decides *every frame*
// which multiplexing strategy to run from its "engaged" tracking id
// (NTL+0x1194), in the engage fn 0x82879310:
//
//   engaged == 0 && policy(+0x1174) == 1 -> 0x82878B38, the candidate SEARCH,
//                                           which only counts slots and
//                                           commits to nobody;
//   engaged != 0 && policy == 1          -> 0x82878EB8 with r4 = engaged id,
//                                           the "track THIS tracking id" path.
//
// The engaged id is latched only when a slot's hysteresis timer
// (NTL+0x1178 + slot*4) reaches 0.2 s (params 0x821B2190+0xCC); the timer grows
// only while the candidate predicate 0x82879158 passes, and that predicate
// requires the weighted reference-pose dot ratio > 0.96 (params+0x2D0) which a
// real standing Kinect v1 body measures at 0.86-0.88 - so under Xenia the
// engagement never happens and the multiplexer searches forever.
//
// Rather than write the engaged id ourselves (the engage fn recomputes and
// clears it at the end of the same frame), hold the timer of every TRACKED slot
// at the title's own cap (params+0x194 = 0.3 s). The hook runs at the getter's
// entry, i.e. inside the driver update *before* its `bl engage`, so the title's
// own code then does the latching, from the frame's own dwTrackingID.
void Jd4ForceEngage(Memory* memory) {
  if (!memory) {
    return;
  }
  auto read32 = [&](uint32_t address) -> uint32_t {
    if (!address) {
      return 0;
    }
    const auto* p = memory->TranslateVirtual<const uint8_t*>(address);
    return p ? xe::load_and_swap<uint32_t>(p) : 0;
  };

  const uint32_t ntl = read32(0x82DE9D44u);
  if (!ntl) {
    return;
  }
  const uint32_t frame = read32(ntl + 0x6F4u);
  if (!frame) {
    return;
  }

  // The binding gate (see Jd4TraceBinding) has to be held every frame, not only
  // when the census logs, or the frames in between skip the binding entirely.
  if (cvars::xam_nui_jd4_force_bind_gate) {
    const uint32_t flags = read32(ntl + 0x764u);
    if ((flags & 0x80000000u) && !(flags & 0x08000000u) &&
        read32(frame + 0x30u) == 2u) {
      if (auto* p = memory->TranslateVirtual<uint8_t*>(ntl + 0x764u)) {
        xe::store_and_swap<uint32_t>(p, flags | 0x08000000u);
      }
    }
  }

  if (!cvars::xam_nui_jd4_force_engage) {
    return;
  }
  // Timer cap straight out of the title's parameter table, so the value we
  // hold is one the title itself would produce.
  float cap = 0.3f;
  {
    const uint32_t raw = read32(0x821B2324u);
    float value;
    std::memcpy(&value, &raw, sizeof(value));
    if (value > 0.0f && value < 10.0f) {
      cap = value;
    }
  }
  for (uint32_t slot = 0; slot < 6; ++slot) {
    if (read32(frame + 0x30u + slot * 0x1C0u) != 2u) {
      continue;
    }
    auto* timer = memory->TranslateVirtual<uint8_t*>(ntl + 0x1178u + slot * 4u);
    if (!timer) {
      continue;
    }
    uint32_t raw;
    std::memcpy(&raw, &cap, sizeof(raw));
    xe::store_and_swap<uint32_t>(timer, raw);

    static std::atomic_bool logged{false};
    bool expected = false;
    if (logged.compare_exchange_strong(expected, true,
                                       std::memory_order_relaxed)) {
      XELOGI(
          "JD4 force_engage: holding NTL engage timer for tracked slot {} at "
          "{:.2f}s (id={:08X}); the title's engage fn should now latch it",
          slot, cap, read32(frame + 0x34u + slot * 0x1C0u));
    }
  }

  // Mirror the latched engaged id (+0x1194, engine-internal) into the primary
  // tracking id (+0x1190), which is the script-visible half of the same state
  // (NTL_MultiplexingGet/SetPrimaryTrackingID). Under policy 1 the engine
  // ignores the primary - it always overrides it with the engaged id - so this
  // changes nothing for the engine and only makes the value a script can read
  // agree with what the engine actually committed to.
  const uint32_t engaged = read32(ntl + 0x1194u);
  if (engaged && !read32(ntl + 0x1190u)) {
    if (auto* p = memory->TranslateVirtual<uint8_t*>(ntl + 0x1190u)) {
      xe::store_and_swap<uint32_t>(p, engaged);
      static std::atomic_bool primary_logged{false};
      bool primary_expected = false;
      if (primary_logged.compare_exchange_strong(primary_expected, true,
                                                 std::memory_order_relaxed)) {
        XELOGI("JD4 force_engage: primary tracking id set to {:08X}", engaged);
      }
    }
  }
}

uint32_t HandleNuiSkeletonGetNextFrame(cpu::ppc::PPCContext* context,
                                       Memory* memory) {
  if (!context || !memory) {
    return 0x80070057u;
  }
  const uint32_t wait_ms = static_cast<uint32_t>(context->r[3]);
  const uint32_t frame_ptr = static_cast<uint32_t>(context->r[4]);
  const bool valid_arguments =
      wait_ms <= kNuiMaximumWaitMilliseconds &&
      NuiScanRangeWritable(memory, frame_ptr, kNuiSkeletonFrameSize);
  const bool injected =
      valid_arguments &&
      kernel::xam::WriteNuiSkeletonFrameToGuest(frame_ptr, wait_ms);

  const uint32_t result =
      valid_arguments ? (injected ? 0u : kNuiFrameNoData) : 0x80070057u;
  if (injected) {
    kernel::xam::ResetNuiSkeletonFrameEvent();
  }
  NuiBackoffHotSkeletonNoDataPoll(context, wait_ms, frame_ptr, result);

  // Census so a log can show whether the title actually polls skeletons and
  // what it receives (diagnosing "the game never recognizes the player").
  static std::atomic<uint32_t> census_calls{0};
  static std::atomic<uint32_t> census_injected{0};
  static std::atomic<uint32_t> census_nodata{0};
  const uint32_t census_n =
      census_calls.fetch_add(1, std::memory_order_relaxed) + 1;
  if (injected) {
    census_injected.fetch_add(1, std::memory_order_relaxed);
  }
  if (result == kNuiFrameNoData) {
    census_nodata.fetch_add(1, std::memory_order_relaxed);
  }
  if (context->kernel_state &&
      context->kernel_state->title_id() == 0x555308B5) {
    Jd4InstallHandJoinHook(memory);
    Jd4ForceEngage(memory);
    Jd4TraceBinding(memory);
  }
  if (census_n <= 4 || (census_n % 300) == 0) {
    // calls_per_frame is the number that matters for the spin: one delivered
    // frame per sensor tick is the floor, anything far above it is a title
    // burning a core on a zero-timeout poll loop.
    const uint32_t census_injected_now =
        census_injected.load(std::memory_order_relaxed);
    XELOGI(
        "NUI skeleton getter census: calls={} injected={} nodata={} "
        "calls_per_frame={} wait_ms={} result={:08X}",
        census_n, census_injected_now,
        census_nodata.load(std::memory_order_relaxed),
        census_injected_now ? census_n / census_injected_now : census_n,
        wait_ms, result);
    // Just Dance 4 (555308B5): its NTL x360 driver update (TU2 runtime
    // 0x8288C900) keeps `this` in the nonvolatile r31 and calls the getter
    // with r4 = *(this + 0x6F4) - a POINTER to the frame buffer, not an
    // embedded one. The hook fires at the getter's entry, before its
    // prologue, so r31 still holds the caller's `this`; verify by checking
    // that the stored pointer matches the frame_ptr we were handed.
    //
    // Engagement machine (TU 0x82879310): per skeleton slot a hysteresis
    // timer at NTL+0x1178 accumulates while the candidate predicate
    // (TU 0x82879158) passes, and at 0.2s the slot's dwTrackingID is latched
    // into NTL+0x1194 = "recognized player". The predicate is
    //   state == 2 && weighted_joint_ratio > 0.96 && history_score < 40
    // so dump both the game's state and the frame we just injected, to see
    // which gate rejects us.
    if (context->kernel_state &&
        context->kernel_state->title_id() == 0x555308B5 && frame_ptr) {
      // One-shot: dump the candidate predicate (TU 0x82879158, ends at the
      // engage fn 0x82879310) with VMX128 decoded, so the exact per-bone
      // math behind the ">0.96 weighted ratio" gate can be read offline.
      static std::atomic_bool disasm_dumped{false};
      bool expected_dump = false;
      if (disasm_dumped.compare_exchange_strong(expected_dump, true,
                                                std::memory_order_relaxed)) {
        // Prove the static analysis maps onto the running image before
        // trusting any address derived from the TU-patched basefile: the LR
        // is the real return address inside the caller (expected 0x8288C92C,
        // i.e. the instruction after `bl getter` in the NTL driver update),
        // and every function entry below must read back as `mflr r12`
        // (0x7D8802A6).
        XELOGI("JD4 address check: lr={:08X} r31={:08X}",
               static_cast<uint32_t>(context->lr),
               static_cast<uint32_t>(context->r[31]));
        for (const auto& probe : {std::pair<uint32_t, const char*>{
                                      0x826832E0u, "getter"},
                                  {0x8288C900u, "driver update"},
                                  {0x82879310u, "engage"},
                                  {0x82879158u, "predicate"}}) {
          const auto* p = memory->TranslateVirtual<const uint8_t*>(probe.first);
          XELOGI("JD4 address check: {:08X} ({}) = {:08X} {}", probe.first,
                 probe.second, p ? xe::load_and_swap<uint32_t>(p) : 0,
                 (p && xe::load_and_swap<uint32_t>(p) == 0x7D8802A6u)
                     ? "== mflr r12 OK"
                     : "MISMATCH");
        }
        NuiDumpGuestDisasm(memory, 0x82879158u, 0x82879310u,
                           "JD4 candidate predicate");
        // The engage fn dispatches on mode (+0x1174, observed = 1); with
        // nobody engaged yet, mode 1 calls this strategy before the timer
        // loop - i.e. this is JD4's "find/assign a player" path.
        NuiDumpGuestDisasm(memory, 0x82878B38u, 0x82878EB8u,
                           "JD4 mode-1 player search");
      }
      const uint32_t ntl = static_cast<uint32_t>(context->r[31]);
      auto* p = memory->TranslateVirtual<const uint8_t*>(ntl);
      const bool ntl_valid =
          p && xe::load_and_swap<uint32_t>(p + 0x6F4) == frame_ptr;
      if (ntl_valid) {
        float timers[6];
        for (uint32_t i = 0; i < 6; ++i) {
          const uint32_t raw = xe::load_and_swap<uint32_t>(p + 0x1178 + i * 4);
          float value;
          std::memcpy(&value, &raw, sizeof(value));
          timers[i] = value;
        }
        XELOGI(
            "JD4 NTL engage probe: ntl={:08X} mode={} engaged=[{:08X},{:08X}] "
            "flags={:08X} timers=[{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f}]",
            ntl, xe::load_and_swap<uint32_t>(p + 0x1174),
            xe::load_and_swap<uint32_t>(p + 0x1190),
            xe::load_and_swap<uint32_t>(p + 0x1194),
            xe::load_and_swap<uint32_t>(p + 0x764), timers[0], timers[1],
            timers[2], timers[3], timers[4], timers[5]);
      } else {
        XELOGI("JD4 NTL engage probe: r31={:08X} is not the NTL object", ntl);
      }

      // Binding-gate watch: log EVERY change of NTL flags(+0x764) plus whether
      // the player-skeleton binding gate (fn 0x8295E808 -> vtable[0xC8] ->
      // `flags & 0x08000000`) would pass. This shows, across menu vs in-song,
      // whether the "active" bit that unlocks binding is ever set - the strong
      // suspect for why a tracked player is never bound.
      if (ntl_valid) {
        const uint32_t flags = xe::load_and_swap<uint32_t>(p + 0x764);
        static std::atomic<uint32_t> last_flags{0xFFFFFFFF};
        if (last_flags.exchange(flags, std::memory_order_relaxed) != flags) {
          XELOGI(
              "JD4 flags watch: flags={:08X} bind_gate(0x08000000)={} "
              "bit0x80000000={} bit0x10000000={}",
              flags, (flags & 0x08000000u) ? 1 : 0,
              (flags & 0x80000000u) ? 1 : 0, (flags & 0x10000000u) ? 1 : 0);
        }

        // EXPERIMENT (cvar xam_nui_jd4_force_bind_gate): the player-skeleton
        // binding fn 0x8295E808 early-exits unless NTL flags(+0x764) bit
        // 0x08000000 is set (via vtable[0xC8]=0x8283CD78), and the flags-watch
        // proved that bit is NEVER set under Xenia -> a tracked player is never
        // bound to an active player slot. Force the bit ON (once the driver is
        // "started", bit 0x80000000, and a body is tracked in slot 0) to test
        // whether the binding then proceeds and the user becomes an active,
        // scored player. A single-bit OR into a field the title itself manages;
        // if it destabilizes, the cvar defaults OFF.
        if (cvars::xam_nui_jd4_force_bind_gate && (flags & 0x80000000u) &&
            !(flags & 0x08000000u)) {
          bool player_present = false;
          if (const auto* fp =
                  memory->TranslateVirtual<const uint8_t*>(frame_ptr)) {
            player_present =
                xe::load_and_swap<uint32_t>(fp + 0x30) == 2u;  // slot0 state
          }
          if (player_present) {
            if (auto* pw = memory->TranslateVirtual<uint8_t*>(ntl + 0x764)) {
              xe::store_and_swap<uint32_t>(pw, flags | 0x08000000u);
              static std::atomic_bool once{false};
              bool expected = false;
              if (once.compare_exchange_strong(expected, true,
                                               std::memory_order_relaxed)) {
                XELOGI(
                    "JD4 force_bind_gate: set flags bit 0x08000000 "
                    "({:08X} -> {:08X}) while player tracked",
                    flags, flags | 0x08000000u);
              }
            }
          }
        }
      }

      // Replicate JD4's gate-2 math exactly as decoded from its VMX128 code
      // (TU 0x828791DC..0x828792D8):
      //   bone_b dir = normalize(pos[idx[2b+1]] - pos[idx[2b]])
      //   v_b        = dot3(dir, ref_b)         ref_b  @ 0x82DEFEC0 + b*0x10
      //   ratio      = sum(w_b * v_b) / sum(w_b)    w_b @ 0x821AE968 + b*4
      // and the slot is a candidate only while ratio > 0.96 (params+0x2D0).
      // Logging the per-bone dots and the reference vectors shows precisely
      // which side of the comparison is wrong.
      {
        auto read_f32 = [&](uint32_t addr) {
          const auto* q = memory->TranslateVirtual<const uint8_t*>(addr);
          if (!q) {
            return 0.0f;
          }
          const uint32_t raw = xe::load_and_swap<uint32_t>(q);
          float value;
          std::memcpy(&value, &raw, sizeof(value));
          return value;
        };
        const uint32_t kIndexTable = 0x821AE918u;
        const uint32_t kWeightTable = 0x821AE968u;
        const uint32_t kReferenceTable = 0x82DEFEC0u;
        const uint32_t skel0 = frame_ptr + 0x30;
        float ref_sum = 0.0f;
        float weighted = 0.0f, weight_total = 0.0f;
        std::string bones;
        for (uint32_t b = 0; b < 10; ++b) {
          const auto* idx_p =
              memory->TranslateVirtual<const uint8_t*>(kIndexTable + b * 8);
          if (!idx_p) {
            break;
          }
          const uint32_t ia = xe::load_and_swap<uint32_t>(idx_p);
          const uint32_t ib = xe::load_and_swap<uint32_t>(idx_p + 4);
          float d[3], r[3];
          for (uint32_t c = 0; c < 3; ++c) {
            d[c] = read_f32(skel0 + 0x20 + ib * 16 + c * 4) -
                   read_f32(skel0 + 0x20 + ia * 16 + c * 4);
            r[c] = read_f32(kReferenceTable + b * 16 + c * 4);
            ref_sum += std::fabs(r[c]);
          }
          const float len =
              std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
          float dot = 0.0f;
          if (len > 0.0f) {
            for (uint32_t c = 0; c < 3; ++c) {
              dot += (d[c] / len) * r[c];
            }
          }
          const float w = read_f32(kWeightTable + b * 4);
          weighted += w * dot;
          weight_total += w;
          bones += fmt::format("{}->{}:{:.2f} ", ia, ib, dot);
        }
        const float ratio = weight_total > 0.0f ? weighted / weight_total : 0.0f;
        XELOGI(
            "JD4 gate2 replay: ratio={:.4f} (needs >0.96) weight_total={:.1f} "
            "reference_table_abs_sum={:.4f} bones[{}]",
            ratio, weight_total, ref_sum, bones);

        // One-shot: what pose does JD4 actually demand, and what are we
        // feeding it? Dump the 10 reference bone directions (runtime-loaded
        // from config at 0x82DEFEC0) next to our own normalized directions.
        static std::atomic_bool pose_dumped{false};
        bool expected_pose = false;
        if (ratio > 0.0f &&
            pose_dumped.compare_exchange_strong(expected_pose, true,
                                                std::memory_order_relaxed)) {
          for (uint32_t b = 0; b < 10; ++b) {
            const auto* idx_p =
                memory->TranslateVirtual<const uint8_t*>(kIndexTable + b * 8);
            if (!idx_p) {
              break;
            }
            const uint32_t ia = xe::load_and_swap<uint32_t>(idx_p);
            const uint32_t ib = xe::load_and_swap<uint32_t>(idx_p + 4);
            float d[3];
            for (uint32_t c = 0; c < 3; ++c) {
              d[c] = read_f32(skel0 + 0x20 + ib * 16 + c * 4) -
                     read_f32(skel0 + 0x20 + ia * 16 + c * 4);
            }
            const float len =
                std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const float inv = len > 0.0f ? 1.0f / len : 0.0f;
            XELOGI(
                "JD4 pose bone{} ({}->{}): ref=({:+.3f},{:+.3f},{:+.3f},w={:+.3f}) "
                "ours=({:+.3f},{:+.3f},{:+.3f}) len={:.3f}",
                b, ia, ib, read_f32(kReferenceTable + b * 16),
                read_f32(kReferenceTable + b * 16 + 4),
                read_f32(kReferenceTable + b * 16 + 8),
                read_f32(kReferenceTable + b * 16 + 12), d[0] * inv,
                d[1] * inv, d[2] * inv, len);
          }
        }
      }

      // What we injected, read back exactly as the predicate reads it:
      // frame header 0x30, skeleton stride 0x1C0, per skeleton +0x00 state,
      // +0x04 tracking id, +0x20 + j*16 positions, +0x160 + j*4 per-joint
      // tracking states.
      if (auto* f = memory->TranslateVirtual<const uint8_t*>(frame_ptr)) {
        for (uint32_t i = 0; i < 6; ++i) {
          const uint8_t* skel = f + 0x30 + i * 0x1C0;
          const uint32_t state = xe::load_and_swap<uint32_t>(skel + 0x00);
          if (state == 0) {
            continue;
          }
          uint32_t tracked_joints = 0, inferred_joints = 0, off_joints = 0;
          uint32_t nonzero_positions = 0;
          for (uint32_t j = 0; j < 20; ++j) {
            switch (xe::load_and_swap<uint32_t>(skel + 0x160 + j * 4)) {
              case 2:
                ++tracked_joints;
                break;
              case 1:
                ++inferred_joints;
                break;
              default:
                ++off_joints;
                break;
            }
            const uint8_t* pos = skel + 0x20 + j * 16;
            if (xe::load_and_swap<uint32_t>(pos + 0) ||
                xe::load_and_swap<uint32_t>(pos + 4) ||
                xe::load_and_swap<uint32_t>(pos + 8)) {
              ++nonzero_positions;
            }
          }
          XELOGI(
              "JD4 injected frame: slot={} state={} id={:08X} "
              "joints[tracked={} inferred={} off={}] nonzero_pos={}/20",
              i, state, xe::load_and_swap<uint32_t>(skel + 0x04),
              tracked_joints, inferred_joints, off_joints, nonzero_positions);
        }
      }
    }
  }
  return result;
}

uint32_t HandleNuiSkeletonTrackingEnable(cpu::ppc::PPCContext* context) {
  if (!context) {
    return 0x80070057u;
  }
  const uint32_t event_handle = static_cast<uint32_t>(context->r[3]);
  const uint32_t flags = static_cast<uint32_t>(context->r[4]);
  const uint32_t result =
      kernel::xam::ConfigureNuiSkeletonTracking(event_handle, flags);
  XELOGI(
      "NUI title NuiSkeletonTrackingEnable(event={:08X}, flags={:08X}) -> "
      "{:08X}",
      event_handle, flags, result);
  return result;
}

uint32_t HandleNuiSkeletonSetTrackedSkeletons(cpu::ppc::PPCContext* context) {
  if (!context) {
    return 0x80070057u;
  }
  const uint32_t tracking_ids_ptr = static_cast<uint32_t>(context->r[3]);
  return kernel::xam::ConfigureNuiTrackedSkeletons(tracking_ids_ptr);
}

uint32_t HandleNuiSetFrameEndEvent(cpu::ppc::PPCContext* context) {
  if (!context) {
    return 0x80070057u;
  }
  const uint32_t event_handle = static_cast<uint32_t>(context->r[3]);
  const uint32_t flags = static_cast<uint32_t>(context->r[4]);
  return kernel::xam::ConfigureNuiFrameEndEvent(event_handle, flags);
}

uint32_t HandleNuiImageStreamOpen(cpu::ppc::PPCContext* context,
                                  Memory* memory) {
  if (!context || !memory) {
    return 0x80070057u;
  }
  const uint32_t image_type = static_cast<uint32_t>(context->r[3]);
  const uint32_t resolution = static_cast<uint32_t>(context->r[4]);
  const uint32_t frame_flags = static_cast<uint32_t>(context->r[5]);
  const uint32_t frame_limit = static_cast<uint32_t>(context->r[6]);
  const uint32_t event_handle = static_cast<uint32_t>(context->r[7]);
  const uint32_t stream_out = static_cast<uint32_t>(context->r[8]);
  const bool valid_arguments =
      NuiIsSupportedImageStream(image_type, resolution) && frame_limit &&
      frame_limit <= kNuiImageStreamFrameLimitMaximum &&
      !(frame_flags & ~kNuiImageStreamFlagSuppressNoFrameData) &&
      NuiScanRangeWritable(memory, stream_out, sizeof(uint32_t));

  // Always logged: a title that never gets here opened no streams at all, which
  // looks exactly like a title whose frames are being dropped.
  XELOGI(
      "NUI image stream open: type={} resolution={} flags={:08X} limit={} "
      "event={:08X} -> {}",
      image_type, resolution, frame_flags, frame_limit, event_handle,
      valid_arguments ? "accepted" : "REJECTED (unsupported arguments)");

  if (!valid_arguments) {
    return 0x80070057u;
  }
  auto* p = memory->TranslateVirtual<uint8_t*>(stream_out);
  if (!p) {
    return 0x80070057u;
  }
  const uint32_t stream_handle = NuiRegisterEmulatedImageStream(
      image_type, resolution, frame_flags, frame_limit, event_handle);
  xe::store_and_swap<uint32_t>(p, stream_handle);
  if (NuiIsColorImageType(image_type)) {
    kernel::xam::SetNuiColorFrameEvent(event_handle);
  } else {
    kernel::xam::SetNuiImageFrameEvent(event_handle);
  }
  return 0;
}

uint32_t HandleNuiImageStreamGetNextFrame(cpu::ppc::PPCContext* context,
                                          Memory* memory) {
  if (!context || !memory) {
    return 0x80070057u;
  }
  const uint32_t stream = static_cast<uint32_t>(context->r[3]);
  const uint32_t wait_ms = static_cast<uint32_t>(context->r[4]);
  const uint32_t frame_out = static_cast<uint32_t>(context->r[5]);
  uint32_t image_type = 0;
  uint32_t resolution = 0;
  uint32_t event_handle = 0;
  const bool is_emulated_stream =
      NuiLookupEmulatedImageStream(stream, &image_type, &resolution,
                                   &event_handle);

  uint32_t node = 0;
  uint32_t result = 0x80070057u;
  if (is_emulated_stream &&
      NuiScanRangeWritable(memory, frame_out, sizeof(uint32_t)) &&
      wait_ms <= kNuiMaximumWaitMilliseconds) {
    kernel::xam::ResetNuiFrameEvent(event_handle);
    node = NuiWaitForEmulatedImageFrame(stream, image_type, wait_ms)
               ? kernel::xam::GetNuiImageFrameNodeGuestAddress(image_type,
                                                               resolution)
               : 0;
    if (auto* p = memory->TranslateVirtual<uint8_t*>(frame_out)) {
      xe::store_and_swap<uint32_t>(p, node);
      result = node ? 0u : kNuiFrameNoData;
    }
  }

  // Same census shape as the skeleton getter: separates "the title never polls"
  // from "it polls and we keep saying no data" from "frames are being served
  // and the problem is further downstream".
  {
    static std::atomic<uint32_t> census_calls{0};
    static std::atomic<uint32_t> census_served{0};
    static std::atomic<uint32_t> census_nodata{0};
    static std::atomic<uint32_t> census_rejected{0};
    const uint32_t census_n =
        census_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!is_emulated_stream) {
      census_rejected.fetch_add(1, std::memory_order_relaxed);
    } else if (node) {
      census_served.fetch_add(1, std::memory_order_relaxed);
    } else {
      census_nodata.fetch_add(1, std::memory_order_relaxed);
    }
    if (census_n <= 4 || (census_n % 300) == 0) {
      XELOGI(
          "NUI image stream getter census: calls={} served={} nodata={} "
          "unknown_stream={} last_type={} wait_ms={} result={:08X}",
          census_n, census_served.load(std::memory_order_relaxed),
          census_nodata.load(std::memory_order_relaxed),
          census_rejected.load(std::memory_order_relaxed), image_type, wait_ms,
          result);
    }
  }

  return result;
}

uint32_t HandleNuiImageStreamReleaseFrame(cpu::ppc::PPCContext* context) {
  if (!context) {
    return 0x80070057u;
  }
  const uint32_t stream = static_cast<uint32_t>(context->r[3]);
  const uint32_t frame = static_cast<uint32_t>(context->r[4]);
  uint32_t image_type = 0;
  uint32_t resolution = 0;
  const bool is_emulated_stream =
      NuiLookupEmulatedImageStream(stream, &image_type, &resolution, nullptr);
  if (!is_emulated_stream ||
      !kernel::xam::IsNuiImageFrameNodeGuestAddressForType(frame,
                                                           image_type)) {
    return 0x80070057u;
  }

  return 0;
}

// nuiapi's internal NuipImageGetColorPixelCoordinatesFromDepthPixel. On
// hardware it evaluates registration polynomials and a per-depth parallax
// table loaded from the sensor's flash; under emulation that data never loads,
// so the real body returns 0x80070015 ("registration not ready") on every call
// and titles' skeleton->colour projections (Just Dance's face-follow
// thumbnail among them) fall back to depth-space coordinates that land in the
// wrong place. The sensor answering the emulator IS a physical Kinect v1, so
// the PC SDK's identically-named export computes the identical mapping from
// the real device's calibration.
// Arguments, verified against the XDK sep13 lib and Just Dance 4's image:
// r3 resolution (unused by the body), r4 optional NUI_IMAGE_VIEW_AREA*,
// r5 depth x, r6 depth y, r7 packed depth (depth<<3|player),
// r8/r9 out colour x/y.
uint32_t HandleNuiImageColorCoords(cpu::ppc::PPCContext* context,
                                   Memory* memory) {
  if (!context || !memory) {
    return 0x80070057u;
  }
  const uint32_t view_area = static_cast<uint32_t>(context->r[4]);
  const int32_t depth_x = static_cast<int32_t>(context->r[5]);
  const int32_t depth_y = static_cast<int32_t>(context->r[6]);
  const uint16_t packed_depth = static_cast<uint16_t>(context->r[7]);
  const uint32_t out_x = static_cast<uint32_t>(context->r[8]);
  const uint32_t out_y = static_cast<uint32_t>(context->r[9]);
  if (!out_x || !out_y) {
    return 0x80070057u;
  }
  auto* px = memory->TranslateVirtual<uint8_t*>(out_x);
  auto* py = memory->TranslateVirtual<uint8_t*>(out_y);
  if (!px || !py) {
    return 0x80070057u;
  }

  int32_t color_x = depth_x * 2;
  int32_t color_y = depth_y * 2;
  kernel::xam::MapNuiDepthPixelToColor(depth_x, depth_y, packed_depth,
                                       &color_x, &color_y);

  // Digital-zoom view area, replicated from the real body: mode 1 (2x) remaps
  // the full-frame pixel into the zoomed view around the area's centre.
  if (view_area) {
    if (const auto* p =
            memory->TranslateVirtual<const uint8_t*>(view_area)) {
      const uint32_t zoom_mode = xe::load_and_swap<uint32_t>(p + 0);
      if (zoom_mode == 1) {
        const int32_t center_x =
            static_cast<int32_t>(xe::load_and_swap<uint32_t>(p + 4));
        const int32_t center_y =
            static_cast<int32_t>(xe::load_and_swap<uint32_t>(p + 8));
        color_x = 2 * (color_x - 160) - center_x;
        color_y = 2 * (color_y - 120) - center_y;
      }
    }
  }

  xe::store_and_swap<uint32_t>(px, static_cast<uint32_t>(color_x));
  xe::store_and_swap<uint32_t>(py, static_cast<uint32_t>(color_y));

  static std::atomic<uint32_t> census{0};
  const uint32_t n = census.fetch_add(1, std::memory_order_relaxed);
  if (n < 4 || (n % 900) == 0) {
    XELOGI(
        "NUI depth->colour registration #{}: depth=({}, {}, {} mm) -> "
        "colour=({}, {})",
        n, depth_x, depth_y, packed_depth >> 3, color_x, color_y);
  }
  return 0;
}

void NuiSkeletonGetNextFrameTrampoline(cpu::ppc::PPCContext* context,
                                       kernel::KernelState* kernel_state) {
  context->r[3] = HandleNuiSkeletonGetNextFrame(
      context, NuiKernelMemory(kernel_state));
}

void NuiSkeletonTrackingEnableTrampoline(cpu::ppc::PPCContext* context,
                                         kernel::KernelState*) {
  context->r[3] = HandleNuiSkeletonTrackingEnable(context);
}

void NuiSkeletonSetTrackedSkeletonsTrampoline(
    cpu::ppc::PPCContext* context, kernel::KernelState*) {
  context->r[3] = HandleNuiSkeletonSetTrackedSkeletons(context);
}

void NuiSetFrameEndEventTrampoline(cpu::ppc::PPCContext* context,
                                   kernel::KernelState*) {
  context->r[3] = HandleNuiSetFrameEndEvent(context);
}

// JD4 script-accessor REPLACEMENT (trampoline) hooks. These faithfully
// reimplement the accessor (global NTL @0x82DE9D44 -> +0x6F4 -> frame ->
// [slot*0x1C0 + 0x30] = eTrackingState, proven byte-identical to what the
// real accessor computes) AND log the slot the script asked about + what it
// receives. Trampoline (clean entry redirect, returns to LR) is safe on this
// hot path, unlike the faulting-load interception that froze the title.
uint32_t Jd4ReadFrameState(Memory* memory, uint32_t slot, uint32_t* out_id) {
  if (out_id) {
    *out_id = 0;
  }
  if (!memory || slot >= 6) {
    return 0;
  }
  const auto* holder = memory->TranslateVirtual<const uint8_t*>(0x82DE9D44u);
  if (!holder) {
    return 0;
  }
  const uint32_t ntl = xe::load_and_swap<uint32_t>(holder);
  const auto* ntl_p = memory->TranslateVirtual<const uint8_t*>(ntl);
  if (!ntl_p) {
    return 0;
  }
  const uint32_t frame = xe::load_and_swap<uint32_t>(ntl_p + 0x6F4);
  const auto* frame_p = memory->TranslateVirtual<const uint8_t*>(frame);
  if (!frame_p) {
    return 0;
  }
  const uint8_t* skel = frame_p + 0x30 + slot * 0x1C0;
  if (out_id) {
    *out_id = xe::load_and_swap<uint32_t>(skel + 0x04);
  }
  return xe::load_and_swap<uint32_t>(skel + 0x00);
}

void Jd4LogScriptQuery(const char* name, uint32_t slot, uint32_t state,
                       uint32_t id, uint32_t result, uint32_t caller = 0) {
  static std::atomic<uint32_t> counter{0};
  const uint32_t n = counter.fetch_add(1, std::memory_order_relaxed);
  if (n < 60 || (n % 600) == 0) {
    XELOGI(
        "JD4 script query #{}: {} slot={} -> state={} id={:08X} result={} "
        "caller={:08X}",
        n, name, slot, state, id, result, caller);
  }
}

void Jd4GetTrackingStateTrampoline(cpu::ppc::PPCContext* context,
                                   kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t slot = static_cast<uint32_t>(context->r[3]);
  uint32_t id = 0;
  const uint32_t state = Jd4ReadFrameState(memory, slot, &id);
  Jd4LogScriptQuery("GetPlayerTrackingState", slot, state, id, state);
  context->r[3] = state;
}

void Jd4IsPlayerTrackedTrampoline(cpu::ppc::PPCContext* context,
                                  kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t slot = static_cast<uint32_t>(context->r[3]);
  uint32_t id = 0;
  const uint32_t state = Jd4ReadFrameState(memory, slot, &id);
  const uint32_t result = (state == 2u) ? 1u : 0u;
  // The trampoline replaces the accessor's entry, so LR still holds the real
  // return address: who in the title is asking. The scripts poll this
  // constantly and yet never ask WHO the body is (GetPlayerTrackingID is never
  // called), so the caller is the last thread to pull on before concluding the
  // consumer is unreachable script data.
  Jd4LogScriptQuery("IsPlayerTracked", slot, state, id, result,
                    static_cast<uint32_t>(context->lr));
  context->r[3] = result;
}

// NTL_GetPlayerTrackingID(slot) = 0x828B91E8: `poGetSkeletonFrame()` then
// `lwz r3, 0x34(frame + slot*0x1C0)` = dwTrackingID. This is THE call a title
// makes when it wants to remember which body a player is - so whether the
// scripts ever call it separates "the game asks who this body is" from "the
// game never even asks", which is the difference between a binding we can fix
// and a flow that never gets there.
// JD4_f.xex 0x881FF528 - the hand-pose half of the "promote this body to an
// active player" predicate. Original test, against constants at 0x8801E810:
//
//   if (left.x > -0.15 && right.x < 0.15) return 0;
//   return (left.y > 0.20 && -left.z > 0.20) || (right.y > 0.20 && -right.z > 0.20)
//       ||  left.y > 0.40 || right.y > 0.40;
//
// The joints arrive in RAW CAMERA SPACE (measured: hands at z = +2.86 m), so
// the `-z > 0.20` clauses can never be true and the whole gesture reduces to
// `hand.y > 0.40` = a hand more than 40 cm ABOVE THE SENSOR. That threshold
// only means "raised" for the sensor height the console shipped with; with the
// sensor lower or higher, a correctly raised hand lands on either side of it -
// measured here at y = 0.37..0.42, flickering across the line, and the caller
// needs 7 CONSECUTIVE passes so it never accumulates.
//
// Reimplement the designers' intent in a way that does not depend on where the
// sensor sits: a hand is raised when it is above the shoulder line. Same
// gesture, same meaning, no sensor-height assumption.
void Jd4HandJoinTrampoline(cpu::ppc::PPCContext* context,
                           kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t slot = static_cast<uint32_t>(context->r[4]);
  uint32_t result = 0;
  float shoulder_y = 0.0f, left_y = 0.0f, right_y = 0.0f;
  if (memory && slot < 6) {
    const auto* holder = memory->TranslateVirtual<const uint8_t*>(0x82DE9D44u);
    const uint32_t ntl = holder ? xe::load_and_swap<uint32_t>(holder) : 0;
    const auto* ntl_p =
        ntl ? memory->TranslateVirtual<const uint8_t*>(ntl) : nullptr;
    const uint32_t frame =
        ntl_p ? xe::load_and_swap<uint32_t>(ntl_p + 0x6F4) : 0;
    if (const auto* f = frame ? memory->TranslateVirtual<const uint8_t*>(frame)
                              : nullptr) {
      const uint8_t* skeleton = f + 0x30 + slot * 0x1C0;
      auto joint_y = [&](uint32_t joint) {
        const uint32_t raw =
            xe::load_and_swap<uint32_t>(skeleton + 0x20 + joint * 16 + 4);
        float value;
        std::memcpy(&value, &raw, sizeof(value));
        return value;
      };
      if (xe::load_and_swap<uint32_t>(skeleton) == 2u) {  // TRACKED
        shoulder_y = joint_y(2);                          // SHOULDER_CENTER
        left_y = joint_y(7);                              // HAND_LEFT
        right_y = joint_y(11);                            // HAND_RIGHT
        result = (left_y > shoulder_y || right_y > shoulder_y) ? 1u : 0u;
      }
    }
  }
  static std::atomic<uint32_t> counter{0};
  const uint32_t n = counter.fetch_add(1, std::memory_order_relaxed);
  if (n < 20 || (n % 300) == 0) {
    XELOGI(
        "JD4 hand-join gesture #{}: slot={} shoulder_y={:+.2f} "
        "hand_y[L={:+.2f} R={:+.2f}] -> raised={}",
        n, slot, shoulder_y, left_y, right_y, result);
  }
  context->r[3] = result;
}

// JD4_f.xex 0x881FF338 - the eviction half of the same machine: the
// CalibrationManager calls it every frame on the CURRENT player and, when it
// returns non-zero, un-promotes them (0x881FF828 with slot -1). Decoded:
//
//   base = [this+0xC] + slot*0xF0                 // its own copy of the joints
//   evict = base[+0x5F8] < -0.40 && base[+0x628] < -0.40
//
// and those two offsets are joint 7 (HAND_LEFT) .y and joint 11 (HAND_RIGHT) .y
// (the array is 0x5A0 + joint*0xC, +4 = y). So: "both hands very low -> this
// person stopped playing". Like the acquire gate it is measured against the
// SENSOR, not the body: on the console's low sensor, hands hanging sit around
// y = -0.15 and never trip it, but with this sensor measured at 1.16 m the same
// relaxed arms land at about -0.41 - one centimetre past the line - so the
// player is promoted on the raised hand and evicted the instant they lower it.
//
// Same translation as the acquire gate: keep the meaning ("both hands hanging
// well below the body"), drop the sensor-height assumption. The console's
// threshold sits ~0.45 m below the hip centre, so use exactly that, relative to
// the player's own hips.
void Jd4HandEvictTrampoline(cpu::ppc::PPCContext* context,
                            kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t slot = static_cast<uint32_t>(context->r[4]);
  uint32_t evict = 0;
  float hip_y = 0.0f, left_y = 0.0f, right_y = 0.0f;
  if (memory && slot < 6) {
    const auto* holder = memory->TranslateVirtual<const uint8_t*>(0x82DE9D44u);
    const uint32_t ntl = holder ? xe::load_and_swap<uint32_t>(holder) : 0;
    const auto* ntl_p =
        ntl ? memory->TranslateVirtual<const uint8_t*>(ntl) : nullptr;
    const uint32_t frame =
        ntl_p ? xe::load_and_swap<uint32_t>(ntl_p + 0x6F4) : 0;
    if (const auto* f = frame ? memory->TranslateVirtual<const uint8_t*>(frame)
                              : nullptr) {
      const uint8_t* skeleton = f + 0x30 + slot * 0x1C0;
      auto joint_y = [&](uint32_t joint) {
        const uint32_t raw =
            xe::load_and_swap<uint32_t>(skeleton + 0x20 + joint * 16 + 4);
        float value;
        std::memcpy(&value, &raw, sizeof(value));
        return value;
      };
      if (xe::load_and_swap<uint32_t>(skeleton) == 2u) {  // TRACKED
        hip_y = joint_y(0);                               // HIP_CENTER
        left_y = joint_y(7);
        right_y = joint_y(11);
        const float floor_line = hip_y - 0.45f;
        evict = (left_y < floor_line && right_y < floor_line) ? 1u : 0u;
      } else {
        evict = 1u;  // nobody there: the title's own conclusion too
      }
    }
  }
  static std::atomic<uint32_t> counter{0};
  const uint32_t n = counter.fetch_add(1, std::memory_order_relaxed);
  if (n < 20 || (n % 300) == 0 || evict) {
    XELOGI(
        "JD4 hand-hold check #{}: slot={} hip_y={:+.2f} hand_y[L={:+.2f} "
        "R={:+.2f}] -> evict={}",
        n, slot, hip_y, left_y, right_y, evict);
  }
  context->r[3] = evict;
}

// JD4_f.xex 0x8826C430 (KinectPlayerMapping) - "which player is dancing this
// coach slot?". Body: `return [[this+8] + index*0x10 + 8]`, with -1 meaning
// nobody. It is the FIRST thing Evaluator_KinectGesture does (0x882A00A0) and a
// -1 makes it skip the whole move, including the call that starts a scored
// evaluation - which matches the clean measurement of move_evals = 0. The user
// also reports being thrown into "a player slot that doesn't exist", and this
// is the exact table that decides that, so report both the index asked for and
// the answer. Reimplemented faithfully (the skipped calls around it are just a
// balanced profiler scope push/pop).
void Jd4DancerToPlayerTrampoline(cpu::ppc::PPCContext* context,
                                 kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t self = static_cast<uint32_t>(context->r[3]);
  const uint32_t index = static_cast<uint32_t>(context->r[4]);
  uint32_t result = 0xFFFFFFFFu;
  uint32_t array = 0;
  if (memory && self) {
    if (const auto* p = memory->TranslateVirtual<const uint8_t*>(self + 8)) {
      array = xe::load_and_swap<uint32_t>(p);
    }
    if (array) {
      const uint32_t entry = array + index * 0x10u;
      if (const auto* p = memory->TranslateVirtual<const uint8_t*>(entry + 8)) {
        result = xe::load_and_swap<uint32_t>(p);
      }
    }
  }
  // Log every distinct answer plus a periodic sample: the interesting event is
  // a change (a coach finally getting a player, or getting the wrong one).
  static std::atomic<uint64_t> last{~0ull};
  static std::atomic<uint32_t> counter{0};
  const uint64_t signature =
      (static_cast<uint64_t>(index) << 32) ^ static_cast<uint64_t>(result);
  const uint32_t n = counter.fetch_add(1, std::memory_order_relaxed);
  if (last.exchange(signature, std::memory_order_relaxed) != signature ||
      (n % 900) == 0) {
    // Also show the whole coach table, so "a slot that doesn't exist" becomes
    // visible rather than inferred.
    StringBuffer coaches;
    if (memory && array) {
      // Exactly FOUR entries: KinectPlayerMapping's own sweep over this array
      // (0x8826B0EC) runs `for (off = 0; off < 0x40; off += 0x10)`. Reading six
      // used to spill into the neighbouring allocation, where a stale Kinect
      // tracking id read as a bogus "coach 4" assignment.
      for (uint32_t i = 0; i < 4; ++i) {
        uint32_t skel = 0xFFFFFFFFu, player = 0xFFFFFFFFu;
        if (const auto* p = memory->TranslateVirtual<const uint8_t*>(
                array + i * 0x10u)) {
          skel = xe::load_and_swap<uint32_t>(p);
          player = xe::load_and_swap<uint32_t>(p + 8);
        }
        coaches.AppendFormat("c{}={}/{} ", i, static_cast<int32_t>(skel),
                             static_cast<int32_t>(player));
      }
    }
    XELOGI(
        "JD4 coach->player query #{}: coach={} -> player={} [skeleton/player] "
        "{}",
        n, static_cast<int32_t>(index), static_cast<int32_t>(result),
        coaches.to_string_view());
  }
  context->r[3] = result;
}

void Jd4GetTrackingIdTrampoline(cpu::ppc::PPCContext* context,
                                kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t slot = static_cast<uint32_t>(context->r[3]);
  uint32_t id = 0;
  const uint32_t state = Jd4ReadFrameState(memory, slot, &id);
  Jd4LogScriptQuery("GetPlayerTrackingID", slot, state, id, id);
  context->r[3] = id;
}

// JD4 NTL *multiplexing* accessors - the script-visible half of the engagement
// machine (LyN names: NTL_MultiPlexSkeleton_CanTrackPlayerWithTrackingID,
// NTL_Multiplexing{Get,Set}PrimaryTrackingID, NTL_Multiplexing{Get,Set}Policy).
// These are 4-instruction LEAF functions, so the replacement trampoline (which
// returns to LR) reproduces them exactly. The point is to see whether JD4's
// scripts talk to the multiplexer at all before deciding to add a dancer: if
// they never call any of these, the reason no dancer is registered is upstream
// of the NUI layer entirely.
uint32_t Jd4Ntl(Memory* memory) {
  if (!memory) {
    return 0;
  }
  const auto* holder = memory->TranslateVirtual<const uint8_t*>(0x82DE9D44u);
  return holder ? xe::load_and_swap<uint32_t>(holder) : 0;
}

uint32_t Jd4NtlField(Memory* memory, uint32_t offset) {
  const uint32_t ntl = Jd4Ntl(memory);
  if (!ntl) {
    return 0;
  }
  const auto* p = memory->TranslateVirtual<const uint8_t*>(ntl + offset);
  return p ? xe::load_and_swap<uint32_t>(p) : 0;
}

void Jd4WriteNtlField(Memory* memory, uint32_t offset, uint32_t value) {
  const uint32_t ntl = Jd4Ntl(memory);
  if (!ntl) {
    return;
  }
  if (auto* p = memory->TranslateVirtual<uint8_t*>(ntl + offset)) {
    xe::store_and_swap<uint32_t>(p, value);
  }
}

void Jd4CanTrackTrampoline(cpu::ppc::PPCContext* context,
                           kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t wanted_id = static_cast<uint32_t>(context->r[3]);
  uint32_t result = 0;
  const uint32_t frame = Jd4NtlField(memory, 0x6F4u);
  if (const auto* p = memory ? memory->TranslateVirtual<const uint8_t*>(frame)
                             : nullptr) {
    for (uint32_t slot = 0; slot < 6; ++slot) {
      const uint8_t* skel = p + 0x30u + slot * 0x1C0u;
      if (xe::load_and_swap<uint32_t>(skel) != 0 &&
          xe::load_and_swap<uint32_t>(skel + 4) == wanted_id) {
        result = 1;
        break;
      }
    }
  }
  Jd4LogScriptQuery("CanTrackPlayerWithTrackingID", wanted_id, 0, wanted_id,
                    result);
  context->r[3] = result;
}

void Jd4GetPrimaryIdTrampoline(cpu::ppc::PPCContext* context,
                               kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t value = Jd4NtlField(memory, 0x1190u);
  Jd4LogScriptQuery("GetPrimaryTrackingID", 0, 0, value, value);
  context->r[3] = value;
}

void Jd4SetPrimaryIdTrampoline(cpu::ppc::PPCContext* context,
                               kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t value = static_cast<uint32_t>(context->r[3]);
  Jd4WriteNtlField(memory, 0x1190u, value);
  XELOGI("JD4 script SetPrimaryTrackingID({:08X})", value);
}

void Jd4GetPolicyTrampoline(cpu::ppc::PPCContext* context,
                            kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t value = Jd4NtlField(memory, 0x1174u);
  Jd4LogScriptQuery("GetMultiplexingPolicy", 0, 0, value, value);
  context->r[3] = value;
}

void Jd4SetPolicyTrampoline(cpu::ppc::PPCContext* context,
                            kernel::KernelState* kernel_state) {
  Memory* memory = NuiKernelMemory(kernel_state);
  const uint32_t value = static_cast<uint32_t>(context->r[3]);
  Jd4WriteNtlField(memory, 0x1174u, value);
  XELOGI("JD4 script SetMultiplexingPolicy({})", value);
}

void NuiImageStreamOpenTrampoline(cpu::ppc::PPCContext* context,
                                  kernel::KernelState* kernel_state) {
  context->r[3] =
      HandleNuiImageStreamOpen(context, NuiKernelMemory(kernel_state));
}

void NuiImageStreamGetNextFrameTrampoline(cpu::ppc::PPCContext* context,
                                          kernel::KernelState* kernel_state) {
  context->r[3] = HandleNuiImageStreamGetNextFrame(
      context, NuiKernelMemory(kernel_state));
}

void NuiImageStreamReleaseFrameTrampoline(
    cpu::ppc::PPCContext* context, kernel::KernelState*) {
  context->r[3] = HandleNuiImageStreamReleaseFrame(context);
}

void NuiImageColorCoordsTrampoline(cpu::ppc::PPCContext* context,
                                   kernel::KernelState* kernel_state) {
  context->r[3] =
      HandleNuiImageColorCoords(context, NuiKernelMemory(kernel_state));
}

}  // namespace

void Emulator::InstallNuiSkeletonInjector() {
  InstallNuiStaticSdkHooks(this);
}

Emulator::GameConfigLoadCallback::GameConfigLoadCallback(Emulator& emulator)
    : emulator_(emulator) {
  emulator_.AddGameConfigLoadCallback(this);
}

Emulator::GameConfigLoadCallback::~GameConfigLoadCallback() {
  emulator_.RemoveGameConfigLoadCallback(this);
}

Emulator::Emulator(const std::filesystem::path& command_line,
                   const std::filesystem::path& storage_root,
                   const std::filesystem::path& content_root,
                   const std::filesystem::path& cache_root)
    : on_launch(),
      on_terminate(),
      on_exit(),
      command_line_(command_line),
      storage_root_(storage_root),
      content_root_(content_root),
      cache_root_(cache_root),
      title_name_(),
      title_version_(),
      display_window_(nullptr),
      memory_(),
      audio_system_(),
      audio_media_player_(),
      graphics_system_(),
      input_system_(),
      export_resolver_(),
      file_system_(),
      kernel_state_(),
      main_thread_(),
      title_id_(std::nullopt),
      game_info_database_(),
      paused_(false),
      restoring_(false),
      restore_fence_() {
  if (cvars::priority_class != 0) {
    if (SetProcessPriorityClass(cvars::priority_class)) {
      XELOGI("Higher priority class request: Successful. New priority: {}",
             cvars::priority_class);
    }
  }

#if XE_PLATFORM_WIN32 == 1
  // Show a disclaimer that links to the quickstart
  // guide the first time they ever open the emulator
  uint64_t persistent_flags = GetPersistentEmulatorFlags();
  if (!(persistent_flags & EmulatorFlagDisclaimerAcknowledged)) {
    if ((MessageBoxW(
             nullptr,
             L"DISCLAIMER: Xenia is not for enabling illegal activity, and "
             "support is unavailable for illegally obtained software.\n\n"
             "Please respect this policy as no further reminders will be "
             "given.\n\nThe quickstart guide explains how to use digital or "
             "physical games from your Xbox 360 console.\n\nWould you like "
             "to open it?",
             L"Xenia", MB_YESNO | MB_ICONQUESTION) == IDYES)) {
      LaunchWebBrowser(
          "https://github.com/xenia-canary/xenia-canary/wiki/"
          "Quickstart#how-to-rip-games");
    }
    SetPersistentEmulatorFlags(persistent_flags |
                               EmulatorFlagDisclaimerAcknowledged);
  }
#endif
}

Emulator::~Emulator() {
  // Note that we delete things in the reverse order they were initialized.

  // Give the systems time to shutdown before we delete them.
  if (graphics_system_) {
    graphics_system_->Shutdown();
  }
  if (audio_system_) {
    audio_system_->Shutdown();
  }

  input_system_.reset();
  graphics_system_.reset();
  audio_system_.reset();
  audio_media_player_.reset();

  kernel_state_.reset();
  file_system_.reset();

  processor_.reset();

  export_resolver_.reset();

  ExceptionHandler::Uninstall(Emulator::ExceptionCallbackThunk, this);
}

X_STATUS Emulator::Setup(
    ui::Window* display_window, ui::ImGuiDrawer* imgui_drawer,
    bool require_cpu_backend,
    std::function<std::unique_ptr<apu::AudioSystem>(cpu::Processor*)>
        audio_system_factory,
    std::function<std::unique_ptr<gpu::GraphicsSystem>()>
        graphics_system_factory,
    std::function<std::vector<std::unique_ptr<hid::InputDriver>>(ui::Window*)>
        input_driver_factory) {
  X_STATUS result = X_STATUS_UNSUCCESSFUL;

  display_window_ = display_window;
  imgui_drawer_ = imgui_drawer;

  // Initialize clock.
  // 360 uses a 50MHz clock.
  Clock::set_guest_tick_frequency(50000000);
  // We could reset this with save state data/constant value to help replays.
  Clock::set_guest_system_time_base(Clock::QueryHostSystemTime());
  // This can be adjusted dynamically, as well.
  Clock::set_guest_time_scalar(cvars::time_scalar);

  // Before we can set thread affinity we must enable the process to use all
  // logical processors.
  xe::threading::EnableAffinityConfiguration();

  XELOGI("{}: Initializing Memory...", __func__);
  // Create memory system first, as it is required for other systems.
  memory_ = std::make_unique<Memory>();
  if (!memory_->Initialize()) {
    XELOGE("{}: Cannot initalize memory!", __func__);
    return result;
  }

  XELOGI("{}: Initializing Exports...", __func__);
  // Shared export resolver used to attach and query for HLE exports.
  export_resolver_ = std::make_unique<xe::cpu::ExportResolver>();

  std::unique_ptr<xe::cpu::backend::Backend> backend;
#if XE_ARCH_AMD64
  if (cvars::cpu == "x64") {
    backend.reset(new xe::cpu::backend::x64::X64Backend());
  }
#elif XE_ARCH_ARM64
  if (cvars::cpu == "a64") {
    backend.reset(new xe::cpu::backend::a64::A64Backend());
  }
#endif  // XE_ARCH
  if (cvars::cpu == "any") {
    if (!backend) {
#if XE_ARCH_AMD64
      backend.reset(new xe::cpu::backend::x64::X64Backend());
#elif XE_ARCH_ARM64
      backend.reset(new xe::cpu::backend::a64::A64Backend());
#endif  // XE_ARCH
    }
  }
  if (!backend && !require_cpu_backend) {
    backend.reset(new xe::cpu::backend::NullBackend());
  }

  XELOGI("{}: Initializing Processor...", __func__);
  // Initialize the CPU.
  processor_ = std::make_unique<xe::cpu::Processor>(memory_.get(),
                                                    export_resolver_.get());
  if (!processor_->Setup(std::move(backend))) {
    XELOGE("{}: Cannot initalize processor!", __func__);
    return X_STATUS_UNSUCCESSFUL;
  }

  XELOGI("{}: Initializing Audio...", __func__);
  // Initialize the APU.
  if (audio_system_factory) {
    audio_system_ = audio_system_factory(processor_.get());
    if (!audio_system_) {
      XELOGE("{}: Cannot initalize audio_system!", __func__);
      return X_STATUS_NOT_IMPLEMENTED;
    }
  }

  XELOGI("{}: Initializing Graphics...", __func__);
  // Initialize the GPU.
  graphics_system_ = graphics_system_factory();
  if (!graphics_system_) {
    XELOGE("{}: Cannot initalize graphics_system!", __func__);
    return X_STATUS_NOT_IMPLEMENTED;
  }

  XELOGI("{}: Initializing HID...", __func__);
  // Initialize the HID.
  input_system_ = std::make_unique<xe::hid::InputSystem>(display_window_);
  if (!input_system_) {
    XELOGE("{}: Cannot initalize input_system!", __func__);
    return X_STATUS_NOT_IMPLEMENTED;
  }
  if (input_driver_factory) {
    auto input_drivers = input_driver_factory(display_window_);
    for (size_t i = 0; i < input_drivers.size(); ++i) {
      input_system_->AddDriver(std::move(input_drivers[i]));
    }
  }

  result = input_system_->Setup();
  if (result) {
    return result;
  }

  // Add inputSystem to UI. Headless tools (trace dump/viewer) have no ImGui
  // drawer.
  if (imgui_drawer_) {
    imgui_drawer_->LoadInputSystem(input_system_.get());
  }

  XELOGI("{}: Initializing VFS...", __func__);
  // Bring up the virtual filesystem used by the kernel.
  file_system_ = std::make_unique<xe::vfs::VirtualFileSystem>();

  patcher_ = std::make_unique<xe::patcher::Patcher>(storage_root_);

  XELOGI("{}: Initializing Kernel...", __func__);
  // Shared kernel state.
  kernel_state_ = std::make_unique<xe::kernel::KernelState>(this);
#define LOAD_KERNEL_MODULE(t) \
  static_cast<void>(kernel_state_->LoadKernelModule<kernel::t>())
  // HLE kernel modules.
  LOAD_KERNEL_MODULE(xboxkrnl::XboxkrnlModule);
  LOAD_KERNEL_MODULE(xam::XamModule);
  LOAD_KERNEL_MODULE(xbdm::XbdmModule);
#undef LOAD_KERNEL_MODULE
  plugin_loader_ = std::make_unique<xe::patcher::PluginLoader>(
      kernel_state_.get(), storage_root() / "plugins");

  XELOGI("{}: Starting graphics_system...", __func__);
  // Setup the core components.
  result = graphics_system_->Setup(
      processor_.get(), kernel_state_.get(),
      display_window_ ? &display_window_->app_context() : nullptr,
      display_window_ != nullptr || cvars::offscreen_presenter);
  if (result) {
    XELOGE("{}: Failed to setup graphics_system!", __func__);
    return result;
  }

  if (audio_system_) {
    XELOGI("{}: Starting audio_system...", __func__);
    result = audio_system_->Setup(kernel_state_.get());
    if (result) {
      XELOGE("{}: Failed to setup audio_system!", __func__);
      return result;
    }
    audio_media_player_ = std::make_unique<apu::AudioMediaPlayer>(
        audio_system_.get(), kernel_state_.get());
    audio_media_player_->Setup();
  }

  // Initialize emulator fallback exception handling last.
  ExceptionHandler::Install(Emulator::ExceptionCallbackThunk, this);

  return result;
}

X_STATUS Emulator::TerminateTitle() {
  if (!is_title_open()) {
    return X_STATUS_UNSUCCESSFUL;
  }

  kernel_state_->TerminateTitle();
  title_id_ = std::nullopt;
  title_name_ = "";
  title_version_ = "";
  on_terminate();
  return X_STATUS_SUCCESS;
}

const std::unique_ptr<vfs::Device> Emulator::CreateVfsDevice(
    const std::filesystem::path& path, const std::string_view mount_path) {
  // Must check if the type has changed e.g. XamSwapDisc
  switch (GetFileSignature(path)) {
    case FileSignatureType::XEX1:
    case FileSignatureType::XEX2:
    case FileSignatureType::ELF: {
      auto parent_path = path.parent_path();
      return std::make_unique<vfs::HostPathDevice>(
          mount_path, parent_path, !cvars::allow_game_relative_writes);
    } break;
    case FileSignatureType::LIVE:
    case FileSignatureType::CON:
    case FileSignatureType::PIRS: {
      return vfs::XContentContainerDevice::CreateContentDevice(mount_path,
                                                               path);
    } break;
    case FileSignatureType::XISO: {
      return std::make_unique<vfs::DiscImageDevice>(mount_path, path);
    } break;
    case FileSignatureType::ZAR: {
      return std::make_unique<vfs::DiscZarchiveDevice>(mount_path, path);
    } break;
    case FileSignatureType::EXE:
    case FileSignatureType::Unknown:
    default:
      return nullptr;
      break;
  }
}

uint64_t Emulator::GetPersistentEmulatorFlags() {
#if XE_PLATFORM_WIN32 == 1
  uint64_t value = 0;
  DWORD value_size = sizeof(value);
  HKEY xenia_hkey = nullptr;
  LSTATUS lstat =
      RegOpenKeyA(HKEY_CURRENT_USER, "SOFTWARE\\Xenia", &xenia_hkey);
  if (!xenia_hkey) {
    // let the Set function create the key and initialize it to 0
    SetPersistentEmulatorFlags(0ULL);
    return 0ULL;
  }

  lstat = RegQueryValueExA(xenia_hkey, "XEFLAGS", 0, NULL,
                           reinterpret_cast<LPBYTE>(&value), &value_size);
  RegCloseKey(xenia_hkey);
  if (lstat) {
    return 0ULL;
  }
  return value;
#else
  return EmulatorFlagDisclaimerAcknowledged;
#endif
}
void Emulator::SetPersistentEmulatorFlags(uint64_t new_flags) {
#if XE_PLATFORM_WIN32 == 1
  uint64_t value = new_flags;
  DWORD value_size = sizeof(value);
  HKEY xenia_hkey = nullptr;
  LSTATUS lstat =
      RegOpenKeyA(HKEY_CURRENT_USER, "SOFTWARE\\Xenia", &xenia_hkey);
  if (!xenia_hkey) {
    lstat = RegCreateKeyA(HKEY_CURRENT_USER, "SOFTWARE\\Xenia", &xenia_hkey);
  }

  lstat = RegSetValueExA(xenia_hkey, "XEFLAGS", 0, REG_QWORD,
                         reinterpret_cast<const BYTE*>(&value), 8);
  RegFlushKey(xenia_hkey);
  RegCloseKey(xenia_hkey);
#endif
}

X_STATUS Emulator::MountPath(const std::filesystem::path& path,
                             const std::string_view mount_path) {
  auto device = CreateVfsDevice(path, mount_path);
  if (!device || !device->Initialize()) {
    XELOGE(
        "Unable to mount the selected file, it is an unsupported format or "
        "corrupted.");
    return X_STATUS_NO_SUCH_FILE;
  }
  if (!file_system_->RegisterDevice(std::move(device))) {
    XELOGE("Unable to register the input file to {}.", mount_path);
    return X_STATUS_NO_SUCH_FILE;
  }

  file_system_->UnregisterSymbolicLink(kDefaultPartitionSymbolicLink);
  file_system_->UnregisterSymbolicLink(kDefaultGameSymbolicLink);
  file_system_->UnregisterSymbolicLink("plugins:");

  // Create symlinks to the device.
  file_system_->RegisterSymbolicLink(kDefaultGameSymbolicLink, mount_path);
  file_system_->RegisterSymbolicLink(kDefaultPartitionSymbolicLink, mount_path);

  return X_STATUS_SUCCESS;
}

Emulator::FileSignatureType Emulator::GetFileSignature(
    const std::filesystem::path& path) {
  FILE* file = xe::filesystem::OpenFile(path, "rb");

  if (!file) {
    return FileSignatureType::Unknown;
  }

  const uint64_t file_size = std::filesystem::file_size(path);
  constexpr int64_t header_size = 4;

  if (file_size < header_size) {
    return FileSignatureType::Unknown;
  }

  char file_magic[header_size];
  fread(file_magic, sizeof(file_magic), 1, file);

  fourcc_t magic_value =
      make_fourcc(file_magic[0], file_magic[1], file_magic[2], file_magic[3]);

  fclose(file);

  switch (magic_value) {
    case xe::cpu::kXEX1Signature:
      return FileSignatureType::XEX1;
    case xe::cpu::kXEX2Signature:
      return FileSignatureType::XEX2;
    case xe::vfs::kCONSignature:
      return FileSignatureType::CON;
    case xe::vfs::kLIVESignature:
      return FileSignatureType::LIVE;
    case xe::vfs::kPIRSSignature:
      return FileSignatureType::PIRS;
    case xe::vfs::kXSFSignature:
      return FileSignatureType::XISO;
    case xe::cpu::kElfSignature:
      return FileSignatureType::ELF;
    default:
      break;
  }

  magic_value = make_fourcc(file_magic[0], file_magic[1], 0, 0);

  if (xe::kernel::kEXESignature == magic_value) {
    return FileSignatureType::EXE;
  }

  file = xe::filesystem::OpenFile(path, "rb");
  xe::filesystem::Seek(file, -header_size, SEEK_END);
  fread(file_magic, 1, header_size, file);
  fclose(file);

  magic_value =
      make_fourcc(file_magic[0], file_magic[1], file_magic[2], file_magic[3]);

  if (xe::vfs::kZarMagic == magic_value) {
    return FileSignatureType::ZAR;
  }

  // Check if XISO
  std::unique_ptr<vfs::Device> device =
      std::make_unique<vfs::DiscImageDevice>("", path);

  XELOGI("Checking for XISO");

  if (device->Initialize()) {
    return FileSignatureType::XISO;
  }

  XELOGE("{}: {} ({:08X})", __func__, path.extension(), magic_value);
  return FileSignatureType::Unknown;
}

X_STATUS Emulator::LaunchPath(const std::filesystem::path& path) {
  X_STATUS mount_result = X_STATUS_SUCCESS;

  switch (GetFileSignature(path)) {
    case FileSignatureType::XEX1:
    case FileSignatureType::XEX2:
    case FileSignatureType::ELF: {
      mount_result = MountPath(path, "\\Device\\Harddisk0\\Partition1");
      return mount_result ? mount_result : LaunchXexFile(path);
    } break;
    case FileSignatureType::LIVE:
    case FileSignatureType::CON:
    case FileSignatureType::PIRS: {
      mount_result = MountPath(path, "\\Device\\Package_0");
      return mount_result ? mount_result : LaunchStfsContainer(path);
    } break;
    case FileSignatureType::XISO: {
      mount_result = MountPath(path, "\\Device\\Cdrom0");
      return mount_result ? mount_result : LaunchDiscImage(path);
    } break;
    case FileSignatureType::ZAR: {
      mount_result = MountPath(path, "\\Device\\Cdrom0");
      return mount_result ? mount_result : LaunchDiscArchive(path);
    } break;
    case FileSignatureType::EXE:
    case FileSignatureType::Unknown:
    default:
      return X_STATUS_NOT_SUPPORTED;
      break;
  }
}

X_STATUS Emulator::LaunchXexFile(const std::filesystem::path& path) {
  // We create a virtual filesystem pointing to its directory and symlink
  // that to the game filesystem.
  // e.g., /my/files/foo.xex will get a local fs at:
  // \\Device\\Harddisk0\\Partition1
  // and then get that symlinked to game:\, so
  // -> game:\foo.xex
  // Get just the filename (foo.xex).
  auto file_name = path.filename();

  // Launch the game.
  auto fs_path = fmt::format("{}\\", kDefaultGameSymbolicLink) +
                 xe::path_to_utf8(file_name);
  X_STATUS result = CompleteLaunch(path, fs_path);

  if (XFAILED(result)) {
    return result;
  }

  kernel_state_->deployment_type_ = XDeploymentType::kInstalledToHDD;

  if (!kernel::IsSystemTitle(kernel_state_->title_id())) {
    return result;
  }

  const std::string mount_path =
      utf8::find_base_guest_path(kernel_state_->GetExecutableModule()->path());

  // System related symlinks. This should point to dashboard location in the
  // future.
  file_system_->RegisterSymbolicLink("\\SystemRoot", mount_path);

  auto module = kernel_state_->LoadUserModule("xam.xex");

  if (!module) {
    module = kernel_state_->LoadUserModule("$flash_xam.xex");
  }

  if (module) {
    result = kernel_state_->FinishLoadingUserModule(module, false);
  }

  return result;
}

X_STATUS Emulator::LaunchDiscImage(const std::filesystem::path& path) {
  std::string module_path = FindLaunchModule();
  X_STATUS result = CompleteLaunch(path, module_path);

  if (result == X_STATUS_NOT_FOUND && !cvars::launch_module.empty()) {
    return LaunchDefaultModule(path);
  }
  kernel_state_->deployment_type_ = XDeploymentType::kOpticalDisc;
  return result;
}

X_STATUS Emulator::LaunchDiscArchive(const std::filesystem::path& path) {
  std::string module_path = FindLaunchModule();
  X_STATUS result = CompleteLaunch(path, module_path);

  if (result == X_STATUS_NOT_FOUND && !cvars::launch_module.empty()) {
    return LaunchDefaultModule(path);
  }
  kernel_state_->deployment_type_ = XDeploymentType::kOpticalDisc;
  return result;
}

X_STATUS Emulator::LaunchStfsContainer(const std::filesystem::path& path) {
  std::string module_path = FindLaunchModule();
  X_STATUS result = CompleteLaunch(path, module_path);

  if (result == X_STATUS_NOT_FOUND && !cvars::launch_module.empty()) {
    return LaunchDefaultModule(path);
  }
  kernel_state_->deployment_type_ = XDeploymentType::kDownload;
  return result;
}

X_STATUS Emulator::LaunchDefaultModule(const std::filesystem::path& path) {
  cvars::launch_module = "";
  std::string module_path = FindLaunchModule();
  X_STATUS result = CompleteLaunch(path, module_path);

  if (XSUCCEEDED(result)) {
    kernel_state_->deployment_type_ = XDeploymentType::kInstalledToHDD;
    auto title_id = kernel_state_->title_id();
    if (!kernel::IsSystemTitle(title_id)) {
      // Assumption that any loaded game is loaded as a disc.
      kernel_state_->deployment_type_ = XDeploymentType::kOpticalDisc;
    }
  }
  return result;
}

X_STATUS Emulator::DataMigration(const uint64_t xuid) {
  uint32_t failure_count = 0;
  const std::string xuid_string = fmt::format("{:016X}", xuid);
  const std::string common_xuid_string = fmt::format("{:016X}", 0);
  const std::filesystem::path path_to_profile_data =
      content_root_ / xuid_string / "FFFE07D1" / "00010000" / xuid_string;
  // Filter directories inside. First we need to find any content type
  // directories.
  // Savefiles must go to user specific directory
  // Everything else goes to common
  const auto titles_to_move = xe::filesystem::FilterByName(
      xe::filesystem::ListDirectories(content_root_),
      std::regex("[A-F0-9]{8}"));

  for (const auto& title : titles_to_move) {
    if (xe::path_to_utf8(title.name) == "FFFE07D1" ||
        xe::path_to_utf8(title.name) == "00000000") {
      // SKip any dashboard/profile related data that was previously installed
      continue;
    }

    const auto content_type_dirs = xe::filesystem::FilterByName(
        xe::filesystem::ListDirectories(title.path / title.name),
        std::regex("[A-F0-9]{8}"));

    for (const auto& content_type : content_type_dirs) {
      const std::string used_xuid =
          xe::path_to_utf8(content_type.name) == "00000001"
              ? xuid_string
              : common_xuid_string;

      const auto previous_path = content_root_ / title.name / content_type.name;
      const auto path = content_root_ / used_xuid / title.name;

      if (!std::filesystem::exists(path)) {
        std::filesystem::create_directories(path);
      }

      std::error_code ec;
      std::filesystem::rename(previous_path, path / content_type.name, ec);

      if (ec) {
        failure_count++;
        XELOGW("{}: Moving from: {} to: {} failed! Error message: {} ({:08X})",
               __func__, previous_path, path / content_type.name, ec.message(),
               ec.value());
      }
    }
    // Other directories:
    // Headers - Just copy everything to both common and xuid locations
    // profile - ?
    if (std::filesystem::exists(title.path / title.name / "Headers")) {
      const auto xuid_path =
          content_root_ / xuid_string / title.name / "Headers";

      std::filesystem::create_directories(xuid_path);

      std::error_code ec;
      // Copy to specific user
      std::filesystem::copy(title.path / title.name / "Headers", xuid_path,
                            std::filesystem::copy_options::recursive |
                                std::filesystem::copy_options::skip_existing,
                            ec);
      if (ec) {
        failure_count++;
        XELOGW("{}: Copying from: {} to: {} failed! Error message: {} ({:08X})",
               __func__, title.path / title.name / "Headers", xuid_path,
               ec.message(), ec.value());
      }

      const auto header_types =
          xe::filesystem::ListDirectories(title.path / title.name / "Headers");

      if (!(header_types.size() == 1 &&
            header_types.at(0).name == "00000001")) {
        const auto common_path =
            content_root_ / common_xuid_string / title.name / "Headers";

        std::filesystem::create_directories(common_path);

        // Copy to common, skip cases where only savefile header is available
        std::filesystem::copy(title.path / title.name / "Headers", common_path,
                              std::filesystem::copy_options::recursive |
                                  std::filesystem::copy_options::skip_existing,
                              ec);
        if (ec) {
          failure_count++;
          XELOGW(
              "{}: Copying from: {} to: {} failed! Error message: {} ({:08X})",
              __func__, title.path / title.name / "Headers", common_path,
              ec.message(), ec.value());
        }
      }

      if (!ec) {
        // Remove previous directory
        std::error_code ec;
        std::filesystem::remove_all(title.path / title.name / "Headers", ec);
      }
    }

    if (std::filesystem::exists(title.path / title.name / "profile")) {
      // Find directory with previous username. There should be only one!
      const auto old_profile_data =
          xe::filesystem::ListDirectories(title.path / title.name / "profile");

      xe::filesystem::FileInfo entry_to_copy = xe::filesystem::FileInfo();
      if (old_profile_data.size() != 1) {
        for (const auto& entry : old_profile_data) {
          if (entry.name == "User") {
            entry_to_copy = entry;
          }
        }
      } else {
        entry_to_copy = old_profile_data.front();
      }

      const auto path_from =
          title.path / title.name / "profile" / entry_to_copy.name;
      std::error_code ec;
      // Move files from inside to outside for convenience
      std::filesystem::rename(path_from, path_to_profile_data / title.name, ec);
      if (ec) {
        failure_count++;
        XELOGW("{}: Moving from: {} to: {} failed! Error message: {} ({:08X})",
               __func__, path_from, path_to_profile_data / title.name,
               ec.message(), ec.value());
      } else {
        std::error_code ec;
        std::filesystem::remove_all(title.path / title.name / "profile", ec);
      }
    }

    const auto remaining_file_list =
        xe::filesystem::ListDirectories(title.path / title.name);

    if (remaining_file_list.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(title.path / title.name, ec);
    }
  }

  std::string migration_status_message =
      fmt::format("Migration finished with {} {}.", failure_count,
                  failure_count == 1 ? "error" : "errors");

  if (failure_count) {
    migration_status_message.append(
        " For more information check xenia.log file.");
  }
  new xe::ui::HostNotificationWindow(imgui_drawer_, "Migration Status",
                                     migration_status_message, 0);
  return X_STATUS_SUCCESS;
}

X_STATUS Emulator::ProcessContentPackageHeader(
    const std::filesystem::path& path, ContentInstallEntry& installation_info) {
  installation_info.name_ = "Invalid Content Package!";
  installation_info.content_type_ = XContentType::kInvalid;
  installation_info.data_installation_path_ = xe::path_to_utf8(path.filename());

  const auto header = vfs::XContentContainerDevice::ReadContainerHeader(path);

  if (!header || !header->content_header.is_magic_valid()) {
    installation_info.installation_state_ = InstallState::failed;
    installation_info.installation_result_ = X_STATUS_INVALID_PARAMETER;
    installation_info.installation_error_message_ = "Invalid Package Type!";
    XELOGE("Failed to initialize device");
    return X_STATUS_INVALID_PARAMETER;
  }

  // Always install savefiles to user signed to slot 0.
  const auto profile =
      kernel_state_->xam_state()->profile_manager()->GetProfile(
          static_cast<uint8_t>(0));

  uint64_t xuid = header->content_metadata.profile_id;
  if (header->content_metadata.content_type == XContentType::kSavedGame &&
      profile) {
    xuid = profile->xuid();
  }

  installation_info.data_installation_path_ = fmt::format(
      "{:016X}/{:08X}/{:08X}/{}", xuid,
      header->content_metadata.execution_info.title_id.get(),
      static_cast<uint32_t>(header->content_metadata.content_type.get()),
      path.filename());

  installation_info.header_installation_path_ = fmt::format(
      "{:016X}/{:08X}/Headers/{:08X}/{}", xuid,
      header->content_metadata.execution_info.title_id.get(),
      static_cast<uint32_t>(header->content_metadata.content_type.get()),
      path.filename());

  installation_info.name_ =
      xe::to_utf8(header->content_metadata.display_name(XLanguage::kEnglish));
  installation_info.content_type_ =
      static_cast<XContentType>(header->content_metadata.content_type);
  installation_info.content_size_ = header->content_metadata.content_size;
  installation_info.installation_state_ = InstallState::pending;

  installation_info.icon_ = imgui_drawer_->LoadImGuiIcon(
      std::span<const uint8_t>(header->content_metadata.title_thumbnail,
                               header->content_metadata.title_thumbnail_size));
  return X_STATUS_SUCCESS;
}

X_STATUS Emulator::InstallContentPackage(
    const std::filesystem::path& path, ContentInstallEntry& installation_info) {
  installation_info.installation_state_ = InstallState::preparing;

  std::unique_ptr<vfs::XContentContainerDevice> device =
      vfs::XContentContainerDevice::CreateContentDevice("", path);

  if (!device || !device->Initialize()) {
    installation_info.installation_state_ = InstallState::failed;
    installation_info.installation_error_message_ =
        "Device initialization failed!";
    installation_info.installation_result_ = X_STATUS_ACCESS_DENIED;
    XELOGE("Failed to initialize device");
    return X_STATUS_INVALID_PARAMETER;
  }

  const std::filesystem::path installation_path =
      content_root() / installation_info.data_installation_path_;

  const std::filesystem::path header_path =
      content_root() / installation_info.header_installation_path_;

  if (!std::filesystem::exists(content_root())) {
    const std::error_code ec = xe::filesystem::CreateFolder(content_root());
    if (ec) {
      installation_info.installation_state_ = InstallState::failed;
      installation_info.installation_error_message_ = ec.message();
      installation_info.installation_result_ = X_STATUS_ACCESS_DENIED;
      return X_STATUS_ACCESS_DENIED;
    }
  }

  const auto disk_space = std::filesystem::space(content_root());
  if (disk_space.available < installation_info.content_size_ * 1.1f) {
    installation_info.installation_state_ = InstallState::failed;
    installation_info.installation_error_message_ = "Insufficient disk space!";
    installation_info.installation_result_ = X_STATUS_DISK_FULL;
    return X_STATUS_DISK_FULL;
  }

  if (std::filesystem::exists(installation_path)) {
    // TODO(Gliniak): Popup
    // Do you want to overwrite already existing data?
  } else {
    std::error_code error_code;
    std::filesystem::create_directories(installation_path, error_code);
    if (error_code) {
      installation_info.installation_state_ = InstallState::failed;
      installation_info.installation_error_message_ =
          "Cannot Create Content Directory!";
      installation_info.installation_result_ = error_code.value();
      return error_code.value();
    }
  }

  installation_info.content_size_ = device->data_size();
  installation_info.installation_state_ = InstallState::installing;

  vfs::VirtualFileSystem::ExtractContentHeader(device.get(), header_path);

  X_STATUS error_code = vfs::VirtualFileSystem::ExtractContentFiles(
      device.get(), installation_path,
      installation_info.currently_installed_size_);
  if (error_code != X_ERROR_SUCCESS) {
    installation_info.installation_state_ = InstallState::failed;
    return error_code;
  }

  installation_info.installation_state_ = InstallState::installed;
  installation_info.currently_installed_size_ = installation_info.content_size_;
  kernel_state()->BroadcastNotification(kXNotificationLiveContentInstalled, 0);

  if (installation_info.content_type_ == XContentType::kProfile) {
    kernel_state_->xam_state()->profile_manager()->ReloadProfiles();
  }

  return error_code;
}

X_STATUS Emulator::ExtractZarchivePackage(
    const std::filesystem::path& path,
    const std::filesystem::path& extract_dir) {
  std::unique_ptr<vfs::Device> device =
      std::make_unique<vfs::DiscZarchiveDevice>("", path);
  if (!device->Initialize()) {
    XELOGE("Failed to initialize device");
    return X_STATUS_INVALID_PARAMETER;
  }

  if (std::filesystem::exists(extract_dir)) {
    // TODO(Gliniak): Popup
    // Do you want to overwrite already existing data?
  } else {
    std::error_code error_code;
    std::filesystem::create_directories(extract_dir, error_code);
    if (error_code) {
      return error_code.value();
    }
  }

  uint64_t progress = 0;
  return vfs::VirtualFileSystem::ExtractContentFiles(device.get(), extract_dir,
                                                     progress);
}

X_STATUS Emulator::CreateZarchivePackage(
    const std::filesystem::path& inputDirectory,
    const std::filesystem::path& outputFile) {
  std::vector<uint8_t> buffer;
  buffer.resize(64 * 1024);

  std::error_code ec;
  PackContext packContext;
  packContext.outputFilePath = outputFile;

  ZArchiveWriter zWriter(
      [](int32_t partIndex, void* ctx) {
        PackContext* packContext = reinterpret_cast<PackContext*>(ctx);
        packContext->currentOutputFile =
            std::ofstream(packContext->outputFilePath, std::ios::binary);

        if (!packContext->currentOutputFile.is_open()) {
          XELOGI("Failed to create output file: {}\n",
                 packContext->outputFilePath.string());
          packContext->hasError = true;
        }
      },
      [](const void* data, size_t length, void* ctx) {
        PackContext* packContext = reinterpret_cast<PackContext*>(ctx);
        packContext->currentOutputFile.write(
            reinterpret_cast<const char*>(data), length);
      },
      &packContext);

  if (packContext.hasError) {
    return X_STATUS_UNSUCCESSFUL;
  }

  for (auto const& dirEntry :
       std::filesystem::recursive_directory_iterator(inputDirectory)) {
    std::filesystem::path pathEntry =
        std::filesystem::relative(dirEntry.path(), inputDirectory, ec);

    if (ec) {
      XELOGI("Failed to get relative path {}\n", pathEntry.string());
      return X_STATUS_UNSUCCESSFUL;
    }

    if (dirEntry.is_directory()) {
      if (!zWriter.MakeDir(pathEntry.generic_string().c_str(), false)) {
        XELOGI("Failed to create directory {}\n", pathEntry.string());
        return X_STATUS_UNSUCCESSFUL;
      }
    } else if (dirEntry.is_regular_file()) {
      // Don't pack itself to prevent infinite packing.
      if (dirEntry == outputFile) {
        continue;
      }

      XELOGI("Adding file: {}\n", pathEntry.string());

      if (!zWriter.StartNewFile(pathEntry.generic_string().c_str())) {
        XELOGI("Failed to create archive file {}\n", pathEntry.string());
        return X_STATUS_UNSUCCESSFUL;
      }

      std::filesystem::path file_to_pack_path = inputDirectory / pathEntry;
      FILE* file = xe::filesystem::OpenFile(file_to_pack_path, "rb");

      if (!file) {
        XELOGI("Failed to open input file {}\n", pathEntry.string());
        return X_STATUS_UNSUCCESSFUL;
      }

      const uint64_t file_size = std::filesystem::file_size(file_to_pack_path);
      uint64_t total_bytes_read = 0;

      while (total_bytes_read < file_size) {
        uint64_t bytes_read = fread(buffer.data(), 1, buffer.size(), file);

        total_bytes_read += bytes_read;

        zWriter.AppendData(buffer.data(), bytes_read);
      }

      fclose(file);
    }

    if (packContext.hasError) {
      return X_STATUS_UNSUCCESSFUL;
    }
  }

  zWriter.Finalize();

  return X_STATUS_SUCCESS;
}

void Emulator::Pause() {
  if (paused_) {
    return;
  }
  paused_ = true;

  // Don't hold the lock on this (so any waits follow through)
  graphics_system_->Pause();
  audio_system_->Pause();

  auto lock = global_critical_region::AcquireDirect();
  auto threads =
      kernel_state()->object_table()->GetObjectsByType<kernel::XThread>(
          kernel::XObject::Type::Thread);
  auto current_thread = kernel::XThread::IsInThread()
                            ? kernel::XThread::GetCurrentThread()
                            : nullptr;
  for (auto thread : threads) {
    // Don't pause ourself or host threads.
    if (thread == current_thread || !thread->can_debugger_suspend()) {
      continue;
    }

    if (thread->is_running()) {
      thread->thread()->Suspend(nullptr);
    }
  }

  XELOGD("! EMULATOR PAUSED !");
}

void Emulator::Resume() {
  if (!paused_) {
    return;
  }
  paused_ = false;
  XELOGD("! EMULATOR RESUMED !");

  graphics_system_->Resume();
  audio_system_->Resume();

  auto threads =
      kernel_state()->object_table()->GetObjectsByType<kernel::XThread>(
          kernel::XObject::Type::Thread);
  for (auto thread : threads) {
    if (!thread->can_debugger_suspend()) {
      // Don't pause host threads.
      continue;
    }

    if (!thread->is_running()) {
      thread->thread()->Resume(nullptr);
    }
  }
}

bool Emulator::SaveToFile(const std::filesystem::path& path) {
  Pause();

  filesystem::CreateEmptyFile(path);
  auto map = MappedMemory::Open(path, MappedMemory::Mode::kReadWrite, 0, 2_GiB);
  if (!map) {
    return false;
  }

  // Save the emulator state to a file
  ByteStream stream(map->data(), map->size());
  stream.Write(kEmulatorSaveSignature);
  stream.Write(title_id_.has_value());
  if (title_id_.has_value()) {
    stream.Write(title_id_.value());
  }

  // It's important we don't hold the global lock here! XThreads need to step
  // forward (possibly through guarded regions) without worry!
  processor_->Save(&stream);
  graphics_system_->Save(&stream);
  audio_system_->Save(&stream);
  kernel_state_->Save(&stream);
  memory_->Save(&stream);
  map->Close(stream.offset());

  Resume();
  return true;
}

bool Emulator::RestoreFromFile(const std::filesystem::path& path) {
  // Restore the emulator state from a file
  auto map = MappedMemory::Open(path, MappedMemory::Mode::kReadWrite);
  if (!map) {
    return false;
  }

  restoring_ = true;

  // Terminate any loaded titles.
  Pause();
  kernel_state_->TerminateTitle();

  auto lock = global_critical_region::AcquireDirect();
  ByteStream stream(map->data(), map->size());
  if (stream.Read<uint32_t>() != kEmulatorSaveSignature) {
    return false;
  }

  auto has_title_id = stream.Read<bool>();
  std::optional<uint32_t> title_id;
  if (!has_title_id) {
    title_id = {};
  } else {
    title_id = stream.Read<uint32_t>();
  }
  if (title_id_.has_value() != title_id.has_value() ||
      title_id_.value() != title_id.value()) {
    // Swapping between titles is unsupported at the moment.
    assert_always();
    return false;
  }

  if (!processor_->Restore(&stream)) {
    XELOGE("Could not restore processor!");
    return false;
  }
  if (!graphics_system_->Restore(&stream)) {
    XELOGE("Could not restore graphics system!");
    return false;
  }
  if (!audio_system_->Restore(&stream)) {
    XELOGE("Could not restore audio system!");
    return false;
  }
  if (!kernel_state_->Restore(&stream)) {
    XELOGE("Could not restore kernel state!");
    return false;
  }
  if (!memory_->Restore(&stream)) {
    XELOGE("Could not restore memory!");
    return false;
  }

  // Update the main thread.
  auto threads =
      kernel_state_->object_table()->GetObjectsByType<kernel::XThread>();
  for (auto thread : threads) {
    if (thread->main_thread()) {
      main_thread_ = thread;
      break;
    }
  }

  Resume();

  restore_fence_.Signal();
  restoring_ = false;

  return true;
}

const std::filesystem::path Emulator::GetNewDiscPath(
    std::string window_message) {
  std::filesystem::path path = "";

  auto file_picker = xe::ui::FilePicker::Create();
  file_picker->set_mode(ui::FilePicker::Mode::kOpen);
  file_picker->set_type(ui::FilePicker::Type::kFile);
  file_picker->set_multi_selection(false);
  file_picker->set_title(!window_message.empty() ? window_message
                                                 : "Select Content Package");
  file_picker->set_extensions({
      {"Supported Files", "*.iso;*.xex;*.xcp;*.*"},
      {"Disc Image (*.iso)", "*.iso"},
      {"Xbox Executable (*.xex)", "*.xex"},
      {"All Files (*.*)", "*.*"},
  });

  if (file_picker->Show()) {
    auto selected_files = file_picker->selected_files();
    if (!selected_files.empty()) {
      path = selected_files[0];
    }
  }
  return path;
}

bool Emulator::ExceptionCallbackThunk(Exception* ex, void* data) {
  return reinterpret_cast<Emulator*>(data)->ExceptionCallback(ex);
}

bool Emulator::ExceptionCallback(Exception* ex) {
  // Check to see if the exception occurred in guest code.
  auto code_cache = processor()->backend()->code_cache();
  auto code_base = code_cache->execute_base_address();
  auto code_end = code_base + code_cache->total_size();

  if (!processor()->is_debugger_attached() && debugging::IsDebuggerAttached()) {
    // If Xenia's debugger isn't attached but another one is, pass it to that
    // debugger.
    return false;
  } else if (processor()->is_debugger_attached()) {
    // Let the debugger handle this exception. It may decide to continue past
    // it (if it was a stepping breakpoint, etc).
    return processor()->OnUnhandledException(ex);
  }

  if (!(ex->pc() >= code_base && ex->pc() < code_end)) {
    // Didn't occur in guest code. Let it pass.
    return false;
  }

  auto current_thread = kernel::XThread::GetCurrentThread();
  assert_not_null(current_thread);

  auto guest_function = code_cache->LookupFunction(ex->pc());
  assert_not_null(guest_function);

  auto context = current_thread->thread_state()->context();
  auto memory = processor()->memory();
  auto guest_pc = guest_function->MapMachineCodeToGuestAddress(ex->pc());

  auto return_to_guest_lr = [&]() -> bool {
    const uint32_t lr = static_cast<uint32_t>(context->lr);
    for (auto* fn : processor()->FindFunctionsWithAddress(lr)) {
      if (fn && fn->is_guest()) {
        auto* caller_fn = static_cast<cpu::GuestFunction*>(fn);
        ex->set_resume_pc(caller_fn->MapGuestAddressToMachineCode(lr));
        return true;
      }
    }
    return false;
  };
  auto resume_after_hook_entry = [&]() -> bool {
    context->r[12] = context->lr;
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
        guest_pc + sizeof(uint32_t)));
    return true;
  };

  const bool nui_hook_fault =
      ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead;

  {
    const uint32_t getter =
        g_nui_skeleton_get_next_frame_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && getter && guest_pc == getter) {
      context->r[3] = HandleNuiSkeletonGetNextFrame(context, memory);
      if (return_to_guest_lr()) {
        return true;
      }

      return resume_after_hook_entry();
    }
  }

  {
    const uint32_t tracking_enable =
        g_nui_skeleton_tracking_enable_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && tracking_enable && guest_pc == tracking_enable) {
      context->r[3] = HandleNuiSkeletonTrackingEnable(context);
      if (return_to_guest_lr()) {
        return true;
      }
      return resume_after_hook_entry();
    }
  }

  {
    const uint32_t set_tracked =
        g_nui_skeleton_set_tracked_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && set_tracked && guest_pc == set_tracked) {
      context->r[3] = HandleNuiSkeletonSetTrackedSkeletons(context);
      if (return_to_guest_lr()) {
        return true;
      }
      return resume_after_hook_entry();
    }
  }

  {
    const uint32_t frame_end =
        g_nui_set_frame_end_event_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && frame_end && guest_pc == frame_end) {
      context->r[3] = HandleNuiSetFrameEndEvent(context);
      if (return_to_guest_lr()) {
        return true;
      }
      return resume_after_hook_entry();
    }
  }


  {
    uint32_t lock_rect_target = 0;
    if (nui_hook_fault &&
        FindNuiTextureRoute(guest_pc, g_nui_d3d_texture_lock_calls,
                            g_nui_d3d_texture_lock_targets,
                            &lock_rect_target)) {
      const uint32_t texture = static_cast<uint32_t>(context->r[3]);
      const bool handled = kernel::xam::LockNuiImageTextureToGuest(
          texture, static_cast<uint32_t>(context->r[4]),
          static_cast<uint32_t>(context->r[5]),
          static_cast<uint32_t>(context->r[6]),
          static_cast<uint32_t>(context->r[7]));
      if (handled) {
        context->lr = guest_pc + sizeof(uint32_t);
        ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
            guest_pc + sizeof(uint32_t)));
        return true;
      }

      // Forward non-NUI textures to the original direct branch target. The
      // target may not have been translated yet - FindFunctionsWithAddress only
      // reports what is already compiled - so resolve it, which compiles it on
      // demand. Returning false here instead used to surface as an unhandled
      // access violation on the patched call site, i.e. the title hanging.
      context->lr = guest_pc + sizeof(uint32_t);
      if (auto* fn = processor()->ResolveFunction(lock_rect_target)) {
        if (fn->is_guest()) {
          auto* target_fn = static_cast<cpu::GuestFunction*>(fn);
          ex->set_resume_pc(
              target_fn->MapGuestAddressToMachineCode(lock_rect_target));
          return true;
        }
      }
      XELOGE(
          "NUI D3DTexture_LockRect route {:08X}: cannot reach the original "
          "{:08X} (texture {:08X}); skipping the lock",
          guest_pc, lock_rect_target, texture);
      ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
          guest_pc + sizeof(uint32_t)));
      return true;
    }
  }

  {
    uint32_t unlock_rect_target = 0;
    if (nui_hook_fault &&
        FindNuiTextureRoute(guest_pc, g_nui_d3d_texture_unlock_calls,
                            g_nui_d3d_texture_unlock_targets,
                            &unlock_rect_target)) {
      const uint32_t texture = static_cast<uint32_t>(context->r[3]);
      if (kernel::xam::IsNuiImageTextureGuestAddress(texture)) {
        context->lr = guest_pc + sizeof(uint32_t);
        ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
            guest_pc + sizeof(uint32_t)));
        return true;
      }

      context->lr = guest_pc + sizeof(uint32_t);
      if (auto* fn = processor()->ResolveFunction(unlock_rect_target)) {
        if (fn->is_guest()) {
          auto* target_fn = static_cast<cpu::GuestFunction*>(fn);
          ex->set_resume_pc(
              target_fn->MapGuestAddressToMachineCode(unlock_rect_target));
          return true;
        }
      }
      XELOGE(
          "NUI D3DTexture_UnlockRect route {:08X}: cannot reach the original "
          "{:08X} (texture {:08X}); skipping the unlock",
          guest_pc, unlock_rect_target, texture);
      ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
          guest_pc + sizeof(uint32_t)));
      return true;
    }
  }

  {
    const uint32_t image_open =
        g_nui_image_stream_open_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && image_open && guest_pc == image_open) {
      context->r[3] = HandleNuiImageStreamOpen(context, memory);
      if (return_to_guest_lr()) {
        return true;
      }
      return resume_after_hook_entry();
    }
  }

  {
    const uint32_t image_get =
        g_nui_image_stream_get_next_frame_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && image_get && guest_pc == image_get) {
      context->r[3] = HandleNuiImageStreamGetNextFrame(context, memory);
      if (return_to_guest_lr()) {
        return true;
      }
      return resume_after_hook_entry();
    }
  }

  {
    const uint32_t image_release =
        g_nui_image_stream_release_frame_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && image_release && guest_pc == image_release) {
      context->r[3] = HandleNuiImageStreamReleaseFrame(context);
      if (return_to_guest_lr()) {
        return true;
      }
      return resume_after_hook_entry();
    }
  }

  {
    const uint32_t color_coords =
        g_nui_image_color_coords_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && color_coords && guest_pc == color_coords) {
      context->r[3] = HandleNuiImageColorCoords(context, memory);
      if (return_to_guest_lr()) {
        return true;
      }
      return resume_after_hook_entry();
    }
  }

  // Dump information into the log *before* pausing: Pause() is called from the
  // faulting guest thread and can block indefinitely (it waits on the graphics
  // system and the global critical region, either of which the faulting thread
  // may already be entangled with). If that happens the title just appears to
  // freeze and no diagnostic is ever written.

  std::string crash_msg;
  crash_msg.append("==== CRASH DUMP ====\n");
  crash_msg.append(fmt::format("Thread ID (Host: 0x{:08X} / Guest: 0x{:08X})\n",
                               current_thread->thread()->system_id(),
                               current_thread->thread_id()));
  crash_msg.append(
      fmt::format("Thread Handle: 0x{:08X}\n", current_thread->handle()));
  crash_msg.append(
      fmt::format("PC: 0x{:08X}\n",
                  guest_function->MapMachineCodeToGuestAddress(ex->pc())));
  if (ex->code() == Exception::Code::kAccessViolation) {
    const char* op_str = "unknown";
    if (ex->access_violation_operation() ==
        Exception::AccessViolationOperation::kRead) {
      op_str = "read";
    } else if (ex->access_violation_operation() ==
               Exception::AccessViolationOperation::kWrite) {
      op_str = "write";
    }
    crash_msg.append(fmt::format("Access Violation: {} at 0x{:016X}\n", op_str,
                                 ex->fault_address()));
  } else if (ex->code() == Exception::Code::kIllegalInstruction) {
    crash_msg.append("Illegal Instruction\n");
  }
  crash_msg.append("Registers:\n");
  for (int i = 0; i < 32; i++) {
    crash_msg.append(fmt::format(" r{:<3} = {:016X}\n", i, context->r[i]));
  }
  for (int i = 0; i < 32; i++) {
    crash_msg.append(fmt::format(" f{:<3} = {:016X} = (double){} = (float){}\n",
                                 i,
                                 *reinterpret_cast<uint64_t*>(&context->f[i]),
                                 context->f[i], *(float*)&context->f[i]));
  }
  for (int i = 0; i < 128; i++) {
    crash_msg.append(
        fmt::format(" v{:<3} = [0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}]\n", i,
                    context->v[i].u32[0], context->v[i].u32[1],
                    context->v[i].u32[2], context->v[i].u32[3]));
  }
  XELOGE("{}", crash_msg);

  // Within range. Pause the emulator and eat the exception.
  Pause();

  std::string crash_dlg = fmt::format(
      "The guest has crashed.\n\n"
      "Xenia has now paused itself.\n\n"
      "{}",
      crash_msg);
  // Display a dialog telling the user the guest has crashed.
  if (display_window_ && imgui_drawer_) {
    display_window_->app_context().CallInUIThreadSynchronous([this,
                                                              &crash_dlg]() {
      xe::ui::ImGuiDialog::ShowMessageBox(imgui_drawer_, "Uh-oh!", crash_dlg);
    });
  }

  // Now suspend ourself (we should be a guest thread).
  current_thread->Suspend(nullptr);

  // We should not arrive here!
  assert_always();
  return false;
}

void Emulator::WaitUntilExit() {
  while (true) {
    if (main_thread_) {
      xe::threading::Wait(main_thread_->thread(), false);
    }

    if (restoring_) {
      restore_fence_.Wait();
    } else {
      // Not restoring and the thread exited. We're finished.
      break;
    }
  }

  on_exit();
}

void Emulator::AddGameConfigLoadCallback(GameConfigLoadCallback* callback) {
  assert_not_null(callback);
  // Game config load callbacks handling is entirely in the UI thread.
  assert_true(!display_window_ ||
              display_window_->app_context().IsInUIThread());
  // Check if already added.
  if (std::find(game_config_load_callbacks_.cbegin(),
                game_config_load_callbacks_.cend(),
                callback) != game_config_load_callbacks_.cend()) {
    return;
  }
  game_config_load_callbacks_.push_back(callback);
}

void Emulator::RemoveGameConfigLoadCallback(GameConfigLoadCallback* callback) {
  assert_not_null(callback);
  // Game config load callbacks handling is entirely in the UI thread.
  assert_true(!display_window_ ||
              display_window_->app_context().IsInUIThread());
  auto it = std::find(game_config_load_callbacks_.cbegin(),
                      game_config_load_callbacks_.cend(), callback);
  if (it == game_config_load_callbacks_.cend()) {
    return;
  }
  if (game_config_load_callback_loop_next_index_ != SIZE_MAX) {
    // Actualize the next callback index after the erasure from the vector.
    size_t existing_index =
        size_t(std::distance(game_config_load_callbacks_.cbegin(), it));
    if (game_config_load_callback_loop_next_index_ > existing_index) {
      --game_config_load_callback_loop_next_index_;
    }
  }
  game_config_load_callbacks_.erase(it);
}

std::string Emulator::FindLaunchModule() {
  std::string path(fmt::format("{}\\", kDefaultGameSymbolicLink));

  auto xam = kernel_state()->GetKernelModule<kernel::xam::XamModule>("xam.xex");

  if (!xam->loader_data().launch_path.empty()) {
    std::string symbolic_link_path;
    if (kernel_state_->file_system()->FindSymbolicLink(kDefaultGameSymbolicLink,
                                                       symbolic_link_path)) {
      std::filesystem::path file_path = symbolic_link_path;
      // Remove previous symbolic links.
      // Some titles can provide root within specific directory.
      kernel_state_->file_system()->UnregisterSymbolicLink(
          kDefaultPartitionSymbolicLink);
      kernel_state_->file_system()->UnregisterSymbolicLink(
          kDefaultGameSymbolicLink);

      file_path /= std::filesystem::path(xam->loader_data().launch_path);

      kernel_state_->file_system()->RegisterSymbolicLink(
          kDefaultPartitionSymbolicLink,
          xe::path_to_utf8(file_path.parent_path()));
      kernel_state_->file_system()->RegisterSymbolicLink(
          kDefaultGameSymbolicLink, xe::path_to_utf8(file_path.parent_path()));

      return xe::path_to_utf8(file_path);
    }
  }

  if (!cvars::launch_module.empty()) {
    return path + cvars::launch_module;
  }

  return path + "default.xex";
}

static std::string format_version(xex2_version version) {
  // fmt::format doesn't like bit fields we use + to bypass it
  return fmt::format("{}.{}.{}.{}", +version.major, +version.minor,
                     +version.build, +version.qfe);
}

// Diagnostic sampler: periodically suspends every guest thread and logs the
// PPC call stack it was executing. A boot hang that shows no kernel calls at
// all is a busy-spin in guest code, and the only way to name the loop is to
// catch the guest PC while it spins. Gated behind guest_stack_sample_ms so it
// costs nothing when off.
static void StartGuestStackSampler(Emulator* emulator) {
  const int32_t interval_ms = cvars::guest_stack_sample_ms;
  if (interval_ms <= 0) {
    return;
  }
  std::thread([emulator, interval_ms]() {
    xe::threading::set_name("Guest Stack Sampler");
    auto* walker = emulator->processor()->stack_walker();
    if (!walker) {
      XELOGW("Guest stack sampler: no stack walker available");
      return;
    }
    const size_t max_frames =
        std::max(1, std::min(64, cvars::guest_stack_sample_depth));
    uint64_t host_pcs[64];
    cpu::StackFrame frames[64];
    for (;;) {
      xe::threading::Sleep(std::chrono::milliseconds(interval_ms));
      auto* kernel_state = emulator->kernel_state();
      if (!kernel_state) {
        continue;
      }
      auto threads =
          kernel_state->object_table()->GetObjectsByType<kernel::XThread>(
              kernel::XObject::Type::Thread);
      StringBuffer sb;
      sb.Append("Guest stack sample:");
      for (auto& thread : threads) {
        if (!thread || !thread->is_guest_thread() || !thread->thread()) {
          continue;
        }
        // The thread must be suspended for GetThreadContext to be meaningful.
        // Resolve only after resuming so a suspended thread can never be
        // holding a lock that ResolveStack needs.
        if (!thread->thread()->Suspend(nullptr)) {
          continue;
        }
        size_t count = walker->CaptureStackTrace(
            thread->thread()->native_handle(), host_pcs, 0, max_frames, nullptr,
            nullptr, nullptr);
        thread->thread()->Resume(nullptr);
        if (!count) {
          continue;
        }
        walker->ResolveStack(host_pcs, frames, count);
        sb.AppendFormat("\n  {:08X} {}:", thread->handle(),
                        thread->thread_name());
        for (size_t i = 0; i < count; ++i) {
          if (frames[i].type == cpu::StackFrame::Type::kGuest) {
            auto* function = frames[i].guest_symbol.function;
            sb.AppendFormat(
                "\n    guest pc={:08X} fn={:08X}", frames[i].guest_pc,
                function ? static_cast<uint32_t>(function->address()) : 0u);
          } else {
            sb.AppendFormat("\n    host  {}", frames[i].host_symbol.name);
          }
        }
      }
      XELOGI("{}", sb.to_string_view());
    }
  }).detach();
}

X_STATUS Emulator::CompleteLaunch(const std::filesystem::path& path,
                                  const std::string_view module_path) {
  // Making changes to the UI (setting the icon) and executing game config
  // load callbacks which expect to be called from the UI thread.
  // If not on UI thread, dispatch to it synchronously.
  if (!display_window_->app_context().IsInUIThread()) {
    X_STATUS result = X_STATUS_UNSUCCESSFUL;
    display_window_->app_context().CallInUIThreadSynchronous(
        [this, &path, &module_path, &result]() {
          result = CompleteLaunch(path, module_path);
        });
    return result;
  }

  // Setup NullDevices for raw HDD partition accesses
  // Cache/STFC code baked into games tries reading/writing to these
  // By using a NullDevice that just returns success to all IO requests it
  // should allow games to believe cache/raw disk was accessed successfully

  // NOTE: this should probably be moved to xenia_main.cc, but right now we
  // need to register the \Device\Harddisk0\ NullDevice _after_ the
  // \Device\Harddisk0\Partition1 HostPathDevice, otherwise requests to
  // Partition1 will go to this. Registering during CompleteLaunch allows us
  // to make sure any HostPathDevices are ready beforehand. (see comment above
  // cache:\ device registration for more info about why)
  auto null_paths = {std::string("\\Partition0"), std::string("\\Cache0"),
                     std::string("\\Cache1")};
  auto null_device =
      std::make_unique<vfs::NullDevice>("\\Device\\Harddisk0", null_paths);
  // Give the raw partitions a persistent backing store. The XAPI cache
  // filesystem statically linked into retail titles (CacheFileSystemFormat /
  // CacheFileSystemReady) formats \Cache0/\Cache1 with raw sector I/O and
  // validates its own structures by reading them back; with writes discarded
  // that validation always failed with STATUS_UNRECOGNIZED_VOLUME and titles
  // reported "no storage" for cache-backed features (Just Dance's Autodance
  // video buffer among them). Sparse-ish images (they only grow to the
  // high-water mark of what a title writes) under the cache root keep the
  // data across sessions.
  null_device->SetBackingRoot(cache_root_ / "harddisk0");
  if (null_device->Initialize()) {
    file_system_->RegisterDevice(std::move(null_device));
  }

  // Reset state.
  title_id_ = std::nullopt;
  title_name_ = "";
  title_version_ = "";
  display_window_->SetIcon(nullptr, 0);
  ResetNuiStaticInjectorState();

  // Allow xam to request module loads.
  auto xam = kernel_state()->GetKernelModule<kernel::xam::XamModule>("xam.xex");

  XELOGI("Loading module {}", module_path);
  auto module = kernel_state_->LoadUserModule(module_path);
  if (!module) {
    XELOGE("Failed to load user module {}", path);
    return X_STATUS_NOT_FOUND;
  }

  if (!module->is_executable()) {
    kernel_state_->UnloadUserModule(module, false);
    XELOGE("Failed to load user module {}", path);
    return X_STATUS_NOT_SUPPORTED;
  }

  X_RESULT result = kernel_state_->ApplyTitleUpdate(module);
  if (XFAILED(result)) {
    XELOGE("Failed to apply title update! Cannot run module {}", path);
    return result;
  }

  result = kernel_state_->FinishLoadingUserModule(module);
  if (XFAILED(result)) {
    XELOGE("Failed to initialize user module {}", path);
    return result;
  }
  // Grab the current title ID.
  xex2_opt_execution_info* info = nullptr;
  uint32_t workspace_address = 0;
  module->GetOptHeader(XEX_HEADER_EXECUTION_INFO, &info);

  kernel_state_->memory()
      ->LookupHeapByType(false, 0x1000)
      ->Alloc(module->workspace_size(), 0x1000,
              kMemoryAllocationReserve | kMemoryAllocationCommit,
              kMemoryProtectRead | kMemoryProtectWrite, false,
              &workspace_address);

  if (!info) {
    title_id_ = 0;
  } else {
    title_id_ = info->title_id;
    auto title_version = info->version();
    if (title_version.value != 0) {
      title_version_ = format_version(title_version);
    }
  }

  // Try and load the resource database (xex only).
  if (module->title_id()) {
    auto title_id = fmt::format("{:08X}", module->title_id());

    // Load the per-game configuration file and make sure updates are handled
    // by the callbacks.
    config::LoadGameConfig(title_id);
    assert_true(game_config_load_callback_loop_next_index_ == SIZE_MAX);
    game_config_load_callback_loop_next_index_ = 0;
    while (game_config_load_callback_loop_next_index_ <
           game_config_load_callbacks_.size()) {
      game_config_load_callbacks_[game_config_load_callback_loop_next_index_++]
          ->PostGameConfigLoad();
    }
    game_config_load_callback_loop_next_index_ = SIZE_MAX;

    const auto db = kernel_state_->module_xdbf(module);

    game_info_database_ =
        std::make_unique<kernel::util::GameInfoDatabase>(db.get());
    kernel_state_->xam_state()->LoadSpaInfo(db.get());

    kernel_state_->xam_state()->user_tracker()->AddTitleToPlayedList();

    if (game_info_database_->IsValid()) {
      title_name_ = game_info_database_->GetTitleName(static_cast<XLanguage>(
          kernel_state_->xconfig()->ReadSetting<uint32_t>(
              kernel::XCONFIG_USER_CATEGORY, kernel::XCONFIG_USER_LANGUAGE)));
      XELOGI("Title name: {}", title_name_);

      // Show achievments data
      tabulate::Table table;
      table.format().multi_byte_characters(true);
      table.add_row({"ID", "Title", "Description", "Type", "Gamerscore"});

      const std::vector<kernel::util::GameInfoDatabase::Achievement>
          achievement_list = game_info_database_->GetAchievements();
      for (const kernel::util::GameInfoDatabase::Achievement& entry :
           achievement_list) {
        const std::string type = GetAchievementTypeName(
            kernel::xam::GetAchievementType(entry.flags));

        table.add_row({fmt::format("{}", entry.id), entry.label,
                       entry.description, type,
                       fmt::format("{}", entry.gamerscore)});
      }
      XELOGI("\n-------------------- ACHIEVEMENTS --------------------\n{}",
             table.str());

      const std::vector<kernel::util::GameInfoDatabase::Property>
          properties_list = game_info_database_->GetProperties();

      // 4D5307DC SPA contains a lot of properties, limit properties to log.
      const auto properties_list_limit =
          properties_list | std::views::take(150);

      table = tabulate::Table();
      table.format().multi_byte_characters(true);
      table.add_row({"ID", "Name", "Matchmaking", "Data Size"});

      for (const kernel::util::GameInfoDatabase::Property& entry :
           properties_list_limit) {
        std::string label =
            string_util::remove_eol(string_util::trim(entry.description));

        table.add_row({fmt::format("{:08X}", entry.id), label,
                       entry.is_matchmaking ? "True" : "False",
                       fmt::format("{}", entry.data_size)});
      }

      std::string properties_totals;

      if (properties_list.size() > properties_list_limit.size()) {
        properties_totals =
            fmt::format("\nProperties: {}/{}", properties_list_limit.size(),
                        properties_list.size());
      }

      XELOGI("\n-------------------- PROPERTIES --------------------{}\n{}",
             properties_totals.c_str(), table.str());

      const std::vector<kernel::util::GameInfoDatabase::Context> contexts_list =
          game_info_database_->GetContexts();

      table = tabulate::Table();
      table.format().multi_byte_characters(true);
      table.add_row(
          {"ID", "Name", "Matchmaking", "Default Value", "Max Value"});

      for (const kernel::util::GameInfoDatabase::Context& entry :
           contexts_list) {
        std::string label =
            string_util::remove_eol(string_util::trim(entry.description));

        table.add_row({fmt::format("{:08X}", entry.id), label,
                       entry.is_matchmaking ? "True" : "False",
                       fmt::format("{}", entry.default_value),
                       fmt::format("{}", entry.max_value)});
      }
      XELOGI("\n-------------------- CONTEXTS --------------------\n{}",
             table.str());

      const std::vector<kernel::util::GameInfoDatabase::StatsView> stats_views =
          game_info_database_->GetStatsViews();

      // 4D5307EA SPA contains a lot of stats, limit views to log.
      const auto stats_views_limit = stats_views | std::views::take(100);

      table = tabulate::Table();
      table.format().multi_byte_characters(true);
      table.add_row({"ID", "View Type", "Name", "Skilled", "Arbitrated",
                     "Hidden", "Team View", "Online Only"});

      for (const kernel::util::GameInfoDatabase::StatsView& entry :
           stats_views_limit) {
        const std::string name =
            string_util::remove_eol(string_util::trim(entry.view.name));

        const std::string view_type =
            kernel::xam::GetViewTypeName(entry.view.view_type);

        table.add_row({fmt::format("{:08X}", entry.view.id), view_type, name,
                       entry.view.skilled ? "True" : "False",
                       entry.view.arbitrated ? "True" : "False",
                       entry.view.hidden ? "True" : "False",
                       entry.view.team_view ? "True" : "False",
                       entry.view.online_only ? "True" : "False"});
      }

      std::string stats_view_totals;

      if (stats_views.size() > stats_views_limit.size()) {
        stats_view_totals = fmt::format(
            "\nViews: {}/{}", stats_views_limit.size(), stats_views.size());
      }
      XELOGI("\n-------------------- STATS VIEWS --------------------{}\n{}",
             stats_view_totals.c_str(), table.str());

      const std::vector<kernel::util::GameInfoDatabase::PresenceMode>
          presence_modes = game_info_database_->GetPresenceModes();

      table = tabulate::Table();
      table.format().multi_byte_characters(true);
      table.add_row({"Context Value", "Contexts Count", "Properties Count"});

      for (const kernel::util::GameInfoDatabase::PresenceMode& entry :
           presence_modes) {
        table.add_row(
            {fmt::format("{}", entry.context_value),
             fmt::format("{}", entry.property_bag.contexts.size()),
             fmt::format("{}", entry.property_bag.properties.size())});
      }
      XELOGI("\n-------------------- PRESENCE MODES --------------------\n{}",
             table.str());

      auto icon_block = game_info_database_->GetIcon();
      if (!icon_block.empty()) {
        display_window_->SetIcon(icon_block.data(), icon_block.size());
      }
    }
  }

  // Initialize shader storage asynchronously - pipeline compilation happens in
  // background while the game goes through its normal startup (loading screens,
  // intro videos, etc.). With async_shader_compilation enabled, draws are
  // skipped until pipelines are ready, so this is safe. By the time actual
  // gameplay starts, most cached pipelines should be compiled.
  if (graphics_system_) {
    on_shader_storage_initialization(true);
    graphics_system_->InitializeShaderStorage(
        cache_root_, title_id_.value(), false,
        [this]() { on_shader_storage_initialization(false); });
  }

  auto main_thread = kernel_state_->LaunchModule(module);
  if (!main_thread) {
    return X_STATUS_UNSUCCESSFUL;
  }
  main_thread_ = main_thread;
  on_launch(title_id_.value(), title_name_);

  // Plugins must be loaded after calling LaunchModule() and
  // FinishLoadingUserModule() which will apply TUs and patching to the main
  // xex.
  if (cvars::allow_plugins) {
    if (plugin_loader_->IsAnyPluginForTitleAvailable(title_id_.value(),
                                                     module->hash().value())) {
      plugin_loader_->LoadTitlePlugins(title_id_.value(),
                                       module->hash().value());
    }
  }

  // Resume the main thread now.
  // If the debugger has requested a suspend this will just decrement the
  // suspend count without resuming it until the debugger wants.
  main_thread_->Resume();

  StartGuestStackSampler(this);

  return X_STATUS_SUCCESS;
}

}  // namespace xe
