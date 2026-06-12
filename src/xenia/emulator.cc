/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2023 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <algorithm>
#include <atomic>
#include <array>
#include <cstring>
#include <ranges>

#include "xenia/emulator.h"

#include "config.h"
#include "third_party/fmt/include/fmt/format.h"
#include "third_party/tabulate/single_include/tabulate/tabulate.hpp"
#include "third_party/zarchive/include/zarchive/zarchivecommon.h"
#include "third_party/zarchive/include/zarchive/zarchivewriter.h"
#include "third_party/zarchive/src/sha_256.h"
#include "xenia/apu/audio_system.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_stream.h"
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
#include "xenia/cpu/cpu_flags.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/gpu/command_processor.h"
#include "xenia/gpu/graphics_system.h"
#include "xenia/hid/input_driver.h"
#include "xenia/hid/input_system.h"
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

DECLARE_bool(allow_plugins);

DEFINE_int32(priority_class, 0,
             "Forces Xenia to use different process priority than default one. "
             "It might affect performance and cause unexpected bugs. Possible "
             "values: 0 - Normal, 1 - Above normal, 2 - High",
             "General");

namespace xe {
using namespace xe::literals;

namespace kernel {
namespace xam {
uint32_t GetEngagedNuiTrackingId();
uint32_t GetNuiTrackedSkeletonCount();
uint32_t GetNuiInjectionState();
// Blocks for a host-tracked skeleton (used by the JD2019 scoring-recovery hook).
uint32_t WaitForNuiTrackedSkeleton(uint32_t timeout_ms);
// Published guest depth buffers for the JD2019 depth-refine / depth-getter hooks.
uint32_t GetNuiDepthGuestAddress();
uint32_t GetNuiDepth384GuestAddress();
uint32_t GetNuiMini128GuestAddress();
bool WriteNuiSkeletonFrameToGuest(uint32_t frame_ptr);
bool WriteNuiSkeletonFrameToGuest(uint32_t frame_ptr, uint32_t wait_ms);
void SetNuiSkeletonFrameEvent(uint32_t event_handle);
void ResetNuiSkeletonFrameEvent();
void SetNuiImageFrameEvent(uint32_t event_handle);
void ResetNuiImageFrameEvent();
void SetNuiColorFrameEvent(uint32_t event_handle);
void ResetNuiColorFrameEvent();
uint32_t GetNuiImageFrameNodeGuestAddress();
uint32_t GetNuiImageFrameNodeRawAddress();
uint32_t GetNuiMiniDepthImageFrameNodeGuestAddress();
uint32_t GetNuiMiniDepthImageFrameNodeRawAddress();
uint32_t GetNuiDepthColorSpaceImageFrameNodeGuestAddress(uint32_t image_type);
uint32_t GetNuiDepthColorSpaceImageFrameNodeRawAddress();
uint32_t GetNuiColorImageFrameNodeGuestAddress();
uint32_t GetNuiColorImageFrameNodeRawAddress();
bool IsNuiImageTextureGuestAddress(uint32_t texture);
bool LockNuiImageTextureToGuest(uint32_t texture, uint32_t level,
                                uint32_t locked_rect, uint32_t rect,
                                uint32_t flags);
}  // namespace xam
}  // namespace kernel

namespace {
constexpr uint32_t kNuiFaultingLoadWord = 0x80000000u;
constexpr uint32_t kNuiFrameNoData = 0x83010001u;
constexpr uint32_t kNuiEmulatedDepthStreamHandle = 0xD0010001u;
constexpr uint32_t kNuiEmulatedColorStreamHandle = 0xD0010002u;
constexpr uint32_t kNuiEmulatedMiniDepthStreamHandle = 0xD0010003u;
constexpr uint32_t kNuiEmulatedDepthColorSpaceStreamHandle = 0xD0010004u;

// Just Dance 2019 KinectAdapter_x360 device-presence gate (title-specific).
// Universal skeleton delivery (the injector below) already hands JD2019's own
// adapter a tracked NUI_SKELETON_FRAME, but the engine reads its connected-Kinect
// count from an internal field device[0x1660] that it only sets to 1 once a
// skeleton read returns S_OK - while refusing to read a skeleton until the count
// is non-zero (a chicken-and-egg wall). These three leaf device methods are
// hooked only to report device-present / tracked / slot-0 when the host sensor
// has a body, so the engine starts consuming the frames its own adapter then
// populates. No skeleton joint data is written here - that stays universal.
// Addresses are specific to the JD2019 build, hence the title gate below.
constexpr uint32_t kJd2019GetSlotIndexFromDeviceId = 0x8279AAD0u;
constexpr uint32_t kJd2019IsDeviceTracked = 0x8279AB00u;
constexpr uint32_t kJd2019GetDeviceCount = 0x8269ED00u;
constexpr uint32_t kJd2019GetSlotIndexResumePc = 0x8279AAF4u;
constexpr uint32_t kJd2019IsDeviceTrackedResumePc = 0x8279AB24u;
constexpr uint32_t kJd2019GetDeviceCountResumePc = 0x8269ED04u;
constexpr uint32_t kJd2019NuiDeviceTableSlot = 0x82FDB6B8u;
constexpr uint32_t kJd2019NuiDeviceTableTracked = 0x82FDB6C0u;
constexpr uint32_t kJd2019NuiDeviceTableStride = 768u;
constexpr uint32_t kJd2019DeviceCountFieldOffset = 0x1660u;

// NuiInitialize internal step gates (diagnostic + faithful re-implementation of
// the patched-out instruction). These log each init step's HRESULT so a run
// shows exactly which step bails (returns negative) before the title decompresses
// its NUI databases (the missing LDIDecompress). The init only proceeds if
// step1/2/3 all return >= 0.
constexpr uint32_t kJd2019NuiInitStep2Ret = 0x82B4C248u;  // mr r26,r3 (step2)
constexpr uint32_t kJd2019NuiInitStep3Ret = 0x82B4C264u;  // mr r26,r3 (step3)
constexpr uint32_t kJd2019NuiInitR26Check = 0x82B4C238u;  // blt 0x82B4C4FC
constexpr uint32_t kJd2019NuiInitR26CheckTaken = 0x82B4C4FCu;  // error exit
constexpr uint32_t kJd2019NuiInitR26CheckFall = 0x82B4C23Cu;   // continue
constexpr uint32_t kJd2019NuiInitR21Gate = 0x82B4C240u;        // beq 0x82B4C278
constexpr uint32_t kJd2019NuiInitR21GateTaken = 0x82B4C278u;   // skip step2/3
constexpr uint32_t kJd2019NuiInitR21GateFall = 0x82B4C244u;    // run step2

// --- JD2019 GPU/silhouette/camera/adapter/depth/engage instrumentation -------
// Ported verbatim (addresses + semantics) from the working fork. These drive the
// hand-cursor, depth-refinement, silhouette and camera-init paths. See the
// matching ExceptionCallback handlers below for the per-address behaviour.

// Engagement getter 0x8269F0F0 (per-bone hand-cursor / intent-to-play). Patch the
// instruction after the prologue (`mr r3,r5`); emulate it and run normally.
constexpr uint32_t kJd2019EngagePatch = 0x8269F104u;
constexpr uint32_t kJd2019EngageReplaceResume = 0x8269F184u;  // mr r3,r31; epilog
constexpr uint32_t kJd2019EngageNormalResume = 0x8269F108u;   // next instruction

// Adapter per-frame cursor-basis force (updater 0x82D6DAE0). r28 = device after
// `mr r28,r3`; force device+0x120 and device+0x3190 to a valid mirror quaternion
// so the basis can't decay to a NaN matrix. Patched instr is `li r23,673`.
constexpr uint32_t kJd2019AdapterBasisForce = 0x82D6DB04u;   // li r23,673
constexpr uint32_t kJd2019AdapterBasisResume = 0x82D6DB08u;  // next instruction

// Depth-image hand-refinement consumer entry (0x826B6548 = `std r31,-8(r1)`). At
// entry r4 = the 320x240 depth buffer (null in Xenia); inject our guest depth.
constexpr uint32_t kJd2019DepthRefineEntry = 0x826B6548u;
constexpr uint32_t kJd2019DepthRefineEntryInstr = 0xFBE1FFF8u;  // std r31,-8(r1)
constexpr uint32_t kJd2019DepthRefineResume = 0x826B654Cu;      // entry + 4

// Depth-buffer getter wrapper 0x8270E448: at 0x8270E480 `lwz r3,84(r1)` reads the
// 320x240 buffer (return value). Emulate the load; optionally hand back depth.
constexpr uint32_t kJd2019DepthGetterRead = 0x8270E480u;    // lwz r3,84(r1)
constexpr uint32_t kJd2019DepthGetterResume = 0x8270E484u;  // next instruction

// Silhouette TextureDyn cache: registerBuffer 0x826B91C0 / getBufferStatus
// 0x826B8C28. Cache base = device + 0x32D0 + slot*16. Both begin `mflr r12`.
constexpr uint32_t kJd2019BufRegister = 0x826B91C0u;
constexpr uint32_t kJd2019BufStatus = 0x826B8C28u;
constexpr uint32_t kJd2019BufCacheBase = 0x32D0u;  // device + this + slot*16
// Instruction after `bl 0x82B439B8` inside registerBuffer; r3 = creator HRESULT.
constexpr uint32_t kJd2019BufCreatorRet = 0x826B9264u;  // lis r9,0x8000
constexpr uint32_t kJd2019GfxGlobalA = 0x82FE318Cu;  // ->0x8007048F gate
constexpr uint32_t kJd2019GfxGlobalB = 0x82FE5A98u;  // ->0x83010005 gate
constexpr uint32_t kJd2019GfxGlobalC = 0x82FF1C84u;  // ->0x83010005 gate

// Silhouette RENDER fn (KinectAdapter, 0x82D6DE20). Read-only gate probe.
constexpr uint32_t kJd2019SilhouetteRender = 0x82D6DE20u;

// gfxC committer 0x82B521F0 (r3=gfxC, r4=device+0x100 skeleton frame). Probe.
constexpr uint32_t kJd2019Committer = 0x82B521F0u;

// texCreate 0x82B4FFE8: `stw r3,0x28(r31)` at 0x82B501DC stores the silhouette
// TextureDyn handle. Probe + emulate the store.
constexpr uint32_t kJd2019TexDynStore = 0x82B501DCu;

// Texture-handle RESOLVER 0x82B4EF10(r3=base, r4=req). Probe the pool handles;
// force the per-entry ready flag so the real pool handle is returned.
constexpr uint32_t kJd2019TexResolve = 0x82B4EF10u;

// Silhouette gate FORCE: the creator's gfxA read `lwz r10,0x7C(r11)` at
// 0x82B439DC (r11=0x82FE3110). Emulate + floor non-zero to pass the gate.
constexpr uint32_t kJd2019CreatorGfxARead = 0x82B439DCu;  // lwz r10,0x7C(r11)

// Camera-init gate in the guest NUI init (0x82B4C044): `blt cr6,0x82B4C56C` at
// 0x82B4C544 skips nuiGfxInit when r26 < 0. Re-implement + force fall-through.
constexpr uint32_t kJd2019NuiInitCamGate = 0x82B4C544u;       // blt cr6,..56C
constexpr uint32_t kJd2019NuiInitCamGateRun = 0x82B4C548u;    // fall: run nuiGfxInit
constexpr uint32_t kJd2019NuiInitCamGateSkip = 0x82B4C56Cu;   // taken: skip

// Inside nuiGfxInit (0x82B49258): `lwz r10,-0x6AE4(r11)` (r11=0x82FC0000) loads
// the first call target. Emulate + log to confirm nuiGfxInit ran.
constexpr uint32_t kJd2019NuiGfxFirstCallLoad = 0x82B49280u;  // lwz r10,-6AE4(r11)

// nuiGfxInit device-count read 0x82B4929C (`lwz r11,0x54(r1)`). Trace only.
constexpr uint32_t kJd2019NuiGfxCountRead = 0x82B4929Cu;     // lwz r11,0x54(r1)
constexpr uint32_t kJd2019NuiGfxCountForce = 4u;
// Camera producer thread (NuipThreadRoutine 0x82B4B3A8) calls nuiGfxInit(arg=1)
// at 0x82B4B410; trace the `li r3,1` at 0x82B4B40C.
constexpr uint32_t kJd2019CamThreadGfxInit = 0x82B4B40Cu;    // li r3,1
// After the dispatcher's KeWaitForMultipleObjects: `slwi r11,r3,2` at 0x82B4B590.
constexpr uint32_t kJd2019CamWaitRet = 0x82B4B590u;          // slwi r11,r3,2
// nuiGfxInit full body: `blt cr6,0x82B494C4` at 0x82B494A0 after the camera depth
// GPU resource create (`bl 0x82B45D70`, r3=2). Re-implement the branch + log.
constexpr uint32_t kJd2019NuiGfxResCreateChk = 0x82B494A0u;  // blt cr6,0x82B494C4
constexpr uint32_t kJd2019NuiGfxResCreateOk = 0x82B494A4u;   // continue
constexpr uint32_t kJd2019NuiGfxResCreateBail = 0x82B494C4u; // bail

// nuiGfxInit full-body bail probes: the 4 branches that abort camera init before
// the depth-resource create. reg/eq_zero/bail/fall:
struct Jd2019BailProbe {
  uint32_t pc;
  uint8_t reg;        // context->r[] index holding the tested value
  bool bail_if_zero;  // true: bail when reg==0 (beq); false: bail when (int32)reg<0 (blt)
  uint32_t bail_pc;
  uint32_t fall_pc;
  const char* name;
};
constexpr Jd2019BailProbe kJd2019BailProbes[] = {
    {0x82B49310u, 29, false, 0x82B494D4u, 0x82B49314u, "subinit1@0x82B45798"},
    {0x82B4931Cu, 3, false, 0x82B494D4u, 0x82B49320u, "subinit2@0x82B49118"},
    {0x82B49340u, 3, false, 0x82B494C4u, 0x82B49344u, "subinit3@0x82B45658"},
    {0x82B4934Cu, 11, true, 0x82B494C4u, 0x82B49350u, "gate[0x82FE3110+0x450]"},
};
constexpr size_t kJd2019BailProbeCount =
    sizeof(kJd2019BailProbes) / sizeof(kJd2019BailProbes[0]);

// NuiImageStreamOpen feature gate at 0x82B402BC (NOT installed; kept for ref).
constexpr uint32_t kJd2019ImgOpenFeatGate = 0x82B402BCu;     // bne cr6,0x82B402D0
constexpr uint32_t kJd2019ImgOpenFeatPass = 0x82B402D0u;     // proceed
constexpr uint32_t kJd2019ImgOpenFeatFail = 0x82B402C0u;     // return error
constexpr uint32_t kJd2019NuiFeatureMask = 0x82FE3110u;      // [+0]=feature bits

// Recognition-path KinectAdapter_x360 device methods we TRACE (log on entry, then
// run normally). All begin with `mfspr r12,lr` (or a lis); emulate + resume at +4.
struct Jd2019TraceMethod {
  uint32_t address;
  const char* name;
  // Original first instruction, emulated on the fault before resuming at +4.
  // Supported: mfspr r12,lr (0x7D8802A6) and addis/lis rD,rA,imm (opcode 15).
  uint32_t first_instr;
};
constexpr Jd2019TraceMethod kJd2019TraceMethods[] = {
    {0x8269EC00u, "getConnectedCount", 0x7D8802A6u},
    {0x82B4AA70u, "nuiInit_firstCall", 0x7D8802A6u},   // 0x82B4BFF4
    {0x82B4B3A8u, "NUISP_thread_entry", 0x7D8802A6u},  // ExCreateThread spawns
    {0x82B47008u, "nuiInit_A", 0x7D8802A6u},           // 0x82B4C0B0
    {0x82B8C970u, "nuiInitStep1", 0x7D8802A6u},        // 0x82B4C204
    {0x82B3F8C0u, "skelCand_82B3F8C0", 0x3FA08301u},   // lis r29,0x8301
    {0x82B46E04u, "skelCand_82B46E04", 0x3D608301u},   // lis r11,0x8301
    {0x82BC3E48u, "skelCand_82BC3E48", 0x3D608301u},   // lis r11,0x8301
    {0x82BC4E08u, "skelCand_82BC4E08", 0x3D408301u},   // lis r10,0x8301
    {0x82C1C7F8u, "skelCand_82C1C7F8", 0x3D608301u},   // lis r11,0x8301
    {0x82B45900u, "camPollBegin", 0x7D8802A6u},
    {0x82B49590u, "depthFetch_1004", 0x7D8802A6u},
    {0x82B45BC8u, "camProcFinish", 0x7D8802A6u},
};
constexpr size_t kJd2019TraceMethodCount =
    sizeof(kJd2019TraceMethods) / sizeof(kJd2019TraceMethods[0]);

bool IsJustDance2019TitleId(uint32_t title_id) {
  switch (title_id) {
    case 0x555308D9:
    case 0x555308D7:
    case 0x555308D5:
    case 0x555308CD:
    case 0x555308C1:
    case 0x55530888:
    case 0x555308B5:
    case 0x555308D3:
      return true;
    default:
      return false;
  }
}

std::atomic<bool> g_jd2019_nui_probes_installed{false};

std::atomic<uint32_t> g_nui_skeleton_get_next_frame_hook{0};
std::atomic<uint32_t> g_nui_skeleton_tracking_enable_hook{0};
std::atomic<uint32_t> g_nui_image_stream_open_hook{0};
std::atomic<uint32_t> g_nui_image_stream_get_next_frame_hook{0};
std::atomic<uint32_t> g_nui_image_stream_release_frame_hook{0};
constexpr size_t kNuiTextureRouteCapacity = 8;
std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>
    g_nui_d3d_texture_lock_calls{};
std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>
    g_nui_d3d_texture_lock_targets{};
std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>
    g_nui_d3d_texture_unlock_calls{};
std::array<std::atomic<uint32_t>, kNuiTextureRouteCapacity>
    g_nui_d3d_texture_unlock_targets{};

bool NuiScanRangeReadable(Memory* memory, uint32_t address, uint32_t size) {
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

// Locates NuiSkeletonGetNextFrame inside the statically-linked nuiapi.lib of any
// title, independent of XDK version. Older titles (e.g. Dance Central 2010) were
// built with a different XDK than newer ones, so the compiled stack-frame size
// and prologue layout shift and a fixed-offset byte signature fails to match.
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
uint32_t FindNuiSkeletonGetNextFrame(Memory* memory) {
  static const uint8_t kAnchor[8] = {0x3C, 0x60, 0x80, 0x07,
                                     0x60, 0x63, 0x00, 0x57};
  constexpr uint32_t kMflrR12 = 0x7D8802A6u;
  constexpr uint32_t kScanBase = 0x82000000u;
  constexpr uint32_t kScanEnd = 0x83000000u;
  for (uint32_t page = kScanBase; page < kScanEnd; page += 0x1000u) {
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
      // E_INVALIDARG, so the prologue match above is not enough on its own (e.g.
      // Dance Central 2010 has two such functions immediately before the real
      // getter). Confirm this is really NuiSkeletonGetNextFrame by the unique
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
uint32_t FindNuiSkeletonTrackingEnable(Memory* memory) {
  static const uint8_t kAnchor[8] = {0x3C, 0x60, 0x83, 0x01,
                                     0x60, 0x63, 0x00, 0x05};
  static const uint8_t kInvalidArg[8] = {0x3C, 0x60, 0x80, 0x07,
                                         0x60, 0x63, 0x00, 0x57};
  constexpr uint32_t kMflrR12 = 0x7D8802A6u;
  constexpr uint32_t kScanBase = 0x82000000u;
  constexpr uint32_t kScanEnd = 0x83000000u;
  for (uint32_t page = kScanBase; page < kScanEnd; page += 0x1000u) {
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

bool FindNuiImageStreamLayout(Memory* memory, uint32_t skeleton_getter,
                              uint32_t* open_out, uint32_t* get_out,
                              uint32_t* release_out) {
  if (!memory || !skeleton_getter || !open_out || !get_out || !release_out) {
    return false;
  }

  struct NuiImageLayout {
    int32_t open_offset;
    int32_t get_offset;
    int32_t release_offset;
  };
  // Known Xbox 360 SDK nuiapi.lib layouts, anchored from the signature-matched
  // NuiSkeletonGetNextFrame entry. Every candidate is validated by the expected
  // PPC function entry before use, so this remains independent of title IDs and
  // absolute addresses.
  static constexpr NuiImageLayout kLayouts[] = {
      {0x00010450, 0x0000F8B0, 0x0000FBD8},
      {-0x00002680, -0x000032C0, -0x00002F98},
      // Dance Central 3 (debug) / same nuiapi.lib build as JD2019. Anchored from
      // NuiSkeletonGetNextFrame @ 829C2790 -> Open 829C9330, Get 829C86F0,
      // Release 829C8A18. Without this the image-stream hooks aren't installed,
      // so the color/depth NUI frame events are never signaled and the title
      // freezes waiting on the camera stream (even with no body tracked).
      {0x00006BA0, 0x00005F60, 0x00006288},
  };
  for (const auto& layout : kLayouts) {
    const uint32_t open = skeleton_getter + layout.open_offset;
    const uint32_t get = skeleton_getter + layout.get_offset;
    const uint32_t release = skeleton_getter + layout.release_offset;
    if (!NuiLooksLikeFunctionEntry(memory, open) ||
        !NuiLooksLikeFunctionEntry(memory, get) ||
        !NuiLooksLikeFunctionEntry(memory, release)) {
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
  return false;
}

bool PatchNuiHookEntry(Memory* memory, uint32_t entry, const char* what) {
  auto* heap = memory->LookupHeap(entry);
  if (!heap) {
    return false;
  }
  const uint32_t page_size = heap->page_size();
  const uint32_t page = entry & ~(page_size - 1);
  if (!heap->Protect(page, page_size,
                     kMemoryProtectRead | kMemoryProtectWrite)) {
    XELOGW("NUI {}: cannot make {:08X} writable; skipped", what, entry);
    return false;
  }
  auto* code = memory->TranslateVirtual<uint8_t*>(entry);
  const uint32_t original = xe::load_and_swap<uint32_t>(code);
  if (original != 0x7D8802A6u) {
    heap->Protect(page, page_size, kMemoryProtectRead);
    XELOGW("NUI {}: unexpected first instr {:08X} @ {:08X}; skipped", what,
           original, entry);
    return false;
  }
  xe::store_and_swap<uint32_t>(code, kNuiFaultingLoadWord);
  heap->Protect(page, page_size, kMemoryProtectRead);
  XELOGW("NUI {} installed @ {:08X}", what, entry);
  return true;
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

void FindAndPatchNuiD3DTextureRoutes(Memory* memory, uint32_t consumer) {
  // Match Xbox 360 SDK texture calls prepared from
  // NUI_IMAGE_FRAME::pFrameTexture at offset 0x14. A prepared r5 identifies
  // LockRect; level=0 without r5 identifies UnlockRect.
  constexpr uint32_t kLwzR3FrameTextureMask = 0xFFE0FFFFu;
  constexpr uint32_t kLwzR3FrameTexture = 0x80600014u;
  constexpr uint32_t kLiR4Zero = 0x38800000u;
  constexpr uint32_t kSetR5Mask = 0xFFE00000u;
  constexpr uint32_t kAddiR5 = 0x38A00000u;
  size_t lock_count = 0;
  size_t unlock_count = 0;
  for (uint32_t i = 1; i < 256; ++i) {
    const uint32_t call_address = consumer + i * sizeof(uint32_t);
    const auto* call_p = memory->TranslateVirtual<const uint8_t*>(call_address);
    if (!call_p) {
      break;
    }
    const uint32_t target = NuiDirectBranchTarget(
        call_address, xe::load_and_swap<uint32_t>(call_p));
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
    if (count >= kNuiTextureRouteCapacity) {
      continue;
    }
    const char* what = sets_locked_rect ? "static D3DTexture_LockRect call"
                                        : "static D3DTexture_UnlockRect call";
    if (PatchNuiCallSite(memory, call_address, target, what)) {
      targets[count].store(target, std::memory_order_relaxed);
      calls[count].store(call_address, std::memory_order_relaxed);
      ++count;
    }
  }
  XELOGI("NUI texture routes installed: lock={} unlock={}", lock_count,
         unlock_count);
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

void InstallNuiSkeletonInjector(Memory* memory) {
  if (!memory ||
      g_nui_skeleton_get_next_frame_hook.load(std::memory_order_relaxed)) {
    return;
  }
  const uint32_t getter = FindNuiSkeletonGetNextFrame(memory);
  if (!getter) {
    XELOGW("NUI skeleton injector: NuiSkeletonGetNextFrame signature not found");
    return;
  }
  if (PatchNuiHookEntry(memory, getter, "skeleton injector")) {
    g_nui_skeleton_get_next_frame_hook.store(getter,
                                             std::memory_order_relaxed);
  }

  uint32_t image_open = 0;
  uint32_t image_get = 0;
  uint32_t image_release = 0;
  if (FindNuiImageStreamLayout(memory, getter, &image_open, &image_get,
                               &image_release)) {
    if (PatchNuiHookEntry(memory, image_open,
                          "image stream open (NuiImageStreamOpen)")) {
      g_nui_image_stream_open_hook.store(image_open,
                                         std::memory_order_relaxed);
    }
    if (PatchNuiHookEntry(memory, image_get,
                          "image stream getter (NuiImageStreamGetNextFrame)")) {
      g_nui_image_stream_get_next_frame_hook.store(
          image_get, std::memory_order_relaxed);
    }
    if (PatchNuiHookEntry(memory, image_release,
                          "image stream release (NuiImageStreamReleaseFrame)")) {
      g_nui_image_stream_release_frame_hook.store(
          image_release, std::memory_order_relaxed);
    }
  } else {
    XELOGW("NUI image stream injector: SDK layout not found");
  }

  const uint32_t tracking_enable = FindNuiSkeletonTrackingEnable(memory);
  if (!tracking_enable) {
    XELOGW(
        "NUI skeleton injector: NuiSkeletonTrackingEnable signature not found "
        "(event-driven titles may fall back to the getter's wait timeout)");
  } else if (PatchNuiHookEntry(memory, tracking_enable,
                               "skeleton event capture")) {
    g_nui_skeleton_tracking_enable_hook.store(tracking_enable,
                                              std::memory_order_relaxed);
  }
}

// Patches the first instruction of JD2019's three KinectAdapter_x360 device
// leaf-methods with a faulting load. The guest-exception handler reproduces each
// method's real result, then reports device-present/tracked/slot-0 while the host
// sensor has a body (see the constants block above). Only called for JD2019.
void InstallJustDance2019NuiProbes(Memory* memory) {
  if (!memory || g_jd2019_nui_probes_installed.exchange(
                     true, std::memory_order_relaxed)) {
    return;
  }
  auto patch_faulting_load = [memory](uint32_t address, const char* kind) {
    auto* heap = memory->LookupHeap(address);
    if (!heap) {
      XELOGW("JD2019 NUI {}: no heap for {:08X}; skipped", kind, address);
      return;
    }
    const uint32_t page_size = heap->page_size();
    const uint32_t page = address & ~(page_size - 1);
    if (!heap->Protect(page, page_size,
                       kMemoryProtectRead | kMemoryProtectWrite)) {
      XELOGW("JD2019 NUI {}: cannot make {:08X} writable; skipped", kind,
             address);
      return;
    }
    auto* code = memory->TranslateVirtual<uint8_t*>(address);
    const uint32_t original = xe::load_and_swap<uint32_t>(code);
    xe::store_and_swap<uint32_t>(code, kNuiFaultingLoadWord);
    heap->Protect(page, page_size, kMemoryProtectRead);
    XELOGW("JD2019 NUI {} installed at {:08X} (original instruction {:08X})",
           kind, address, original);
  };
  patch_faulting_load(kJd2019GetSlotIndexFromDeviceId,
                      "getSlotIndexFromDeviceId");
  patch_faulting_load(kJd2019IsDeviceTracked, "isDeviceTracked");
  patch_faulting_load(kJd2019GetDeviceCount, "getDeviceCount");
  patch_faulting_load(kJd2019NuiInitStep2Ret, "initStep2-ret");
  patch_faulting_load(kJd2019NuiInitStep3Ret, "initStep3-ret");
  patch_faulting_load(kJd2019NuiInitR26Check, "initR26-check");
  patch_faulting_load(kJd2019NuiInitR21Gate, "initR21-gate");

  // --- Ported from the working fork: GPU/silhouette/camera/adapter/depth hooks.
  // Engagement getter replace-hook (resume after emulating `mr r3,r5`).
  patch_faulting_load(kJd2019EngagePatch, "engage-hook");
  // Force a valid cursor-basis quaternion every frame (game zeroes its input
  // under Xenia, decaying the basis into a NaN matrix -> NaN cursor).
  patch_faulting_load(kJd2019AdapterBasisForce, "basis-force");
  // Entry hook on the depth-refinement consumer: inject our real depth buffer.
  patch_faulting_load(kJd2019DepthRefineEntry, "depth-refine");
  // Hook the depth-buffer getter's result read.
  patch_faulting_load(kJd2019DepthGetterRead, "depth-getter");
  // SILHOUETTE PIPELINE HOOKS DISABLED: the proven-working build (xenia_JD2019.log)
  // does NOT drive the silhouette at all (gate-force/CREATOR-RET never fire) and
  // works fine. Forcing gfxA=1 (creator-gfxA-force) turns the silhouette path ON,
  // the title then tries to create the silhouette texture, the creator fails
  // (hr=83010008, no real depth segmentation), and the title LOOPS forever waiting
  // for the gfxC stream to reach state=2 -> freeze. Leaving these unpatched runs
  // the title's own code, exactly like the working build.
  // patch_faulting_load(kJd2019BufRegister, "buf-register");
  // patch_faulting_load(kJd2019BufStatus, "buf-status");
  // patch_faulting_load(kJd2019BufCreatorRet, "buf-creator-ret");
  // patch_faulting_load(kJd2019SilhouetteRender, "silhouette-render");
  // patch_faulting_load(kJd2019Committer, "committer");
  // patch_faulting_load(kJd2019TexDynStore, "texdyn-store");
  // patch_faulting_load(kJd2019TexResolve, "tex-resolve");
  // patch_faulting_load(kJd2019CreatorGfxARead, "creator-gfxA-force");
  patch_faulting_load(kJd2019NuiInitCamGate, "nuiInit-cam-gate-force");
  patch_faulting_load(kJd2019NuiGfxFirstCallLoad, "nuiGfx-firstcall-load");
  patch_faulting_load(kJd2019NuiGfxCountRead, "nuiGfx-count-read");
  patch_faulting_load(kJd2019CamThreadGfxInit, "camthread-gfxinit-trace");
  patch_faulting_load(kJd2019CamWaitRet, "camwait-ret-trace");
  patch_faulting_load(kJd2019NuiGfxResCreateChk, "nuiGfx-rescreate-chk");
  for (const auto& probe : kJd2019BailProbes) {
    patch_faulting_load(probe.pc, "nuiGfx-bail-probe");
  }
  // Trace-hooks (log on entry, emulate the first instruction, resume at +4).
  for (const auto& method : kJd2019TraceMethods) {
    patch_faulting_load(method.address, "trace");
  }
}
}  // namespace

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

  // Add inputSystem to UI
  imgui_drawer_->LoadInputSystem(input_system_.get());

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
      display_window_ != nullptr);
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

  const bool nui_hook_fault =
      ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead;

  {
    const uint32_t getter =
        g_nui_skeleton_get_next_frame_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && getter && guest_pc == getter) {
      const uint32_t wait_ms = static_cast<uint32_t>(context->r[3]);
      const uint32_t frame_ptr = static_cast<uint32_t>(context->r[4]);
      const bool injected =
          frame_ptr &&
          kernel::xam::WriteNuiSkeletonFrameToGuest(frame_ptr, wait_ms);
      cpu::GuestFunction* caller_fn = nullptr;
      if (injected) {
        const uint32_t lr = static_cast<uint32_t>(context->lr);
        for (auto* fn : processor()->FindFunctionsWithAddress(lr)) {
          if (fn && fn->is_guest()) {
            caller_fn = static_cast<cpu::GuestFunction*>(fn);
            break;
          }
        }
      }

      static std::atomic<uint32_t> getter_calls{0};
      const uint32_t n =
          getter_calls.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 16 || (n & (n - 1)) == 0) {
        XELOGW(
            "NUI skeleton getter #{} @ {:08X}: wait={} frame={:08X} "
            "injected={} state={} tracked={} engaged_id={} lr={:08X}",
            n, getter, wait_ms, frame_ptr, injected ? 1 : 0,
            kernel::xam::GetNuiInjectionState(),
            kernel::xam::GetNuiTrackedSkeletonCount(),
            kernel::xam::GetEngagedNuiTrackingId(),
            static_cast<uint32_t>(context->lr));
      }
      kernel::xam::ResetNuiSkeletonFrameEvent();

      if (injected && caller_fn) {
        context->r[3] = 0;
        ex->set_resume_pc(caller_fn->MapGuestAddressToMachineCode(
            static_cast<uint32_t>(context->lr)));
        return true;
      }

      context->r[12] = context->lr;
      ex->set_resume_pc(
          guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
      return true;
    }
  }

  {
    const uint32_t tracking_enable =
        g_nui_skeleton_tracking_enable_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && tracking_enable && guest_pc == tracking_enable) {
      const uint32_t event_handle = static_cast<uint32_t>(context->r[3]);
      kernel::xam::SetNuiSkeletonFrameEvent(event_handle);
      static std::atomic<uint32_t> enable_calls{0};
      const uint32_t n =
          enable_calls.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 8 || (n & (n - 1)) == 0) {
        XELOGW(
            "NUI skeleton tracking enable #{} @ {:08X}: hEvent={:08X} "
            "flags={:08X}",
            n, tracking_enable, event_handle,
            static_cast<uint32_t>(context->r[4]));
      }
      context->r[12] = context->lr;
      ex->set_resume_pc(
          guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
      return true;
    }
  }

  // Just Dance 2019 NuiInitialize step diagnostics. These faithfully re-implement
  // the patched-out instruction (so behaviour is unchanged) and log each init
  // step's HRESULT, so a run shows exactly which step bails before the title
  // decompresses its NUI databases.
  if (nui_hook_fault && IsJustDance2019TitleId(title_id()) &&
      (guest_pc == kJd2019NuiInitStep2Ret ||
       guest_pc == kJd2019NuiInitStep3Ret)) {
    const uint32_t step = (guest_pc == kJd2019NuiInitStep2Ret) ? 2u : 3u;
    const uint32_t ret = static_cast<uint32_t>(context->r[3]);
    XELOGW("JD2019 NUI initStep{} returned HRESULT={:08X} ({})", step, ret,
           (ret & 0x80000000u) ? "FAIL/negative" : "ok");
    context->r[26] = context->r[3];  // emulate `mr r26,r3`
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
    return true;
  }

  if (nui_hook_fault && IsJustDance2019TitleId(title_id()) &&
      guest_pc == kJd2019NuiInitR26Check) {
    const int32_t r26 = static_cast<int32_t>(context->r[26]);
    const bool bail = r26 < 0;  // re-implement `blt 0x82B4C4FC`
    XELOGW("JD2019 NUI init r26 (post-step1) = {:08X} -> {}",
           static_cast<uint32_t>(r26),
           bail ? "BAIL to error exit (this HRESULT blocks the DB load)"
                : "continue");
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
        bail ? kJd2019NuiInitR26CheckTaken : kJd2019NuiInitR26CheckFall));
    return true;
  }

  if (nui_hook_fault && IsJustDance2019TitleId(title_id()) &&
      guest_pc == kJd2019NuiInitR21Gate) {
    const uint32_t r21 = static_cast<uint32_t>(context->r[21]);
    const bool skip = r21 == 0;  // re-implement `beq 0x82B4C278`
    XELOGW("JD2019 NUI init r21 (skeleton/head-orientation gate) = {:08X} -> {}",
           r21, skip ? "SKIP step2/3" : "run step2");
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
        skip ? kJd2019NuiInitR21GateTaken : kJd2019NuiInitR21GateFall));
    return true;
  }

  // Just Dance 2019 device-presence gate. The three hooked leaf methods fault on
  // their patched first instruction; reproduce each one's real result (so guest
  // behaviour is unchanged when no body is present), then report device-present /
  // tracked / slot-0 once the host sensor has a tracked body, breaking the
  // engine's "0 devices" wall. Joint data is delivered by the universal injector
  // above; nothing title-specific is written here.
  if (nui_hook_fault &&
      (guest_pc == kJd2019GetSlotIndexFromDeviceId ||
       guest_pc == kJd2019IsDeviceTracked ||
       guest_pc == kJd2019GetDeviceCount) &&
      IsJustDance2019TitleId(title_id())) {
    auto read_probe_u32 = [memory](uint32_t address, uint32_t* out) -> bool {
      if (!address || address + sizeof(uint32_t) < address) {
        return false;
      }
      auto* heap = memory->LookupHeap(address);
      if (!heap || heap != memory->LookupHeap(address + sizeof(uint32_t) - 1)) {
        return false;
      }
      const auto access =
          heap->QueryRangeAccess(address, address + sizeof(uint32_t) - 1);
      if (access != xe::memory::PageAccess::kReadOnly &&
          access != xe::memory::PageAccess::kReadWrite &&
          access != xe::memory::PageAccess::kExecuteReadOnly &&
          access != xe::memory::PageAccess::kExecuteReadWrite) {
        return false;
      }
      *out = xe::load_and_swap<uint32_t>(
          memory->TranslateVirtual<uint8_t*>(address));
      return true;
    };

    const uint32_t arg = static_cast<uint32_t>(context->r[3]);
    const char* name = "";
    uint32_t result = 0;
    uint32_t resume_pc = 0;
    uint32_t probe_index = 0;
    if (guest_pc == kJd2019GetDeviceCount) {
      name = "getDeviceCount";
      probe_index = 2;
      resume_pc = kJd2019GetDeviceCountResumePc;
      read_probe_u32(arg + kJd2019DeviceCountFieldOffset, &result);
    } else {
      const bool is_slot = guest_pc == kJd2019GetSlotIndexFromDeviceId;
      name = is_slot ? "getSlotIndexFromDeviceId" : "isDeviceTracked";
      probe_index = is_slot ? 0u : 1u;
      resume_pc =
          is_slot ? kJd2019GetSlotIndexResumePc : kJd2019IsDeviceTrackedResumePc;
      result = is_slot ? 0xFFFFFFFFu : 0u;
      if (arg < 10) {
        const uint32_t base =
            is_slot ? kJd2019NuiDeviceTableSlot : kJd2019NuiDeviceTableTracked;
        read_probe_u32(base + arg * kJd2019NuiDeviceTableStride, &result);
      }
    }

    // Single sensor, single body -> our one skeleton maps to slot 0 regardless
    // of the queried device id. Fall through to the real value when no body is
    // tracked (nui_state < required), keeping behaviour identical.
    const uint32_t nui_state = kernel::xam::GetNuiInjectionState();
    const uint32_t real_result = result;
    if (guest_pc == kJd2019GetDeviceCount) {
      if (nui_state >= 1) {
        result = 1;
      }
    } else if (guest_pc == kJd2019GetSlotIndexFromDeviceId) {
      if (nui_state >= 2) {
        result = 0;
      }
    } else {  // isDeviceTracked
      if (nui_state >= 2) {
        result = 1;
      }
    }

    static std::atomic<uint32_t> probe_counts[3] = {};
    const uint32_t count =
        probe_counts[probe_index].fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 24 || (count & (count - 1)) == 0) {
      XELOGW(
          "JD2019 NUI probe: {} #{} arg={:08X} -> {:08X} (real {:08X}, nui "
          "state={}, tracked={})",
          name, count, arg, result, real_result, nui_state,
          kernel::xam::GetNuiTrackedSkeletonCount());
    }
    context->r[3] = result;
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(resume_pc));
    return true;
  }

  // --- Just Dance 2019 crash recovery (fixes the freeze/crash when a real body
  // is tracked). When the player appears, the engine's per-player feedback and
  // per-joint refinement code dereferences pointers that are uninitialised or
  // garbage in Xenia (there is no full depth/segmentation pipeline), so it faults
  // and the title hangs. These handlers catch those READ access violations and
  // recover exactly as the engine would on a clean miss, so processing continues.
  const bool jd_recovery_title = IsJustDance2019TitleId(title_id());

  // Specific feedback/joint sites get smarter recovery than blanket null-zeroing
  // (zeroing the feedback wrapper just cascades deeper into an infinite loop).
  auto is_jd_specific_recovery_pc = [](uint32_t pc) {
    return pc == 0x826A2CC8u || pc == 0x826A2C80u || pc == 0x8280D9A4u ||
           pc == 0x82843BF8u || pc == 0x826B6604u;
  };

  // Generic null-read recovery: an access-violation READ whose effective address
  // lands in the X360 null page (< 64 KiB) is emulated as a hardware null read
  // (returns 0). Decode the faulting load, write 0 to its destination, resume at
  // the next instruction. Title-gated so it can't mask real null derefs in other
  // titles; the specific PCs above are deferred to their own handlers.
  if (jd_recovery_title && !is_jd_specific_recovery_pc(guest_pc) &&
      ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead) {
    const auto* instr_ptr = memory->TranslateVirtual<uint8_t*>(guest_pc);
    const uint32_t instr =
        instr_ptr ? xe::load_and_swap<uint32_t>(instr_ptr) : 0;
    const uint32_t op = instr >> 26;
    const uint32_t rd = (instr >> 21) & 0x1F;
    const uint32_t ra = (instr >> 16) & 0x1F;
    const uint32_t rb = (instr >> 11) & 0x1F;
    bool handled = false, is_fpr = false, update = false, indexed = false;
    int32_t disp = 0;
    // 0x80000000 (`lwz r0,0(r0)`) is OUR faulting-load hook sentinel, not a guest
    // null read. Decode ONLY genuine guest loads so our own hooks still fire.
    if (instr != kNuiFaultingLoadWord) {
      switch (op) {
        case 32: case 34: case 40: case 42:  // lwz lbz lhz lha
          handled = true; break;
        case 33: case 35: case 41: case 43:  // lwzu lbzu lhzu lhau
          handled = update = true; break;
        case 48: case 50:  // lfs lfd
          handled = is_fpr = true; break;
        case 49: case 51:  // lfsu lfdu
          handled = is_fpr = update = true; break;
        case 58:  // ld(0)/ldu(1)/lwa(2) - DS-form
          handled = true; update = (instr & 0x3) == 1;
          disp = static_cast<int16_t>(instr & 0xFFFC); break;
        case 31: {
          indexed = true;
          switch ((instr >> 1) & 0x3FF) {
            case 23: case 87: case 279: case 343: case 21:  // lwzx lbzx lhzx lhax ldx
              handled = true; break;
            case 55: case 119: case 311: case 375: case 53:  // *ux
              handled = update = true; break;
            case 535: case 599:  // lfsx lfdx
              handled = is_fpr = true; break;
            case 567: case 631:  // lfsux lfdux
              handled = is_fpr = update = true; break;
          }
          break;
        }
      }
      if (handled && op != 58 && op != 31) {
        disp = static_cast<int16_t>(instr & 0xFFFF);  // D-form offset
      }
    }
    if (handled) {
      const uint64_t base = (ra == 0) ? 0 : context->r[ra];
      const uint32_t ea = indexed
                              ? static_cast<uint32_t>(base + context->r[rb])
                              : static_cast<uint32_t>(base + disp);
      if (ea < 0x10000u) {  // null-page read: emulate X360 (returns 0)
        if (is_fpr) {
          context->f[rd] = 0.0;
        } else {
          context->r[rd] = 0;
        }
        if (update && ra != 0) {
          context->r[ra] = ea;
        }
        static std::atomic<uint32_t> jd_nullread{0};
        const uint32_t n = jd_nullread.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 16 || (n & (n - 1)) == 0) {
          XELOGW("JD2019 null-read #{} @ {:08X} instr={:08X} ea={:08X} -> dest 0",
                 n, guest_pc, instr, ea);
        }
        ex->set_resume_pc(
            guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
        return true;
      }
    }
  }

  // Per-player feedback accessor (vtable slot 0x98) at 0x826A2CC8: null/garbage
  // feedback deref -> return to caller with r3=0 (skip the whole feedback wrapper;
  // zeroing it in place just cascades deeper into an infinite loop).
  if (jd_recovery_title && guest_pc == 0x826A2CC8u &&
      ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead) {
    const uint32_t lr = static_cast<uint32_t>(context->lr);
    cpu::GuestFunction* caller_fn = nullptr;
    for (auto* fn : processor()->FindFunctionsWithAddress(lr)) {
      if (fn && fn->is_guest()) {
        caller_fn = static_cast<cpu::GuestFunction*>(fn);
        break;
      }
    }
    if (caller_fn) {
      context->r[3] = 0;
      static std::atomic<uint32_t> n{0};
      const uint32_t c = n.fetch_add(1, std::memory_order_relaxed) + 1;
      if (c <= 8 || (c & (c - 1)) == 0) {
        XELOGW("JD2019 feedback-null recovery #{} @ 0x826A2CC8 -> caller {:08X}",
               c, lr);
      }
      ex->set_resume_pc(caller_fn->MapGuestAddressToMachineCode(lr));
      return true;
    }
  }

  // Per-player feedback accessor (vtable slot 0x94) at 0x826A2C80: invalid (non-
  // null) feedback deref -> resume at the function's OWN null-feedback epilogue
  // 0x826A2CAC (what the engine does for null feedback) and zero the 2-dword out
  // buffer [r31] so the caller reads a clean zero.
  if (jd_recovery_title && guest_pc == 0x826A2C80u &&
      ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead) {
    const uint32_t out_ptr = static_cast<uint32_t>(context->r[31]);
    if (out_ptr) {
      auto* out = memory->TranslateVirtual<uint8_t*>(out_ptr);
      if (out) {
        std::memset(out, 0, 8);
      }
    }
    static std::atomic<uint32_t> n{0};
    const uint32_t c = n.fetch_add(1, std::memory_order_relaxed) + 1;
    if (c <= 8 || (c & (c - 1)) == 0) {
      XELOGW("JD2019 feedback-skip recovery #{} @ 0x826A2C80 -> resume 0x826A2CAC",
             c);
    }
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(0x826A2CACu));
    return true;
  }

  // Per-joint refinement loop at 0x8280D9A4: `lwzx r3,r4,r28` reads from a depth/
  // segmentation buffer that is invalid in Xenia. The loop's own out-of-bounds
  // branch target 0x8280D9F0 continues without using r3, so resume there to drop
  // the element cleanly.
  if (jd_recovery_title && guest_pc == 0x8280D9A4u &&
      ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead) {
    static std::atomic<uint32_t> n{0};
    const uint32_t c = n.fetch_add(1, std::memory_order_relaxed) + 1;
    if (c <= 8 || (c & (c - 1)) == 0) {
      XELOGW("JD2019 joint-loop recovery #{} @ 0x8280D9A4 -> resume 0x8280D9F0",
             c);
    }
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(0x8280D9F0u));
    return true;
  }

  // ===== Ported JD2019 GPU/camera/silhouette/depth/engage handlers (from the
  // working fork). All gated on jd_recovery_title (== IsJustDance2019TitleId).

  // JD2019 early-init protected zero-page read at 0x82843BF8 (fault addr 0xB0):
  // emulate the read as 0 (r30=0) and resume at +4.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == 0x82843BF8u &&
      ex->fault_address() == 0xB0) {
    static std::atomic<uint32_t> jd2019_zero_page_read_recoveries{0};
    const uint32_t recovery_count =
        jd2019_zero_page_read_recoveries.fetch_add(1,
                                                   std::memory_order_relaxed) +
        1;
    context->r[30] = 0;
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(0x82843BFC));
    if (recovery_count <= 16 || (recovery_count & (recovery_count - 1)) == 0) {
      XELOGW(
          "JD2019 NUI early init recovery #{}: emulated protected zero-page "
          "read at guest PC 0x{:08X}; fault=0x{:016X}, r3={:08X}, "
          "r11={:08X}, r30=00000000",
          recovery_count, guest_pc, ex->fault_address(),
          static_cast<uint32_t>(context->r[3]),
          static_cast<uint32_t>(context->r[11]));
    }
    return true;
  }

  // JD2019 depth-refinement ENTRY hook at 0x826B6548 (patched to fault). Emulate
  // the patched-out `std r31,-8(r1)`, then inject our guest depth buffer into r4
  // if published. Resume at entry+4.
  if (ex->code() == Exception::Code::kAccessViolation &&
      jd_recovery_title && guest_pc == kJd2019DepthRefineEntry) {
    const uint32_t ea = static_cast<uint32_t>(context->r[1]) - 8;
    if (auto* slot = memory->TranslateVirtual<uint8_t*>(ea)) {
      xe::store_and_swap<uint64_t>(slot, context->r[31]);
    }
    const uint32_t depth_buffer = kernel::xam::GetNuiDepthGuestAddress();
    bool injected = false;
    if (depth_buffer) {
      context->r[4] = depth_buffer;
      injected = true;
    }
    static std::atomic<uint32_t> jd2019_depth_inject_count{0};
    const uint32_t n =
        jd2019_depth_inject_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || n % 600 == 0) {
      XELOGW(
          "JD2019 NUI depth-refine entry #{}: injected={} r4={:08X} "
          "(depth_buffer={:08X})",
          n, injected ? 1 : 0, static_cast<uint32_t>(context->r[4]),
          depth_buffer);
    }
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019DepthRefineResume));
    return true;
  }

  // JD2019 depth-buffer getter result read at 0x8270E480 (`lwz r3,84(r1)`).
  // Emulate the load with the manager's real (empty) result; the SDK-stride depth
  // buffers stay published but are NOT substituted here (deeper RE needed).
  if (ex->code() == Exception::Code::kAccessViolation &&
      jd_recovery_title && guest_pc == kJd2019DepthGetterRead) {
    const uint32_t r1 = static_cast<uint32_t>(context->r[1]);
    uint32_t real_result = 0;
    if (auto* p = memory->TranslateVirtual<uint8_t*>(r1 + 84)) {
      real_result = xe::load_and_swap<uint32_t>(p);
    }
    const uint32_t depth_buffer = kernel::xam::GetNuiDepth384GuestAddress();
    const uint32_t mini_buffer = kernel::xam::GetNuiMini128GuestAddress();
    context->r[3] = real_result;
    static std::atomic<uint32_t> jd2019_depth_getter_count{0};
    const uint32_t n =
        jd2019_depth_getter_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || n % 600 == 0) {
      XELOGW(
          "JD2019 NUI depth-getter #{}: real={:08X} (NOT substituted; "
          "depth384={:08X} mini128={:08X} ready)",
          n, real_result, depth_buffer, mini_buffer);
    }
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019DepthGetterResume));
    return true;
  }

  // NUI init camera-gate (0x82B4C544 `blt cr6,0x82B4C56C`): FORCE fall-through
  // (run nuiGfxInit) regardless of r26, so the camera/depth init executes.
  if (ex->code() == Exception::Code::kAccessViolation &&
      jd_recovery_title && guest_pc == kJd2019NuiInitCamGate) {
    const int32_t r26 = static_cast<int32_t>(context->r[26]);
    static std::atomic<uint32_t> cam_gate_calls{0};
    const uint32_t n = cam_gate_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 NUI init cam-gate #{} r26={:08X} ({}) -> FORCING nuiGfxInit to "
          "run (camera/depth init)",
          n, static_cast<uint32_t>(r26), r26 < 0 ? "would-skip" : "would-run");
    }
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019NuiInitCamGateRun));
    return true;
  }

  // nuiGfxInit first-call load (0x82B49280 `lwz r10,-0x6AE4(r11)`).
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019NuiGfxFirstCallLoad) {
    const uint32_t r11 = static_cast<uint32_t>(context->r[11]);
    const uint32_t ea = r11 - 0x6AE4u;
    uint32_t target = 0xDEADDEADu;
    if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
      target = xe::load_and_swap<uint32_t>(p);
    }
    context->r[10] = target;  // emulate the lwz
    static std::atomic<uint32_t> firstcall_calls{0};
    const uint32_t n =
        firstcall_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 nuiGfxInit RAN #{}: r11={:08X} first-call target "
          "[{:08X}]={:08X} (0x82F8BF0C=PsCamDeviceRequest thunk)",
          n, r11, ea, target);
    }
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
        kJd2019NuiGfxFirstCallLoad + 4));
    return true;
  }

  // nuiGfxInit device-count read (0x82B4929C `lwz r11,0x54(r1)`). Trace only.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019NuiGfxCountRead) {
    const uint32_t r1 = static_cast<uint32_t>(context->r[1]);
    uint32_t cnt = 0;
    if (auto* p = memory->TranslateVirtual<uint8_t*>(r1 + 0x54u)) {
      cnt = xe::load_and_swap<uint32_t>(p);
    }
    context->r[11] = cnt;  // emulate the load with the NATURAL count
    static std::atomic<uint32_t> count_calls{0};
    const uint32_t n = count_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || (n & (n - 1)) == 0) {
      XELOGW("JD2019 nuiGfxInit count-read #{}: N=[r1+0x54]={:08X} (4=full init)",
             n, cnt);
    }
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019NuiGfxCountRead + 4));
    return true;
  }

  // Camera thread (NuipThreadRoutine 0x82B4B3A8) `li r3,1` at 0x82B4B40C trace.
  if (ex->code() == Exception::Code::kAccessViolation &&
      jd_recovery_title && guest_pc == kJd2019CamThreadGfxInit) {
    const uint32_t r31 = static_cast<uint32_t>(context->r[31]);  // 0x82FE3110
    auto rd = [&](uint32_t ea) -> uint32_t {
      if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
        return xe::load_and_swap<uint32_t>(p);
      }
      return 0xDEADDEADu;
    };
    static std::atomic<uint32_t> ct_calls{0};
    const uint32_t n = ct_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 camThread nuiGfxInit(1) #{}: r31={:08X} [+0x80]={:08X} "
          "[+0x24]={:08X} -> calling full camera init",
          n, r31, rd(r31 + 0x80u), rd(r31 + 0x24u));
    }
    context->r[3] = 1;  // emulate `li r3,1`
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
        kJd2019CamThreadGfxInit + 4));
    return true;
  }

  // Camera dispatcher KeWaitForMultipleObjects return (0x82B4B590 `slwi r11,r3,2`).
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019CamWaitRet) {
    const uint32_t r3 = static_cast<uint32_t>(context->r[3]);
    context->r[11] = (r3 << 2) & 0xFFFFFFFFu;  // emulate slwi r11,r3,2
    static std::atomic<uint32_t> wr_calls{0};
    const uint32_t n = wr_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || (n & (n - 1)) == 0) {
      XELOGW("JD2019 camera wait-return #{}: KeWaitForMultipleObjects -> {:08X}",
             n, r3);
    }
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019CamWaitRet + 4));
    return true;
  }

  // nuiGfxInit full-body bail probes: re-implement each branch + log which bails.
  if (ex->code() == Exception::Code::kAccessViolation && jd_recovery_title) {
    for (size_t i = 0; i < kJd2019BailProbeCount; ++i) {
      const auto& probe = kJd2019BailProbes[i];
      if (guest_pc != probe.pc) {
        continue;
      }
      const uint32_t v = static_cast<uint32_t>(context->r[probe.reg]);
      const bool bail = probe.bail_if_zero ? (v == 0u)
                                           : (static_cast<int32_t>(v) < 0);
      static std::atomic<uint32_t> probe_counts[kJd2019BailProbeCount] = {};
      const uint32_t n =
          probe_counts[i].fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 4 || (n & (n - 1)) == 0) {
        XELOGW("JD2019 nuiGfxInit bail-probe {} #{}: value={:08X} -> {}",
               probe.name, n, v, bail ? "BAIL (camera init aborts here)" : "ok");
      }
      ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
          bail ? probe.bail_pc : probe.fall_pc));
      return true;
    }
  }

  // nuiGfxInit camera-resource-create result (0x82B494A0 `blt cr6,0x82B494C4`).
  if (ex->code() == Exception::Code::kAccessViolation &&
      jd_recovery_title && guest_pc == kJd2019NuiGfxResCreateChk) {
    const int32_t r3 = static_cast<int32_t>(context->r[3]);
    const uint32_t r31 = static_cast<uint32_t>(context->r[31]);  // 0x82FE3110
    uint32_t gate450 = 0xDEADDEADu;
    if (auto* p = memory->TranslateVirtual<uint8_t*>(r31 + 0x450u)) {
      gate450 = xe::load_and_swap<uint32_t>(p);
    }
    const bool bail = r3 < 0;
    static std::atomic<uint32_t> rc_calls{0};
    const uint32_t n = rc_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 nuiGfxInit res-create #{}: 0x82B45D70 result={:08X} "
          "[+0x450]={:08X} -> {}",
          n, static_cast<uint32_t>(r3), gate450,
          bail ? "BAIL (no gfxC entry)" : "OK (proceed to create entry)");
    }
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
        bail ? kJd2019NuiGfxResCreateBail : kJd2019NuiGfxResCreateOk));
    return true;
  }

  // JD2019 depth-image loop null read at 0x826B6604: skip the WHOLE function via
  // its epilogue 0x826B66B4 (result is discarded by the adapter caller).
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == 0x826B6604u) {
    static std::atomic<uint32_t> jd2019_depth_loop_recoveries{0};
    const uint32_t n =
        jd2019_depth_loop_recoveries.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 NUI depth-loop recovery #{}: null depth buffer at 0x826B6604 "
          "(fault=0x{:016X}) -> return via epilogue 0x826B66B4",
          n, ex->fault_address());
    }
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(0x826B66B4));
    return true;
  }

  // JD2019 scoring feedback-retry block at 0x826A81B0 / 0x826A81D4 / 0x826A81DC:
  // repair the unreadable per-player feedback pointer (zero/seed its page) and,
  // when a real body is present, seed a minimal feedback object so the read
  // succeeds; otherwise skip the element cleanly.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title &&
      (guest_pc == 0x826A81B0 || guest_pc == 0x826A81D4 ||
       guest_pc == 0x826A81DC)) {
    static std::atomic<uint32_t> jd2019_nui_scoring_recoveries{0};
    static std::atomic<uint32_t> jd2019_nui_zeroed_feedback_page{0};
    const uint32_t recovery_count =
        jd2019_nui_scoring_recoveries.fetch_add(1, std::memory_order_relaxed) +
        1;
    const uint32_t feedback_ptr = static_cast<uint32_t>(context->r[5]);
    bool feedback_page_zeroed = false;
    bool feedback_object_seeded = false;
    uint32_t feedback_tracked_count = kernel::xam::GetNuiTrackedSkeletonCount();
    uint32_t feedback_tracking_id = kernel::xam::GetEngagedNuiTrackingId();
    uint32_t feedback_waited_count = feedback_tracked_count;

    if (guest_pc == 0x826A81B0) {
      constexpr uint32_t kFeedbackPageSize = 0x1000;
      const uint32_t feedback_page = feedback_ptr & ~(kFeedbackPageSize - 1);
      if (feedback_page &&
          jd2019_nui_zeroed_feedback_page.load(std::memory_order_relaxed) !=
              feedback_page) {
        auto feedback_heap = memory->LookupHeap(feedback_page);
        if (feedback_heap &&
            feedback_heap == memory->LookupHeap(feedback_page +
                                                kFeedbackPageSize - 1)) {
          const auto page_access = feedback_heap->QueryRangeAccess(
              feedback_page, feedback_page + kFeedbackPageSize - 1);
          if (page_access == xe::memory::PageAccess::kNoAccess) {
            feedback_page_zeroed = feedback_heap->AllocFixed(
                feedback_page, kFeedbackPageSize, kFeedbackPageSize,
                kMemoryAllocationReserve | kMemoryAllocationCommit,
                kMemoryProtectRead | kMemoryProtectWrite);
          } else {
            if (page_access != xe::memory::PageAccess::kReadWrite &&
                page_access != xe::memory::PageAccess::kExecuteReadWrite) {
              feedback_heap->Protect(feedback_page, kFeedbackPageSize,
                                     kMemoryProtectRead | kMemoryProtectWrite);
            }
            feedback_page_zeroed = true;
          }

          if (feedback_page_zeroed) {
            auto page = memory->TranslateVirtual<uint8_t*>(feedback_page);
            std::fill_n(page, kFeedbackPageSize, uint8_t(0));
            const uint32_t feedback_offset = feedback_ptr - feedback_page;
            constexpr uint32_t kFeedbackObjectOffset = 0x200;
            constexpr uint32_t kCachedFeedbackPointerOffset = 0x54;
            constexpr uint32_t kTrackingIdOffset = 0x54;
            constexpr uint32_t kFeedbackByte0Offset = 0x8C;
            constexpr uint32_t kFeedbackByte1Offset = 0x8D;
            const uint32_t feedback_object =
                feedback_page + kFeedbackObjectOffset;
            if (feedback_tracked_count == 0 || feedback_tracking_id == 0) {
              feedback_waited_count =
                  kernel::xam::WaitForNuiTrackedSkeleton(7000);
              feedback_tracked_count =
                  kernel::xam::GetNuiTrackedSkeletonCount();
              feedback_tracking_id = kernel::xam::GetEngagedNuiTrackingId();
            }
            auto store_guest_u32 = [](uint8_t* target, uint32_t value) {
              target[0] = uint8_t(value >> 24);
              target[1] = uint8_t(value >> 16);
              target[2] = uint8_t(value >> 8);
              target[3] = uint8_t(value);
            };
            if (feedback_offset + kCachedFeedbackPointerOffset +
                        sizeof(uint32_t) <=
                    kFeedbackPageSize &&
                feedback_tracked_count != 0 && feedback_tracking_id != 0) {
              store_guest_u32(
                  page + feedback_offset + kCachedFeedbackPointerOffset,
                  feedback_object);
              auto feedback = page + kFeedbackObjectOffset;
              store_guest_u32(feedback + kTrackingIdOffset,
                              feedback_tracking_id);
              feedback[kFeedbackByte0Offset] = 1;
              feedback[kFeedbackByte1Offset] = 0;
              feedback_object_seeded = true;
              jd2019_nui_zeroed_feedback_page.store(feedback_page,
                                                    std::memory_order_relaxed);
            }
          }
        }
      }
    }
    const bool should_log =
        recovery_count <= 32 || (recovery_count & (recovery_count - 1)) == 0;
    const bool retry_seeded_feedback_read =
        guest_pc == 0x826A81B0 && feedback_object_seeded;
    if (should_log) {
      XELOGW(
          "JD2019 NUI scoring recovery #{}: repairing unreadable feedback "
          "pointer 0x{:08X}/cached 0x{:08X} at title 0x{:08X} "
          "guest PC 0x{:08X}; fault=0x{:016X}, zeroed_page={}, "
          "seeded_feedback={}, action={}, sdk_tracked_count={}, "
          "engaged_id={}, waited_count={}, "
          "r3={:08X} r4={:08X} r6={:08X} r7={:08X} r8={:08X}",
          recovery_count, feedback_ptr, static_cast<uint32_t>(context->r[31]),
          title_id(), guest_pc, ex->fault_address(),
          feedback_page_zeroed ? 1 : 0, feedback_object_seeded ? 1 : 0,
          retry_seeded_feedback_read ? "retry" : "skip", feedback_tracked_count,
          feedback_tracking_id, feedback_waited_count,
          static_cast<uint32_t>(context->r[3]),
          static_cast<uint32_t>(context->r[4]),
          static_cast<uint32_t>(context->r[6]),
          static_cast<uint32_t>(context->r[7]),
          static_cast<uint32_t>(context->r[8]));
    }
    if (retry_seeded_feedback_read) {
      return true;
    }
    context->r[5] = 0;
    context->r[31] = 0;
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
        guest_pc == 0x826A81B0 ? 0x826A81BC : 0x826A81C8));
    return true;
  }

  // JD2019 recognition-path trace methods: emulate the patched first instruction
  // (mfspr r12,lr or lis), log, then resume at +4 so the method runs normally.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title) {
    for (size_t i = 0; i < kJd2019TraceMethodCount; ++i) {
      if (guest_pc != kJd2019TraceMethods[i].address) {
        continue;
      }
      const uint32_t fi = kJd2019TraceMethods[i].first_instr;
      if (fi == 0x7D8802A6u) {
        context->r[12] = context->lr;  // mfspr r12,lr
      } else if ((fi >> 26) == 15) {   // addis/lis rD,rA,SIMM
        const uint32_t rd = (fi >> 21) & 0x1F;
        const uint32_t ra = (fi >> 16) & 0x1F;
        const uint32_t hi = (fi & 0xFFFF) << 16;
        const uint64_t base = (ra == 0) ? 0 : context->r[ra];
        context->r[rd] = base + hi;
      }
      static std::atomic<uint32_t> trace_counts[kJd2019TraceMethodCount] = {};
      const uint32_t n =
          trace_counts[i].fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 16 || (n & (n - 1)) == 0) {
        XELOGW(
            "JD2019 NUI trace: {} #{} r3(this)={:08X} r4(arg)={:08X} caller "
            "LR={:08X} inject_state={}",
            kJd2019TraceMethods[i].name, n,
            static_cast<uint32_t>(context->r[3]),
            static_cast<uint32_t>(context->r[4]),
            static_cast<uint32_t>(context->lr),
            kernel::xam::GetNuiInjectionState());
      }
      ex->set_resume_pc(
          guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
      return true;
    }
  }

  // JD2019 silhouette RENDER-GATE probe (read-only): dump the 3 gate inputs, then
  // emulate `mflr r12` and resume so the render runs normally.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019SilhouetteRender) {
    const uint32_t device = static_cast<uint32_t>(context->r[3]);
    const uint32_t arg1 = static_cast<uint32_t>(context->r[4]);
    auto rd32 = [&](uint32_t ea) -> uint32_t {
      if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
        return xe::load_and_swap<uint32_t>(p);
      }
      return 0xFFFFFFFFu;
    };
    auto rd64 = [&](uint32_t ea) -> uint64_t {
      if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
        return xe::load_and_swap<uint64_t>(p);
      }
      return 0;
    };
    const uint32_t gate1 = rd32(device + 0x1660u);
    const uint64_t ts_now = rd64(device + 0x100u);
    const uint64_t ts_prev = rd64(device + 0x3280u);
    static std::atomic<uint32_t> render_calls{0};
    const uint32_t n = render_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 silhouette render #{}: device={:08X} gate1[+1660]={:08X} "
          "gate3(arg1&FF)={:02X} skelTS_now={:016X} skelTS_prev={:016X} "
          "delta={} skel_inject_state={} tracked={}",
          n, device, gate1, arg1 & 0xFFu, ts_now, ts_prev,
          static_cast<int64_t>(ts_now - ts_prev),
          kernel::xam::GetNuiInjectionState(),
          kernel::xam::GetNuiTrackedSkeletonCount());
    }
    context->r[12] = context->lr;  // emulate the patched-out mflr r12
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
    return true;
  }

  // JD2019 NUI-GPU texture-POOL probe + per-entry ready-flag force at 0x82B4EF10.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019TexResolve) {
    const uint32_t base = static_cast<uint32_t>(context->r[3]);
    const uint32_t req = static_cast<uint32_t>(context->r[4]);
    auto rd = [&](uint32_t ea) -> uint32_t {
      if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
        return xe::load_and_swap<uint32_t>(p);
      }
      return 0xDEADDEADu;
    };
    const uint32_t gfxc = rd(0x82FF1C84u);
    const uint32_t req_type = req ? rd(req) : 0xFFFFFFFFu;
    const uint32_t req_flag = req ? rd(req + 4u) : 0xFFFFFFFFu;
    static std::atomic<uint32_t> res_calls{0};
    const uint32_t n = res_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 12 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 TEX-RESOLVE #{}: base={:08X} req={:08X} type={:08X} flag={:08X} "
          "| pool gfxC={:08X} [+0x8F2A4](t1/3)={:08X} [+0x8F414](t2)={:08X} "
          "[base+0x238]={:08X}",
          n, base, req, req_type, req_flag, gfxc,
          gfxc != 0xDEADDEADu ? rd(gfxc + 0x8F2A4u) : 0xDEADDEADu,
          gfxc != 0xDEADDEADu ? rd(gfxc + 0x8F414u) : 0xDEADDEADu,
          rd(base + 0x238u));
    }
    if (auto* p = memory->TranslateVirtual<uint8_t*>(base + 0x238u)) {
      const uint32_t v = xe::load_and_swap<uint32_t>(p);
      xe::store_and_swap<uint32_t>(p, v | 1u);
    }
    context->r[12] = context->lr;  // emulate the patched-out mflr r12
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019TexResolve + 4));
    return true;
  }

  // JD2019 TextureDyn handle probe at 0x82B501DC: log + emulate `stw r3,0x28(r31)`.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019TexDynStore) {
    const uint32_t handle = static_cast<uint32_t>(context->r[3]);
    const uint32_t texdyn_obj = static_cast<uint32_t>(context->r[31]);
    static std::atomic<uint32_t> texdyn_calls{0};
    const uint32_t n = texdyn_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 12 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 TEXDYN-STORE #{}: m_platformTextureDyn handle={:08X} -> "
          "TextureDyn obj {:08X} (+0x28); handle==0 means no surface",
          n, handle, texdyn_obj);
    }
    if (auto* p = memory->TranslateVirtual<uint8_t*>(texdyn_obj + 0x28u)) {
      xe::store_and_swap<uint32_t>(p, handle);
    }
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019TexDynStore + 4));
    return true;
  }

  // JD2019 gfxC COMMITTER probe (read-only): dump the skeleton slot states.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019Committer) {
    const uint32_t gfxc = static_cast<uint32_t>(context->r[3]);
    const uint32_t skelframe = static_cast<uint32_t>(context->r[4]);
    auto rd = [&](uint32_t ea) -> uint32_t {
      if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
        return xe::load_and_swap<uint32_t>(p);
      }
      return 0xFFFFFFFFu;
    };
    static std::atomic<uint32_t> commit_calls{0};
    const uint32_t n = commit_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 12 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 COMMITTER #{} RAN: gfxC={:08X} skelFrame={:08X} "
          "slots state:id = [{}:{:X} {}:{:X} {}:{:X} {}:{:X} {}:{:X} {}:{:X}]",
          n, gfxc, skelframe, rd(skelframe + 0x30u), rd(skelframe + 0x34u),
          rd(skelframe + 0x1F0u), rd(skelframe + 0x1F4u), rd(skelframe + 0x3B0u),
          rd(skelframe + 0x3B4u), rd(skelframe + 0x570u), rd(skelframe + 0x574u),
          rd(skelframe + 0x730u), rd(skelframe + 0x734u), rd(skelframe + 0x8F0u),
          rd(skelframe + 0x8F4u));
    }
    context->r[12] = context->lr;  // emulate the patched-out mflr r12
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
    return true;
  }

  // JD2019 silhouette/depth cache diagnostics: registerBuffer (0x826B91C0) /
  // getBufferStatus (0x826B8C28). Log caller + live cache, emulate `mflr r12`.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title &&
      (guest_pc == kJd2019BufRegister || guest_pc == kJd2019BufStatus)) {
    const bool is_register = (guest_pc == kJd2019BufRegister);
    const uint32_t device = static_cast<uint32_t>(context->r[3]);
    const uint32_t arg = static_cast<uint32_t>(context->r[4]);
    const uint32_t caller_lr = static_cast<uint32_t>(context->lr);
    static std::atomic<uint32_t> reg_calls{0};
    static std::atomic<uint32_t> stat_calls{0};
    const uint32_t n = (is_register ? reg_calls : stat_calls)
                           .fetch_add(1, std::memory_order_relaxed) +
                       1;
    if ((is_register && n <= 4) || n <= 24 || (n & (n - 1)) == 0) {
      uint32_t st[6] = {0}, tx[6] = {0};
      for (int s = 0; s < 6; ++s) {
        const uint32_t ea = device + kJd2019BufCacheBase + s * 16u;
        if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
          st[s] = xe::load_and_swap<uint32_t>(p);
          tx[s] = xe::load_and_swap<uint32_t>(p + 8);
        }
      }
      auto rd = [&](uint32_t ea) -> uint32_t {
        if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
          return xe::load_and_swap<uint32_t>(p);
        }
        return 0xDEADDEADu;
      };
      XELOGW(
          "JD2019 silhouette {} #{} device={:08X} arg(texDyn)={:08X} "
          "caller_LR={:08X} | cache s0={}/{:08X} s1={}/{:08X} s2={}/{:08X} "
          "s3={}/{:08X} | gfxA[{:08X}]={:08X} gfxB[{:08X}]={:08X} "
          "gfxC[{:08X}]={:08X} creatorInput[dev+0x134]={:08X}",
          is_register ? "REGISTER" : "status", n, device, arg, caller_lr, st[0],
          tx[0], st[1], tx[1], st[2], tx[2], st[3], tx[3], kJd2019GfxGlobalA,
          rd(kJd2019GfxGlobalA), kJd2019GfxGlobalB, rd(kJd2019GfxGlobalB),
          kJd2019GfxGlobalC, rd(kJd2019GfxGlobalC), rd(device + 0x134u));
      const uint32_t gfxc = rd(kJd2019GfxGlobalC);
      const uint32_t want_key = rd(device + 0x134u);
      if (gfxc && gfxc != 0xDEADDEADu) {
        for (int i = 0; i < 6; ++i) {
          const uint32_t entry = gfxc + 0x160u * static_cast<uint32_t>(i);
          XELOGW(
              "  gfxC entry[{}] @ {:08X}: key[+224]={:08X} state[+228]={:08X} "
              "(want key={:08X} state=2)",
              i, entry, rd(entry + 0x224u), rd(entry + 0x228u), want_key);
        }
      }
      for (int i = 0; i < 6; ++i) {
        const uint32_t s = device + 0x130u + 0x1C0u * static_cast<uint32_t>(i);
        XELOGW("  skelSlot[{}] @ {:08X}: state[+0]={:08X} id[+4]={:08X}", i, s,
               rd(s), rd(s + 4u));
      }
      XELOGW(
          "  produceBuf device+0x88={:08X} global+0x88[82FE3198]={:08X} "
          "consumeDesc device+0xA0={:08X}",
          rd(device + 0x88u), rd(0x82FE3198u), rd(device + 0xA0u));
    }
    context->r[12] = context->lr;  // emulate the patched-out mflr r12
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
    return true;
  }

  // JD2019 silhouette creator return value at 0x826B9264: force E_PENDING -> S_OK
  // so registerBuffer marks the slot ready; emulate `lis r9,0x8000`.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019BufCreatorRet) {
    const uint32_t hr = static_cast<uint32_t>(context->r[3]);
    static std::atomic<uint32_t> creator_calls{0};
    const uint32_t n =
        creator_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGW("JD2019 silhouette CREATOR-RET #{} hr={:08X} ({})", n, hr,
             hr == 0x8000000Au   ? "E_PENDING/queued-ok"
             : hr == 0x8007048Fu ? "gfxA null (device not ready)"
             : hr == 0x83010005u ? "gfxB/gfxC null"
             : hr == 0x80070057u ? "E_INVALIDARG"
                                 : "other");
    }
    if (hr == 0x8000000Au) {
      context->r[3] = 0u;  // E_PENDING -> S_OK: mark the silhouette texture ready
    }
    context->r[9] = 0x80000000u;  // emulate `lis r9,0x8000`
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019BufCreatorRet + 4));
    return true;
  }

  // JD2019 silhouette gate FORCE at 0x82B439DC: emulate `lwz r10,0x7C(r11)` but
  // floor it non-zero so the creator passes the "NUI graphics ready" gate.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019CreatorGfxARead) {
    const uint32_t r11 = static_cast<uint32_t>(context->r[11]);
    uint32_t val = 0;
    if (auto* p = memory->TranslateVirtual<uint8_t*>(r11 + 0x7Cu)) {
      val = xe::load_and_swap<uint32_t>(p);  // the real gfxA value
    }
    if (val == 0) {
      val = 1;  // floor to non-zero: pass the readiness gate
    }
    context->r[10] = val;  // emulate `lwz r10,0x7C(r11)` with the floored value
    static std::atomic<uint32_t> gate_calls{0};
    const uint32_t n = gate_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 4 || (n & (n - 1)) == 0) {
      auto rd = [&](uint32_t ea) -> uint32_t {
        if (auto* p = memory->TranslateVirtual<uint8_t*>(ea)) {
          return xe::load_and_swap<uint32_t>(p);
        }
        return 0xDEADDEADu;
      };
      const uint32_t gfxc = rd(kJd2019GfxGlobalC);
      uint32_t key[6] = {0}, sta[6] = {0};
      for (int i = 0; i < 6; ++i) {
        key[i] = rd(gfxc + 0x224u + i * 0x160u);
        sta[i] = rd(gfxc + 0x228u + i * 0x160u);
      }
      XELOGW(
          "JD2019 silhouette gate-force #{} gfxA->{:08X} | gfxC={:08X} streamtbl "
          "key/state: [0]{:08X}/{} [1]{:08X}/{} [2]{:08X}/{} [3]{:08X}/{} "
          "[4]{:08X}/{} [5]{:08X}/{}",
          n, static_cast<uint32_t>(val), gfxc, key[0], sta[0], key[1], sta[1],
          key[2], sta[2], key[3], sta[3], key[4], sta[4], key[5], sta[5]);
    }
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(
        kJd2019CreatorGfxARead + 4));
    return true;
  }

  // JD2019 engagement getter at 0x8269F104: emulate `mr r3,r5` and run normally
  // (the engine's own VMX transform produces the cursor from the fed engage block).
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kRead &&
      jd_recovery_title && guest_pc == kJd2019EngagePatch) {
    const uint32_t bone = static_cast<uint32_t>(context->r[6]);
    static std::atomic<uint32_t> engage_count{0};
    const uint32_t n = engage_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGW(
          "JD2019 engage getter #{} bone={} -> running engine VMX transform "
          "(no inject; slot forced 0, engage block fed)",
          n, bone);
    }
    context->r[3] = context->r[5];  // emulate `mr r3,r5`
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019EngageNormalResume));
    return true;
  }

  // JD2019 adapter cursor-basis force at 0x82D6DB04: stamp device+0x120 and
  // device+0x3190 with a valid mirror quaternion, then emulate `li r23,673`.
  if (ex->code() == Exception::Code::kAccessViolation &&
      jd_recovery_title && guest_pc == kJd2019AdapterBasisForce) {
    const uint32_t device = static_cast<uint32_t>(context->r[28]);
    if (device) {
      auto put = [&](uint32_t off, float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        if (auto* p = memory->TranslateVirtual<uint8_t*>(device + off)) {
          xe::store_and_swap<uint32_t>(p, u);
        }
      };
      for (uint32_t base_off : {0x120u, 0x3190u}) {
        put(base_off + 0, 0.004f);
        put(base_off + 4, 0.750f);
        put(base_off + 8, 0.020f);
        put(base_off + 12, 0.0f);
      }
    }
    context->r[23] = 673;  // emulate `li r23,673`
    ex->set_resume_pc(
        guest_function->MapGuestAddressToMachineCode(kJd2019AdapterBasisResume));
    return true;
  }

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

      // Forward non-NUI textures to the original direct branch target.
      context->lr = guest_pc + sizeof(uint32_t);
      for (auto* fn : processor()->FindFunctionsWithAddress(lock_rect_target)) {
        if (fn && fn->is_guest()) {
          auto* target_fn = static_cast<cpu::GuestFunction*>(fn);
          ex->set_resume_pc(
              target_fn->MapGuestAddressToMachineCode(lock_rect_target));
          return true;
        }
      }
      return false;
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
      for (auto* fn :
           processor()->FindFunctionsWithAddress(unlock_rect_target)) {
        if (fn && fn->is_guest()) {
          auto* target_fn = static_cast<cpu::GuestFunction*>(fn);
          ex->set_resume_pc(
              target_fn->MapGuestAddressToMachineCode(unlock_rect_target));
          return true;
        }
      }
      return false;
    }
  }

  {
    const uint32_t image_open =
        g_nui_image_stream_open_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && image_open && guest_pc == image_open) {
      const uint32_t image_type = static_cast<uint32_t>(context->r[3]);
      const uint32_t resolution = static_cast<uint32_t>(context->r[4]);
      const uint32_t frame_flags = static_cast<uint32_t>(context->r[5]);
      const uint32_t frame_limit = static_cast<uint32_t>(context->r[6]);
      const uint32_t event_handle = static_cast<uint32_t>(context->r[7]);
      const uint32_t stream_out = static_cast<uint32_t>(context->r[8]);
      const bool is_depth_320 = image_type == 0 && resolution == 1;
      const bool is_color_640 = image_type == 1 && resolution == 2;
      const bool is_depth_80 = image_type == 7 && resolution == 0;
      const bool is_depth_color_space =
          (image_type == 4 || image_type == 5) && resolution == 1;
      const bool is_emulated_stream =
          is_depth_320 || is_color_640 || is_depth_80 || is_depth_color_space;

      static std::atomic<uint32_t> open_calls{0};
      const uint32_t n =
          open_calls.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 16 || (n & (n - 1)) == 0 || is_emulated_stream) {
        XELOGW(
            "NUI image open #{} @ {:08X}: type={} res={} flags={:08X} "
            "limit={} event={:08X} out={:08X} emulated={}",
            n, image_open, image_type, resolution, frame_flags, frame_limit,
            event_handle, stream_out, is_emulated_stream ? 1 : 0);
      }

      if (is_emulated_stream && stream_out) {
        if (auto* p = memory->TranslateVirtual<uint8_t*>(stream_out)) {
          const uint32_t stream_handle =
              is_color_640
                  ? kNuiEmulatedColorStreamHandle
                  : is_depth_80 ? kNuiEmulatedMiniDepthStreamHandle
                                : is_depth_color_space
                                      ? kNuiEmulatedDepthColorSpaceStreamHandle
                                      : kNuiEmulatedDepthStreamHandle;
          xe::store_and_swap<uint32_t>(p, stream_handle);
          if (is_color_640) {
            kernel::xam::SetNuiColorFrameEvent(event_handle);
          } else {
            kernel::xam::SetNuiImageFrameEvent(event_handle);
          }
          context->r[3] = 0;
          if (return_to_guest_lr()) {
            return true;
          }
        }
      }

      context->r[12] = context->lr;
      ex->set_resume_pc(
          guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
      return true;
    }
  }

  {
    const uint32_t image_get =
        g_nui_image_stream_get_next_frame_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && image_get && guest_pc == image_get) {
      const uint32_t stream = static_cast<uint32_t>(context->r[3]);
      const uint32_t wait_ms = static_cast<uint32_t>(context->r[4]);
      const uint32_t frame_out = static_cast<uint32_t>(context->r[5]);
      const bool is_depth_stream = stream == kNuiEmulatedDepthStreamHandle;
      const bool is_color_stream = stream == kNuiEmulatedColorStreamHandle;
      const bool is_mini_depth_stream =
          stream == kNuiEmulatedMiniDepthStreamHandle;
      const bool is_depth_color_space_stream =
          stream == kNuiEmulatedDepthColorSpaceStreamHandle;

      if ((is_depth_stream || is_color_stream || is_mini_depth_stream ||
           is_depth_color_space_stream) &&
          frame_out) {
        if (is_color_stream) {
          kernel::xam::ResetNuiColorFrameEvent();
        } else {
          kernel::xam::ResetNuiImageFrameEvent();
        }
        uint32_t node = 0;
        if (is_color_stream) {
          node = kernel::xam::GetNuiColorImageFrameNodeGuestAddress();
        } else if (is_mini_depth_stream) {
          node = kernel::xam::GetNuiMiniDepthImageFrameNodeGuestAddress();
        } else if (is_depth_color_space_stream) {
          node = kernel::xam::GetNuiDepthColorSpaceImageFrameNodeGuestAddress(
              4);
        } else {
          node = kernel::xam::GetNuiImageFrameNodeGuestAddress();
        }
        if (auto* p = memory->TranslateVirtual<uint8_t*>(frame_out)) {
          xe::store_and_swap<uint32_t>(p, node);
          context->r[3] = node ? 0u : kNuiFrameNoData;

          static std::atomic<uint32_t> get_calls{0};
          const uint32_t n =
              get_calls.fetch_add(1, std::memory_order_relaxed) + 1;
          if (n <= 16 || (n & (n - 1)) == 0) {
            XELOGW(
                "NUI image getter #{} @ {:08X}: stream={:08X} wait={} "
                "ppFrame={:08X} node={:08X} result={:08X} lr={:08X}",
                n, image_get, stream, wait_ms, frame_out, node,
                static_cast<uint32_t>(context->r[3]),
                static_cast<uint32_t>(context->lr));
          }
          if (n == 1) {
            const uint32_t caller_pc = static_cast<uint32_t>(context->lr);
            XELOGI(
                "NUI image getter caller registers: r3={:08X} r4={:08X} "
                "r5={:08X} r6={:08X} r7={:08X} r8={:08X} r9={:08X} "
                "r10={:08X} r11={:08X} r12={:08X}",
                static_cast<uint32_t>(context->r[3]),
                static_cast<uint32_t>(context->r[4]),
                static_cast<uint32_t>(context->r[5]),
                static_cast<uint32_t>(context->r[6]),
                static_cast<uint32_t>(context->r[7]),
                static_cast<uint32_t>(context->r[8]),
                static_cast<uint32_t>(context->r[9]),
                static_cast<uint32_t>(context->r[10]),
                static_cast<uint32_t>(context->r[11]),
                static_cast<uint32_t>(context->r[12]));
            uint32_t first_direct_call_target = 0;
            for (uint32_t i = 0; i < 32; ++i) {
              const uint32_t instruction_address =
                  caller_pc + i * sizeof(uint32_t);
              const auto* instruction_ptr =
                  memory->TranslateVirtual<uint8_t*>(instruction_address);
              if (!instruction_ptr) {
                break;
              }
              const uint32_t instruction =
                  xe::load_and_swap<uint32_t>(instruction_ptr);
              XELOGI("NUI image getter caller code {:08X}: {:08X}",
                     instruction_address, instruction);
              if (!first_direct_call_target) {
                first_direct_call_target =
                    NuiDirectBranchTarget(instruction_address, instruction);
              }
            }
            if (first_direct_call_target) {
              XELOGI("NUI image first consumer call target: {:08X}",
                     first_direct_call_target);
              for (uint32_t i = 0; i < 96; ++i) {
                const uint32_t instruction_address =
                    first_direct_call_target + i * sizeof(uint32_t);
                const auto* instruction_ptr =
                    memory->TranslateVirtual<uint8_t*>(instruction_address);
                if (!instruction_ptr) {
                  break;
                }
                XELOGI("NUI image first consumer code {:08X}: {:08X}",
                       instruction_address,
                       xe::load_and_swap<uint32_t>(instruction_ptr));
              }
              FindAndPatchNuiD3DTextureRoutes(memory,
                                              first_direct_call_target);
            }
          }
          if (return_to_guest_lr()) {
            return true;
          }
        }
      }

      context->r[12] = context->lr;
      ex->set_resume_pc(
          guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
      return true;
    }
  }

  {
    const uint32_t image_release =
        g_nui_image_stream_release_frame_hook.load(std::memory_order_relaxed);
    if (nui_hook_fault && image_release && guest_pc == image_release) {
      const uint32_t stream = static_cast<uint32_t>(context->r[3]);
      const uint32_t frame = static_cast<uint32_t>(context->r[4]);
      const uint32_t depth_node =
          kernel::xam::GetNuiImageFrameNodeRawAddress();
      const uint32_t color_node =
          kernel::xam::GetNuiColorImageFrameNodeRawAddress();
      const uint32_t mini_depth_node =
          kernel::xam::GetNuiMiniDepthImageFrameNodeRawAddress();
      const uint32_t depth_color_space_node =
          kernel::xam::GetNuiDepthColorSpaceImageFrameNodeRawAddress();
      if (frame && (frame == depth_node || frame == color_node ||
                    frame == mini_depth_node ||
                    frame == depth_color_space_node)) {
        static std::atomic<uint32_t> release_calls{0};
        const uint32_t n =
            release_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 16 || (n & (n - 1)) == 0) {
          XELOGW(
              "NUI image release #{} @ {:08X}: stream={:08X} frame={:08X} "
              "skipped lr={:08X}",
              n, image_release, stream, frame,
              static_cast<uint32_t>(context->lr));
        }
        if (n == 1) {
          XELOGI(
              "NUI image release caller registers: r3={:08X} r4={:08X} "
              "r5={:08X} r6={:08X} r7={:08X} r8={:08X} r9={:08X} "
              "r10={:08X} r11={:08X} r12={:08X}",
              static_cast<uint32_t>(context->r[3]),
              static_cast<uint32_t>(context->r[4]),
              static_cast<uint32_t>(context->r[5]),
              static_cast<uint32_t>(context->r[6]),
              static_cast<uint32_t>(context->r[7]),
              static_cast<uint32_t>(context->r[8]),
              static_cast<uint32_t>(context->r[9]),
              static_cast<uint32_t>(context->r[10]),
              static_cast<uint32_t>(context->r[11]),
              static_cast<uint32_t>(context->r[12]));
        }
        context->r[3] = 0;
        if (return_to_guest_lr()) {
          return true;
        }
      }

      context->r[12] = context->lr;
      ex->set_resume_pc(
          guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
      return true;
    }
  }

  if (nui_hook_fault) {
    const auto* instr_ptr = memory->TranslateVirtual<uint8_t*>(guest_pc);
    const uint32_t instr =
        instr_ptr ? xe::load_and_swap<uint32_t>(instr_ptr) : 0;
    const uint32_t op = instr >> 26;
    const uint32_t rd = (instr >> 21) & 0x1F;
    const uint32_t ra = (instr >> 16) & 0x1F;
    const uint32_t rb = (instr >> 11) & 0x1F;
    bool handled = false;
    bool is_fpr = false;
    bool update = false;
    bool indexed = false;
    int32_t disp = 0;

    if (instr != kNuiFaultingLoadWord) {
      switch (op) {
        case 32:  // lwz
        case 34:  // lbz
        case 40:  // lhz
        case 42:  // lha
          handled = true;
          break;
        case 33:  // lwzu
        case 35:  // lbzu
        case 41:  // lhzu
        case 43:  // lhau
          handled = true;
          update = true;
          break;
        case 48:  // lfs
        case 50:  // lfd
          handled = true;
          is_fpr = true;
          break;
        case 49:  // lfsu
        case 51:  // lfdu
          handled = true;
          is_fpr = true;
          update = true;
          break;
        case 58:  // ld / ldu / lwa
          handled = true;
          update = (instr & 0x3) == 1;
          disp = static_cast<int16_t>(instr & 0xFFFC);
          break;
        case 31:
          indexed = true;
          switch ((instr >> 1) & 0x3FF) {
            case 23:   // lwzx
            case 87:   // lbzx
            case 279:  // lhzx
            case 343:  // lhax
            case 21:   // ldx
              handled = true;
              break;
            case 55:   // lwzux
            case 119:  // lbzux
            case 311:  // lhzux
            case 375:  // lhaux
            case 53:   // ldux
              handled = true;
              update = true;
              break;
            case 535:  // lfsx
            case 599:  // lfdx
              handled = true;
              is_fpr = true;
              break;
            case 567:  // lfsux
            case 631:  // lfdux
              handled = true;
              is_fpr = true;
              update = true;
              break;
          }
          break;
      }
      if (handled && op != 58 && op != 31) {
        disp = static_cast<int16_t>(instr & 0xFFFF);
      }
    }

    if (handled) {
      const uint64_t base = (ra == 0) ? 0 : context->r[ra];
      const uint32_t ea = indexed
                              ? static_cast<uint32_t>(base + context->r[rb])
                              : static_cast<uint32_t>(base + disp);
      if (ea < 0x10000u) {
        if (is_fpr) {
          context->f[rd] = 0.0;
        } else {
          context->r[rd] = 0;
        }
        if (update && ra != 0) {
          context->r[ra] = ea;
        }
        static std::atomic<uint32_t> null_read_count{0};
        const uint32_t n =
            null_read_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 16 || (n & (n - 1)) == 0) {
          XELOGW(
              "Guest null-page read #{} @ {:08X}: instr={:08X} ea={:08X} "
              "dest={}{} -> 0",
              n, guest_pc, instr, ea, is_fpr ? "f" : "r", rd);
        }
        ex->set_resume_pc(
            guest_function->MapGuestAddressToMachineCode(guest_pc + 4));
        return true;
      }
    }
  }

  // Null-page WRITE recovery. The null-read handler above only covers loads, so
  // a STORE through a null pointer (e.g. DataArray::AddRef @0x82429D2C writing an
  // incremented refcount through a null `this` — the gesture system dispatches a
  // Kinect message whose DataArray is null) falls through to the Pause() below
  // and freezes the whole emulator. Skip the offending store (all PPC ops are
  // 4 bytes) and continue, mirroring the X360-like null-page behaviour.
  if (ex->code() == Exception::Code::kAccessViolation &&
      ex->access_violation_operation() ==
          Exception::AccessViolationOperation::kWrite &&
      ex->fault_address() < 0x10000u && guest_function) {
    const uint32_t gpc =
        guest_function->MapMachineCodeToGuestAddress(ex->pc());
    static std::atomic<uint32_t> null_write_count{0};
    const uint32_t n =
        null_write_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || (n & (n - 1)) == 0) {
      XELOGW("Guest null-page write #{} @ {:08X}: addr={:016X} -> skipped", n,
             gpc, ex->fault_address());
    }
    ex->set_resume_pc(guest_function->MapGuestAddressToMachineCode(gpc + 4));
    return true;
  }

  // Within range. Pause the emulator and eat the exception.
  Pause();

  // Dump information into the log.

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
  if (null_device->Initialize()) {
    file_system_->RegisterDevice(std::move(null_device));
  }

  // Reset state.
  title_id_ = std::nullopt;
  title_name_ = "";
  title_version_ = "";
  display_window_->SetIcon(nullptr, 0);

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

  InstallNuiSkeletonInjector(memory());
  if (IsJustDance2019TitleId(title_id())) {
    InstallJustDance2019NuiProbes(memory());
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

  return X_STATUS_SUCCESS;
}

}  // namespace xe
