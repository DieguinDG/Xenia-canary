/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2025 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "xenia/base/logging.h"
#include "xenia/memory.h"

#if XE_PLATFORM_WIN32
#include "xenia/base/platform_win.h"
#endif  // XE_PLATFORM_WIN32

#include "xenia/emulator.h"
#include "xenia/kernel/kernel_flags.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xam/xam_private.h"
#include "xenia/kernel/xevent.h"
#include "xenia/ui/imgui_dialog.h"
#include "xenia/ui/imgui_drawer.h"
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app_context.h"
#include "xenia/xbox.h"

namespace xe {
namespace kernel {
namespace xam {
// https://web.cs.ucdavis.edu/~okreylos/ResDev/Kinect/MainPage.html

constexpr uint32_t kNuiInvalidTrackingId = 0;
constexpr uint32_t kNuiSyntheticTrackingId = 1;
constexpr uint32_t kNuiSkeletonCount = 6;
constexpr uint32_t kNuiSkeletonPositionCount = 20;
constexpr uint32_t kNuiSkeletonPositionOnly = 1;
constexpr uint32_t kNuiSkeletonTracked = 2;
constexpr int32_t kNuiSkeletonPositionInferred = 1;
constexpr int32_t kNuiSkeletonPositionTracked = 2;
constexpr uint32_t kNuiStatusDisconnected = 0;
constexpr uint32_t kNuiStatusConnected = 1;
constexpr uint32_t kNuiBodyStatusTracked = 2;
constexpr uint32_t kNuiHardwareStatusConnected = 0x00000001;
constexpr uint32_t kNuiHardwareStatusReady = 0x00000002;
constexpr uint32_t kNuiHardwareStatusActive = 0x00000008;

struct X_NUI_VECTOR4 {
  xe::be<float> x;
  xe::be<float> y;
  xe::be<float> z;
  xe::be<float> w;
};
static_assert(sizeof(X_NUI_VECTOR4) == 16, "NUI Vector4 size must match XDK");

struct X_NUI_SKELETON_DATA {
  xe::be<int32_t> tracking_state;
  xe::be<uint32_t> tracking_id;
  xe::be<uint32_t> enrollment_index;
  xe::be<uint32_t> user_index;
  X_NUI_VECTOR4 position;
  X_NUI_VECTOR4 skeleton_positions[kNuiSkeletonPositionCount];
  xe::be<int32_t> skeleton_position_tracking_state[kNuiSkeletonPositionCount];
  xe::be<uint32_t> quality_flags;
  xe::be<uint32_t> padding[3];
};
static_assert(sizeof(X_NUI_SKELETON_DATA) == 448,
              "NUI skeleton data size must match XDK");

#pragma pack(push, 16)
struct X_NUI_SKELETON_FRAME {
  xe::be<int64_t> timestamp;
  xe::be<uint32_t> frame_number;
  xe::be<uint32_t> flags;
  X_NUI_VECTOR4 floor_clip_plane;
  X_NUI_VECTOR4 normal_to_gravity;
  X_NUI_SKELETON_DATA skeleton_data[kNuiSkeletonCount];
};
#pragma pack(pop)
static_assert(sizeof(X_NUI_SKELETON_FRAME) == 2736,
              "NUI skeleton frame size must match XDK");

inline bool IsNuiJointUsable(int32_t state) {
  return state == kNuiSkeletonPositionTracked ||
         state == kNuiSkeletonPositionInferred;
}

template <typename SkeletonData>
uint32_t CountUsableNuiJoints(const SkeletonData& skeleton) {
  uint32_t count = 0;
  for (uint32_t i = 0; i < kNuiSkeletonPositionCount; ++i) {
    if (IsNuiJointUsable(
            static_cast<int32_t>(skeleton.skeleton_position_tracking_state[i]))) {
      ++count;
    }
  }
  return count;
}

template <typename SkeletonData>
bool HasUsableNuiSkeletonJoints(const SkeletonData& skeleton) {
  if (static_cast<uint32_t>(skeleton.tracking_state) != kNuiSkeletonTracked ||
      static_cast<uint32_t>(skeleton.tracking_id) == kNuiInvalidTrackingId) {
    return false;
  }

  return CountUsableNuiJoints(skeleton) >= 8;
}

constexpr uint32_t kXamNuiFrameNoData = 0x83010001u;
constexpr uint32_t kNuiD3DDepthWidth = 320;
constexpr uint32_t kNuiD3DDepthHeight = 240;
constexpr uint32_t kNuiD3DColorWidth = 640;
constexpr uint32_t kNuiD3DColorHeight = 480;
constexpr uint32_t kNuiD3DColorPitch = kNuiD3DColorWidth * 4;
constexpr uint32_t kNuiD3DDepthStridePixels = 384;
constexpr uint32_t kNuiD3DDepthPitch =
    kNuiD3DDepthStridePixels * sizeof(uint16_t);
constexpr uint32_t kNuiD3DMiniDepthWidth = 80;
constexpr uint32_t kNuiD3DMiniDepthHeight = 60;
constexpr uint32_t kNuiD3DMiniDepthStridePixels = 128;
constexpr uint32_t kNuiD3DMiniDepthPitch =
    kNuiD3DMiniDepthStridePixels * sizeof(uint16_t);
constexpr uint32_t kNuiD3DCommonTypeTexture = 3;
constexpr uint32_t kNuiD3DCommonD3DCreated = 0x00100000;
constexpr uint32_t kNuiD3DCommonCpuCachedMemory = 0x00200000;
constexpr uint32_t kNuiD3DFlushInitialValue = 0xFFFF0000;
constexpr uint32_t kNuiD3DTextureObjectSize = 128;
constexpr uint32_t kNuiD3DTextureIdentifier = 0x4E554954;  // "NUIT"
constexpr uint32_t kNuiD3DTextureFormatOffset = 0x1C;
constexpr uint32_t kNuiGpuTextureFetchTypeTexture = 2;
constexpr uint32_t kNuiGpuTextureSignUnsigned = 0;
constexpr uint32_t kNuiGpuTextureClampToEdge = 2;
constexpr uint32_t kNuiGpuTextureFormat16 = 24;
constexpr uint32_t kNuiGpuEndian8In16 = 1;
constexpr uint32_t kNuiGpuRequestSize256Bit = 0;
constexpr uint32_t kNuiGpuNumFormatInteger = 1;
constexpr uint32_t kNuiGpuSwizzleABGR =
    0 | (1u << 3) | (2u << 6) | (3u << 9);
constexpr uint32_t kNuiGpuTextureFilterPoint = 0;
constexpr uint32_t kNuiGpuMipFilterBaseMap = 2;
constexpr uint32_t kNuiGpuAnisoDisabled = 0;
constexpr uint32_t kNuiGpuDimension2D = 1;

struct X_D3DLOCKED_RECT {
  xe::be<int32_t> pitch;
  xe::be<uint32_t> bits;
};
static_assert(sizeof(X_D3DLOCKED_RECT) == 8,
              "D3DLOCKED_RECT size must match XDK");

struct X_RECT {
  xe::be<int32_t> left;
  xe::be<int32_t> top;
  xe::be<int32_t> right;
  xe::be<int32_t> bottom;
};
static_assert(sizeof(X_RECT) == 16, "RECT size must match XDK");

#if XE_PLATFORM_WIN32
constexpr DWORD kNuiInitializeFlagUsesDepthAndPlayerIndex = 0x00000001;
constexpr DWORD kNuiInitializeFlagUsesColor = 0x00000002;
constexpr DWORD kNuiInitializeFlagUsesSkeleton = 0x00000008;
constexpr DWORD kNuiInitializeFlags =
    kNuiInitializeFlagUsesDepthAndPlayerIndex |
    kNuiInitializeFlagUsesColor |
    kNuiInitializeFlagUsesSkeleton;
constexpr DWORD kNuiSkeletonTrackingAutomatic = 0;
constexpr DWORD kNuiSkeletonTrackingFlagTitleSetsTrackedSkeletons = 0x00000002;
constexpr DWORD kNuiSkeletonPollWaitMs = 40;
constexpr auto kNuiTrackedSkeletonHoldDuration = std::chrono::seconds(30);
constexpr DWORD kNuiImageStreamFlagSuppressNoFrameData = 0x00010000;
constexpr DWORD kNuiImageStreamFrameLimit = 2;
constexpr int kNuiImageTypeDepthAndPlayerIndex = 0;
constexpr int kNuiImageTypeColor = 1;
constexpr int kNuiImageTypeDepthAndPlayerIndexInColorSpace = 4;
constexpr int kNuiImageTypeDepthInColorSpace = 5;
constexpr int kNuiImageTypeDepthAndPlayerIndex80x60 = 7;
constexpr int kNuiImageResolution320x240 = 1;
constexpr int kNuiImageResolution640x480 = 2;
constexpr int kNuiImageResolution80x60 = 0;
constexpr uint32_t kNuiDepthWidth = 320;
constexpr uint32_t kNuiDepthHeight = 240;
constexpr uint32_t kNuiColorWidth = 640;
constexpr uint32_t kNuiColorHeight = 480;
constexpr HRESULT kNuiFrameNoData = static_cast<HRESULT>(0x83010001u);

bool EnsureKinectComInitializedForCurrentThread() {
  struct ThreadComState {
    ThreadComState() {
      hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
      should_uninitialize = hr == S_OK || hr == S_FALSE;
    }
    ~ThreadComState() {
      if (should_uninitialize) {
        CoUninitialize();
      }
    }

    HRESULT hr = E_FAIL;
    bool should_uninitialize = false;
  };

  thread_local ThreadComState com_state;
  if (FAILED(com_state.hr) && com_state.hr != RPC_E_CHANGED_MODE) {
    static std::atomic_bool logged_failure{false};
    if (!logged_failure.exchange(true, std::memory_order_relaxed)) {
      XELOGW("Kinect v1 COM initialization failed: {:08X}",
             static_cast<uint32_t>(com_state.hr));
    }
    return false;
  }
  return true;
}

std::string GetNuiBackendName() {
  std::string backend = cvars::xam_nui_backend;
  std::transform(backend.begin(), backend.end(), backend.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return backend;
}

bool IsRealKinectBackendRequested() {
  const std::string backend = GetNuiBackendName();
  if (backend == "fake" || backend == "stub" || backend == "disabled") {
    return false;
  }
  if (cvars::xam_nui_use_real_kinect) {
    return true;
  }
  return backend == "auto" || backend == "sdk" || backend == "real" ||
         backend == "kinect" || backend == "kinect_sdk";
}

struct NuiVector4 {
  FLOAT x;
  FLOAT y;
  FLOAT z;
  FLOAT w;
};
static_assert(sizeof(NuiVector4) == 16, "NUI Vector4 size must match SDK");

struct NuiSkeletonData {
  int32_t tracking_state;
  DWORD tracking_id;
  DWORD enrollment_index;
  DWORD user_index;
  NuiVector4 position;
  NuiVector4 skeleton_positions[kNuiSkeletonPositionCount];
  int32_t skeleton_position_tracking_state[kNuiSkeletonPositionCount];
  DWORD quality_flags;
};
static_assert(sizeof(NuiSkeletonData) == 436,
              "NUI skeleton data size must match SDK");

#pragma pack(push, 16)
struct NuiSkeletonFrame {
  LARGE_INTEGER timestamp;
  DWORD frame_number;
  DWORD flags;
  NuiVector4 floor_clip_plane;
  NuiVector4 normal_to_gravity;
  NuiSkeletonData skeleton_data[kNuiSkeletonCount];
};
#pragma pack(pop)
static_assert(sizeof(NuiSkeletonFrame) == 2664,
              "NUI skeleton frame size must match SDK");

struct NuiImageViewArea {
  int32_t digital_zoom;
  LONG center_x;
  LONG center_y;
};
static_assert(sizeof(NuiImageViewArea) == 12,
              "NUI image view area size must match SDK");

struct NuiLockedRect {
  INT pitch;
  int size;
  BYTE* bits;
};
static_assert(sizeof(NuiLockedRect) == 16,
              "NUI locked rect size must match SDK");

struct NuiSurfaceDesc {
  UINT width;
  UINT height;
};
static_assert(sizeof(NuiSurfaceDesc) == 8,
              "NUI surface desc size must match SDK");

struct NuiFrameTexture : public IUnknown {
  virtual int STDMETHODCALLTYPE BufferLen() = 0;
  virtual int STDMETHODCALLTYPE Pitch() = 0;
  virtual HRESULT STDMETHODCALLTYPE LockRect(UINT level, NuiLockedRect* rect,
                                             RECT* source_rect,
                                             DWORD flags) = 0;
  virtual HRESULT STDMETHODCALLTYPE GetLevelDesc(UINT level,
                                                 NuiSurfaceDesc* desc) = 0;
  virtual HRESULT STDMETHODCALLTYPE UnlockRect(UINT level) = 0;
};

struct NuiImageFrame {
  LARGE_INTEGER timestamp;
  DWORD frame_number;
  int32_t image_type;
  int32_t resolution;
  NuiFrameTexture* frame_texture;
  DWORD frame_flags;
  NuiImageViewArea view_area;
};
static_assert(sizeof(NuiImageFrame) == 48,
              "NUI image frame size must match SDK on Win64");

struct INuiSensor {
  virtual HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid,
                                                  void** object) = 0;
  virtual ULONG STDMETHODCALLTYPE AddRef() = 0;
  virtual ULONG STDMETHODCALLTYPE Release() = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiInitialize(DWORD flags) = 0;
  virtual void STDMETHODCALLTYPE NuiShutdown() = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiSetFrameEndEvent(HANDLE event,
                                                        DWORD flags) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiImageStreamOpen(
      int image_type, int resolution, DWORD frame_flags, DWORD frame_limit,
      HANDLE next_frame_event, HANDLE* stream_handle) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiImageStreamSetImageFrameFlags(
      HANDLE stream, DWORD flags) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiImageStreamGetImageFrameFlags(
      HANDLE stream, DWORD* flags) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiImageStreamGetNextFrame(
      HANDLE stream, DWORD wait_ms, void* image_frame) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiImageStreamReleaseFrame(
      HANDLE stream, void* image_frame) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiImageGetColorPixelCoordinatesFromDepthPixel(
      int color_resolution, const void* view_area, LONG depth_x, LONG depth_y,
      USHORT depth_value, LONG* color_x, LONG* color_y) = 0;
  virtual HRESULT STDMETHODCALLTYPE
  NuiImageGetColorPixelCoordinatesFromDepthPixelAtResolution(
      int color_resolution, int depth_resolution, const void* view_area,
      LONG depth_x, LONG depth_y, USHORT depth_value, LONG* color_x,
      LONG* color_y) = 0;
  virtual HRESULT STDMETHODCALLTYPE
  NuiImageGetColorPixelCoordinateFrameFromDepthPixelFrameAtResolution(
      int color_resolution, int depth_resolution, DWORD depth_value_count,
      USHORT* depth_values, DWORD color_coordinate_count,
      LONG* color_coordinates) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiCameraElevationSetAngle(LONG angle) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiCameraElevationGetAngle(LONG* angle) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiSkeletonTrackingEnable(
      HANDLE next_frame_event, DWORD flags) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiSkeletonTrackingDisable() = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiSkeletonSetTrackedSkeletons(
      DWORD* tracking_ids) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiSkeletonGetNextFrame(
      DWORD wait_ms, NuiSkeletonFrame* skeleton_frame) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiTransformSmooth(
      NuiSkeletonFrame* skeleton_frame, const void* smoothing_params) = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiGetAudioSource(void** audio_source) = 0;
  virtual int STDMETHODCALLTYPE NuiInstanceIndex() = 0;
  virtual wchar_t* STDMETHODCALLTYPE NuiDeviceConnectionId() = 0;
  virtual wchar_t* STDMETHODCALLTYPE NuiUniqueId() = 0;
  virtual wchar_t* STDMETHODCALLTYPE NuiAudioArrayId() = 0;
  virtual HRESULT STDMETHODCALLTYPE NuiStatus() = 0;
};

class KinectV1SkeletonRuntime {
 public:
  ~KinectV1SkeletonRuntime() { Shutdown(); }

  bool IsEnabled() const { return IsRealKinectBackendRequested(); }

  bool EnsureStarted() {
    if (!IsEnabled() || !EnsureKinectComInitializedForCurrentThread()) {
      return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (started_) {
      return true;
    }
    if (!LoadSdk()) {
      return false;
    }

    if (nui_get_sensor_count_) {
      int sensor_count = 0;
      const HRESULT count_hr = nui_get_sensor_count_(&sensor_count);
      XELOGI("Kinect v1 NuiGetSensorCount: hr={:08X} count={}",
             static_cast<uint32_t>(count_hr), sensor_count);
      sensor_count_ = SUCCEEDED(count_hr) ? sensor_count : 0;
    }
    if (sensor_count_ > 0) {
      OpenBestSensor();
    }

    const HRESULT init_hr =
        sensor_ ? sensor_->NuiInitialize(kNuiInitializeFlags)
                : nui_initialize_(kNuiInitializeFlags);
    if (FAILED(init_hr)) {
      LogFailureOnce("NuiInitialize failed", init_hr);
      ReleaseSensor();
      return false;
    }

    started_ = true;
    XELOGI("Kinect v1 SDK initialized for XAM NUI skeleton/depth/color tracking");
    EnableSkeletonTracking();
    OpenDepthStream();
    OpenColorStream();
    PollSkeletonFrameOnce(static_cast<DWORD>(
        std::max<int32_t>(0, cvars::xam_nui_initial_skeleton_wait_ms)));
    StartSkeletonPoller();
    StartColorPoller();
    return true;
  }

  bool IsReady() { return EnsureStarted(); }

  void Shutdown() {
    StopSkeletonPoller();
    StopColorPoller();
    EnsureKinectComInitializedForCurrentThread();
    std::lock_guard<std::mutex> lock(mutex_);
    if (sensor_) {
      sensor_->NuiSkeletonTrackingDisable();
    }
    if (started_) {
      if (sensor_) {
        sensor_->NuiShutdown();
      } else if (nui_shutdown_) {
        nui_shutdown_();
      }
      XELOGI("Kinect v1 SDK shut down");
    }
    ReleaseSensor();
    if (module_) {
      FreeLibrary(module_);
      module_ = nullptr;
    }
    CloseKinectEvent();
    started_ = false;
  }

  uint32_t TrackedSkeletonCount() const {
    return tracked_skeleton_count_.load(std::memory_order_relaxed);
  }

  uint32_t BestTrackingId() const {
    return best_tracking_id_.load(std::memory_order_relaxed);
  }

  uint32_t LatestSkeletonFrameNumber() const {
    return latest_skeleton_frame_number_.load(std::memory_order_relaxed);
  }

  void SetSkeletonFrameEventHandle(uint32_t event_handle) {
    if (event_handle) {
      auto event =
          kernel_state()
              ? kernel_state()->object_table()->LookupObject<XEvent>(
                    event_handle)
              : nullptr;
      if (!event) {
        static std::atomic<uint32_t> rejected_event_count{0};
        const uint32_t n =
            rejected_event_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
          XELOGW(
              "Kinect v1 rejected non-event skeleton frame handle #{}: "
              "{:08X}",
              n, event_handle);
        }
        return;
      }
    }
    const uint32_t previous =
        skeleton_frame_event_handle_.exchange(event_handle,
                                              std::memory_order_relaxed);
    if (previous != event_handle) {
      XELOGI("Kinect v1 skeleton frame event handle set: {:08X}",
             event_handle);
    }
  }

  void ResetSkeletonFrameEvent() {
    const uint32_t event_handle =
        skeleton_frame_event_handle_.load(std::memory_order_relaxed);
    if (!event_handle || !kernel_state()) {
      return;
    }
    auto event = kernel_state()->object_table()->LookupObject<XEvent>(
        event_handle);
    if (event) {
      event->Reset();
    }
  }

  void SetImageFrameEventHandle(uint32_t event_handle) {
    const uint32_t previous =
        image_frame_event_handle_.exchange(event_handle,
                                           std::memory_order_relaxed);
    if (previous != event_handle) {
      XELOGI("Kinect v1 NUI image frame event handle set: {:08X}",
             event_handle);
    }
  }

  void SignalImageFrameEvent() {
    const uint32_t event_handle =
        image_frame_event_handle_.load(std::memory_order_relaxed);
    if (!event_handle || !kernel_state()) {
      return;
    }
    auto event = kernel_state()->object_table()->LookupObject<XEvent>(
        event_handle);
    if (event) {
      event->Set(0, false);
    }
  }

  void ResetImageFrameEvent() {
    const uint32_t event_handle =
        image_frame_event_handle_.load(std::memory_order_relaxed);
    if (!event_handle || !kernel_state()) {
      return;
    }
    auto event = kernel_state()->object_table()->LookupObject<XEvent>(
        event_handle);
    if (event) {
      event->Reset();
    }
  }

  void SetColorFrameEventHandle(uint32_t event_handle) {
    const uint32_t previous =
        color_frame_event_handle_.exchange(event_handle,
                                           std::memory_order_relaxed);
    if (previous != event_handle) {
      XELOGI("Kinect v1 NUI color frame event handle set: {:08X}",
             event_handle);
    }
  }

  void SignalColorFrameEvent() {
    const uint32_t event_handle =
        color_frame_event_handle_.load(std::memory_order_relaxed);
    if (!event_handle || !kernel_state()) {
      return;
    }
    auto event = kernel_state()->object_table()->LookupObject<XEvent>(
        event_handle);
    if (event) {
      event->Set(0, false);
    }
  }

  void ResetColorFrameEvent() {
    const uint32_t event_handle =
        color_frame_event_handle_.load(std::memory_order_relaxed);
    if (!event_handle || !kernel_state()) {
      return;
    }
    auto event = kernel_state()->object_table()->LookupObject<XEvent>(
        event_handle);
    if (event) {
      event->Reset();
    }
  }

  bool CopyLatestSkeletonFrame(X_NUI_SKELETON_FRAME* frame) const {
    if (!frame || latest_skeleton_frame_number_.load(
                      std::memory_order_relaxed) == 0) {
      return false;
    }
    std::lock_guard<std::mutex> lock(latest_skeleton_frame_mutex_);
    *frame = latest_skeleton_frame_;
    return true;
  }

  bool WaitForTrackedSkeletonFrame(uint32_t wait_ms) {
    if (!EnsureStarted()) {
      return false;
    }
    if (TrackedSkeletonCount() != 0 && LatestSkeletonFrameNumber() != 0) {
      return true;
    }
    if (wait_ms == 0) {
      return false;
    }

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    do {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        break;
      }
      const auto remaining_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
              .count();
      PollSkeletonFrameOnce(static_cast<DWORD>(
          std::clamp<int64_t>(remaining_ms, 1, kNuiSkeletonPollWaitMs)));
      if (TrackedSkeletonCount() != 0 && LatestSkeletonFrameNumber() != 0) {
        return true;
      }
    } while (std::chrono::steady_clock::now() < deadline);
    return TrackedSkeletonCount() != 0 && LatestSkeletonFrameNumber() != 0;
  }

  bool HasDepthFrame() const {
    return depth_guest_valid_.load(std::memory_order_relaxed);
  }

  int64_t DepthTimestamp() const {
    return latest_depth_timestamp_.load(std::memory_order_relaxed);
  }

  uint32_t DepthFrameNumber() const {
    return latest_depth_frame_number_.load(std::memory_order_relaxed);
  }

  uint32_t DepthGuestAddress() const {
    return HasDepthFrame() ? depth_guest_addr_.load(std::memory_order_relaxed)
                           : 0;
  }

  uint32_t Depth384GuestAddress() const {
    return HasDepthFrame()
               ? depth384_guest_addr_.load(std::memory_order_relaxed)
               : 0;
  }

  uint32_t MiniDepthGuestAddress() const {
    return HasDepthFrame()
               ? mini_depth_guest_addr_.load(std::memory_order_relaxed)
               : 0;
  }

  uint32_t Mini128DepthGuestAddress() const {
    return HasDepthFrame()
               ? mini128_depth_guest_addr_.load(std::memory_order_relaxed)
               : 0;
  }

  bool HasColorFrame() const {
    return color_guest_valid_.load(std::memory_order_relaxed);
  }

  int64_t ColorTimestamp() const {
    return latest_color_timestamp_.load(std::memory_order_relaxed);
  }

  uint32_t ColorFrameNumber() const {
    return latest_color_frame_number_.load(std::memory_order_relaxed);
  }

  uint32_t ColorGuestAddress() const {
    return HasColorFrame() ? color_guest_addr_.load(std::memory_order_relaxed)
                           : 0;
  }

 private:
  using NuiInitializeFn = HRESULT(WINAPI*)(DWORD);
  using NuiShutdownFn = VOID(WINAPI*)();
  using NuiGetSensorCountFn = HRESULT(WINAPI*)(int*);
  using NuiCreateSensorByIndexFn = HRESULT(WINAPI*)(int, INuiSensor**);
  using NuiImageStreamOpenFn =
      HRESULT(WINAPI*)(int, int, DWORD, DWORD, HANDLE, HANDLE*);
  using NuiImageStreamGetNextFrameFn =
      HRESULT(WINAPI*)(HANDLE, DWORD, const NuiImageFrame**);
  using NuiImageStreamReleaseFrameFn =
      HRESULT(WINAPI*)(HANDLE, const NuiImageFrame*);
  using NuiSkeletonTrackingEnableFn = HRESULT(WINAPI*)(HANDLE, DWORD);
  using NuiSkeletonGetNextFrameFn = HRESULT(WINAPI*)(DWORD, NuiSkeletonFrame*);
  using NuiSkeletonSetTrackedSkeletonsFn = HRESULT(WINAPI*)(DWORD*);
  using NuiTransformSmoothFn = HRESULT(WINAPI*)(NuiSkeletonFrame*, const void*);

  template <typename T>
  T LoadProc(const char* name) {
    return reinterpret_cast<T>(GetProcAddress(module_, name));
  }

  bool LoadSdk() {
    if (module_) {
      return nui_initialize_ && nui_shutdown_ && HasSkeletonFrameReader();
    }
    module_ = LoadLibraryW(L"Kinect10.dll");
    if (!module_) {
      LogFailureOnce("Kinect10.dll was not found",
                     HRESULT_FROM_WIN32(GetLastError()));
      return false;
    }
    nui_initialize_ = LoadProc<NuiInitializeFn>("NuiInitialize");
    nui_shutdown_ = LoadProc<NuiShutdownFn>("NuiShutdown");
    nui_get_sensor_count_ = LoadProc<NuiGetSensorCountFn>("NuiGetSensorCount");
    nui_create_sensor_by_index_ =
        LoadProc<NuiCreateSensorByIndexFn>("NuiCreateSensorByIndex");
    nui_image_stream_open_ =
        LoadProc<NuiImageStreamOpenFn>("NuiImageStreamOpen");
    nui_image_stream_get_next_frame_ =
        LoadProc<NuiImageStreamGetNextFrameFn>("NuiImageStreamGetNextFrame");
    nui_image_stream_release_frame_ =
        LoadProc<NuiImageStreamReleaseFrameFn>("NuiImageStreamReleaseFrame");
    nui_skeleton_tracking_enable_ =
        LoadProc<NuiSkeletonTrackingEnableFn>("NuiSkeletonTrackingEnable");
    nui_skeleton_get_next_frame_ =
        LoadProc<NuiSkeletonGetNextFrameFn>("NuiSkeletonGetNextFrame");
    nui_skeleton_set_tracked_skeletons_ =
        LoadProc<NuiSkeletonSetTrackedSkeletonsFn>(
            "NuiSkeletonSetTrackedSkeletons");
    nui_transform_smooth_ =
        LoadProc<NuiTransformSmoothFn>("NuiTransformSmooth");
    if (!nui_initialize_ || !nui_shutdown_ || !HasSkeletonFrameReader()) {
      LogFailureOnce("Kinect10.dll is missing required NUI skeleton exports",
                     E_FAIL);
      return false;
    }
    return true;
  }

  bool OpenBestSensor() {
    if (!nui_create_sensor_by_index_ || sensor_count_ <= 0) {
      return false;
    }
    for (int i = 0; i < sensor_count_; ++i) {
      INuiSensor* candidate = nullptr;
      const HRESULT create_hr = nui_create_sensor_by_index_(i, &candidate);
      if (FAILED(create_hr) || !candidate) {
        continue;
      }
      const HRESULT status_hr = candidate->NuiStatus();
      XELOGI("Kinect v1 sensor[{}] status={:08X}", i,
             static_cast<uint32_t>(status_hr));
      if (SUCCEEDED(status_hr)) {
        sensor_ = candidate;
        return true;
      }
      candidate->Release();
    }
    return false;
  }

  void ReleaseSensor() {
    if (sensor_) {
      sensor_->Release();
      sensor_ = nullptr;
    }
  }

  bool HasSkeletonFrameReader() const {
    return sensor_ || nui_skeleton_get_next_frame_;
  }

  void EnableSkeletonTracking() {
    if ((!sensor_ && !nui_skeleton_tracking_enable_) ||
        !HasSkeletonFrameReader()) {
      return;
    }
    if (!skeleton_event_) {
      skeleton_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    }
    const int32_t configured_flags = cvars::xam_nui_skeleton_tracking_flags;
    // Force TITLE_SETS_TRACKED_SKELETONS so we can explicitly request FULL
    // skeletal tracking (real joints) of the detected player via
    // NuiSkeletonSetTrackedSkeletons. In plain automatic mode the SDK was only
    // delivering POSITION-ONLY skeletons here (center position, no limb joints),
    // so the hand cursor stayed at (0,0,0) and the title's "raise your hand"
    // navigation never worked. With this flag set we drive SetTrackedSkeletons
    // from the poller whenever a position-only skeleton appears.
    const DWORD tracking_flags =
        (configured_flags >= 0 ? static_cast<DWORD>(configured_flags)
                               : kNuiSkeletonTrackingAutomatic) |
        kNuiSkeletonTrackingFlagTitleSetsTrackedSkeletons;
    const HRESULT hr =
        sensor_ ? sensor_->NuiSkeletonTrackingEnable(skeleton_event_,
                                                     tracking_flags)
                : nui_skeleton_tracking_enable_(skeleton_event_,
                                                tracking_flags);
    if (FAILED(hr)) {
      XELOGW("Kinect v1 skeleton tracking enable failed: {:08X}",
             static_cast<uint32_t>(hr));
    } else {
      XELOGI("Kinect v1 skeleton tracking enabled with flags {:08X}",
             tracking_flags);
    }
  }

  // Request the SDK FULLY track the given skeleton id (real joints) instead of
  // leaving it position-only. Only valid in TITLE_SETS_TRACKED_SKELETONS mode
  // (which EnableSkeletonTracking forces). Re-requested whenever the host
  // tracking id changes (the v1 sensor churns ids on re-acquire).
  void SetTrackedSkeletons(uint32_t tracking_id) {
    if (tracking_id == 0 || tracking_id == kNuiInvalidTrackingId) {
      return;
    }
    if (last_requested_tracked_id_ == tracking_id) {
      return;
    }
    if (!sensor_ && !nui_skeleton_set_tracked_skeletons_) {
      return;
    }
    DWORD ids[2] = {static_cast<DWORD>(tracking_id), 0};
    const HRESULT hr = sensor_
                           ? sensor_->NuiSkeletonSetTrackedSkeletons(ids)
                           : nui_skeleton_set_tracked_skeletons_(ids);
    if (SUCCEEDED(hr)) {
      last_requested_tracked_id_ = tracking_id;
      XELOGI("Kinect v1 SetTrackedSkeletons({}) -> requesting full tracking",
             tracking_id);
    } else {
      static std::atomic_bool logged{false};
      if (!logged.exchange(true, std::memory_order_relaxed)) {
        XELOGW("Kinect v1 NuiSkeletonSetTrackedSkeletons({}) failed: {:08X}",
               tracking_id, static_cast<uint32_t>(hr));
      }
    }
  }

  void OpenDepthStream() {
    if (depth_stream_ ||
        ((!sensor_ && !nui_image_stream_open_) || !HasImageFrameReader())) {
      return;
    }
    if (!depth_event_) {
      depth_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    }
    // Open the depth+player stream with image-frame flags = 0, matching the
    // working fork. NUI_IMAGE_STREAM_FLAG_SUPPRESS_NO_FRAME_DATA (0x10000)
    // changes the depth stream's buffering/timing and was observed to leave the
    // SDK delivering position-only skeletons with NO player segmentation
    // (player_pixels=0), so full skeletal tracking never engages.
    const DWORD frame_flags = 0;
    const HRESULT hr =
        sensor_ ? sensor_->NuiImageStreamOpen(
                      kNuiImageTypeDepthAndPlayerIndex,
                      kNuiImageResolution320x240, frame_flags,
                      kNuiImageStreamFrameLimit, depth_event_, &depth_stream_)
                : nui_image_stream_open_(
                      kNuiImageTypeDepthAndPlayerIndex,
                      kNuiImageResolution320x240, frame_flags,
                      kNuiImageStreamFrameLimit, depth_event_, &depth_stream_);
    if (FAILED(hr)) {
      XELOGW("Kinect v1 depth stream open failed: {:08X}",
             static_cast<uint32_t>(hr));
      depth_stream_ = nullptr;
    } else {
      XELOGI("Kinect v1 depth+player stream opened: handle={:016X} flags={:08X}",
             static_cast<uint64_t>(reinterpret_cast<uintptr_t>(depth_stream_)),
             frame_flags);
    }
  }

  void OpenColorStream() {
    if (color_stream_ ||
        ((!sensor_ && !nui_image_stream_open_) || !HasImageFrameReader())) {
      return;
    }
    if (!color_event_) {
      color_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    }
    // Image-frame flags = 0, matching the working fork's OpenImageStream.
    const DWORD frame_flags = 0;
    const HRESULT hr =
        sensor_ ? sensor_->NuiImageStreamOpen(
                      kNuiImageTypeColor, kNuiImageResolution640x480,
                      frame_flags, kNuiImageStreamFrameLimit, color_event_,
                      &color_stream_)
                : nui_image_stream_open_(
                      kNuiImageTypeColor, kNuiImageResolution640x480,
                      frame_flags, kNuiImageStreamFrameLimit, color_event_,
                      &color_stream_);
    if (FAILED(hr)) {
      XELOGW("Kinect v1 color stream open failed: {:08X}",
             static_cast<uint32_t>(hr));
      color_stream_ = nullptr;
    } else {
      XELOGI("Kinect v1 color stream opened: handle={:016X} flags={:08X}",
             static_cast<uint64_t>(reinterpret_cast<uintptr_t>(color_stream_)),
             frame_flags);
    }
  }

  HRESULT ReadSkeletonFrame(DWORD wait_ms, NuiSkeletonFrame* frame) {
    return sensor_ ? sensor_->NuiSkeletonGetNextFrame(wait_ms, frame)
                   : nui_skeleton_get_next_frame_(wait_ms, frame);
  }

  bool HasImageFrameReader() const {
    return sensor_ ||
           (nui_image_stream_get_next_frame_ &&
            nui_image_stream_release_frame_);
  }

  HRESULT ReadImageFrame(HANDLE stream, DWORD wait_ms, NuiImageFrame* storage,
                         const NuiImageFrame** frame) {
    if (!frame) {
      return E_POINTER;
    }
    *frame = nullptr;
    if (sensor_) {
      const HRESULT hr =
          sensor_->NuiImageStreamGetNextFrame(stream, wait_ms, storage);
      if (SUCCEEDED(hr)) {
        *frame = storage;
      }
      return hr;
    }
    return nui_image_stream_get_next_frame_(stream, wait_ms, frame);
  }

  void ReleaseImageFrame(HANDLE stream, const NuiImageFrame* frame) {
    if (!frame) {
      return;
    }
    if (sensor_) {
      sensor_->NuiImageStreamReleaseFrame(stream,
                                          const_cast<NuiImageFrame*>(frame));
    } else if (nui_image_stream_release_frame_) {
      nui_image_stream_release_frame_(stream, frame);
    }
  }

  bool PollDepthFrameOnce(DWORD wait_ms) {
    if (!depth_stream_ || !HasImageFrameReader() ||
        !EnsureKinectComInitializedForCurrentThread()) {
      return false;
    }

    NuiImageFrame frame_storage = {};
    const NuiImageFrame* frame = nullptr;
    const HRESULT hr =
        ReadImageFrame(depth_stream_, wait_ms, &frame_storage, &frame);
    if (hr == S_FALSE || hr == kNuiFrameNoData) {
      return false;
    }
    if (FAILED(hr)) {
      static std::atomic<uint32_t> failure_count{0};
      const uint32_t n =
          failure_count.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 8 || (n & (n - 1)) == 0) {
        XELOGW("Kinect v1 depth NuiImageStreamGetNextFrame failed #{}: {:08X}",
               n, static_cast<uint32_t>(hr));
      }
      return false;
    }
    if (!frame || !frame->frame_texture) {
      ReleaseImageFrame(depth_stream_, frame);
      return false;
    }
    const int64_t frame_timestamp = frame->timestamp.QuadPart;
    const uint32_t frame_number = frame->frame_number;

    NuiLockedRect rect = {};
    const HRESULT lock_hr =
        frame->frame_texture->LockRect(0, &rect, nullptr, 0);
    if (FAILED(lock_hr) || !rect.bits ||
        rect.pitch < static_cast<INT>(kNuiDepthWidth * sizeof(uint16_t))) {
      ReleaseImageFrame(depth_stream_, frame);
      return false;
    }

    uint32_t player_pixels = 0;
    uint32_t depth_pixels = 0;
    uint16_t center_depth_mm = 0;
    const uint32_t selected_host_player_index =
        selected_host_player_index_.load(std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(latest_depth_mutex_);
      if (latest_depth_.size() != kNuiDepthWidth * kNuiDepthHeight) {
        latest_depth_.assign(kNuiDepthWidth * kNuiDepthHeight, 0);
      }
      for (uint32_t y = 0; y < kNuiDepthHeight; ++y) {
        const auto* src = reinterpret_cast<const uint16_t*>(
            rect.bits + static_cast<size_t>(y) * rect.pitch);
        auto* dst = &latest_depth_[y * kNuiDepthWidth];
        for (uint32_t x = 0; x < kNuiDepthWidth; ++x) {
          uint16_t packed = src[x];
          const uint16_t host_player_index = packed & 0x7;
          if (selected_host_player_index > 1) {
            if (host_player_index == selected_host_player_index) {
              packed = static_cast<uint16_t>((packed & ~uint16_t(0x7)) | 1);
            } else if (host_player_index == 1) {
              packed = static_cast<uint16_t>(
                  (packed & ~uint16_t(0x7)) | selected_host_player_index);
            }
          }
          dst[x] = packed;
        }
      }
      for (uint16_t packed : latest_depth_) {
        if (packed >> 3) {
          ++depth_pixels;
        }
        if (packed & 0x7) {
          ++player_pixels;
        }
      }
      center_depth_mm =
          latest_depth_[(kNuiDepthHeight / 2) * kNuiDepthWidth +
                        (kNuiDepthWidth / 2)] >>
          3;
      latest_depth_valid_.store(true, std::memory_order_relaxed);
    }

    latest_depth_timestamp_.store(frame_timestamp, std::memory_order_relaxed);
    latest_depth_frame_number_.store(frame_number, std::memory_order_relaxed);
    frame->frame_texture->UnlockRect(0);
    ReleaseImageFrame(depth_stream_, frame);
    const uint32_t n =
        depth_frame_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGI(
          "Kinect v1 depth read #{}: frame={} pitch={} size={} "
          "depth_pixels={} player_pixels={} center_mm={} host_player_index={}",
          n, frame_number, rect.pitch, rect.size, depth_pixels, player_pixels,
          center_depth_mm, selected_host_player_index);
    }
    return true;
  }

  void PublishDepthToGuest() {
    if (!latest_depth_valid_.load(std::memory_order_relaxed) ||
        !kernel_state()) {
      return;
    }
    auto* memory = kernel_state()->memory();
    const uint32_t flat_size = kNuiDepthWidth * kNuiDepthHeight *
                               static_cast<uint32_t>(sizeof(uint16_t));
    uint32_t flat_addr =
        depth_guest_addr_.load(std::memory_order_relaxed);
    if (!flat_addr) {
      flat_addr = memory->SystemHeapAlloc(flat_size);
      if (!flat_addr) {
        return;
      }
      depth_guest_addr_.store(flat_addr, std::memory_order_relaxed);
      XELOGI("Kinect v1 depth guest buffer 320x240 at {:08X}", flat_addr);
    }

    constexpr uint32_t stride_width = 384;
    constexpr uint32_t stride_size =
        stride_width * kNuiDepthHeight * sizeof(uint16_t);
    uint32_t stride_addr =
        depth384_guest_addr_.load(std::memory_order_relaxed);
    if (!stride_addr) {
      stride_addr = memory->SystemHeapAlloc(stride_size);
      if (!stride_addr) {
        return;
      }
      depth384_guest_addr_.store(stride_addr, std::memory_order_relaxed);
      XELOGI("Kinect v1 depth guest buffer 384x240 pitch 768 at {:08X}",
             stride_addr);
    }

    constexpr uint32_t mini_width = 80;
    constexpr uint32_t mini_height = 60;
    constexpr uint32_t mini_stride_width = 128;
    uint32_t mini_addr =
        mini_depth_guest_addr_.load(std::memory_order_relaxed);
    if (!mini_addr) {
      mini_addr =
          memory->SystemHeapAlloc(mini_width * mini_height * sizeof(uint16_t));
      if (mini_addr) {
        mini_depth_guest_addr_.store(mini_addr, std::memory_order_relaxed);
        XELOGI("Kinect v1 mini depth guest buffer 80x60 at {:08X}",
               mini_addr);
      }
    }
    uint32_t mini128_addr =
        mini128_depth_guest_addr_.load(std::memory_order_relaxed);
    if (!mini128_addr) {
      mini128_addr = memory->SystemHeapAlloc(mini_stride_width * mini_height *
                                             sizeof(uint16_t));
      if (mini128_addr) {
        mini128_depth_guest_addr_.store(mini128_addr,
                                        std::memory_order_relaxed);
        XELOGI("Kinect v1 mini depth guest buffer 128x60 pitch 256 at {:08X}",
               mini128_addr);
      }
    }

    auto* flat = memory->TranslateVirtual<uint8_t*>(flat_addr);
    auto* stride = memory->TranslateVirtual<uint8_t*>(stride_addr);
    auto* mini = mini_addr ? memory->TranslateVirtual<uint8_t*>(mini_addr)
                           : nullptr;
    auto* mini128 = mini128_addr
                        ? memory->TranslateVirtual<uint8_t*>(mini128_addr)
                        : nullptr;
    if (!flat || !stride) {
      return;
    }

    std::lock_guard<std::mutex> lock(latest_depth_mutex_);
    if (latest_depth_.size() != kNuiDepthWidth * kNuiDepthHeight) {
      return;
    }
    for (uint32_t y = 0; y < kNuiDepthHeight; ++y) {
      uint8_t* flat_row = flat + y * kNuiDepthWidth * sizeof(uint16_t);
      uint8_t* stride_row = stride + y * stride_width * sizeof(uint16_t);
      std::memset(stride_row, 0, stride_width * sizeof(uint16_t));
      for (uint32_t x = 0; x < kNuiDepthWidth; ++x) {
        const uint16_t packed = latest_depth_[y * kNuiDepthWidth + x];
        flat_row[x * 2] = static_cast<uint8_t>(packed >> 8);
        flat_row[x * 2 + 1] = static_cast<uint8_t>(packed & 0xFF);
        stride_row[x * 2] = static_cast<uint8_t>(packed >> 8);
        stride_row[x * 2 + 1] = static_cast<uint8_t>(packed & 0xFF);
      }
    }
    if (mini || mini128) {
      if (mini128) {
        std::memset(mini128, 0, mini_stride_width * mini_height *
                                  sizeof(uint16_t));
      }
      for (uint32_t my = 0; my < mini_height; ++my) {
        for (uint32_t mx = 0; mx < mini_width; ++mx) {
          uint16_t best = 0xFFFF;
          for (uint32_t dy = 0; dy < 4; ++dy) {
            for (uint32_t dx = 0; dx < 4; ++dx) {
              const uint16_t packed =
                  latest_depth_[(my * 4 + dy) * kNuiDepthWidth +
                                (mx * 4 + dx)];
              if (packed && packed < best) {
                best = packed;
              }
            }
          }
          if (best == 0xFFFF) {
            best = 0;
          }
          if (mini) {
            const uint32_t index = my * mini_width + mx;
            mini[index * 2] = static_cast<uint8_t>(best >> 8);
            mini[index * 2 + 1] = static_cast<uint8_t>(best & 0xFF);
          }
          if (mini128) {
            const uint32_t index = my * mini_stride_width + mx;
            mini128[index * 2] = static_cast<uint8_t>(best >> 8);
            mini128[index * 2 + 1] = static_cast<uint8_t>(best & 0xFF);
          }
        }
      }
    }
    depth_guest_valid_.store(true, std::memory_order_relaxed);
    SignalImageFrameEvent();
  }

  bool PollColorFrameOnce(DWORD wait_ms) {
    if (!color_stream_ || !HasImageFrameReader() ||
        !EnsureKinectComInitializedForCurrentThread()) {
      return false;
    }

    NuiImageFrame frame_storage = {};
    const NuiImageFrame* frame = nullptr;
    const HRESULT hr =
        ReadImageFrame(color_stream_, wait_ms, &frame_storage, &frame);
    if (hr == S_FALSE || hr == kNuiFrameNoData) {
      return false;
    }
    if (FAILED(hr) || !frame || !frame->frame_texture) {
      return false;
    }

    NuiLockedRect rect = {};
    const HRESULT lock_hr =
        frame->frame_texture->LockRect(0, &rect, nullptr, 0);
    if (FAILED(lock_hr) || !rect.bits ||
        rect.pitch < static_cast<INT>(kNuiColorWidth * 4)) {
      ReleaseImageFrame(color_stream_, frame);
      return false;
    }

    {
      std::lock_guard<std::mutex> lock(latest_color_mutex_);
      if (latest_color_.size() != kNuiColorWidth * kNuiColorHeight * 4) {
        latest_color_.assign(kNuiColorWidth * kNuiColorHeight * 4, 0);
      }
      for (uint32_t y = 0; y < kNuiColorHeight; ++y) {
        std::memcpy(&latest_color_[y * kNuiColorWidth * 4],
                    rect.bits + static_cast<size_t>(y) * rect.pitch,
                    kNuiColorWidth * 4);
      }
      latest_color_valid_.store(true, std::memory_order_relaxed);
    }

    const uint32_t frame_number = frame->frame_number;
    latest_color_timestamp_.store(frame->timestamp.QuadPart,
                                  std::memory_order_relaxed);
    latest_color_frame_number_.store(frame_number, std::memory_order_relaxed);
    frame->frame_texture->UnlockRect(0);
    ReleaseImageFrame(color_stream_, frame);
    const uint32_t n =
        color_frame_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGI("Kinect v1 color read #{}: frame={} pitch={} size={}", n,
             frame_number, rect.pitch, rect.size);
    }
    return true;
  }

  void PublishColorToGuest() {
    if (!latest_color_valid_.load(std::memory_order_relaxed) ||
        !kernel_state()) {
      return;
    }
    auto* memory = kernel_state()->memory();
    uint32_t addr = color_guest_addr_.load(std::memory_order_relaxed);
    if (!addr) {
      addr = memory->SystemHeapAlloc(kNuiColorWidth * kNuiColorHeight * 4);
      if (!addr) {
        return;
      }
      color_guest_addr_.store(addr, std::memory_order_relaxed);
      XELOGI("Kinect v1 color guest buffer 640x480 pitch 2560 at {:08X}",
             addr);
    }
    auto* dst = memory->TranslateVirtual<uint8_t*>(addr);
    if (!dst) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(latest_color_mutex_);
      if (latest_color_.size() != kNuiColorWidth * kNuiColorHeight * 4) {
        return;
      }
      std::memcpy(dst, latest_color_.data(), latest_color_.size());
    }
    color_guest_valid_.store(true, std::memory_order_relaxed);
    SignalColorFrameEvent();
  }

  void SmoothSkeletonFrame(NuiSkeletonFrame* frame) {
    // Deliver raw joints, matching real hardware: NuiSkeletonGetNextFrame returns
    // the unsmoothed skeleton and the title applies its own NuiTransformSmooth.
    // Pre-smoothing on the host double-smoothed the data and added latency.
    (void)frame;
  }

  bool PollSkeletonFrameOnce(DWORD wait_ms) {
    if (!HasSkeletonFrameReader() ||
        !EnsureKinectComInitializedForCurrentThread()) {
      return false;
    }

    std::lock_guard<std::mutex> lock(skeleton_poll_mutex_);
    NuiSkeletonFrame frame = {};
    const HRESULT hr = ReadSkeletonFrame(wait_ms, &frame);
    if (hr == S_FALSE || hr == kNuiFrameNoData) {
      const uint32_t no_data =
          skeleton_no_data_count_.fetch_add(1, std::memory_order_relaxed) + 1;
      if (no_data == 1 || no_data % 1000 == 0) {
        XELOGI("Kinect v1 skeleton polling: no frame yet ({}) hr={:08X}",
               no_data, static_cast<uint32_t>(hr));
      }
      return false;
    }
    if (FAILED(hr)) {
      XELOGW("Kinect v1 NuiSkeletonGetNextFrame failed: {:08X}",
             static_cast<uint32_t>(hr));
      return false;
    }

    SmoothSkeletonFrame(&frame);

    const auto now = std::chrono::steady_clock::now();
    uint32_t tracked_count = 0;
    uint32_t best_tracking_id = kNuiInvalidTrackingId;
    uint32_t best_skeleton_index = std::numeric_limits<uint32_t>::max();
    uint32_t position_only_index = std::numeric_limits<uint32_t>::max();
    uint32_t position_only_tracking_id = kNuiInvalidTrackingId;
    for (uint32_t i = 0; i < kNuiSkeletonCount; ++i) {
      auto& skeleton = frame.skeleton_data[i];
      if (skeleton.tracking_state == kNuiSkeletonPositionOnly &&
          skeleton.tracking_id != kNuiInvalidTrackingId &&
          position_only_tracking_id == kNuiInvalidTrackingId) {
        position_only_index = i;
        position_only_tracking_id = skeleton.tracking_id;
      }
      if (skeleton.tracking_state != kNuiSkeletonTracked) {
        continue;
      }
      if (!HasUsableNuiSkeletonJoints(skeleton)) {
        if (skeleton.tracking_id != kNuiInvalidTrackingId &&
            position_only_tracking_id == kNuiInvalidTrackingId) {
          position_only_index = i;
          position_only_tracking_id = skeleton.tracking_id;
        }
        static std::atomic<uint32_t> unusable_tracked_log_count{0};
        const uint32_t n = unusable_tracked_log_count.fetch_add(
                               1, std::memory_order_relaxed) +
                           1;
        if (n <= 8 || (n & (n - 1)) == 0) {
          XELOGI(
              "Kinect v1 ignoring tracked skeleton without usable joints #{}: "
              "index={} id={} usable_joints={}",
              n, i, skeleton.tracking_id, CountUsableNuiJoints(skeleton));
        }
        continue;
      }
      ++tracked_count;
      if (best_tracking_id == kNuiInvalidTrackingId) {
        best_tracking_id = skeleton.tracking_id;
        best_skeleton_index = i;
      }
    }

    // Ask the SDK to FULLY track the detected player (real joints). In
    // TITLE_SETS mode the sensor returns position-only until we name an id; once
    // requested, subsequent frames carry full skeletal joints -> the hand cursor
    // works. Position-only is presence only; never publish it as TRACKED.
    if (tracked_count != 0 && best_tracking_id != kNuiInvalidTrackingId) {
      SetTrackedSkeletons(best_tracking_id);
    } else if (position_only_tracking_id != kNuiInvalidTrackingId) {
      SetTrackedSkeletons(position_only_tracking_id);
    }

    if (tracked_count == 0 &&
        position_only_index != std::numeric_limits<uint32_t>::max() &&
        position_only_tracking_id != kNuiInvalidTrackingId) {
      static std::atomic<uint32_t> wait_full_tracking_log_count{0};
      const uint32_t n =
          wait_full_tracking_log_count.fetch_add(1, std::memory_order_relaxed) +
          1;
      if (n <= 16 || (n & (n - 1)) == 0) {
        XELOGI(
            "Kinect v1 waiting for full skeleton joints #{}: index={} id={}",
            n, position_only_index, position_only_tracking_id);
      }
    }

    bool publish_current_frame = true;
    if (tracked_count != 0) {
      last_tracked_skeleton_time_ = now;
    } else if (last_tracked_skeleton_time_ !=
                   std::chrono::steady_clock::time_point{} &&
               now - last_tracked_skeleton_time_ <=
                   kNuiTrackedSkeletonHoldDuration) {
      tracked_count = tracked_skeleton_count_.load(std::memory_order_relaxed);
      best_tracking_id = best_tracking_id_.load(std::memory_order_relaxed);
      const uint32_t previous_player_index =
          selected_host_player_index_.load(std::memory_order_relaxed);
      best_skeleton_index =
          previous_player_index
              ? previous_player_index - 1
              : std::numeric_limits<uint32_t>::max();
      publish_current_frame = false;
    } else {
      last_tracked_skeleton_time_ = {};
    }

    X_NUI_SKELETON_FRAME guest_frame = {};
    if (publish_current_frame) {
      ConvertSkeletonFrameToGuest(frame, &guest_frame);
      {
        std::lock_guard<std::mutex> latest_lock(latest_skeleton_frame_mutex_);
        latest_skeleton_frame_ = guest_frame;
      }
    }
    tracked_skeleton_count_.store(tracked_count, std::memory_order_relaxed);
    best_tracking_id_.store(tracked_count ? kNuiSyntheticTrackingId : 0,
                            std::memory_order_relaxed);
    const uint32_t selected_host_player_index =
        tracked_count &&
                best_skeleton_index != std::numeric_limits<uint32_t>::max()
            ? best_skeleton_index + 1
            : 0;
    selected_host_player_index_.store(selected_host_player_index,
                                      std::memory_order_relaxed);
    const uint32_t published =
        latest_skeleton_frame_number_.fetch_add(1,
                                                std::memory_order_relaxed) + 1;
    const bool tracked_count_changed =
        tracked_count != last_logged_tracked_count_.exchange(
                             tracked_count, std::memory_order_relaxed);
    const bool host_player_index_changed =
        selected_host_player_index != last_logged_host_player_index_.exchange(
                                          selected_host_player_index,
                                          std::memory_order_relaxed);
    if (tracked_count_changed || host_player_index_changed) {
      XELOGI(
          "Kinect v1 skeleton frame: tracked_count={} best_host_id={} "
          "host_player_index={}",
          tracked_count, best_tracking_id, selected_host_player_index);
    }
    if (published == 1 || published % 300 == 0) {
      XELOGI("Kinect v1 skeleton guest frame published: published={} sdk={}",
             published, frame.frame_number);
    }
    SignalSkeletonFrameEvent();
    return true;
  }

  static void WriteGuestVector(X_NUI_VECTOR4& guest_vector,
                               const NuiVector4& host_vector) {
    guest_vector.x = host_vector.x;
    guest_vector.y = host_vector.y;
    guest_vector.z = host_vector.z;
    guest_vector.w = host_vector.w;
  }

  static void ConvertSkeletonFrameToGuest(
      const NuiSkeletonFrame& host_frame, X_NUI_SKELETON_FRAME* guest_frame) {
    std::memset(guest_frame, 0, sizeof(*guest_frame));
    guest_frame->timestamp = static_cast<int64_t>(host_frame.timestamp.QuadPart);
    guest_frame->frame_number = host_frame.frame_number;
    guest_frame->flags = host_frame.flags;
    WriteGuestVector(guest_frame->floor_clip_plane,
                     host_frame.floor_clip_plane);
    WriteGuestVector(guest_frame->normal_to_gravity,
                     host_frame.normal_to_gravity);

    // vNormalToGravity is the "up" vector titles feed to NuiTransformMatrixLevel
    // to level the skeleton against camera tilt (see the XDK's own
    // AtgNuiCommon::ApplyTiltCorrectionInPlayerSpace). The Windows Kinect v1 SDK
    // leaves it zero, which makes a tilted-camera pose read wrong even with
    // perfect joints. Synthesize it from the floor clip plane normal exactly as
    // the XDK does ("synthesize it from the floor plane if that data is
    // present"), falling back to straight up.
    {
      const float gx = host_frame.normal_to_gravity.x;
      const float gy = host_frame.normal_to_gravity.y;
      const float gz = host_frame.normal_to_gravity.z;
      const bool gravity_zero = std::fabs(gx) < 1e-6f &&
                                std::fabs(gy) < 1e-6f && std::fabs(gz) < 1e-6f;
      if (gravity_zero) {
        const float fx = host_frame.floor_clip_plane.x;
        const float fy = host_frame.floor_clip_plane.y;
        const float fz = host_frame.floor_clip_plane.z;
        const float mag = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (mag > 1e-6f) {
          guest_frame->normal_to_gravity.x = fx / mag;
          guest_frame->normal_to_gravity.y = fy / mag;
          guest_frame->normal_to_gravity.z = fz / mag;
        } else {
          guest_frame->normal_to_gravity.x = 0.0f;
          guest_frame->normal_to_gravity.y = 1.0f;
          guest_frame->normal_to_gravity.z = 0.0f;
        }
        guest_frame->normal_to_gravity.w = 0.0f;
      }
    }

    int tracked_slot = -1;
    for (uint32_t i = 0; i < kNuiSkeletonCount; ++i) {
      const auto& host_skeleton = host_frame.skeleton_data[i];
      auto& guest_skeleton = guest_frame->skeleton_data[i];
      guest_skeleton.tracking_state = host_skeleton.tracking_state;
      guest_skeleton.tracking_id = host_skeleton.tracking_id;
      guest_skeleton.enrollment_index = host_skeleton.enrollment_index;
      guest_skeleton.user_index = host_skeleton.user_index;
      WriteGuestVector(guest_skeleton.position, host_skeleton.position);
      for (uint32_t j = 0; j < kNuiSkeletonPositionCount; ++j) {
        WriteGuestVector(guest_skeleton.skeleton_positions[j],
                         host_skeleton.skeleton_positions[j]);
        guest_skeleton.skeleton_position_tracking_state[j] =
            host_skeleton.skeleton_position_tracking_state[j];
      }
      guest_skeleton.quality_flags = host_skeleton.quality_flags;
      if (HasUsableNuiSkeletonJoints(host_skeleton) && tracked_slot < 0) {
        tracked_slot = static_cast<int>(i);
      }
    }

    if (tracked_slot > 0) {
      X_NUI_SKELETON_DATA tmp = guest_frame->skeleton_data[0];
      guest_frame->skeleton_data[0] = guest_frame->skeleton_data[tracked_slot];
      guest_frame->skeleton_data[tracked_slot] = tmp;
    }
    if (tracked_slot >= 0) {
      guest_frame->skeleton_data[0].tracking_id = kNuiSyntheticTrackingId;
      guest_frame->skeleton_data[0].enrollment_index = 0;
      guest_frame->skeleton_data[0].user_index = 0;
    }
  }

  void StartSkeletonPoller() {
    if (!HasSkeletonFrameReader() ||
        poller_running_.exchange(true, std::memory_order_relaxed)) {
      return;
    }
    poller_thread_ = std::thread([this]() {
      EnsureKinectComInitializedForCurrentThread();
      XELOGI("Kinect v1 skeleton background polling started");
      while (poller_running_.load(std::memory_order_relaxed)) {
        const auto poll_start = std::chrono::steady_clock::now();
        PollSkeletonFrameOnce(kNuiSkeletonPollWaitMs);
        if (PollDepthFrameOnce(0)) {
          PublishDepthToGuest();
        }
        const auto elapsed = std::chrono::steady_clock::now() - poll_start;
        // Poll at the SDK's native skeleton rate (~30 Hz). Throttling the poller
        // slower than the sensor delivers drops skeleton frames, which makes the
        // real tracking flicker (tracked_count 1<->0) and the engagement gate
        // never latch. The old working fork uses a 16 ms target so the loop never
        // sleeps past one sensor frame; PollSkeletonFrameOnce already blocks up to
        // kNuiSkeletonPollWaitMs for the next frame.
        constexpr auto target = std::chrono::milliseconds(16);
        if (elapsed < target) {
          std::this_thread::sleep_for(target - elapsed);
        }
      }
      XELOGI("Kinect v1 skeleton background polling stopped");
    });
  }

  void StopSkeletonPoller() {
    if (!poller_running_.exchange(false, std::memory_order_relaxed)) {
      return;
    }
    if (poller_thread_.joinable()) {
      poller_thread_.join();
    }
  }

  void StartColorPoller() {
    if (!color_stream_ ||
        color_poller_running_.exchange(true, std::memory_order_relaxed)) {
      return;
    }
    color_poller_thread_ = std::thread([this]() {
      EnsureKinectComInitializedForCurrentThread();
      XELOGI("Kinect v1 color background polling started");
      while (color_poller_running_.load(std::memory_order_relaxed)) {
        if (PollColorFrameOnce(30)) {
          PublishColorToGuest();
        }
      }
      XELOGI("Kinect v1 color background polling stopped");
    });
  }

  void StopColorPoller() {
    if (!color_poller_running_.exchange(false, std::memory_order_relaxed)) {
      return;
    }
    if (color_poller_thread_.joinable()) {
      color_poller_thread_.join();
    }
  }

  void SignalSkeletonFrameEvent() {
    const uint32_t event_handle =
        skeleton_frame_event_handle_.load(std::memory_order_relaxed);
    if (!event_handle || !kernel_state()) {
      return;
    }
    auto event = kernel_state()->object_table()->LookupObject<XEvent>(
        event_handle);
    if (event) {
      event->Set(0, false);
    }
  }

  void CloseKinectEvent() {
    if (skeleton_event_) {
      CloseHandle(skeleton_event_);
      skeleton_event_ = nullptr;
    }
    if (depth_event_) {
      CloseHandle(depth_event_);
      depth_event_ = nullptr;
    }
    if (color_event_) {
      CloseHandle(color_event_);
      color_event_ = nullptr;
    }
  }

  static void LogFailureOnce(const char* message, HRESULT hr) {
    static std::mutex log_mutex;
    static std::string last_message;
    static HRESULT last_hr = S_OK;
    std::lock_guard<std::mutex> lock(log_mutex);
    if (last_message == message && last_hr == hr) {
      return;
    }
    last_message = message;
    last_hr = hr;
    XELOGW("Kinect v1 {}: {:08X}", message, static_cast<uint32_t>(hr));
  }

  mutable std::mutex latest_skeleton_frame_mutex_;
  std::mutex mutex_;
  std::mutex skeleton_poll_mutex_;
  std::thread poller_thread_;
  std::thread color_poller_thread_;
  HMODULE module_ = nullptr;
  INuiSensor* sensor_ = nullptr;
  NuiInitializeFn nui_initialize_ = nullptr;
  NuiShutdownFn nui_shutdown_ = nullptr;
  NuiGetSensorCountFn nui_get_sensor_count_ = nullptr;
  NuiCreateSensorByIndexFn nui_create_sensor_by_index_ = nullptr;
  NuiImageStreamOpenFn nui_image_stream_open_ = nullptr;
  NuiImageStreamGetNextFrameFn nui_image_stream_get_next_frame_ = nullptr;
  NuiImageStreamReleaseFrameFn nui_image_stream_release_frame_ = nullptr;
  NuiSkeletonTrackingEnableFn nui_skeleton_tracking_enable_ = nullptr;
  NuiSkeletonGetNextFrameFn nui_skeleton_get_next_frame_ = nullptr;
  NuiSkeletonSetTrackedSkeletonsFn nui_skeleton_set_tracked_skeletons_ = nullptr;
  uint32_t last_requested_tracked_id_ = 0;
  NuiTransformSmoothFn nui_transform_smooth_ = nullptr;
  HANDLE skeleton_event_ = nullptr;
  HANDLE depth_event_ = nullptr;
  HANDLE depth_stream_ = nullptr;
  HANDLE color_event_ = nullptr;
  HANDLE color_stream_ = nullptr;
  int sensor_count_ = 0;
  bool started_ = false;
  std::atomic_bool poller_running_ = false;
  std::atomic_bool color_poller_running_ = false;
  std::atomic<uint32_t> skeleton_no_data_count_ = 0;
  std::atomic<uint32_t> latest_skeleton_frame_number_ = 0;
  std::atomic<uint32_t> skeleton_frame_event_handle_ = 0;
  std::atomic<uint32_t> image_frame_event_handle_ = 0;
  std::atomic<uint32_t> color_frame_event_handle_ = 0;
  std::atomic<uint32_t> tracked_skeleton_count_ = 0;
  std::atomic<uint32_t> best_tracking_id_ = kNuiInvalidTrackingId;
  std::atomic<uint32_t> selected_host_player_index_ = 0;
  mutable std::mutex latest_depth_mutex_;
  std::vector<uint16_t> latest_depth_;
  std::atomic_bool latest_depth_valid_ = false;
  std::atomic<int64_t> latest_depth_timestamp_ = 0;
  std::atomic<uint32_t> latest_depth_frame_number_ = 0;
  std::atomic_bool depth_guest_valid_ = false;
  std::atomic<uint32_t> depth_frame_count_ = 0;
  std::atomic<uint32_t> depth_guest_addr_ = 0;
  std::atomic<uint32_t> depth384_guest_addr_ = 0;
  std::atomic<uint32_t> mini_depth_guest_addr_ = 0;
  std::atomic<uint32_t> mini128_depth_guest_addr_ = 0;
  mutable std::mutex latest_color_mutex_;
  std::vector<uint8_t> latest_color_;
  std::atomic_bool latest_color_valid_ = false;
  std::atomic<int64_t> latest_color_timestamp_ = 0;
  std::atomic<uint32_t> latest_color_frame_number_ = 0;
  std::atomic_bool color_guest_valid_ = false;
  std::atomic<uint32_t> color_frame_count_ = 0;
  std::atomic<uint32_t> color_guest_addr_ = 0;
  std::atomic<uint32_t> last_logged_tracked_count_ =
      std::numeric_limits<uint32_t>::max();
  std::atomic<uint32_t> last_logged_host_player_index_ =
      std::numeric_limits<uint32_t>::max();
  std::chrono::steady_clock::time_point last_tracked_skeleton_time_;
  X_NUI_SKELETON_FRAME latest_skeleton_frame_ = {};
};

KinectV1SkeletonRuntime& GetKinectV1SkeletonRuntime() {
  static KinectV1SkeletonRuntime runtime;
  return runtime;
}
#endif  // XE_PLATFORM_WIN32

bool IsNuiFakeConnected() {
  return cvars::xam_nui_fake_connected ||
         (kernel_state()->xconfig()->ReadSetting<uint32_t>(
              X_CONFIG_CATEGORY::XCONFIG_USER_CATEGORY,
              XCONFIG_USER_RETAIL_FLAGS) &
          X_RETAIL_FLAGS::KinectInitialized);
}

bool IsNuiRealReady() {
#if XE_PLATFORM_WIN32
  return GetKinectV1SkeletonRuntime().IsReady();
#else
  return false;
#endif
}

uint32_t g_engaged_nui_tracking_id = 0;
std::atomic_bool g_nui_force_device_off{false};
std::atomic_bool g_nui_automation_enabled{false};
std::atomic_bool g_natal_playback_enabled{false};

constexpr uint32_t kNuiIdentityMessageFrameProcessed = 0;
constexpr uint32_t kNuiIdentityMessageComplete = 1;
constexpr uint32_t kNuiIdentityOperationIdentify = 1;
constexpr uint32_t kNuiIdentityOperationEnroll = 2;
constexpr uint32_t kNuiIdentityEnrollSkeletonFlag = 1;
constexpr uint32_t kNuiIdentityNoEnrollmentIndex = 0xFFFFFFFFu;
constexpr uint32_t kNuiIdentityPending = 0x8000000Au;
constexpr uint32_t kNuiUserIndexNone = 0xFFu;
constexpr uint32_t kNuiOutNoUser = 0xFEu;

struct NuiIdentityCompatMessage {
  uint32_t message_id;
  uint32_t operation_id;
  uint32_t tracking_id;
  uint32_t frame_number;
  uint32_t result;
  uint32_t enrollment_index;
  uint32_t user_index;
  uint32_t profile_matched;
  uint32_t quality_flags;
};

std::mutex g_nui_identity_message_mutex;
NuiIdentityCompatMessage g_pending_nui_identity_message = {};
bool g_pending_nui_identity_message_available = false;
std::atomic<uint32_t> g_last_queued_nui_identity_tracking_id{0};
std::atomic_bool g_nui_identity_poll_fallback_message_queued{false};

uint32_t GetNuiDeviceStatus() {
  if (g_nui_force_device_off.load(std::memory_order_relaxed)) {
    return 0;
  }
  return (IsNuiRealReady() || IsNuiFakeConnected()) ? 1 : 0;
}

bool IsNuiReady() { return GetNuiDeviceStatus() != 0; }

uint32_t GetNuiTrackedSkeletonCount() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.TrackedSkeletonCount();
  }
#endif
  return IsNuiFakeConnected() ? 1 : 0;
}

// Blocks (up to timeout_ms) for the host sensor to deliver a tracked skeleton,
// then returns the tracked count.
uint32_t WaitForNuiTrackedSkeleton(uint32_t timeout_ms) {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    runtime.WaitForTrackedSkeletonFrame(timeout_ms);
    return runtime.TrackedSkeletonCount();
  }
#else
  (void)timeout_ms;
#endif
  return GetNuiTrackedSkeletonCount();
}

uint32_t GetNuiBestTrackingId() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    const uint32_t tracking_id = runtime.BestTrackingId();
    if (tracking_id != 0) {
      return tracking_id;
    }
  }
#endif
  return IsNuiFakeConnected() ? kNuiSyntheticTrackingId : 0;
}

uint32_t GetNuiBestSkeletonIndex() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady() && runtime.TrackedSkeletonCount() != 0) {
    return 0;
  }
#endif
  return IsNuiFakeConnected() ? 0 : 0xFFFFFFFFu;
}

bool HasNuiIdentityPlayer(uint32_t tracking_id) {
  return IsNuiReady() && GetNuiTrackedSkeletonCount() != 0 &&
         tracking_id != kNuiInvalidTrackingId;
}

uint32_t GetNuiIdentityEnrollmentIndex(uint32_t tracking_id) {
  return HasNuiIdentityPlayer(tracking_id) ? 0 : kNuiIdentityNoEnrollmentIndex;
}

uint32_t GetNuiIdentityUserIndex(uint32_t tracking_id) {
  return HasNuiIdentityPlayer(tracking_id) ? 0 : kNuiUserIndexNone;
}

uint32_t GetNuiIdentityEnrollmentFlags(uint32_t tracking_id) {
  return HasNuiIdentityPlayer(tracking_id) ? kNuiIdentityEnrollSkeletonFlag : 0;
}

uint32_t GetNuiSkeletonFrameNumber() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.LatestSkeletonFrameNumber();
  }
#endif
  static uint32_t frame_number = 1;
  return IsNuiReady() ? frame_number++ : 0;
}

uint32_t ResolveNuiIdentityTrackingId(uint32_t requested_tracking_id) {
  if (requested_tracking_id != kNuiInvalidTrackingId &&
      requested_tracking_id != kNuiIdentityNoEnrollmentIndex) {
    return requested_tracking_id;
  }
  return GetNuiBestTrackingId();
}

void QueueNuiIdentityCompleteMessage(
    uint32_t requested_tracking_id, const char* reason, bool force = false,
    uint32_t operation_id = kNuiIdentityOperationIdentify) {
  const uint32_t tracking_id =
      ResolveNuiIdentityTrackingId(requested_tracking_id);
  if (!HasNuiIdentityPlayer(tracking_id)) {
    return;
  }

  const uint32_t previous_tracking_id =
      g_last_queued_nui_identity_tracking_id.load(std::memory_order_relaxed);
  if (!force && previous_tracking_id == tracking_id) {
    return;
  }

  NuiIdentityCompatMessage message = {};
  message.message_id = kNuiIdentityMessageComplete;
  message.operation_id = operation_id;
  message.tracking_id = tracking_id;
  message.frame_number = GetNuiSkeletonFrameNumber();
  message.result = X_E_SUCCESS;
  message.enrollment_index = GetNuiIdentityEnrollmentIndex(tracking_id);
  message.user_index = GetNuiIdentityUserIndex(tracking_id);
  message.profile_matched = 1;

  {
    std::lock_guard<std::mutex> lock(g_nui_identity_message_mutex);
    g_pending_nui_identity_message = message;
    g_pending_nui_identity_message_available = true;
  }
  g_last_queued_nui_identity_tracking_id.store(tracking_id,
                                               std::memory_order_relaxed);
  XELOGI("KINECT: NUI identity complete queued reason={} tracking_id={:08X} "
         "operation={} enrollment={:08X} user={:08X} frame={}",
         reason ? reason : "", message.tracking_id, message.operation_id,
         message.enrollment_index, message.user_index, message.frame_number);
}

bool PopNuiIdentityMessage(NuiIdentityCompatMessage* message) {
  std::lock_guard<std::mutex> lock(g_nui_identity_message_mutex);
  if (!g_pending_nui_identity_message_available) {
    return false;
  }
  if (message) {
    *message = g_pending_nui_identity_message;
  }
  g_pending_nui_identity_message_available = false;
  return true;
}

int64_t GetNuiDepthTimestamp() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.DepthTimestamp();
  }
#endif
  return 0;
}

uint32_t GetNuiDepthFrameNumber() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.DepthFrameNumber();
  }
#endif
  return GetNuiSkeletonFrameNumber();
}

uint32_t GetNuiDepthGuestAddress() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.DepthGuestAddress();
  }
#endif
  return 0;
}

uint32_t GetNuiDepth384GuestAddress() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.Depth384GuestAddress();
  }
#endif
  return 0;
}

// SDK-stride (128x96 / pitch 256) mini depth map for titles that request the
// 80x60 depth stream through the NUI image APIs.
uint32_t GetNuiMini128GuestAddress() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.Mini128DepthGuestAddress();
  }
#endif
  return 0;
}

uint32_t GetNuiMiniDepthGuestAddress() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.MiniDepthGuestAddress();
  }
#endif
  return 0;
}

uint32_t GetNuiMini128DepthGuestAddress() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.Mini128DepthGuestAddress();
  }
#endif
  return 0;
}

int64_t GetNuiColorTimestamp() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.ColorTimestamp();
  }
#endif
  return 0;
}

uint32_t GetNuiColorFrameNumber() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.ColorFrameNumber();
  }
#endif
  return GetNuiSkeletonFrameNumber();
}

uint32_t GetNuiColorGuestAddress() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.ColorGuestAddress();
  }
#endif
  return 0;
}

std::atomic<uint32_t> g_nui_image_frame_node_guest_addr{0};
std::atomic<uint32_t> g_nui_image_texture_guest_addr{0};
std::atomic<uint32_t> g_nui_color_image_frame_node_guest_addr{0};
std::atomic<uint32_t> g_nui_color_image_texture_guest_addr{0};
std::atomic<uint32_t> g_nui_mini_depth_image_frame_node_guest_addr{0};
std::atomic<uint32_t> g_nui_mini_depth_image_texture_guest_addr{0};
std::atomic<uint32_t> g_nui_depth_color_space_image_frame_node_guest_addr{0};

void WriteNuiDepthTextureFetch(uint8_t* texture, uint32_t depth_base,
                               uint32_t width, uint32_t height,
                               uint32_t stride_pixels) {
  const uint32_t pitch_field = stride_pixels >> 5;
  const uint32_t base_address_field = depth_base >> 12;
  const uint32_t width_minus_one = width - 1;
  const uint32_t height_minus_one = height - 1;

  uint32_t fetch[6] = {};
  fetch[0] = kNuiGpuTextureFetchTypeTexture |
             (kNuiGpuTextureSignUnsigned << 2) |
             (kNuiGpuTextureSignUnsigned << 4) |
             (kNuiGpuTextureSignUnsigned << 6) |
             (kNuiGpuTextureSignUnsigned << 8) |
             (kNuiGpuTextureClampToEdge << 10) |
             (kNuiGpuTextureClampToEdge << 13) |
             (kNuiGpuTextureClampToEdge << 16) | (pitch_field << 22);
  fetch[1] = kNuiGpuTextureFormat16 | (kNuiGpuEndian8In16 << 6) |
             (kNuiGpuRequestSize256Bit << 8) |
             (base_address_field << 12);
  fetch[2] = width_minus_one | (height_minus_one << 13);
  fetch[3] = kNuiGpuNumFormatInteger | (kNuiGpuSwizzleABGR << 1) |
             (kNuiGpuTextureFilterPoint << 19) |
             (kNuiGpuTextureFilterPoint << 21) |
             (kNuiGpuMipFilterBaseMap << 23) |
             (kNuiGpuAnisoDisabled << 25);
  fetch[4] = 0;
  fetch[5] = kNuiGpuDimension2D << 9;

  for (uint32_t i = 0; i < 6; ++i) {
    xe::store_and_swap<uint32_t>(
        texture + kNuiD3DTextureFormatOffset + i * sizeof(uint32_t), fetch[i]);
  }

  static std::atomic_bool logged{false};
  bool expected = false;
  if (logged.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
    XELOGI("Kinect v1 NUI D3DTexture fetch: depth={:08X} {}x{} stride={} "
           "fetch={:08X} {:08X} {:08X} {:08X} {:08X} {:08X}",
           depth_base, width, height, stride_pixels, fetch[0], fetch[1],
           fetch[2], fetch[3], fetch[4], fetch[5]);
  }
}

uint32_t GetNuiImageTextureGuestAddress() {
  const uint32_t depth = GetNuiDepth384GuestAddress();
  if (!depth || !kernel_state()) {
    return 0;
  }
  auto* memory = kernel_state()->memory();
  uint32_t addr =
      g_nui_image_texture_guest_addr.load(std::memory_order_relaxed);
  if (!addr) {
    addr = memory->SystemHeapAlloc(kNuiD3DTextureObjectSize);
    if (!addr) {
      return 0;
    }
    g_nui_image_texture_guest_addr.store(addr, std::memory_order_relaxed);
    XELOGI("Kinect v1 NUI D3DTexture sentinel allocated at {:08X}", addr);
  }

  auto* p = memory->TranslateVirtual<uint8_t*>(addr);
  if (!p) {
    return 0;
  }

  // Xbox 360 D3DTexture inherits D3DBaseTexture/D3DResource. This sentinel is
  // intentionally only a CPU-lockable NUI texture, not a general GPU resource.
  std::memset(p, 0, kNuiD3DTextureObjectSize);
  xe::store_and_swap<uint32_t>(
      p + 0x00, kNuiD3DCommonTypeTexture | kNuiD3DCommonD3DCreated |
                    kNuiD3DCommonCpuCachedMemory);
  xe::store_and_swap<uint32_t>(p + 0x04, 1);
  xe::store_and_swap<uint32_t>(p + 0x10, kNuiD3DTextureIdentifier);
  xe::store_and_swap<uint32_t>(p + 0x14, kNuiD3DFlushInitialValue);
  xe::store_and_swap<uint32_t>(p + 0x18, kNuiD3DFlushInitialValue);
  WriteNuiDepthTextureFetch(p, depth, kNuiD3DDepthWidth, kNuiD3DDepthHeight,
                            kNuiD3DDepthStridePixels);
  return addr;
}

uint32_t GetNuiMiniDepthImageTextureGuestAddress() {
  const uint32_t depth = GetNuiMini128DepthGuestAddress();
  if (!depth || !kernel_state()) {
    return 0;
  }
  auto* memory = kernel_state()->memory();
  uint32_t addr =
      g_nui_mini_depth_image_texture_guest_addr.load(std::memory_order_relaxed);
  if (!addr) {
    addr = memory->SystemHeapAlloc(kNuiD3DTextureObjectSize);
    if (!addr) {
      return 0;
    }
    g_nui_mini_depth_image_texture_guest_addr.store(
        addr, std::memory_order_relaxed);
    XELOGI("Kinect v1 NUI mini depth D3DTexture sentinel allocated at {:08X}",
           addr);
  }

  auto* p = memory->TranslateVirtual<uint8_t*>(addr);
  if (!p) {
    return 0;
  }
  std::memset(p, 0, kNuiD3DTextureObjectSize);
  xe::store_and_swap<uint32_t>(
      p + 0x00, kNuiD3DCommonTypeTexture | kNuiD3DCommonD3DCreated |
                    kNuiD3DCommonCpuCachedMemory);
  xe::store_and_swap<uint32_t>(p + 0x04, 1);
  xe::store_and_swap<uint32_t>(p + 0x10, kNuiD3DTextureIdentifier);
  xe::store_and_swap<uint32_t>(p + 0x14, kNuiD3DFlushInitialValue);
  xe::store_and_swap<uint32_t>(p + 0x18, kNuiD3DFlushInitialValue);
  WriteNuiDepthTextureFetch(p, depth, kNuiD3DMiniDepthWidth,
                            kNuiD3DMiniDepthHeight,
                            kNuiD3DMiniDepthStridePixels);
  return addr;
}

uint32_t GetNuiColorImageTextureGuestAddress() {
  if (!GetNuiColorGuestAddress() || !kernel_state()) {
    return 0;
  }
  auto* memory = kernel_state()->memory();
  uint32_t addr =
      g_nui_color_image_texture_guest_addr.load(std::memory_order_relaxed);
  if (!addr) {
    addr = memory->SystemHeapAlloc(kNuiD3DTextureObjectSize);
    if (!addr) {
      return 0;
    }
    g_nui_color_image_texture_guest_addr.store(addr, std::memory_order_relaxed);
    XELOGI("Kinect v1 NUI color D3DTexture sentinel allocated at {:08X}",
           addr);
  }

  auto* p = memory->TranslateVirtual<uint8_t*>(addr);
  if (!p) {
    return 0;
  }
  std::memset(p, 0, kNuiD3DTextureObjectSize);
  xe::store_and_swap<uint32_t>(
      p + 0x00, kNuiD3DCommonTypeTexture | kNuiD3DCommonD3DCreated |
                    kNuiD3DCommonCpuCachedMemory);
  xe::store_and_swap<uint32_t>(p + 0x04, 1);
  xe::store_and_swap<uint32_t>(p + 0x10, kNuiD3DTextureIdentifier);
  xe::store_and_swap<uint32_t>(p + 0x14, kNuiD3DFlushInitialValue);
  xe::store_and_swap<uint32_t>(p + 0x18, kNuiD3DFlushInitialValue);
  return addr;
}

bool IsNuiImageTextureGuestAddress(uint32_t texture) {
  const uint32_t depth_texture =
      g_nui_image_texture_guest_addr.load(std::memory_order_relaxed);
  const uint32_t color_texture =
      g_nui_color_image_texture_guest_addr.load(std::memory_order_relaxed);
  const uint32_t mini_depth_texture =
      g_nui_mini_depth_image_texture_guest_addr.load(std::memory_order_relaxed);
  return texture && (texture == depth_texture || texture == color_texture ||
                     texture == mini_depth_texture);
}

bool LockNuiImageTextureToGuest(uint32_t texture, uint32_t level,
                                uint32_t locked_rect, uint32_t rect,
                                uint32_t flags) {
  if (!IsNuiImageTextureGuestAddress(texture)) {
    return false;
  }

  auto* memory = kernel_state() ? kernel_state()->memory() : nullptr;
  auto* locked = memory && locked_rect
                     ? memory->TranslateVirtual<X_D3DLOCKED_RECT*>(locked_rect)
                     : nullptr;
  if (!locked || level != 0) {
    XELOGW("Kinect v1 NUI depth texture LockRect rejected: tex={:08X} "
           "level={} out={:08X}",
           texture, level, locked_rect);
    return true;
  }

  const bool is_color =
      texture ==
      g_nui_color_image_texture_guest_addr.load(std::memory_order_relaxed);
  const bool is_mini_depth =
      texture == g_nui_mini_depth_image_texture_guest_addr.load(
                     std::memory_order_relaxed);
  const uint32_t width = is_color ? kNuiD3DColorWidth
                                  : is_mini_depth ? kNuiD3DMiniDepthWidth
                                                  : kNuiD3DDepthWidth;
  const uint32_t height = is_color ? kNuiD3DColorHeight
                                   : is_mini_depth ? kNuiD3DMiniDepthHeight
                                                   : kNuiD3DDepthHeight;
  const uint32_t pitch = is_color ? kNuiD3DColorPitch
                                  : is_mini_depth ? kNuiD3DMiniDepthPitch
                                                  : kNuiD3DDepthPitch;
  const uint32_t bytes_per_pixel = is_color ? 4u : 2u;
  uint32_t left = 0;
  uint32_t top = 0;
  auto* r = memory && rect ? memory->TranslateVirtual<X_RECT*>(rect) : nullptr;
  if (r) {
    left = static_cast<uint32_t>(
        std::clamp<int32_t>(int32_t(r->left), 0,
                            int32_t(width - 1)));
    top = static_cast<uint32_t>(
        std::clamp<int32_t>(int32_t(r->top), 0,
                            int32_t(height - 1)));
  }

  const uint32_t image = is_color       ? GetNuiColorGuestAddress()
                         : is_mini_depth ? GetNuiMini128DepthGuestAddress()
                                         : GetNuiDepth384GuestAddress();
  if (!image) {
    locked->pitch = 0;
    locked->bits = 0;
    XELOGW("Kinect v1 NUI {} texture LockRect has no frame yet",
           is_color ? "color" : "depth");
    return true;
  }

  const uint32_t bits = image + top * pitch + left * bytes_per_pixel;
  locked->pitch = static_cast<int32_t>(pitch);
  locked->bits = bits;

  static std::atomic<uint32_t> nui_lock_calls{0};
  const uint32_t n =
      nui_lock_calls.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n <= 16 || (n & (n - 1)) == 0) {
    XELOGI("Kinect v1 NUI {} texture LockRect #{}: tex={:08X} "
           "level={} out={:08X} rect={:08X} flags={:08X} pitch={} bits={:08X}",
           is_color ? "color" : is_mini_depth ? "mini-depth" : "depth", n,
           texture, level, locked_rect, rect,
           flags, pitch, bits);
  }
  return true;
}

uint32_t GetNuiImageFrameNodeGuestAddress() {
  const uint32_t texture = GetNuiImageTextureGuestAddress();
  if (!texture || !kernel_state()) {
    return 0;
  }
  auto* memory = kernel_state()->memory();
  uint32_t addr =
      g_nui_image_frame_node_guest_addr.load(std::memory_order_relaxed);
  if (!addr) {
    addr = memory->SystemHeapAlloc(64);
    if (!addr) {
      return 0;
    }
    g_nui_image_frame_node_guest_addr.store(addr, std::memory_order_relaxed);
    XELOGI("Kinect v1 NUI image frame node allocated at {:08X}", addr);
  }
  auto* p = memory->TranslateVirtual<uint8_t*>(addr);
  if (!p) {
    return 0;
  }

  // Xbox 360 NUI_IMAGE_FRAME layout from NuiImageCamera.h:
  // +0x00 LARGE_INTEGER, +0x08 frame number, +0x0C image type,
  // +0x10 resolution, +0x14 IDirect3DTexture9*, +0x18 flags,
  // +0x1C NUI_IMAGE_VIEW_AREA.
  std::memset(p, 0, 64);
  const int64_t timestamp = GetNuiDepthTimestamp();
  const uint32_t frame_number = GetNuiDepthFrameNumber();
  xe::store_and_swap<int64_t>(p + 0x00, timestamp);
  xe::store_and_swap<uint32_t>(p + 0x08, frame_number);
  xe::store_and_swap<uint32_t>(p + 0x0C, 0);  // DEPTH_AND_PLAYER_INDEX
  xe::store_and_swap<uint32_t>(p + 0x10, 1);  // 320x240
  xe::store_and_swap<uint32_t>(p + 0x14, texture);
  xe::store_and_swap<uint32_t>(p + 0x18, 0);
  static std::atomic<uint32_t> log_count{0};
  const uint32_t n = log_count.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n <= 8 || (n & (n - 1)) == 0) {
    XELOGI("Kinect v1 NUI image frame #{}: timestamp={} frame={} texture={:08X}",
           n, timestamp, frame_number, texture);
  }
  return addr;
}

uint32_t GetNuiImageFrameNodeRawAddress() {
  return g_nui_image_frame_node_guest_addr.load(std::memory_order_relaxed);
}

uint32_t GetNuiMiniDepthImageFrameNodeGuestAddress() {
  const uint32_t texture = GetNuiMiniDepthImageTextureGuestAddress();
  if (!texture || !kernel_state()) {
    return 0;
  }
  auto* memory = kernel_state()->memory();
  uint32_t addr = g_nui_mini_depth_image_frame_node_guest_addr.load(
      std::memory_order_relaxed);
  if (!addr) {
    addr = memory->SystemHeapAlloc(64);
    if (!addr) {
      return 0;
    }
    g_nui_mini_depth_image_frame_node_guest_addr.store(
        addr, std::memory_order_relaxed);
    XELOGI("Kinect v1 NUI mini depth image frame node allocated at {:08X}",
           addr);
  }
  auto* p = memory->TranslateVirtual<uint8_t*>(addr);
  if (!p) {
    return 0;
  }
  std::memset(p, 0, 64);
  xe::store_and_swap<int64_t>(p + 0x00, GetNuiDepthTimestamp());
  xe::store_and_swap<uint32_t>(p + 0x08, GetNuiDepthFrameNumber());
  xe::store_and_swap<uint32_t>(p + 0x0C,
                               kNuiImageTypeDepthAndPlayerIndex80x60);
  xe::store_and_swap<uint32_t>(p + 0x10, kNuiImageResolution80x60);
  xe::store_and_swap<uint32_t>(p + 0x14, texture);
  xe::store_and_swap<uint32_t>(p + 0x18, 0);
  return addr;
}

uint32_t GetNuiMiniDepthImageFrameNodeRawAddress() {
  return g_nui_mini_depth_image_frame_node_guest_addr.load(
      std::memory_order_relaxed);
}

uint32_t GetNuiDepthColorSpaceImageFrameNodeGuestAddress(uint32_t image_type) {
  const uint32_t texture = GetNuiImageTextureGuestAddress();
  if (!texture || !kernel_state()) {
    return 0;
  }
  auto* memory = kernel_state()->memory();
  uint32_t addr = g_nui_depth_color_space_image_frame_node_guest_addr.load(
      std::memory_order_relaxed);
  if (!addr) {
    addr = memory->SystemHeapAlloc(64);
    if (!addr) {
      return 0;
    }
    g_nui_depth_color_space_image_frame_node_guest_addr.store(
        addr, std::memory_order_relaxed);
    XELOGI(
        "Kinect v1 NUI depth/color-space image frame node allocated at {:08X}",
        addr);
  }
  auto* p = memory->TranslateVirtual<uint8_t*>(addr);
  if (!p) {
    return 0;
  }
  std::memset(p, 0, 64);
  xe::store_and_swap<int64_t>(p + 0x00, GetNuiDepthTimestamp());
  xe::store_and_swap<uint32_t>(p + 0x08, GetNuiDepthFrameNumber());
  xe::store_and_swap<uint32_t>(p + 0x0C, image_type);
  xe::store_and_swap<uint32_t>(p + 0x10, kNuiImageResolution320x240);
  xe::store_and_swap<uint32_t>(p + 0x14, texture);
  xe::store_and_swap<uint32_t>(p + 0x18, 0);
  return addr;
}

uint32_t GetNuiDepthColorSpaceImageFrameNodeRawAddress() {
  return g_nui_depth_color_space_image_frame_node_guest_addr.load(
      std::memory_order_relaxed);
}

uint32_t GetNuiColorImageFrameNodeGuestAddress() {
  const uint32_t texture = GetNuiColorImageTextureGuestAddress();
  if (!texture || !kernel_state()) {
    return 0;
  }
  auto* memory = kernel_state()->memory();
  uint32_t addr =
      g_nui_color_image_frame_node_guest_addr.load(std::memory_order_relaxed);
  if (!addr) {
    addr = memory->SystemHeapAlloc(64);
    if (!addr) {
      return 0;
    }
    g_nui_color_image_frame_node_guest_addr.store(addr,
                                                  std::memory_order_relaxed);
    XELOGI("Kinect v1 NUI color image frame node allocated at {:08X}", addr);
  }
  auto* p = memory->TranslateVirtual<uint8_t*>(addr);
  if (!p) {
    return 0;
  }
  std::memset(p, 0, 64);
  xe::store_and_swap<int64_t>(p + 0x00, GetNuiColorTimestamp());
  xe::store_and_swap<uint32_t>(p + 0x08, GetNuiColorFrameNumber());
  xe::store_and_swap<uint32_t>(p + 0x0C, kNuiImageTypeColor);
  xe::store_and_swap<uint32_t>(p + 0x10, kNuiImageResolution640x480);
  xe::store_and_swap<uint32_t>(p + 0x14, texture);
  xe::store_and_swap<uint32_t>(p + 0x18, 0);
  return addr;
}

uint32_t GetNuiColorImageFrameNodeRawAddress() {
  return g_nui_color_image_frame_node_guest_addr.load(
      std::memory_order_relaxed);
}

uint32_t GetNuiInjectionState() {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady()) {
    return runtime.TrackedSkeletonCount() ? 2 : 1;
  }
#endif
  return 0;
}

void SetNuiSkeletonFrameEvent(uint32_t event_handle) {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  runtime.EnsureStarted();
  runtime.SetSkeletonFrameEventHandle(event_handle);
#else
  (void)event_handle;
#endif
}

void ResetNuiSkeletonFrameEvent() {
#if XE_PLATFORM_WIN32
  GetKinectV1SkeletonRuntime().ResetSkeletonFrameEvent();
#endif
}

void SetNuiImageFrameEvent(uint32_t event_handle) {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  runtime.EnsureStarted();
  runtime.SetImageFrameEventHandle(event_handle);
#else
  (void)event_handle;
#endif
}

void ResetNuiImageFrameEvent() {
#if XE_PLATFORM_WIN32
  GetKinectV1SkeletonRuntime().ResetImageFrameEvent();
#endif
}

void SetNuiColorFrameEvent(uint32_t event_handle) {
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  runtime.EnsureStarted();
  runtime.SetColorFrameEventHandle(event_handle);
#else
  (void)event_handle;
#endif
}

void ResetNuiColorFrameEvent() {
#if XE_PLATFORM_WIN32
  GetKinectV1SkeletonRuntime().ResetColorFrameEvent();
#endif
}

bool WriteNuiSkeletonFrameToGuest(uint32_t frame_ptr, uint32_t wait_ms) {
  if (!frame_ptr || !kernel_state()) {
    return false;
  }
#if XE_PLATFORM_WIN32
  auto& runtime = GetKinectV1SkeletonRuntime();
  if (runtime.IsReady() && GetNuiInjectionState() < 2 && wait_ms != 0) {
    runtime.WaitForTrackedSkeletonFrame(wait_ms);
  }
#endif
  if (GetNuiInjectionState() < 2) {
    return false;
  }
  auto* memory = kernel_state()->memory();
  constexpr uint32_t frame_size =
      static_cast<uint32_t>(sizeof(X_NUI_SKELETON_FRAME));
  auto* heap = memory->LookupHeap(frame_ptr);
  if (!heap || heap != memory->LookupHeap(frame_ptr + frame_size - 1)) {
    return false;
  }
  const auto access = heap->QueryRangeAccess(frame_ptr, frame_ptr + frame_size - 1);
  if (access != xe::memory::PageAccess::kReadWrite &&
      access != xe::memory::PageAccess::kExecuteReadWrite) {
    return false;
  }

  X_NUI_SKELETON_FRAME frame = {};
#if XE_PLATFORM_WIN32
  if (!GetKinectV1SkeletonRuntime().CopyLatestSkeletonFrame(&frame)) {
    return false;
  }
#else
  return false;
#endif
  // Diagnostic: scoring needs REAL per-joint data. A promoted position-only
  // skeleton reports tracking_state=TRACKED but carries 0 tracked joints, which
  // looks identical to a real track in the getter log yet scores nothing. Count
  // how many of the 20 body joints arrived TRACKED (2) / INFERRED (1) in the
  // player slot so a gameplay run proves whether real joints reach the title.
  {
    constexpr int32_t kJointTracked = 2;
    constexpr int32_t kJointInferred = 1;
    const auto& player = frame.skeleton_data[0];
    uint32_t tracked_joints = 0;
    uint32_t inferred_joints = 0;
    for (uint32_t j = 0; j < kNuiSkeletonPositionCount; ++j) {
      const int32_t st = player.skeleton_position_tracking_state[j];
      if (st == kJointTracked) {
        ++tracked_joints;
      } else if (st == kJointInferred) {
        ++inferred_joints;
      }
    }
    // Scoring-orientation probe. Beyond joints, a Kinect dance title needs the
    // frame's floor reference to place/orient the body: vFloorClipPlane (plane
    // A,B,C,D) and vNormalToGravity. If these arrive ZERO the title cannot
    // ground/orient the skeleton, so a correct pose still reads wrong. Also log
    // the player Position (overall body center) + head for sanity.
    const auto& head = player.skeleton_positions[3];
    const auto& pos = player.position;
    const auto& floor = frame.floor_clip_plane;
    const auto& grav = frame.normal_to_gravity;
    static std::atomic<uint32_t> inject_log{0};
    const uint32_t n = inject_log.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || (n & (n - 1)) == 0) {
      XELOGI(
          "NUI inject #{}: fn={} state={} tracked={}/{} inf={} "
          "pos=({:.2f},{:.2f},{:.2f}) head=({:.2f},{:.2f},{:.2f}) "
          "floor=({:.3f},{:.3f},{:.3f},{:.3f}) grav=({:.3f},{:.3f},{:.3f})",
          n, static_cast<uint32_t>(frame.frame_number),
          static_cast<uint32_t>(player.tracking_state), tracked_joints,
          kNuiSkeletonPositionCount, inferred_joints, static_cast<float>(pos.x),
          static_cast<float>(pos.y), static_cast<float>(pos.z),
          static_cast<float>(head.x), static_cast<float>(head.y),
          static_cast<float>(head.z), static_cast<float>(floor.x),
          static_cast<float>(floor.y), static_cast<float>(floor.z),
          static_cast<float>(floor.w), static_cast<float>(grav.x),
          static_cast<float>(grav.y), static_cast<float>(grav.z));
    }
    if (!HasUsableNuiSkeletonJoints(player)) {
      static std::atomic<uint32_t> suppress_log_count{0};
      const uint32_t s =
          suppress_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
      if (s <= 8 || (s & (s - 1)) == 0) {
        XELOGI(
            "NUI inject suppressed #{}: state={} tracked={}/{} inf={} "
            "waiting for full skeleton joints",
            s, static_cast<uint32_t>(player.tracking_state), tracked_joints,
            kNuiSkeletonPositionCount, inferred_joints);
      }
      return false;
    }
  }

  auto* dst = memory->TranslateVirtual<uint8_t*>(frame_ptr);
  if (!dst) {
    return false;
  }
  std::memcpy(dst, &frame, sizeof(frame));
  return true;
}

bool WriteNuiSkeletonFrameToGuest(uint32_t frame_ptr) {
  return WriteNuiSkeletonFrameToGuest(frame_ptr, 0);
}

uint32_t GetEngagedNuiTrackingId() {
  if (!IsNuiReady()) {
    g_engaged_nui_tracking_id = 0;
    return 0;
  }

  const uint32_t active_tracking_id = GetNuiBestTrackingId();
  if (active_tracking_id != kNuiInvalidTrackingId) {
    const uint32_t previous_tracking_id = g_engaged_nui_tracking_id;
    g_engaged_nui_tracking_id = active_tracking_id;
    if (previous_tracking_id != active_tracking_id) {
      QueueNuiIdentityCompleteMessage(active_tracking_id,
                                      "active tracking id");
    }
  }
  return g_engaged_nui_tracking_id;
}

void SetEngagedNuiTrackingId(uint32_t tracking_id) {
  if (!IsNuiReady()) {
    g_engaged_nui_tracking_id = 0;
    return;
  }

  const uint32_t resolved_tracking_id =
      tracking_id != kNuiInvalidTrackingId ? tracking_id
                                           : GetNuiBestTrackingId();
  const uint32_t previous_tracking_id = g_engaged_nui_tracking_id;
  g_engaged_nui_tracking_id = resolved_tracking_id;
  if (resolved_tracking_id != kNuiInvalidTrackingId &&
      previous_tracking_id != resolved_tracking_id) {
    QueueNuiIdentityCompleteMessage(resolved_tracking_id,
                                    "engaged tracking id set", true);
  }
}

bool HasNuiUserForSlot(uint32_t nui_slot_index, uint32_t* tracking_id_out) {
  const uint32_t tracking_id = GetEngagedNuiTrackingId();
  if (tracking_id_out) {
    *tracking_id_out = tracking_id;
  }
  return nui_slot_index == 0 && HasNuiIdentityPlayer(tracking_id);
}

bool ReadGuestDwords(uint32_t guest_address, uint32_t* words,
                     size_t word_count) {
  if (!kernel_state() || !guest_address || !words) {
    return false;
  }
  auto* source =
      kernel_state()->memory()->TranslateVirtual<const uint8_t*>(guest_address);
  if (!source) {
    return false;
  }
  for (size_t i = 0; i < word_count; ++i) {
    words[i] = xe::load_and_swap<uint32_t>(source + i * sizeof(uint32_t));
  }
  return true;
}

void WriteAnsiString(lpvoid_t buffer, dword_t buffer_size,
                     std::string_view value) {
  if (!buffer || !buffer_size || !kernel_state()) {
    return;
  }
  const uint32_t max_bytes = buffer_size.value();
  const uint32_t copy_bytes =
      std::min<uint32_t>(static_cast<uint32_t>(value.size()), max_bytes - 1);
  auto* dst = kernel_state()->memory()->TranslateVirtual<uint8_t*>(
      buffer.guest_address());
  if (!dst) {
    return;
  }
  if (copy_bytes) {
    std::memcpy(dst, value.data(), copy_bytes);
  }
  dst[copy_bytes] = 0;
}

bool IsKnownXStudioNuiCommand(uint32_t command) {
  switch (command) {
    case 0x00000001:
    case 0x00000006:
    case 0x00000007:
    case 0x00000251:
    case 0x00000252:
    case 0x00000301:
    case 0x00000302:
    case 0x00001003:
    case 0x00001004:
    case 0x00001005:
    case 0x00001401:
    case 0x00001402:
    case 0x00001410:
    case 0x00001502:
      return true;
    default:
      return false;
  }
}

dword_result_t XamXStudioRequest_entry(dword_t command, lpvoid_t in_out) {
  const uint32_t command_value = command.value();
  const uint32_t request_address = in_out.guest_address();
  uint32_t request_words[4] = {};
  const bool request_readable =
      ReadGuestDwords(request_address, request_words,
                      sizeof(request_words) / sizeof(request_words[0]));
  static std::atomic<uint32_t> log_count{0};
  const uint32_t call = log_count.fetch_add(1, std::memory_order_relaxed) + 1;
  const bool high_frequency_command =
      command_value == 0x00000006 || command_value == 0x00001003 ||
      command_value == 0x00001004 || command_value == 0x00001401 ||
      command_value == 0x00001402;
  const bool should_log =
      call <= 16 || !high_frequency_command || (call & (call - 1)) == 0;
  if (should_log) {
    XELOGI(
        "KINECT: XamXStudioRequest #{} command={:08X} in_out={:08X} "
        "readable={} ready={} words=[{:08X} {:08X} {:08X} {:08X}]",
        call, command_value, request_address, request_readable ? 1 : 0,
        IsNuiReady() ? 1 : 0, request_words[0], request_words[1],
        request_words[2], request_words[3]);
  }

  if (command_value == 0x00000006) {
    auto* out = request_address && kernel_state()
                    ? kernel_state()
                          ->memory()
                          ->TranslateVirtual<xe::be<uint32_t>*>(
                              request_address)
                    : nullptr;
    if (out) {
      out[0] = IsNuiReady() ? 0u : 0x80000000u;
    }
    return X_ERROR_SUCCESS;
  }

  if (command_value == 0x00001402) {
    const uint32_t out_frame_ptr = request_words[0];
    const uint32_t out_frame_size = request_words[1];
    const bool wrote =
        request_readable && out_frame_ptr &&
        out_frame_size >= static_cast<uint32_t>(sizeof(X_NUI_SKELETON_FRAME)) &&
        WriteNuiSkeletonFrameToGuest(out_frame_ptr);
    auto* out = request_address && kernel_state()
                    ? kernel_state()
                          ->memory()
                          ->TranslateVirtual<xe::be<uint32_t>*>(
                              request_address)
                    : nullptr;
    if (out) {
      out[2] = wrote ? static_cast<uint32_t>(sizeof(X_NUI_SKELETON_FRAME)) : 0u;
    }
    static std::atomic<uint32_t> skeleton_log_count{0};
    const uint32_t skeleton_call =
        skeleton_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (skeleton_call <= 16 ||
        (skeleton_call & (skeleton_call - 1)) == 0) {
      XELOGI(
          "KINECT: XamXStudioRequest(00001402) frame_ptr={:08X} size={:08X} "
          "wrote={} state={} tracked={}",
          out_frame_ptr, out_frame_size, wrote ? 1 : 0,
          GetNuiInjectionState(), GetNuiTrackedSkeletonCount());
    }
    return wrote ? X_ERROR_SUCCESS : kXamNuiFrameNoData;
  }

  if (command_value == 0x00001003 && request_address && kernel_state()) {
    auto* out = kernel_state()->memory()->TranslateVirtual<xe::be<uint32_t>*>(
        request_address);
    if (out) {
      out[1] = 0;  // wrapper HRESULT-ish return (>=0 = OK)
    }
    // cmd 0x1003 = the Kinect camera-device passthrough. request_words[0] points
    // to a _NUICAM_REQUEST whose first dword is the camera OPCODE. The guest's
    // nuiGfxInit issues a sequence of these; each expects specific output fields
    // written back (on hardware the kernel camera driver fills them). Writing
    // nothing made nuiGfxInit bail and the depth/silhouette pipeline never
    // initialise (the title then loops here forever -> black screen). Emulate the
    // driver replies. UNIVERSAL: any Kinect title's nuiapi.lib camera init uses
    // this _NUICAM_REQUEST path.
    if (request_readable && request_words[0] && IsNuiReady()) {
      auto* req = kernel_state()->memory()->TranslateVirtual<xe::be<uint32_t>*>(
          request_words[0]);
      if (req) {
        const uint32_t opcode = req[0];
        switch (opcode) {
          case 0x00000000:
            // config-count query (nuiGfxInit's first call): report config 4
            // (full depth+colour camera) -> nuiGfxInit runs the full init path.
            req[1] = 4u;
            break;
          case 0x00000019:
            // depth geometry/timing query. req[9] (device+0x450) MUST be non-zero
            // or nuiGfxInit bails before the depth-resource create; req[13]/[14]
            // feed depth-buffer sizing. Kinect v1 depth = 320x240.
            for (int i = 1; i <= 14; ++i) {
              req[i] = 1u;
            }
            req[9] = 320u;
            req[13] = 320u;
            req[14] = 240u;
            break;
          case 0x0000000D:
            // firmware-version query: report 5.1 so the guest takes the full-
            // calibration path.
            req[1] = 0x05010000u;
            break;
          case 0x00000005:
            // per-poll device/stream STATUS: report connected + ready so the
            // engine's camera state machine keeps advancing.
            req[1] = 1u;  // connected
            req[2] = 1u;  // ready / streams available
            break;
          default:
            // Other opcodes acknowledged as success (out[1]=0 -> wrapper >=0).
            break;
        }
      }
    }
  }

  if (command_value == 0x00001004 && request_address && kernel_state()) {
    auto* out = kernel_state()->memory()->TranslateVirtual<xe::be<uint32_t>*>(
        request_address);
    if (out) {
      const bool have_depth = GetNuiDepth384GuestAddress() != 0;
      out[1] = have_depth ? 0x00000005u : 0x00000000u;
      static std::atomic<uint32_t> depth_fetch_log_count{0};
      const uint32_t n =
          depth_fetch_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 16 || (n & (n - 1)) == 0) {
        XELOGI(
            "KINECT: XamXStudioRequest(00001004) depth_fetch #{} "
            "stream={:08X} have_depth={} out1={:08X}",
            n, request_words[0], have_depth ? 1 : 0, uint32_t(out[1]));
      }
    }
  }

  if (IsKnownXStudioNuiCommand(command_value)) {
    return IsNuiReady() ? X_ERROR_SUCCESS : X_E_FAIL;
  }
  return X_E_FAIL;
}
DECLARE_XAM_EXPORT2(XamXStudioRequest, kNone, kStub, kHighFrequency);

struct X_NUI_DEVICE_STATUS {
  /* Notes:
     - for one side func of XamNuiGetDeviceStatus
       - if some data addressis less than zero then unk1 = it
       - else another func is called and its return can set unk1 = c0051200 or
     some value involving DetroitDeviceRequest
       - next PsCamDeviceRequest is called and if its return is less than zero
     then X_NUI_DEVICE_STATUS = return of PsCamDeviceRequest
       - else it equals an unknown local_1c
       - finally McaDeviceRequest is called and if its return is less than zero
     then unk2 = return of McaDeviceRequest
       - else it equals an unknown local_14
     - status can be set to X_NUI_DEVICE_STATUS[3] | 0x44 or | 0x40
  */
  xe::be<uint32_t> unk0;
  xe::be<uint32_t> unk1;
  xe::be<uint32_t> unk2;
  xe::be<uint32_t> status;
  xe::be<uint32_t> unk4;
  xe::be<uint32_t> unk5;
};
static_assert(sizeof(X_NUI_DEVICE_STATUS) == 24, "Size matters");

// Get
dword_result_t XamNuiGetDeviceStatus_entry(
    pointer_t<X_NUI_DEVICE_STATUS> status_ptr) {
  static std::atomic<uint32_t> call_count{0};
  const uint32_t call =
      call_count.fetch_add(1, std::memory_order_relaxed) + 1;
  if (call <= 16 || (call & (call - 1)) == 0) {
    XELOGI("KINECT: XamNuiGetDeviceStatus #{} status_ptr={:08X}", call,
           status_ptr.guest_address());
  }
  /* Notes:
     - it does return a value that is not always used
     - returns values are X_ERROR_SUCCESS, 0xC0050006, and others
     - 1) On func start *status_ptr = 0, status_ptr->unk1 = 0, status_ptr->unk2
     = 0, and status_ptr->status = 0
     - 2) calls XamXStudioRequest(6,&var <- = 0);
     - if return is greater than -1 && var & 0x80000000 != 0 then set
     status_ptr->unk1 = 0xC000009D, status_ptr->unk2 = 0xC000009D, and
     status_ptr->status = status_ptr[3] = 0x20
     - lots of branching functions after
  */

  status_ptr.Zero();

  const bool kinect_initialized = IsNuiReady();
  uint32_t tracked_count = kinect_initialized ? GetNuiTrackedSkeletonCount() : 0;
  uint32_t tracking_id =
      kinect_initialized ? GetEngagedNuiTrackingId() : kNuiInvalidTrackingId;
  if (kinect_initialized && tracked_count == 0 &&
      tracking_id != kNuiInvalidTrackingId) {
    tracked_count = 1;
  }
  const uint32_t body_status =
      tracked_count != 0 ? kNuiBodyStatusTracked
                         : (kinect_initialized ? kNuiStatusConnected
                                               : kNuiStatusDisconnected);
  const uint32_t status =
      kinect_initialized ? kNuiHardwareStatusConnected |
                               kNuiHardwareStatusReady |
                               kNuiHardwareStatusActive
                         : 0;
  status_ptr->unk0 = status;
  status_ptr->unk1 = kinect_initialized ? 1 : 0;
  status_ptr->unk2 = body_status;
  status_ptr->status = status;
  status_ptr->unk4 = tracking_id;
  status_ptr->unk5 = tracked_count;
  if (call <= 16 || (call & (call - 1)) == 0) {
    XELOGI("KINECT: XamNuiGetDeviceStatus #{} wrote status={:08X} "
           "body_status={:08X} tracking_id={:08X} tracked_count={} "
           "result={:08X}",
           call, status, body_status, tracking_id, tracked_count,
           kinect_initialized ? X_ERROR_SUCCESS : 0xC0050006);
  }
  return kinect_initialized ? X_ERROR_SUCCESS : 0xC0050006;
}
DECLARE_XAM_EXPORT1(XamNuiGetDeviceStatus, kNone, kStub);

dword_result_t XamUserNuiGetUserIndex_entry(dword_t nui_slot_index,
                                            lpdword_t out_user_index) {
  uint32_t tracking_id = 0;
  const bool engaged_slot =
      HasNuiUserForSlot(nui_slot_index.value(), &tracking_id);
  const uint32_t out_value =
      engaged_slot ? GetNuiIdentityUserIndex(tracking_id) : kNuiOutNoUser;
  if (out_user_index) {
    *out_user_index = out_value;
  }
  XELOGI("KINECT: XamUserNuiGetUserIndex slot={} out_ptr={:08X} "
         "out={:08X} tracking_id={:08X} engaged_slot={}",
         nui_slot_index.value(), out_user_index.guest_address(), out_value,
         tracking_id, engaged_slot ? 1 : 0);
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamUserNuiGetUserIndex, kNone, kStub);

dword_result_t XamUserNuiGetUserIndexForSignin_entry() {
  const uint32_t tracking_id = GetEngagedNuiTrackingId();
  const uint32_t result = GetNuiIdentityUserIndex(tracking_id);
  XELOGI("KINECT: XamUserNuiGetUserIndexForSignin -> {:08X}; "
         "tracking_id={:08X}",
         result, tracking_id);
  return result;
}
DECLARE_XAM_EXPORT1(XamUserNuiGetUserIndexForSignin, kNone, kStub);

dword_result_t XamUserNuiGetUserIndexForBind_entry() {
  const uint32_t tracking_id = GetEngagedNuiTrackingId();
  const uint32_t result = GetNuiIdentityUserIndex(tracking_id);
  XELOGI("KINECT: XamUserNuiGetUserIndexForBind -> {:08X}; "
         "tracking_id={:08X}",
         result, tracking_id);
  return result;
}
DECLARE_XAM_EXPORT1(XamUserNuiGetUserIndexForBind, kNone, kStub);

dword_result_t XamUserNuiBind_entry() {
  XELOGI("KINECT: XamUserNuiBind");
  GetEngagedNuiTrackingId();
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamUserNuiBind, kNone, kStub);

dword_result_t XamUserNuiUnbind_entry() {
  XELOGI("KINECT: XamUserNuiUnbind");
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamUserNuiUnbind, kNone, kStub);

dword_result_t XamNuiGetDepthCalibration_entry(lpdword_t unk1) {
  XELOGI("KINECT: XamNuiGetDepthCalibration out_ptr={:08X}",
         unk1.guest_address());
  /* Notes:
     - Possible returns X_STATUS_NO_SUCH_FILE, and 0x10000000
  */
  return X_STATUS_NO_SUCH_FILE;
}
DECLARE_XAM_EXPORT1(XamNuiGetDepthCalibration, kNone, kStub);

dword_result_t XamNuiGetLoadedDepthCalibration_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiGetLoadedDepthCalibration {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return 0;
}
DECLARE_XAM_EXPORT1(XamNuiGetLoadedDepthCalibration, kNone, kStub);

dword_result_t XamNuiGetTrueColorInfo_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiGetTrueColorInfo {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return 0;
}
DECLARE_XAM_EXPORT1(XamNuiGetTrueColorInfo, kNone, kStub);

dword_result_t XamNuiGetCameraIntrinsics_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiGetCameraIntrinsics {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return 0;
}
DECLARE_XAM_EXPORT1(XamNuiGetCameraIntrinsics, kNone, kStub);

dword_result_t XamNuiStoreDepthCalibration_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiStoreDepthCalibration {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiStoreDepthCalibration, kNone, kStub);

dword_result_t XamNuiGetDeviceSerialNumber_entry(lpvoid_t buffer,
                                                 dword_t buffer_size) {
  XELOGI("KINECT: XamNuiGetDeviceSerialNumber buffer={:08X} size={}",
         buffer.guest_address(), buffer_size.value());
  WriteAnsiString(buffer, buffer_size, "XENIA-KINECT-00000001");
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiGetDeviceSerialNumber, kNone, kStub);

dword_result_t XamNuiGetFanRate_entry() {
  return 0;
}
DECLARE_XAM_EXPORT1(XamNuiGetFanRate, kNone, kStub);

dword_result_t XamFlushAgraTemperatureReport_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamFlushAgraTemperatureReport {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFlushAgraTemperatureReport, kNone, kStub);

dword_result_t XamReportKinectSettingsChangedEvent_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamReportKinectSettingsChangedEvent {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamReportKinectSettingsChangedEvent, kNone, kStub);

dword_result_t XamNatalDeviceAudioCalibrate_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNatalDeviceAudioCalibrate {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         r3.value(), r4.value(), r5.value(), r6.value(), r7.value(),
         r8.value());
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNatalDeviceAudioCalibrate, kNone, kStub);

dword_result_t XamEnableNatalPlayback_entry(dword_t enabled) {
  g_natal_playback_enabled.store(enabled.value() != 0,
                                 std::memory_order_relaxed);
  XELOGI("KINECT: XamEnableNatalPlayback enabled={}",
         enabled.value() != 0 ? 1 : 0);
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamEnableNatalPlayback, kNone, kStub);

dword_result_t XamSetupCameraPreviewStuff_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamSetupCameraPreviewStuff {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamSetupCameraPreviewStuff, kNone, kStub);

dword_result_t XamReleaseCameraPreviewStuff_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamReleaseCameraPreviewStuff {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamReleaseCameraPreviewStuff, kNone, kStub);

dword_result_t XamRenderCameraPreviewStuff_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT2(XamRenderCameraPreviewStuff, kNone, kStub, kHighFrequency);

// Skeleton
qword_result_t XamNuiSkeletonGetBestSkeletonIndex_entry(int_t unk) {
  XELOGI("KINECT: XamNuiSkeletonGetBestSkeletonIndex unk={:08X}",
         unk.value());
  const uint32_t best_index = GetNuiBestSkeletonIndex();
  return best_index != 0xFFFFFFFFu ? best_index : 0xffffffffffffffff;
}
DECLARE_XAM_EXPORT1(XamNuiSkeletonGetBestSkeletonIndex, kNone, kStub);

/* XamNuiCamera Notes
   - most require message calls to xam in 0x0002Bxxx area
*/

dword_result_t XamNuiCameraTiltGetStatus_entry(lpvoid_t unk) {
  XELOGI("KINECT: XamNuiCameraTiltGetStatus status_ptr={:08X}",
         unk.guest_address());
  /* Notes:
     - Used by XamNuiCameraElevationGetAngle, and XamNuiCameraSetFlags
     - if it returns anything greater than -1 then both above functions continue
     - Both funcs send in a param of *unk = 0x50 bytes to copy
     - unk2
     - Ghidra decompile fails
  */
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraTiltGetStatus, kNone, kStub);

dword_result_t XamNuiCameraTiltReportStatus_entry(unknown_t unk1,
                                                  unknown_t unk2,
                                                  unknown_t unk3) {
  XELOGI("KINECT: XamNuiCameraTiltReportStatus {:08X} {:08X} {:08X}",
         unk1.value(), unk2.value(), unk3.value());
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraTiltReportStatus, kNone, kStub);

dword_result_t XamNuiCameraAdjustTilt_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiCameraAdjustTilt {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraAdjustTilt, kNone, kStub);

dword_result_t XamNuiCameraElevationGetAngle_entry(lpdword_t angle_ptr,
                                                   lpdword_t status_ptr) {
  XELOGI("KINECT: XamNuiCameraElevationGetAngle angle_ptr={:08X} "
         "status_ptr={:08X}",
         angle_ptr.guest_address(), status_ptr.guest_address());
  if (angle_ptr) {
    *angle_ptr = 0;
  }
  if (status_ptr) {
    *status_ptr = 0;
  }
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraElevationGetAngle, kNone, kStub);

dword_result_t XamNuiCameraElevationSetAngle_entry(dword_t angle) {
  // Do not drive the host Kinect motor from guest requests. Some titles repeatedly
  // request a downward tilt during init; reporting success keeps the title moving
  // without physically moving the sensor.
  XELOGI("KINECT: XamNuiCameraElevationSetAngle angle={} ignored",
         int32_t(angle.value()));
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraElevationSetAngle, kNone, kStub);

dword_result_t XamNuiCameraElevationAutoTilt_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiCameraElevationAutoTilt {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraElevationAutoTilt, kNone, kStub);

dword_result_t XamNuiCameraElevationStopMovement_entry(unknown_t unk1) {
  XELOGI("KINECT: XamNuiCameraElevationStopMovement {:08X}", unk1.value());
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraElevationStopMovement, kNone, kStub);

dword_result_t XamNuiCameraElevationSetCallback_entry(lpvoid_t callback,
                                                      lpvoid_t context) {
  XELOGI("KINECT: XamNuiCameraElevationSetCallback callback={:08X} "
         "context={:08X}",
         callback.guest_address(), context.guest_address());
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiCameraElevationSetCallback, kNone, kStub);

dword_result_t XamNuiCameraGetTiltControllerType_entry() {
  XELOGI("KINECT: XamNuiCameraGetTiltControllerType");
  /* Notes:
     - undefined unk[8]
     - undefined8 local_28;
     - undefined8 local_20;
     - undefined8 local_18;
     - undefined4 local_10;
     - local_20 = 0;
     - local_18 = 0;
     - local_10 = 0;
     - local_28 = 0xf030000000000;
     - calls DetroitDeviceRequest(unk) -> result
     - returns (ulonglong)(LZCOUNT(result) << 0x20) >> 0x25
  */
  return IsNuiReady() ? 1 : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraGetTiltControllerType, kNone, kStub);

dword_result_t XamNuiCameraSetFlags_entry(qword_t unk1, dword_t unk2) {
  XELOGI("KINECT: XamNuiCameraSetFlags {:016X} {:08X}", unk1.value(),
         unk2.value());
  /* Notes:
     - if XamNuiCameraGetTiltControllerType returns 1 then operation is done
     - else 0xffffffff8007048f
  */
  X_STATUS result = X_E_DEVICE_NOT_CONNECTED;
  int Controller_Type = XamNuiCameraGetTiltControllerType_entry();

  if (Controller_Type == 1) {
    uint32_t tilt_status[] = {0x58745373, 0x50};  // (XtSs)? & bytes to copy
    result = XamNuiCameraTiltGetStatus_entry(tilt_status);
    if (XSUCCEEDED(result)) {
      // op here
      // result =
    }
  }
  return result;
}
DECLARE_XAM_EXPORT1(XamNuiCameraSetFlags, kNone, kStub);

dword_result_t XamNuiCameraRememberFloor_entry(unknown_t unk1,
                                               unknown_t unk2) {
  XELOGI("KINECT: XamNuiCameraRememberFloor {:08X} {:08X}", unk1.value(),
         unk2.value());
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraRememberFloor, kNone, kStub);

dword_result_t XamNuiCameraElevationReverseAutoTilt_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiCameraElevationReverseAutoTilt {:08X} {:08X} "
         "{:08X} {:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraElevationReverseAutoTilt, kNone, kStub);

dword_result_t XamNuiCameraTiltSetCallback_entry(unknown_t callback,
                                                 unknown_t context) {
  XELOGI("KINECT: XamNuiCameraTiltSetCallback callback={:08X} context={:08X}",
         callback.value(), context.value());
  return IsNuiReady() ? X_STATUS_SUCCESS : X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiCameraTiltSetCallback, kNone, kStub);

dword_result_t XamIsNuiUIActive_entry() {
  return kernel_state()->xam_state()->xam_nui_dialogs_shown_ > 0;
}
DECLARE_XAM_EXPORT1(XamIsNuiUIActive, kNone, kImplemented);

dword_result_t XamNuiIsDeviceReady_entry() {
  XELOGI("KINECT: XamNuiIsDeviceReady");
  /* device_state Notes:
   - used with XNotifyBroadcast(kXNotificationSystemNUIHardwareStatusChanged,
   device_state)
   - known values:
     - 0x0001
     - 0x0004
     - 0x0040
  */
  return IsNuiReady() ? 1 : 0;
}
DECLARE_XAM_EXPORT1(XamNuiIsDeviceReady, kNone, kImplemented);

dword_result_t XamNuiSetForceDeviceOff_entry(dword_t force_off) {
  const bool forced_off = force_off.value() != 0;
  g_nui_force_device_off.store(forced_off, std::memory_order_relaxed);
  if (forced_off) {
    g_engaged_nui_tracking_id = 0;
  }
  XELOGI("KINECT: XamNuiSetForceDeviceOff force_off={}",
         forced_off ? 1 : 0);
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiSetForceDeviceOff, kNone, kStub);

dword_result_t XamKinectGetHardwareType_entry() {
  const uint32_t hardware_type = IsNuiReady() ? 1 : 0;
  XELOGI("KINECT: XamKinectGetHardwareType -> {:08X}", hardware_type);
  return hardware_type;
}
DECLARE_XAM_EXPORT1(XamKinectGetHardwareType, kNone, kStub);

dword_result_t XamLoaderIsKinectUIPreferredForLogonTitle_entry() {
  const uint32_t preferred = IsNuiReady() ? 1 : 0;
  XELOGI("KINECT: XamLoaderIsKinectUIPreferredForLogonTitle -> {:08X}",
         preferred);
  return preferred;
}
DECLARE_XAM_EXPORT1(XamLoaderIsKinectUIPreferredForLogonTitle, kNone, kStub);

dword_result_t XamIsNuiAutomationEnabled_entry(unknown_t unk1, unknown_t unk2) {
  return g_nui_automation_enabled.load(std::memory_order_relaxed) ? 1 : 0;
}
DECLARE_XAM_EXPORT2(XamIsNuiAutomationEnabled, kNone, kStub, kHighFrequency);

dword_result_t XamIsNatalPlaybackEnabled_entry(unknown_t unk1, unknown_t unk2) {
  return g_natal_playback_enabled.load(std::memory_order_relaxed) ? 1 : 0;
}
DECLARE_XAM_EXPORT2(XamIsNatalPlaybackEnabled, kNone, kStub, kHighFrequency);

dword_result_t XamEnableNuiAutomation_entry(dword_t enabled) {
  g_nui_automation_enabled.store(enabled.value() != 0,
                                 std::memory_order_relaxed);
  XELOGI("KINECT: XamEnableNuiAutomation enabled={}",
         enabled.value() != 0 ? 1 : 0);
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamEnableNuiAutomation, kNone, kStub);

dword_result_t XamNuiIsChatMicEnabled_entry() {
  /* Notes:
     - calls a second function with a param of uint local_20 [4];
     - Second function calls ExGetXConfigSetting(7,9,local_30,0x1c,local_40);
     - Result is sent to *local_20[0] = ^
     - Once sent back to XamNuiIsChatMicEnabled it looks for byte that
     correlates to NUI mic setting
     - return uVar2 = (~(ulonglong)local_20[0] << 0x20) >> 0x23 & 1;
     - unless the second function returns something -1 or less then
     XamNuiIsChatMicEnabled 1
  */
  return false;
}
DECLARE_XAM_EXPORT1(XamNuiIsChatMicEnabled, kNone, kImplemented);

dword_result_t XamNuiEnableChatMic_entry(dword_t enabled) {
  XELOGI("KINECT: XamNuiEnableChatMic enabled={}",
         enabled.value() != 0 ? 1 : 0);
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiEnableChatMic, kNone, kStub);

/* HUD Notes:
   - XamNuiHudGetEngagedTrackingID, XamNuiHudIsEnabled,
   XamNuiHudSetEngagedTrackingID, XamNuiHudInterpretFrame, and
   XamNuiHudGetEngagedEnrollmentIndex all utilize the same data address
   - engaged_tracking_id set second param of XamShowNuiTroubleshooterUI
*/
uint32_t nui_unknown_1 = 0;
char nui_unknown_2 = '\0';

dword_result_t XamNuiHudSetEngagedTrackingID_entry(dword_t id) {
  XELOGI("KINECT: XamNuiHudSetEngagedTrackingID id={:08X}", id.value());
  if (IsNuiReady()) {
    SetEngagedNuiTrackingId(id);
    nui_unknown_1 = 1;
    return X_STATUS_SUCCESS;
  }

  if (!id) {
    return X_STATUS_SUCCESS;
  }

  if (nui_unknown_1 != 0) {
    SetEngagedNuiTrackingId(id);
    return X_STATUS_SUCCESS;
  }

  return X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiHudSetEngagedTrackingID, kNone, kImplemented);

qword_result_t XamNuiHudGetEngagedTrackingID_entry() {
  XELOGI("KINECT: XamNuiHudGetEngagedTrackingID");
  if (IsNuiReady()) {
    return GetEngagedNuiTrackingId();
  }

  if (nui_unknown_1 != 0) {
    return GetEngagedNuiTrackingId();
  }

  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiHudGetEngagedTrackingID, kNone, kImplemented);

dword_result_t XamNuiHudGetEngagedEnrollmentIndex_entry() {
  const uint32_t tracking_id = GetEngagedNuiTrackingId();
  const uint32_t enrollment_index = GetNuiIdentityEnrollmentIndex(tracking_id);
  XELOGI("KINECT: XamNuiHudGetEngagedEnrollmentIndex -> {:08X}; "
         "tracking_id={:08X}, user={:08X}, flags={:08X}",
         enrollment_index, tracking_id, GetNuiIdentityUserIndex(tracking_id),
         GetNuiIdentityEnrollmentFlags(tracking_id));
  return enrollment_index;
}
DECLARE_XAM_EXPORT1(XamNuiHudGetEngagedEnrollmentIndex, kNone, kStub);

dword_result_t XamNuiHudIsEnabled_entry() {
  XELOGI("KINECT: XamNuiHudIsEnabled");
  /* Notes:
     - checks if XamNuiIsDeviceReady false, if nui_unknown_1 exists, and
     nui_unknown_2 is equal to null terminated string
     - only returns true if one check fails and allows for other NUI functions
     to progress
  */
  if (IsNuiReady()) {
    return true;
  }

  bool result = XamNuiIsDeviceReady_entry();
  if (nui_unknown_1 != 0 && nui_unknown_2 != '\0' && result) {
    return true;
  }
  return false;
}
DECLARE_XAM_EXPORT1(XamNuiHudIsEnabled, kNone, kImplemented);

uint32_t XeXamNuiHudCheck(dword_t unk1) {
  uint32_t check = XamNuiHudIsEnabled_entry();
  if (check == 0) {
    return X_ERROR_ACCESS_DENIED;
  }

  check = XamNuiHudSetEngagedTrackingID_entry(unk1);
  if (check != 0) {
    return X_ERROR_FUNCTION_FAILED;
  }
  return X_STATUS_SUCCESS;
}

dword_result_t XamNuiHudGetInitializeFlags_entry() {
  /* HUD_Flags Notes:
     - set by 0x2B003
     - set to 0 by unnamed func alongside version_id
     - known values:
       - 0x40000000
       - 0x200
  */
  return 0;
}
DECLARE_XAM_EXPORT1(XamNuiHudGetInitializeFlags, kNone, kImplemented);

void XamNuiHudGetVersions_entry(lpqword_t unk1, lpqword_t unk2) {
  /* version_id Notes:
     - set by 0x2B003
     - set to 0 by unnamed func alongside HUD_Flags
  */
  if (unk1) {
    *unk1 = 0;
  }
  if (unk2) {
    *unk2 = 0;
  }
}
DECLARE_XAM_EXPORT1(XamNuiHudGetVersions, kNone, kImplemented);

dword_result_t XamNuiGetSystemGestureControl_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiGetSystemGestureControl {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return 0;
}
DECLARE_XAM_EXPORT1(XamNuiGetSystemGestureControl, kNone, kStub);

dword_result_t XamNuiHudInterpretFrame_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiHudInterpretFrame {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiHudInterpretFrame, kNone, kStub);

dword_result_t XamNuiHudEnableInputFilter_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiHudEnableInputFilter {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiHudEnableInputFilter, kNone, kStub);

dword_result_t ControlPackGetCursorPosition_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: ControlPackGetCursorPosition {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(ControlPackGetCursorPosition, kNone, kStub);

dword_result_t ControlPackShouldShowCursor_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: ControlPackShouldShowCursor {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return IsNuiReady() ? 1 : 0;
}
DECLARE_XAM_EXPORT1(ControlPackShouldShowCursor, kNone, kStub);

dword_result_t ControlpackNuiCursorSetTrackingId_entry(
    dword_t tracking_id, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  if (tracking_id.value() != 0) {
    SetEngagedNuiTrackingId(tracking_id.value());
  }
  XELOGI("KINECT: ControlpackNuiCursorSetTrackingId {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}; engaged={:08X}",
         tracking_id.value(), uint32_t(r4), uint32_t(r5), uint32_t(r6),
         uint32_t(r7), uint32_t(r8), GetEngagedNuiTrackingId());
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(ControlpackNuiCursorSetTrackingId, kNone, kStub);

dword_result_t ControlPackSideNavControlGetNuiHandle_entry() {
  const uint32_t handle = IsNuiReady() ? 1 : 0;
  XELOGI("KINECT: ControlPackSideNavControlGetNuiHandle -> {:08X}", handle);
  return handle;
}
DECLARE_XAM_EXPORT1(ControlPackSideNavControlGetNuiHandle, kNone, kStub);

dword_result_t ControlPackSimpleCursorGetRayFromScreenPosition_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: ControlPackSimpleCursorGetRayFromScreenPosition {:08X} "
         "{:08X} {:08X} {:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(ControlPackSimpleCursorGetRayFromScreenPosition, kNone,
                    kStub);

dword_result_t XamNuiNatalCameraUpdateStarting_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiNatalCameraUpdateStarting {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiNatalCameraUpdateStarting, kNone, kStub);

dword_result_t XamNuiNatalCameraUpdateComplete_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiNatalCameraUpdateComplete {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiNatalCameraUpdateComplete, kNone, kStub);

// UI
dword_result_t XamShowNuiTroubleshooterUI_entry(dword_t user_index,
                                                dword_t tracking_id,
                                                dword_t flags) {
  XELOGI("KINECT: XamShowNuiTroubleshooterUI user={} tracking_id={:08X} "
         "flags={:08X}",
         user_index.value(), tracking_id.value(), flags.value());
  /* Notes:
     - calls XamPackageManagerGetExperienceMode(&var) with var = 1
     - If returns less than zero or (var & 1) == 0 then get error message:
       - if XamPackageManagerGetExperienceMode = 0 then call XamShowMessageBoxUI
         - if XamShowMessageBoxUI returns 0x3e5 then XamShowNuiTroubleshooterUI
     returns 0
       - else XamShowNuiTroubleshooterUI returns 0x65b and call another func
     - else:
       - call XamNuiHudSetEngagedTrackingID(tracking_id) and doesn't care aboot
     return and set var2 = 2
       - checks if (flag & 0x800000) == 0
         - if true call XamNuiGetDeviceStatus.
           - if XamNuiGetDeviceStatus != 0 set var2 = 3
       - else var2 = 4
       - XamAppRequestLoadEx(var2);
       - if return = 0 then XamShowNuiTroubleshooterUI returns 5
       - else set buffer[8] and call
     XMsgSystemProcessCall(0xfe,0x21028,buffer,0xc);
     - XamNuiNatalCameraUpdateComplete calls
     XamShowNuiTroubleshooterUI(0xff,0,0) if param = -0x7ff8fffe
  */

  if (IsNuiReady()) {
    return X_ERROR_SUCCESS;
  }

  if (cvars::headless) {
    return 0;
  }

  const Emulator* emulator = kernel_state()->emulator();
  ui::Window* display_window = emulator->display_window();
  ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  if (display_window && imgui_drawer) {
    xe::threading::Fence fence;
    if (display_window->app_context().CallInUIThreadSynchronous([&]() {
          xe::ui::ImGuiDialog::ShowMessageBox(
              imgui_drawer, "NUI Troubleshooter",
              "The game has indicated there is a problem with NUI (Kinect).")
              ->Then(&fence);
        })) {
      kernel_state()->xam_state()->xam_dialogs_shown_++;
      fence.Wait();
      kernel_state()->xam_state()->xam_dialogs_shown_--;
    }
  }

  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamShowNuiTroubleshooterUI, kNone, kStub);

dword_result_t XamShowNuiHardwareRequiredUI_entry(unknown_t unk1) {
  XELOGI("KINECT: XamShowNuiHardwareRequiredUI {:08X}", unk1.value());
  if (unk1 != 0) {
    return X_ERROR_INVALID_PARAMETER;
  }

  return XamShowNuiTroubleshooterUI_entry(0xff, 0, 0x400000);
}
DECLARE_XAM_EXPORT1(XamShowNuiHardwareRequiredUI, kNone, kImplemented);

dword_result_t XamShowNuiGuideUI_entry(unknown_t unk1, unknown_t unk2) {
  XELOGI("KINECT: XamShowNuiGuideUI {:08X} {:08X}", unk1.value(),
         unk2.value());
  /* Notes:
   - calls an unnamed function that checks XamNuiHudIsEnabled and
   XamNuiHudSetEngagedTrackingID
     - if XamNuiHudIsEnabled returns false then fuctions fails return
   X_ERROR_ACCESS_DENIED
     - else calls XamNuiHudSetEngagedTrackingID and if returns less than 0 then
   returns X_ERROR_FUNCTION_FAILED
     - else return X_ERROR_SUCCESS
   - if return offunc is X_ERROR_SUCCESS then call up ui screen
   - else return value of func
  */

  // decompiler error stops me from knowing which param gets used here
  uint32_t result = XeXamNuiHudCheck(0);
  if (!result) {
    // operations here
    // XMsgSystemProcessCall(0xfe,0x21030, undefined local_30[8] ,0xc);
  }
  return result;
}
DECLARE_XAM_EXPORT1(XamShowNuiGuideUI, kNone, kStub);

dword_result_t XamShowNuiGamerCardUIForXUID_entry(unknown_t unk1,
                                                  unknown_t unk2,
                                                  unknown_t unk3) {
  XELOGI("KINECT: XamShowNuiGamerCardUIForXUID {:08X} {:08X} {:08X}",
         unk1.value(), unk2.value(), unk3.value());
  return IsNuiReady() ? X_ERROR_SUCCESS : X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamShowNuiGamerCardUIForXUID, kNone, kStub);

dword_result_t XamShowNuiAchievementsUI_entry(unknown_t unk1, unknown_t unk2,
                                              unknown_t unk3) {
  XELOGI("KINECT: XamShowNuiAchievementsUI {:08X} {:08X} {:08X}",
         unk1.value(), unk2.value(), unk3.value());
  return IsNuiReady() ? X_ERROR_SUCCESS : X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamShowNuiAchievementsUI, kNone, kStub);

dword_result_t XamShowNuiMarketplaceUI_entry(unknown_t unk1, unknown_t unk2,
                                             unknown_t unk3, unknown_t unk4,
                                             unknown_t unk5, unknown_t unk6) {
  XELOGI("KINECT: XamShowNuiMarketplaceUI {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         unk1.value(), unk2.value(), unk3.value(), unk4.value(), unk5.value(),
         unk6.value());
  return IsNuiReady() ? X_ERROR_SUCCESS : X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamShowNuiMarketplaceUI, kNone, kStub);

dword_result_t XamShowNuiDeviceSelectorUI_entry(unknown_t unk1,
                                                unknown_t unk2,
                                                unknown_t unk3,
                                                unknown_t unk4) {
  XELOGI("KINECT: XamShowNuiDeviceSelectorUI {:08X} {:08X} {:08X} {:08X}",
         unk1.value(), unk2.value(), unk3.value(), unk4.value());
  return IsNuiReady() ? X_ERROR_SUCCESS : X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamShowNuiDeviceSelectorUI, kNone, kStub);

void XamShowNuiDirtyDiscErrorUI_entry(unknown_t unk1) {
  XELOGI("KINECT: XamShowNuiDirtyDiscErrorUI {:08X}", unk1.value());
}
DECLARE_XAM_EXPORT1(XamShowNuiDirtyDiscErrorUI, kNone, kStub);

#define XAM_SHOW_NUI_SUCCESS_STUB(name)                                  \
  dword_result_t name##_entry(unknown_t r3, unknown_t r4, unknown_t r5,   \
                              unknown_t r6, unknown_t r7, unknown_t r8) { \
    XELOGI("KINECT: " #name " {:08X} {:08X} {:08X} {:08X} {:08X} {:08X}", \
           uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6),         \
           uint32_t(r7), uint32_t(r8));                                   \
    return X_ERROR_SUCCESS;                                               \
  }                                                                       \
  DECLARE_XAM_EXPORT1(name, kNone, kStub)

XAM_SHOW_NUI_SUCCESS_STUB(XamTestShowNuiTroubleshooterUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiCommunitySessionsUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiFriendsUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiGameInviteUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiMarketplaceDownloadItemsUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiMessageBoxUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiPartyUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiFriendRequestUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiControllerRequiredUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiGamesUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiMessagesUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiJoinSessionInProgressUI);
XAM_SHOW_NUI_SUCCESS_STUB(XamShowNuiVideoRichPresenceUI);

#undef XAM_SHOW_NUI_SUCCESS_STUB

/* XamNuiIdentity Notes:
   - most require message calls to xam in 0x0002Cxxx area
*/
uint64_t NUI_Session_Id = 0;

qword_result_t XamNuiIdentityGetSessionId_entry() {
  XELOGI("KINECT: XamNuiIdentityGetSessionId");
  if (NUI_Session_Id == 0) {
    // xboxkrnl::XeCryptRandom_entry(NUI_Session_Id, 8);
    NUI_Session_Id = 0xDEADF00DDEADF00D;
  }
  return NUI_Session_Id;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityGetSessionId, kNone, kImplemented);

bool WriteNuiEnrollmentInfo(uint32_t guest_address, uint32_t user_index,
                            uint32_t enrollment_flags) {
  if (!guest_address || !kernel_state()) {
    return false;
  }
  auto* info =
      kernel_state()->memory()->TranslateVirtual<uint8_t*>(guest_address);
  if (!info) {
    return false;
  }
  std::memset(info, 0, 8);
  xe::store_and_swap<uint32_t>(info + 0x00, user_index);
  xe::store_and_swap<uint32_t>(info + 0x04, enrollment_flags);
  return true;
}

dword_result_t XamNuiIdentityGetEnrollmentInfo_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  uint32_t requested_enrollment_index = uint32_t(r3);
  uint32_t info_address = uint32_t(r4);

  if (!kernel_state()->memory()->TranslateVirtual<uint8_t*>(info_address) &&
      kernel_state()->memory()->TranslateVirtual<uint8_t*>(uint32_t(r3))) {
    info_address = uint32_t(r3);
    requested_enrollment_index =
        GetNuiIdentityEnrollmentIndex(GetEngagedNuiTrackingId());
  }

  const uint32_t tracking_id = GetEngagedNuiTrackingId();
  const bool active_enrollment =
      requested_enrollment_index == GetNuiIdentityEnrollmentIndex(tracking_id);
  const uint32_t user_index =
      active_enrollment ? GetNuiIdentityUserIndex(tracking_id)
                        : kNuiUserIndexNone;
  const uint32_t enrollment_flags =
      active_enrollment ? GetNuiIdentityEnrollmentFlags(tracking_id) : 0;
  const bool written =
      WriteNuiEnrollmentInfo(info_address, user_index, enrollment_flags);

  XELOGI("KINECT: XamNuiIdentityGetEnrollmentInfo {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}; tracking_id={:08X} enrollment={:08X} "
         "user={:08X} flags={:08X} written={}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8), tracking_id, requested_enrollment_index, user_index,
         enrollment_flags, written ? 1 : 0);
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityGetEnrollmentInfo, kNone, kStub);

dword_result_t XamNuiIdentityUnenroll_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiIdentityUnenroll {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityUnenroll, kNone, kStub);

dword_result_t XamNuiIdentityGetColorTexture_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiIdentityGetColorTexture {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return 0;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityGetColorTexture, kNone, kStub);

dword_result_t XamNuiIdentityEnrollForSignIn_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  const uint32_t tracking_id = ResolveNuiIdentityTrackingId(uint32_t(r3));
  const uint32_t force_enrollment_index = uint32_t(r4);
  const uint32_t flags = uint32_t(r5);
  SetEngagedNuiTrackingId(tracking_id);
  QueueNuiIdentityCompleteMessage(tracking_id, "enroll for sign-in", true,
                                  kNuiIdentityOperationEnroll);
  XELOGI("KINECT: XamNuiIdentityEnrollForSignIn {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X} -> {:08X}; tracking_id={:08X} "
         "force_enrollment={:08X} flags={:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8), kNuiIdentityPending, tracking_id,
         force_enrollment_index, flags);
  return kNuiIdentityPending;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityEnrollForSignIn, kNone, kStub);

dword_result_t XamNuiIdentityIdentifyWithBiometric_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  const uint32_t tracking_id = ResolveNuiIdentityTrackingId(uint32_t(r3));
  const uint32_t flags = uint32_t(r4);
  SetEngagedNuiTrackingId(tracking_id);
  QueueNuiIdentityCompleteMessage(tracking_id, "identify with biometric", true,
                                  kNuiIdentityOperationIdentify);
  XELOGI("KINECT: XamNuiIdentityIdentifyWithBiometric {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X} -> {:08X}; tracking_id={:08X} flags={:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8), kNuiIdentityPending, tracking_id, flags);
  return kNuiIdentityPending;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityIdentifyWithBiometric, kNone, kStub);

dword_result_t XamNuiIdentityGetQualityFlags_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiIdentityGetQualityFlags {:08X} {:08X} {:08X} "
         "{:08X} {:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return 0;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityGetQualityFlags, kNone, kStub);

bool WriteNuiIdentityMessage(uint32_t guest_address,
                             const NuiIdentityCompatMessage& message) {
  if (!guest_address || !kernel_state()) {
    return false;
  }
  auto* target =
      kernel_state()->memory()->TranslateVirtual<uint8_t*>(guest_address);
  if (!target) {
    return false;
  }

  constexpr uint32_t kMessageSize = 0x1C;
  std::memset(target, 0, kMessageSize);
  xe::store_and_swap<uint32_t>(target + 0x00, message.message_id);
  xe::store_and_swap<uint32_t>(target + 0x04, message.operation_id);
  xe::store_and_swap<uint32_t>(target + 0x08, message.tracking_id);
  xe::store_and_swap<uint32_t>(target + 0x0C, message.frame_number);
  if (message.message_id == kNuiIdentityMessageFrameProcessed) {
    xe::store_and_swap<uint32_t>(target + 0x10, message.quality_flags);
  } else {
    xe::store_and_swap<uint32_t>(target + 0x10, message.result);
    xe::store_and_swap<uint32_t>(target + 0x14, message.enrollment_index);
    xe::store_and_swap<uint32_t>(target + 0x18, message.profile_matched);
  }
  return true;
}

dword_result_t XamNuiIdentityGetQualityFlagsMessage_entry(
    lpvoid_t message, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  NuiIdentityCompatMessage identity_message = {};
  bool dequeued = PopNuiIdentityMessage(&identity_message);
  if (!dequeued && IsNuiReady()) {
    bool expected = false;
    if (g_nui_identity_poll_fallback_message_queued.compare_exchange_strong(
            expected, true, std::memory_order_relaxed)) {
      QueueNuiIdentityCompleteMessage(kNuiInvalidTrackingId,
                                      "message poll fallback", true,
                                      kNuiIdentityOperationIdentify);
      dequeued = PopNuiIdentityMessage(&identity_message);
    }
  }
  const bool written =
      dequeued ? WriteNuiIdentityMessage(message.guest_address(),
                                         identity_message)
               : false;
  const uint32_t result =
      dequeued && written ? X_STATUS_SUCCESS : X_E_NO_MORE_FILES;
  XELOGI("KINECT: XamNuiIdentityGetQualityFlagsMessage msg={:08X} "
         "{:08X} {:08X} {:08X} {:08X} {:08X} -> {:08X}; dequeued={} "
         "written={} tracking_id={:08X} operation={} enrollment={:08X} "
         "user={:08X}",
         message.guest_address(), uint32_t(r4), uint32_t(r5), uint32_t(r6),
         uint32_t(r7), uint32_t(r8), result, dequeued ? 1 : 0,
         written ? 1 : 0, identity_message.tracking_id,
         identity_message.operation_id, identity_message.enrollment_index,
         identity_message.user_index);
  return result;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityGetQualityFlagsMessage, kNone, kStub);

dword_result_t XamNuiIdentityAbort_entry(dword_t unk) {
  XELOGI("KINECT: XamNuiIdentityAbort {:08X}", unk.value());
  if (IsNuiReady()) {
    return X_STATUS_SUCCESS;
  }

  if (XamNuiHudIsEnabled_entry() == false) {
    return X_E_FAIL;
  }
  // buffer [4]
  // buffer[0] = unk
  // return func(0xfe,0x2c00e,buffer,4,0)
  return X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamNuiIdentityAbort, kNone, kStub);

// Other
dword_result_t XamUserNuiEnableBiometric_entry(dword_t user_index,
                                               int_t enable) {
  XELOGI("KINECT: XamUserNuiEnableBiometric user={} enable={}",
         user_index.value(), enable.value());
  if (IsNuiReady()) {
    return X_STATUS_SUCCESS;
  }
  return X_E_INVALIDARG;
}
DECLARE_XAM_EXPORT1(XamUserNuiEnableBiometric, kNone, kStub);

dword_result_t XamUserNuiGetEnrollmentIndex_entry(
    dword_t nui_slot_index, lpdword_t out_enrollment_index) {
  uint32_t tracking_id = 0;
  const bool engaged_slot =
      HasNuiUserForSlot(nui_slot_index.value(), &tracking_id);
  const uint32_t out_value =
      engaged_slot ? GetNuiIdentityEnrollmentIndex(tracking_id) : kNuiOutNoUser;
  if (out_enrollment_index) {
    *out_enrollment_index = out_value;
  }
  XELOGI("KINECT: XamUserNuiGetEnrollmentIndex slot={} out_ptr={:08X} "
         "out={:08X} tracking_id={:08X} engaged_slot={}",
         nui_slot_index.value(), out_enrollment_index.guest_address(),
         out_value, tracking_id, engaged_slot ? 1 : 0);
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamUserNuiGetEnrollmentIndex, kNone, kStub);

dword_result_t XamReadBiometricData_entry(unknown_t unk1, unknown_t unk2,
                                          unknown_t unk3, unknown_t unk4,
                                          unknown_t unk5) {
  XELOGI("KINECT: XamReadBiometricData {:08X} {:08X} {:08X} {:08X} {:08X}",
         unk1.value(), unk2.value(), unk3.value(), unk4.value(), unk5.value());
  return IsNuiReady() ? X_ERROR_SUCCESS : X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamReadBiometricData, kNone, kStub);

dword_result_t XamWriteBiometricData_entry(unknown_t unk1, unknown_t unk2,
                                           unknown_t unk3, unknown_t unk4,
                                           unknown_t unk5) {
  XELOGI("KINECT: XamWriteBiometricData {:08X} {:08X} {:08X} {:08X} {:08X}",
         unk1.value(), unk2.value(), unk3.value(), unk4.value(), unk5.value());
  return IsNuiReady() ? X_ERROR_SUCCESS : X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamWriteBiometricData, kNone, kStub);

dword_result_t XamNuiSkeletonScoreUpdate_entry(
    unknown_t r3, unknown_t r4, unknown_t r5, unknown_t r6, unknown_t r7,
    unknown_t r8) {
  XELOGI("KINECT: XamNuiSkeletonScoreUpdate {:08X} {:08X} {:08X} {:08X} "
         "{:08X} {:08X}",
         uint32_t(r3), uint32_t(r4), uint32_t(r5), uint32_t(r6), uint32_t(r7),
         uint32_t(r8));
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiSkeletonScoreUpdate, kNone, kStub);

dword_result_t XamNuiPlayerEngagementUpdate_entry(
    qword_t unk1, unknown_t unk2, lpvoid_t engagement_state, unknown_t r6,
    unknown_t r7, unknown_t r8) {
  const uint32_t tracking_id = GetEngagedNuiTrackingId();
  const uint32_t tracked_count = GetNuiTrackedSkeletonCount();
  const uint32_t best_index = GetNuiBestSkeletonIndex();
  const uint32_t frame_number = GetNuiSkeletonFrameNumber();
  const bool has_player =
      tracked_count != 0 && tracking_id != kNuiInvalidTrackingId;

  if (engagement_state) {
    auto* state = static_cast<uint8_t*>(engagement_state);
    std::memset(state, 0, 0x1C);
    if (has_player) {
      constexpr uint32_t kKinectDetectionResultNo = 1;
      constexpr uint32_t kKinectDetectionResultYes = 3;
      xe::store_and_swap<uint32_t>(state + 0x00, 1);
      xe::store_and_swap<uint32_t>(state + 0x04, tracking_id);
      xe::store_and_swap<uint32_t>(
          state + 0x08, best_index != 0xFFFFFFFFu ? best_index : 0);
      xe::store_and_swap<uint32_t>(state + 0x0C, kKinectDetectionResultYes);
      xe::store_and_swap<uint32_t>(state + 0x10, kKinectDetectionResultNo);
      xe::store_and_swap<uint32_t>(state + 0x14, kKinectDetectionResultYes);
      xe::store_and_swap<uint32_t>(state + 0x18, frame_number);
    }
  }

  XELOGI("KINECT: XamNuiPlayerEngagementUpdate {:016X} {:08X} ptr={:08X} "
         "{:08X} {:08X} {:08X}; tracked_count={} tracking_id={:08X} "
         "best_index={:08X} engaged={}",
         unk1.value(), uint32_t(unk2), engagement_state.guest_address(),
         uint32_t(r6), uint32_t(r7), uint32_t(r8), tracked_count, tracking_id,
         best_index, has_player ? 1 : 0);
  return X_STATUS_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamNuiPlayerEngagementUpdate, kNone, kStub);

void D3DTexture_LockRect_entry(lpvoid_t texture, dword_t level,
                               lpvoid_t locked_rect, lpvoid_t rect,
                               dword_t flags) {
  const uint32_t texture_addr = texture.guest_address();
  if (!LockNuiImageTextureToGuest(
          texture_addr, level.value(), locked_rect.guest_address(),
          rect.guest_address(), flags.value())) {
    static std::atomic<uint32_t> non_nui_calls{0};
    const uint32_t n =
        non_nui_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
      XELOGW("D3DTexture_LockRect non-NUI texture #{} tex={:08X} level={} "
             "out={:08X} rect={:08X} flags={:08X}",
             n, texture_addr, level.value(), locked_rect.guest_address(),
             rect.guest_address(), flags.value());
    }
    return;
  }
}
DECLARE_XAM_EXPORT2(D3DTexture_LockRect, kVideo, kImplemented,
                    kHighFrequency);

void D3DTexture_UnlockRect_entry(lpvoid_t texture, dword_t level) {
  if (!IsNuiImageTextureGuestAddress(texture.guest_address())) {
    return;
  }
  static std::atomic<uint32_t> nui_unlock_calls{0};
  const uint32_t n =
      nui_unlock_calls.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n <= 16 || (n & (n - 1)) == 0) {
    XELOGI("Kinect v1 NUI depth texture UnlockRect #{}: tex={:08X} level={}",
           n, texture.guest_address(), level.value());
  }
}
DECLARE_XAM_EXPORT2(D3DTexture_UnlockRect, kVideo, kImplemented,
                    kHighFrequency);

}  // namespace xam
}  // namespace kernel
}  // namespace xe

DECLARE_XAM_EMPTY_REGISTER_EXPORTS(NUI);
