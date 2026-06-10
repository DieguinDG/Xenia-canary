/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/kernel_flags.h"

DEFINE_bool(headless, false,
            "Don't display any UI, using defaults for prompts as needed.",
            "UI");
DEFINE_bool(log_high_frequency_kernel_calls, false,
            "Log kernel calls with the kHighFrequency tag.", "Logging");
DEFINE_bool(xam_nui_fake_connected, false,
            "Expose a synthetic connected Kinect/NUI device to titles.",
            "Kernel");
DEFINE_bool(xam_nui_use_real_kinect, false,
            "Use the Windows Kinect v1 SDK as the XAM NUI device backend.",
            "Kernel");
DEFINE_string(xam_nui_backend, "auto",
              "Kinect/NUI backend. Use: [auto, sdk, real, fake, disabled].",
              "Kernel");
DEFINE_int32(xam_nui_initial_skeleton_wait_ms, 250,
             "Milliseconds to wait for a real Kinect skeleton during backend "
             "startup before the background poller takes over. Use 0 to "
             "disable.",
             "Kernel");
DEFINE_int32(xam_nui_skeleton_tracking_flags, 1,
             "Windows Kinect v1 SDK NuiSkeletonTrackingEnable flags. The "
             "default enables NUI_SKELETON_TRACKING_FLAG_SUPPRESS_NO_FRAME_DATA.",
             "Kernel");
