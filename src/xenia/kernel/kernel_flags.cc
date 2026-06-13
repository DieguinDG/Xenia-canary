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
DEFINE_int32(xam_nui_skeleton_tracking_flags, 0,
             "Windows Kinect v1 SDK NuiSkeletonTrackingEnable flags. The "
             "default uses automatic tracking, matching the Xbox 360 NUI SDK.",
             "Kernel");
DEFINE_bool(xam_nui_silhouette_segment, true,
            "Background-remove the 640x480 silhouette depth buffer: keep depth "
            "only where the Kinect marked a player (low 3 player-index bits "
            "set), zero everywhere else. The Xbox NUI silhouette converter / "
            "ps_mumo_silhouette shader paints whatever has depth, so without "
            "this the whole room is drawn instead of just the dancer. Only "
            "affects the silhouette buffer, not skeleton tracking. Disable to "
            "feed the raw full-room depth.",
            "Kernel");
DEFINE_bool(xam_nui_drive_tracked_skeletons, true,
            "Drive the Windows Kinect v1 SDK body segmentation the same way "
            "the official Kinect SDK 'Segmentation' sample does: enable "
            "TITLE_SETS_TRACKED_SKELETONS and, every skeleton frame, ask the "
            "SDK to fully track the closest detected bodies. Full tracking is "
            "what makes the depth+player stream carry the per-pixel player "
            "index (body silhouette); without it player_pixels stays 0 and "
            "titles get a whole-room silhouette instead of a body cutout. "
            "Disable to fall back to pure automatic tracking.",
            "Kernel");
