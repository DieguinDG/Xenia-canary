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
DEFINE_bool(
    xam_nui_color_crop_to_view, false,
    "Crop the Kinect colour buffer to the head-following digital-zoom "
    "view area inside Xenia (the SDK behaviour: titles that display the "
    "colour feed as-is, like Just Dance's face-follow thumbnail, expect "
    "the colour stream already cropped/zoomed onto the player's head). "
    "Set false to hand the title the full uncropped colour frame for "
    "titles that crop it themselves.",
    "Kernel");
DEFINE_int32(xam_nui_color_crop_zoom_percent, 150,
             "Software zoom used for the Kinect colour face-follow crop. "
             "100 keeps the full frame, 150 frames the whole head, and 200 "
             "matches the Xbox NUI 2x digital zoom.",
             "Kernel");
DEFINE_bool(xam_nui_synthesize_head_for_facecam, false,
            "Give Kinect titles a continuous head joint for the colour "
            "face-follow thumbnail. Host skeletal tracking flickers between "
            "fully-tracked and position-only, so most frames carry no joints "
            "and titles (e.g. Just Dance) that centre the colour crop on the "
            "HEAD joint stick on a fixed point. When set, position-only bodies "
            "are presented as tracked with a head joint inferred above the "
            "body centre; other joints stay NOT_TRACKED so dance scoring still "
            "ignores them. Disable if it disturbs engagement or scoring.",
            "Kernel");
DEFINE_int32(xam_nui_color_view_y_offset, 0,
             "Vertical pixel bias for the Kinect colour face-follow crop. The "
             "skeleton head joint projects to the top of the head, so the 2x "
             "digital-zoom crop centres above the face; this shifts it down "
             "(positive = down) to frame the face. Tune per camera height/tilt "
             "(0 = centre exactly on the head joint).",
             "Kernel");
DEFINE_int32(
    xam_nui_color_view_x_offset, 0,
    "Horizontal pixel bias for the Kinect colour face-follow crop "
    "(positive = right). Usually 0; tune if the framing is off-centre.",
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
DEFINE_int32(
    xam_nui_log_skeleton_values, 0,
    "Diagnostic: dump the full real-Kinect skeleton the host hands the title "
    "every N published frames (0 = off, 30 ~= once per second). Logs the bound "
    "body's tracking id/state, all 20 joints (index, per-joint tracking state, "
    "x/y/z metres), the body centre, vNormalToGravity and vFloorClipPlane, plus "
    "a per-frame head-joint jitter delta so raw SDK noise is visible. Use this "
    "to verify the values feeding dance scoring (Just Dance / Dance Central) "
    "rather than guessing at tracking instability.",
    "Kernel");
DEFINE_bool(
    xam_nui_gravity_from_floor, true,
    "Feed titles a real gravity-up vector (vNormalToGravity) derived from the "
    "Kinect floor clip plane when the SDK leaves vNormalToGravity zero (it "
    "almost always does). Xbox Kinect titles level the skeleton with "
    "NuiTransformMatrixLevel(vNormalToGravity) before scoring hand/spine/head "
    "positions (see the XDK AtgNuiRelativeCoordinates sample); handing them a "
    "flat (0,1,0) when the camera is tilted leaves every pose rotated by the "
    "camera tilt, so correctly performed moves score wrong. The floor normal is "
    "low-pass smoothed and the last valid normal is held across frames where "
    "the SDK drops the floor plane. Disable to fall back to a flat (0,1,0) up "
    "vector.",
    "Kernel");
DEFINE_bool(xam_nui_drive_tracked_skeletons, false,
            "Drive the Windows Kinect v1 SDK body segmentation the same way "
            "the official Kinect SDK 'Segmentation' sample does: enable "
            "TITLE_SETS_TRACKED_SKELETONS and, every skeleton frame, ask the "
            "SDK to fully track the closest detected bodies. Full tracking is "
            "what makes the depth+player stream carry the per-pixel player "
            "index (body silhouette); without it player_pixels stays 0 and "
            "titles get a whole-room silhouette instead of a body cutout. "
            "Disable to fall back to pure automatic tracking.",
            "Kernel");
