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
            "are presented as tracked with HEAD and SHOULDER_CENTER joints "
            "inferred above the body centre (the title sizes the digital zoom "
            "from the head<->shoulder span, so both are needed for it to "
            "magnify); other joints stay NOT_TRACKED so dance scoring still "
            "ignores them. Disable if it disturbs engagement or scoring.",
            "Kernel");
DEFINE_double(xam_nui_facecam_head_drop, 0.0,
              "Slide the colour face-cam crop DOWN onto the face. Titles centre "
              "the thumbnail on the HEAD joint, which sits at the top of the "
              "head, so the face lands low with empty headroom above. This is "
              "off by default because moving HEAD/SHOULDER_CENTER in real "
              "tracked skeletons can perturb dance scoring; nonzero values are "
              "only applied to synthesized position-only facecam continuity "
              "bodies. 0 = off (raw scoring joints).",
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
DEFINE_bool(xam_nui_depth_test_pattern, false,
            "Diagnostic: replace the depth+player stream with a full-frame "
            "gradient, every pixel marked as player 1. Titles that read our "
            "depth buffer then draw an unmistakable ramp where the silhouette "
            "belongs. Use it to tell apart 'the title never reads our buffer' "
            "(nothing appears - the fetch-constant base or stream type is "
            "wrong) from 'it reads it but the contents are wrong' (the ramp "
            "appears). Leave off for normal play.",
            "Kernel");
DEFINE_bool(xam_nui_dc3_camera_dispatch, false,
            "Dance Central 3 (title 373307D9) only. DC3 uses a push camera "
            "model: it registers depth buffers via the _NUICAM opcode 0x05 and "
            "expects the driver to deliver each frame by writing a descriptor to "
            "its NUI context and signalling the frame event, rather than pulling "
            "frames. When set, the host synthesizes that frame delivery each "
            "depth frame so the silhouette panel receives real depth instead of "
            "an empty buffer. Off by default.",
            "Kernel");
DEFINE_bool(xam_nui_jd4_camera_experiment, true,
            "Just Dance 4 (title 555308B5) only. JD4 drives the camera with a "
            "push/DMA model and polls the _NUICAM opcode 0x24 for a ready frame. "
            "When set, 0x24 reports a frame ready in a rotating buffer so JD4 "
            "consumes the host-filled silhouette buffers.",
            "Kernel");
DEFINE_bool(xam_nui_jd4_force_bind_gate, false,
            "Just Dance 4 (title 555308B5) only, EXPERIMENTAL. JD4's "
            "player-skeleton binding is gated on an internal NTL 'active' flag "
            "(flags+0x764 bit 0x08000000) that never gets set under Xenia, so a "
            "tracked player is never bound to an active player slot. When set, "
            "forces that bit on while a body is tracked, to test whether the "
            "game then makes the player active/scored. Off by default.",
            "Kernel");
DEFINE_bool(xam_nui_jd4_force_coach0, false,
            "Just Dance 4 (title 555308B5) only. JD4's lobby allocates a coach "
            "slot per player with a running counter and, for a single Kinect "
            "player here, lands on coach 4 - one past the song's four dancer "
            "slots (0..3), so the song polls all four, finds nobody, and never "
            "scores a move. When set, that one assignment is pinned to coach 0. "
            "Solo only: with several local players they would all collapse onto "
            "the first slot. Tested and it did NOT help: the write that lands on entry "
            "4 comes from another site inside KinectPlayerMapping, not from the "
            "lobby, so this is off by default.",
            "Kernel");
DEFINE_bool(xam_nui_jd4_hand_join_assist, true,
            "Just Dance 4 (title 555308B5) only. JD4 promotes a tracked body to "
            "an active player only after a raised-hand gesture holds for 7 "
            "consecutive frames, and its test (JD4_f.xex 0x881FF528) asks for a "
            "hand more than 0.40 m ABOVE THE SENSOR - a threshold that only "
            "means 'raised' at the sensor height the console assumed. When set, "
            "the same gesture is measured against the player's own shoulder "
            "line, so it works at any sensor height.",
            "Kernel");
DEFINE_bool(xam_nui_jd4_camera_dispatch, true,
            "Just Dance 4 (title 555308B5) only. JD4 drives the Kinect camera "
            "with the XStudio PUSH model: it registers its own frame buffers "
            "and expects the driver to deliver each frame by CALLING the stream "
            "callback it registered, never using the pull path Xenia emulates "
            "for the other Just Dance titles - so it receives no camera image "
            "at all. When set, the host calls that callback per depth frame, "
            "exactly as the camera driver would.",
            "Kernel");
DEFINE_bool(xam_nui_jd4_force_engage, true,
            "Just Dance 4 (title 555308B5) only, EXPERIMENTAL. JD4's NTL only "
            "commits to a dancer once a skeleton slot stays a 'candidate' for "
            "0.2s, and its candidate test compares the body against a fixed "
            "reference pose (weighted dot ratio > 0.96) that a real Kinect v1 "
            "body never reaches (measured 0.86-0.88), so the engagement never "
            "latches and the multiplexer keeps searching forever. When set, "
            "holds the hysteresis timer of every TRACKED slot at the title's "
            "own cap so its engage function latches the tracking id itself.",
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
DEFINE_bool(
    xam_nui_gravity_from_accelerometer, false,
    "Allow the Kinect's 3-axis accelerometer to seed vNormalToGravity before a "
    "measured floor clip plane is available. Off by default to match the known "
    "working DC1/DC3 scoring path: once a real floor normal has been seen, "
    "scoring holds that floor-derived up vector across floor-plane dropouts "
    "instead of drifting toward accelerometer bias. Enable only for diagnostics "
    "or setups where the SDK never reports a usable floor plane.",
    "Kernel");
DEFINE_bool(
    xam_nui_multiplayer_identity, true,
    "Give every body the Kinect reports its own player identity instead of "
    "naming a single one. The XDK documents NUI_SKELETON_DATA.dwEnrollmentIndex "
    "and dwUserIndex as the fields a title reads to tell one player from "
    "another (dwUserIndex is 'a value between 0 and 3' when the skeleton is "
    "bound to a signed-in user, XUSER_INDEX_NONE otherwise). Xenia used to fill "
    "them in for one chosen body and report 'no enrollment, no user' for every "
    "other tracked body, so every player slot a multi-player title asked about "
    "resolved to the same person - three dancers ended up sharing one "
    "silhouette and one camera feed. Each body now keeps a stable slot (and "
    "therefore a stable enrollment index) across the tracking-id churn the "
    "sensor produces, and the per-player XAM identity exports answer about the "
    "player they were asked about. Disable to go back to the single-player "
    "behaviour.",
    "Kernel");
DEFINE_double(
    xam_nui_player_slot_grace_seconds, 30.0,
    "How long a player keeps their identity (enrollment index / player slot) "
    "after the sensor stops reporting them. Kinect v1 loses a body constantly - "
    "a measured Dance Central session alone in the room dropped the player for "
    "3 s and then 20.8 s, and each recovery came back under a brand new "
    "tracking id, exactly as the XDK warns ('a given player is not synonymous "
    "with a particular tracking ID'). If the slot expires in between, the title "
    "sees a stranger and restarts whatever it had bound to that player. Within "
    "the grace window a body reappearing at roughly the same spot reclaims its "
    "old slot, so a longer window makes that reclaim MORE effective, not less. "
    "Set to 0 to release a slot as soon as the body is gone.",
    "Kernel");
DEFINE_bool(
    xam_nui_skeleton_poll_backoff, true,
    "Throttle a title that busy-spins on the NUI skeleton getter. Titles poll "
    "NuiSkeletonGetNextFrame with a zero timeout in a tight loop; a measured "
    "Dance Central session hit 31337 calls per second against a sensor that "
    "produces 30 frames per second, so 999 of every 1000 calls returned "
    "E_NUI_FRAME_NO_DATA. That burns a core for nothing and starves the host "
    "sensor poller, which is a prime suspect for the sensor dropping the player "
    "in the first place. When set, a guest thread that keeps getting no-data "
    "sleeps briefly between polls. Disable if a title misbehaves when its poll "
    "loop is slowed down.",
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
DEFINE_bool(
    xam_nui_extrapolate_floor_plane, true,
    "Emulate the Xbox NUI_INITIALIZE_FLAG_EXTRAPOLATE_FLOOR_PLANE (XDK "
    "nuiapi.h 0x800), which the desktop Kinect v1 SDK does not implement. On "
    "real hardware the runtime reports a floor clip plane derived from the "
    "camera tilt even with NO body in view, so a title's start-up 'lower the "
    "sensor to scan the floor / set the field of view' calibration can finish "
    "and raise the camera. The Windows SDK leaves vFloorClipPlane zero until a "
    "skeleton is tracked, so that calibration lowers and then hangs forever. "
    "When set, the host synthesizes the floor plane from the real elevation "
    "angle and an assumed camera height whenever (and only when) the SDK left "
    "it empty; a tracked body's real floor plane is never overridden. Disable "
    "to pass the SDK's raw (usually zero) floor plane through unchanged.",
    "Kernel");
DEFINE_double(
    xam_nui_camera_height_meters, 1.68,
    "Assumed Kinect sensor height above the floor, in metres, used to "
    "synthesize the floor clip plane distance (D) when "
    "xam_nui_extrapolate_floor_plane fills in a plane the SDK left empty. The "
    "desktop SDK cannot measure the height without a tracked body, so this is "
    "the fallback the title calibrates its field of view against (the official "
    "Kinect 'assume 5.5 ft off the floor' default is 1.68). Set it to your "
    "real sensor height for the most accurate start-up framing.",
    "Kernel");
DEFINE_bool(
    xam_nui_tilt_complete_notify, false,
    "Fire an asynchronous XAM tilt-move-complete notification (message "
    "0x0002B00A) to the title's registered tilt callback after the camera "
    "elevation motor settles. The proven-working reference behaviour (and the "
    "real console for the floor-scan calibration) delivers no such callback - "
    "the statically linked NUI runtime drives its own floor search off the "
    "live skeleton/floor-clip-plane stream - so this is OFF by default and "
    "XamNuiCameraElevationSetAngle simply forwards the angle to the motor. "
    "Enable only to experiment with the callback path.",
    "Kernel");
DEFINE_bool(
    xam_nui_lock_elevation, true,
    "Keep the Kinect tilt motor locked in its mounted position and never let a "
    "title physically move it. Titles tilt the camera down at start-up to scan "
    "the floor; that motion is disruptive and, on the desktop SDK, can leave "
    "the sensor stuck pointing at the floor. When set, XamNuiCameraElevation"
    "SetAngle does not drive the motor - it accepts the commanded angle "
    "virtually and XamNuiCameraElevationGetAngle reports that value back, so a "
    "title's calibration still completes (paired with "
    "xam_nui_extrapolate_floor_plane, which supplies the floor plane at the "
    "commanded angle) while the real sensor stays put. Disable to allow titles "
    "to physically tilt the sensor again.",
    "Kernel");
