# XAM NUI — clean-room behavioral spec

Sources (all legal): the existing upstream `xam_nui.cc` export surface (Xenia,
BSD), the **public** Microsoft *Kinect for Windows* v1 SDK (publicly released by
Microsoft), public Microsoft documentation, and behaviour observed by tracing
legally-owned guest titles in Xenia. The Xbox 360 XDK is **not** a source here
and must not be consulted.

Scope: fill the existing general NUI surface with real data from a connected
Kinect via the public Windows SDK. No per-title conditionals, no hard-coded
guest build addresses, no game-specific dispatch.

## Backend (public Windows Kinect for Windows v1 SDK)

- `NuiGetSensorCount` / `NuiCreateSensorByIndex` → obtain `INuiSensor`.
- Initialise with skeleton + colour + depth(+player index) subsystems.
- Poll on a background thread at the sensor's native rate (~30 Hz):
  - `NuiSkeletonGetNextFrame` → `NUI_SKELETON_FRAME` (up to 6 bodies, 20 joints
    each: position xyz in metres, per-joint tracking state).
  - `NuiImageStreamGetNextFrame` (colour) → 640x480 BGRA.
  - `NuiImageStreamGetNextFrame` (depth+player) → 320x240, 16-bit
    `(depth_mm << 3) | player_index`.
- All structures/formats above are documented in the public SDK.

## Guest-facing surface (already declared upstream)

Implement against the exports already present in upstream `xam_nui.cc`. General
behaviour only:

| Export | General behaviour |
|---|---|
| `XamNuiGetDeviceStatus` | report connected/ready when a sensor is present, else not-connected |
| `XamNuiIsDeviceReady` | mirror sensor presence |
| `XamNuiCameraElevationGet/SetAngle` | forward to / read back the sensor tilt motor |
| skeleton query path | hand the guest the latest converted `NUI_SKELETON_FRAME` |
| image stream query path | hand the guest the latest colour / depth+player frame |
| identity / HUD / engagement exports | report a single present player when one body is tracked; no enrollment DB |

## Guest→host data conversion

The guest NUI structures (skeleton frame, image frame headers) are the console's
documented ABI; fill them from the Windows SDK frames field-by-field. Coordinate
system and joint ordering match between the two NUI generations (public info).

## Explicit non-goals (not upstreamable)

- No `if (title_id == ...)` paths.
- No hard-coded guest addresses / hooks into specific game executables.
- No silhouette/face-cam/scoring tailored to a specific title.

## Open items to resolve by legal observation

- Exact return codes each export expects (trace owned titles).
- Whether titles poll a pull API or expect pushed frames (observe call pattern).
- Floor-plane / gravity handling: derive from the SDK's reported floor clip
  plane only; no XDK extrapolation constant.
