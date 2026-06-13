/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_KERNEL_KERNEL_FLAGS_H_
#define XENIA_KERNEL_KERNEL_FLAGS_H_
#include "xenia/base/cvar.h"

DECLARE_bool(headless);
DECLARE_bool(log_high_frequency_kernel_calls);
DECLARE_bool(xam_nui_fake_connected);
DECLARE_bool(xam_nui_use_real_kinect);
DECLARE_string(xam_nui_backend);
DECLARE_int32(xam_nui_initial_skeleton_wait_ms);
DECLARE_int32(xam_nui_skeleton_tracking_flags);
DECLARE_bool(xam_nui_drive_tracked_skeletons);
DECLARE_bool(xam_nui_silhouette_segment);

#endif  // XENIA_KERNEL_KERNEL_FLAGS_H_
