/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xam/xam_private.h"
#include "xenia/xbox.h"

namespace xe {
namespace kernel {
namespace xam {

bool IsNuiReady();

dword_result_t XamVoiceIsActiveProcess_entry() {
  return IsNuiReady() ? 1 : 0;
}
DECLARE_XAM_EXPORT1(XamVoiceIsActiveProcess, kNone, kStub);

dword_result_t XamVoiceCreate_entry(dword_t user_index,
                                    dword_t max_attached_packets,  // 0xF
                                    lpdword_t out_voice_ptr) {
  // Null out the ptr.
  out_voice_ptr.Zero();
  return X_ERROR_ACCESS_DENIED;
}
DECLARE_XAM_EXPORT1(XamVoiceCreate, kNone, kStub);

dword_result_t XamVoiceClose_entry(lpunknown_t voice_ptr) { return 0; }
DECLARE_XAM_EXPORT1(XamVoiceClose, kNone, kStub);

dword_result_t XamVoiceHeadsetPresent_entry(lpunknown_t voice_ptr) { return 0; }
DECLARE_XAM_EXPORT1(XamVoiceHeadsetPresent, kNone, kStub);

dword_result_t XamVoiceSubmitPacket_entry(lpdword_t unk1, dword_t unk2,
                                          lpdword_t unk3) {
  // also may return 0xD000009D
  return 0x800700AA;
}
DECLARE_XAM_EXPORT1(XamVoiceSubmitPacket, kNone, kStub);

dword_result_t XamVoiceGetMicArrayStatus_entry() {
  return IsNuiReady() ? 1 : 0;
}
DECLARE_XAM_EXPORT1(XamVoiceGetMicArrayStatus, kNone, kStub);

dword_result_t XamVoiceGetBatteryStatus_entry(dword_t user_index,
                                              lpdword_t out_status) {
  if (out_status) {
    *out_status = IsNuiReady() ? 1 : 0;
  }
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceGetBatteryStatus, kNone, kStub);

dword_result_t XamVoiceSetAudioCaptureRoutine_entry(unknown_t r3, unknown_t r4,
                                                    unknown_t r5) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceSetAudioCaptureRoutine, kNone, kStub);

dword_result_t XamVoiceGetDirectionalData_entry(unknown_t r3, lpvoid_t out_ptr,
                                                dword_t out_size) {
  if (out_ptr && out_size) {
    out_ptr.Zero(out_size);
  }
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceGetDirectionalData, kNone, kStub);

dword_result_t XamVoiceGetMicArrayAudio_entry(unknown_t r3, unknown_t r4,
                                              unknown_t r5, unknown_t r6,
                                              unknown_t r7, unknown_t r8) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT2(XamVoiceGetMicArrayAudio, kNone, kStub, kHighFrequency);

dword_result_t XamVoiceRecordUserPrivileges_entry(unknown_t r3, unknown_t r4,
                                                  unknown_t r5) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceRecordUserPrivileges, kNone, kStub);

dword_result_t XamVoiceSetMicArrayIdleUsers_entry(unknown_t r3, unknown_t r4) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceSetMicArrayIdleUsers, kNone, kStub);

dword_result_t XamVoiceMuteMicArray_entry(unknown_t r3) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceMuteMicArray, kNone, kStub);

dword_result_t XamVoiceGetMicArrayUnderrunStatus_entry() { return 0; }
DECLARE_XAM_EXPORT1(XamVoiceGetMicArrayUnderrunStatus, kNone, kStub);

dword_result_t XamVoiceGetMicArrayAudioEx_entry(unknown_t r3, unknown_t r4,
                                                unknown_t r5, unknown_t r6,
                                                unknown_t r7, unknown_t r8) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT2(XamVoiceGetMicArrayAudioEx, kNone, kStub, kHighFrequency);

dword_result_t XamVoiceDisableMicArray_entry(unknown_t r3) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceDisableMicArray, kNone, kStub);

dword_result_t XamVoiceSetMicArrayBeamAngle_entry(float_t angle) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceSetMicArrayBeamAngle, kNone, kStub);

dword_result_t XamVoiceGetMicArrayFilenameDesc_entry(unknown_t r3,
                                                     unknown_t r4,
                                                     unknown_t r5) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamVoiceGetMicArrayFilenameDesc, kNone, kStub);

}  // namespace xam
}  // namespace kernel
}  // namespace xe

DECLARE_XAM_EMPTY_REGISTER_EXPORTS(Voice);
