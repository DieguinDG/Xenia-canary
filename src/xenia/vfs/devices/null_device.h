/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_VFS_DEVICES_NULL_DEVICE_H_
#define XENIA_VFS_DEVICES_NULL_DEVICE_H_

#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "xenia/base/filesystem.h"
#include "xenia/vfs/device.h"

namespace xe {
namespace vfs {

class NullEntry;

class NullDevice : public Device {
 public:
  NullDevice(const std::string& mount_path,
             const std::initializer_list<std::string>& null_paths);
  ~NullDevice() override;

  bool Initialize() override;
  void Dump(StringBuffer* string_buffer) override;
  Entry* ResolvePath(const std::string_view path) override;

  bool is_read_only() const override { return false; }

  const std::string& name() const override { return name_; }
  uint32_t attributes() const override { return 0; }
  uint32_t component_name_max_length() const override { return 40; }

  // 0x2000 units * 0x80 sectors * 0x200 bytes = 512 MiB. The HDD title cache
  // partition (\Device\Harddisk0\Cache*) is backed by this NullDevice; JD2019
  // formats it as FATX for its Autodance video buffer and disables Autodance
  // (TRC_AUTODANCEREQUIRESHDD) if it looks too small. MUST stay consistent with
  // cache_size in NtDeviceIoControlFile (xboxkrnl_io.cc).
  uint32_t total_allocation_units() const override { return 0x2000; }
  uint32_t available_allocation_units() const override { return 0x2000; }

  // STFC/cache code seems to require the product of the next two to equal
  // 0x10000
  uint32_t sectors_per_allocation_unit() const override { return 0x80; }

  // STFC requires <= 0x1000
  uint32_t bytes_per_sector() const override { return 0x200; }

  // Persist raw reads/writes to per-path image files under `root`. Without a
  // backing root this device swallows writes and returns zeroed reads - which
  // is fatal for the XAPI cache filesystem (CacheFileSystemFormat /
  // CacheFileSystemReady in xapilib) every retail title carries: it formats
  // the raw cache partition, reads its own structures back to validate them,
  // gets zeros, and reports STATUS_UNRECOGNIZED_VOLUME (0xC000014F) - the
  // in-game "no storage available" for Autodance/video features. With a
  // backing store the title's own filesystem code just works.
  void SetBackingRoot(const std::filesystem::path& root) {
    backing_root_ = root;
  }
  bool has_backing() const { return !backing_root_.empty(); }

  // Both zero-extend reads past the image's current end (an unwritten disk
  // reads as zeros) and grow the image on writes. Thread-safe.
  bool BackingRead(const std::string& key, size_t offset, void* buffer,
                   size_t length);
  bool BackingWrite(const std::string& key, size_t offset, const void* buffer,
                    size_t length);

  // Report the geometry of whatever filesystem the title itself put on this
  // partition - which is what a mounted volume on real hardware reports.
  // XMountUtilityDrive (xapilib) formats the cache partition as FATX with the
  // cluster size the TITLE chose, then validates via
  // XapiValidateDiskPartitionEx that FsSizeInformation's
  // sectors_per_allocation_unit * bytes_per_sector equals that cluster size,
  // and declares STATUS_UNRECOGNIZED_VOLUME on mismatch. With the fixed
  // whole-device constants (0x80 * 0x200 = 64 KiB) a title formatting 4 KiB
  // clusters (Just Dance 4 does: XTAF header, sectors_per_cluster 8) could
  // never mount its own freshly formatted volume. Parses the XTAF header from
  // the backing image; falls back to the constants when there is none.
  bool QuerySizeInfoForEntry(const Entry* entry,
                             VolumeSizeInfo* out_info) override;

 private:
  xe::filesystem::FileHandle* GetBackingFile(const std::string& key);

  std::string name_;
  std::unique_ptr<Entry> root_entry_;
  std::vector<std::string> null_paths_;
  std::filesystem::path backing_root_;
  std::mutex backing_mutex_;
  std::map<std::string, std::unique_ptr<xe::filesystem::FileHandle>>
      backing_files_;
};

}  // namespace vfs
}  // namespace xe

#endif  // XENIA_VFS_DEVICES_NULL_DEVICE_H_
