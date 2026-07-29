/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/vfs/devices/null_device.h"

#include <cstring>

#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/string.h"
#include "xenia/kernel/xfile.h"
#include "xenia/vfs/devices/null_entry.h"

namespace xe {
namespace vfs {

NullDevice::NullDevice(const std::string& mount_path,
                       const std::initializer_list<std::string>& null_paths)
    : Device(mount_path), name_("NullDevice"), null_paths_(null_paths) {}

NullDevice::~NullDevice() = default;

bool NullDevice::Initialize() {
  auto root_entry = new NullEntry(this, nullptr, mount_path_);
  root_entry->attributes_ = kFileAttributeDirectory;
  root_entry_ = std::unique_ptr<Entry>(root_entry);

  for (auto path : null_paths_) {
    auto child = NullEntry::Create(this, root_entry, path);
    root_entry->children_.push_back(std::unique_ptr<Entry>(child));
  }
  return true;
}

void NullDevice::Dump(StringBuffer* string_buffer) {
  auto global_lock = global_critical_region_.Acquire();
  root_entry_->Dump(string_buffer, 0);
}

Entry* NullDevice::ResolvePath(const std::string_view path) {
  XELOGFS("NullDevice::ResolvePath({})", path);

  auto root = root_entry_.get();
  if (path.empty()) {
    return root_entry_.get();
  }

  for (auto& child : root->children()) {
    if (!xe_strcasecmp(child->path().c_str(), path.data())) {
      return child.get();
    }
  }

  return nullptr;
}

xe::filesystem::FileHandle* NullDevice::GetBackingFile(
    const std::string& key) {
  // Callers hold backing_mutex_.
  auto it = backing_files_.find(key);
  if (it != backing_files_.end()) {
    return it->second.get();
  }
  // "\Cache1" -> <root>/Cache1.bin
  std::string file_name;
  for (char c : key) {
    if (c != '\\' && c != '/') {
      file_name += c;
    }
  }
  if (file_name.empty()) {
    return nullptr;
  }
  const auto image_path = backing_root_ / (file_name + ".bin");
  xe::filesystem::CreateFolder(backing_root_);
  if (!std::filesystem::exists(image_path)) {
    if (!xe::filesystem::CreateEmptyFile(image_path)) {
      XELOGE("NullDevice: cannot create backing image {}",
             xe::path_to_utf8(image_path));
      backing_files_.emplace(key, nullptr);
      return nullptr;
    }
  }
  auto handle = xe::filesystem::FileHandle::OpenExisting(
      image_path, xe::filesystem::FileAccess::kGenericRead |
                      xe::filesystem::FileAccess::kGenericWrite);
  if (!handle) {
    XELOGE("NullDevice: cannot open backing image {}",
           xe::path_to_utf8(image_path));
  } else {
    XELOGI("NullDevice: {} backed by {}", key, xe::path_to_utf8(image_path));
  }
  auto* raw = handle.get();
  backing_files_.emplace(key, std::move(handle));
  return raw;
}

bool NullDevice::BackingRead(const std::string& key, size_t offset,
                             void* buffer, size_t length) {
  // An unwritten region of a raw disk reads as zeros; the image only holds the
  // high-water mark of what the title has written.
  std::memset(buffer, 0, length);
  std::lock_guard<std::mutex> lock(backing_mutex_);
  auto* file = GetBackingFile(key);
  if (!file) {
    return false;
  }
  std::error_code ec;
  const uint64_t size = std::filesystem::file_size(file->path(), ec);
  if (ec || offset >= size) {
    return true;
  }
  const size_t available =
      static_cast<size_t>(std::min<uint64_t>(length, size - offset));
  size_t bytes_read = 0;
  file->Read(offset, buffer, available, &bytes_read);
  return true;
}

bool NullDevice::BackingWrite(const std::string& key, size_t offset,
                              const void* buffer, size_t length) {
  std::lock_guard<std::mutex> lock(backing_mutex_);
  auto* file = GetBackingFile(key);
  if (!file) {
    return false;
  }
  size_t bytes_written = 0;
  return file->Write(offset, buffer, length, &bytes_written) &&
         bytes_written == length;
}

bool NullDevice::QuerySizeInfoForEntry(const Entry* entry,
                                       VolumeSizeInfo* out_info) {
  if (!entry || !out_info || !has_backing()) {
    return false;
  }
  // FATX volume header, big-endian: +0x00 magic "XTAF", +0x04 volume id,
  // +0x08 sectors per cluster, +0x0C first root-directory cluster.
  uint8_t header[16] = {};
  if (!BackingRead(entry->path(), 0, header, sizeof(header))) {
    return false;
  }
  if (std::memcmp(header, "XTAF", 4) != 0) {
    return false;  // never formatted; the whole-device constants apply
  }
  const uint32_t sectors_per_cluster =
      (uint32_t(header[8]) << 24) | (uint32_t(header[9]) << 16) |
      (uint32_t(header[10]) << 8) | uint32_t(header[11]);
  // FATX allows 1..0x400 sectors per cluster, powers of two.
  if (!sectors_per_cluster || sectors_per_cluster > 0x400 ||
      (sectors_per_cluster & (sectors_per_cluster - 1))) {
    return false;
  }
  const uint64_t partition_bytes = uint64_t(total_allocation_units()) *
                                   sectors_per_allocation_unit() *
                                   bytes_per_sector();
  const uint64_t cluster_bytes =
      uint64_t(sectors_per_cluster) * bytes_per_sector();
  out_info->total_allocation_units = partition_bytes / cluster_bytes;
  out_info->available_allocation_units = out_info->total_allocation_units;
  out_info->sectors_per_allocation_unit = sectors_per_cluster;
  out_info->bytes_per_sector = bytes_per_sector();
  return true;
}

}  // namespace vfs
}  // namespace xe
