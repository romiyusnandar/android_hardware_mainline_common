/*
 * Copyright (C) 2025  Levi Marvin (LIU, YUANCHEN) <levimarvin@icloud.com>
 *
 * Authors:
 *      Levi Marvin (LIU, YUANCHEN) <levimarvin@icloud.com>
 */

#ifndef GRALLOC_GBM_MESA_STABLEC_MAPPER_MAPPER_CPP_
#define GRALLOC_GBM_MESA_STABLEC_MAPPER_MAPPER_CPP_

#include "Mapper.h"

#define LOG_TAG "mapper.gm"

#include <aidl/android/hardware/graphics/allocator/BufferDescriptorInfo.h>
#include <aidl/android/hardware/graphics/common/BufferUsage.h>
#include <aidl/android/hardware/graphics/common/PixelFormat.h>
#include <aidl/android/hardware/graphics/common/StandardMetadataType.h>
#include <android-base/unique_fd.h>
#include <android/hardware/graphics/mapper/IMapper.h>
#include <android/hardware/graphics/mapper/utils/IMapperMetadataTypes.h>
#include <android/hardware/graphics/mapper/utils/IMapperProvider.h>
#include <cutils/native_handle.h>
#include <fcntl.h>
#include <gralloctypes/Gralloc4.h>
#include <hardware/gralloc.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "gralloc_gbm_mesa.h"
#include "gbm_mesa_loader.h"
#include "log.h"

using aidl::android::hardware::graphics::common::BlendMode;
using aidl::android::hardware::graphics::common::Dataspace;
using aidl::android::hardware::graphics::common::Cta861_3;
using aidl::android::hardware::graphics::common::Smpte2086;

using namespace aidl::android::hardware::graphics::common;
using namespace android::hardware::graphics::mapper;
using aidl::android::hardware::graphics::allocator::BufferDescriptorInfo;
using android::base::unique_fd;

#define REQUIRE_DRIVER()                                           \
    if (!mInitialized) {                                           \
        log_e("Failed to %s. Driver is uninitialized.", __func__); \
        return AIMAPPER_ERROR_NO_RESOURCES;                        \
    }

#define VALIDATE_BUFFER_HANDLE(bufferHandle)                    \
    if (!(bufferHandle)) {                                      \
        log_e("Failed to %s. Null buffer_handle_t.", __func__); \
        return AIMAPPER_ERROR_BAD_BUFFER;                       \
    }

#define VALIDATE_DRIVER_AND_BUFFER_HANDLE(bufferHandle) \
    REQUIRE_DRIVER()                                    \
    VALIDATE_BUFFER_HANDLE(bufferHandle)

constexpr const char* STANDARD_METADATA_NAME =
        "android.hardware.graphics.common.StandardMetadataType";

static bool isStandardMetadata(AIMapper_MetadataType metadataType) {
    return strcmp(STANDARD_METADATA_NAME, metadataType.name) == 0;
}

int getPlaneLayouts(uint32_t gbmFormat, std::vector<PlaneLayout>* outPlaneLayouts);

// Immortal singleton map/mutex: __cxa_finalize() must not destroy these
// while a detached Binder thread is still freeing a buffer.
static auto& gralloc_metadata_map =
        *new std::unordered_map<const native_handle_t*, std::shared_ptr<gralloc_shared_metadata>>();
static auto& gralloc_metadata_mutex = *new std::mutex();
static auto& hdr_io_mutex = *new std::mutex();

static void closeHandleFds(const native_handle_t* handle) {
    // Closing any fd to the metadata memfd drops this process's POSIX record
    // locks on it, so serialize with HDR metadata access.
    std::lock_guard<std::mutex> lock(hdr_io_mutex);
    native_handle_close(handle);
}

static gralloc_handle_t* validateHandle(const native_handle_t* buffer) {
    if (!buffer || buffer->numFds != GRALLOC_HANDLE_NUM_FDS ||
        buffer->numInts != GRALLOC_HANDLE_NUM_INTS) {
        return nullptr;
    }
    gralloc_handle_t* hnd = gralloc_handle(buffer);
    if (hnd->magic != GRALLOC_HANDLE_MAGIC || hnd->version != GRALLOC_HANDLE_VERSION ||
        hnd->metadata_fd < 0) {
        return nullptr;
    }
    return hnd;
}

static std::shared_ptr<gralloc_shared_metadata> mapSharedMetadata(int metadata_fd) {
    if (metadata_fd < 0) {
        log_e("Invalid metadata fd %d", metadata_fd);
        return nullptr;
    }

    const size_t metadata_size = gralloc_shared_metadata_size();
    struct stat st = {};
    if (fstat(metadata_fd, &st) != 0) {
        log_e("fstat(metadata_fd=%d) failed: %s", metadata_fd, strerror(errno));
        return nullptr;
    }
    if (st.st_size < static_cast<off_t>(metadata_size)) {
        log_e("Metadata fd %d is too small: %lld < %zu", metadata_fd,
              static_cast<long long>(st.st_size), metadata_size);
        return nullptr;
    }

    int seals = fcntl(metadata_fd, F_GET_SEALS);
    if (seals < 0 || (seals & (F_SEAL_SHRINK | F_SEAL_GROW)) != (F_SEAL_SHRINK | F_SEAL_GROW)) {
        log_e("Metadata fd %d is not sealed for size (seals=%d): %s", metadata_fd, seals,
              seals < 0 ? strerror(errno) : "missing shrink/grow seals");
        return nullptr;
    }

    void* ptr = mmap(nullptr, metadata_size, PROT_READ | PROT_WRITE, MAP_SHARED, metadata_fd, 0);
    if (ptr == MAP_FAILED) {
        log_e("mmap(metadata_fd=%d) failed: %s", metadata_fd, strerror(errno));
        return nullptr;
    }

    auto* metadata = static_cast<gralloc_shared_metadata*>(ptr);
    if (__atomic_load_n(&metadata->magic, __ATOMIC_ACQUIRE) != GRALLOC_SHARED_METADATA_MAGIC ||
        __atomic_load_n(&metadata->version, __ATOMIC_RELAXED) != GRALLOC_SHARED_METADATA_VERSION) {
        log_e("Bad metadata header on fd %d (magic=0x%08x version=%u)", metadata_fd,
              __atomic_load_n(&metadata->magic, __ATOMIC_RELAXED),
              __atomic_load_n(&metadata->version, __ATOMIC_RELAXED));
        munmap(ptr, metadata_size);
        return nullptr;
    }

    return std::shared_ptr<gralloc_shared_metadata>(metadata,
                                                    [metadata_size](gralloc_shared_metadata* p) {
                                                        if (p) munmap(p, metadata_size);
                                                    });
}

static std::shared_ptr<gralloc_shared_metadata> getSharedMetadata(buffer_handle_t buffer) {
    {
        std::lock_guard<std::mutex> lock(gralloc_metadata_mutex);
        auto it = gralloc_metadata_map.find(buffer);
        if (it != gralloc_metadata_map.end()) {
            return it->second;
        }
    }

    gralloc_handle_t* hnd = validateHandle(buffer);
    if (!hnd) {
        return nullptr;
    }
    return mapSharedMetadata(hnd->metadata_fd);
}

static_assert(sizeof(float) == sizeof(uint32_t), "expected 32-bit float");
static_assert(static_cast<uint32_t>(Dataspace::UNKNOWN) == 0u,
              "unexpected Dataspace::UNKNOWN value");
static_assert(static_cast<uint32_t>(BlendMode::NONE) == 1u, "unexpected BlendMode::NONE value");

static float bitsToFloat(uint32_t bits) {
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t floatToBits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static bool lockSharedHdr(int metadata_fd) {
    struct flock lock = {};
    lock.l_type = F_WRLCK;
    lock.l_whence = SEEK_SET;
    while (fcntl(metadata_fd, F_SETLKW, &lock) < 0) {
        if (errno == EINTR) {
            continue;
        }
        log_e("Failed to lock shared HDR metadata: %s", strerror(errno));
        return false;
    }
    return true;
}

static bool unlockSharedHdr(int metadata_fd) {
    struct flock lock = {};
    lock.l_type = F_UNLCK;
    lock.l_whence = SEEK_SET;
    while (fcntl(metadata_fd, F_SETLK, &lock) < 0) {
        if (errno == EINTR) {
            continue;
        }
        log_e("Failed to unlock shared HDR metadata: %s", strerror(errno));
        return false;
    }
    return true;
}

static bool writeSharedHdrWords(gralloc_shared_metadata* metadata, int metadata_fd,
                                uint32_t valid_bit, uint32_t* data_words, const uint32_t* words,
                                size_t word_count, bool valid) {
    std::lock_guard<std::mutex> lock(hdr_io_mutex);
    if (!lockSharedHdr(metadata_fd)) {
        return false;
    }
    uint32_t valid_flags = __atomic_load_n(&metadata->valid_flags, __ATOMIC_RELAXED);
    if (valid) {
        valid_flags |= valid_bit;
    } else {
        valid_flags &= ~valid_bit;
    }
    __atomic_store_n(&metadata->valid_flags, valid_flags, __ATOMIC_RELAXED);
    for (size_t i = 0; i < word_count; ++i) {
        __atomic_store_n(&data_words[i], words[i], __ATOMIC_RELAXED);
    }
    return unlockSharedHdr(metadata_fd);
}

enum class SharedHdrReadResult {
    kError,
    kUnset,
    kValid,
};

static SharedHdrReadResult readSharedHdrWords(gralloc_shared_metadata* metadata, int metadata_fd,
                                              const uint32_t* data_words, uint32_t* out_words,
                                              size_t word_count, uint32_t valid_bit) {
    std::lock_guard<std::mutex> lock(hdr_io_mutex);
    if (!lockSharedHdr(metadata_fd)) {
        return SharedHdrReadResult::kError;
    }
    uint32_t valid_flags = __atomic_load_n(&metadata->valid_flags, __ATOMIC_RELAXED);
    for (size_t i = 0; i < word_count; ++i) {
        out_words[i] = __atomic_load_n(&data_words[i], __ATOMIC_RELAXED);
    }
    if (!unlockSharedHdr(metadata_fd)) {
        return SharedHdrReadResult::kError;
    }
    return (valid_flags & valid_bit) ? SharedHdrReadResult::kValid : SharedHdrReadResult::kUnset;
}

static bool writeSmpte2086(gralloc_shared_metadata* metadata, int metadata_fd,
                           const std::optional<Smpte2086>& value) {
    uint32_t words[10] = {};
    if (value.has_value()) {
        const Smpte2086& v = *value;
        words[0] = floatToBits(v.primaryRed.x);
        words[1] = floatToBits(v.primaryRed.y);
        words[2] = floatToBits(v.primaryGreen.x);
        words[3] = floatToBits(v.primaryGreen.y);
        words[4] = floatToBits(v.primaryBlue.x);
        words[5] = floatToBits(v.primaryBlue.y);
        words[6] = floatToBits(v.whitePoint.x);
        words[7] = floatToBits(v.whitePoint.y);
        words[8] = floatToBits(v.maxLuminance);
        words[9] = floatToBits(v.minLuminance);
    }
    return writeSharedHdrWords(metadata, metadata_fd, GRALLOC_META_VALID_SMPTE2086,
                               metadata->smpte2086_bits, words, 10, value.has_value());
}

static bool readSmpte2086(gralloc_shared_metadata* metadata, int metadata_fd,
                          std::optional<Smpte2086>* out) {
    *out = std::nullopt;
    uint32_t words[10] = {};
    SharedHdrReadResult result = readSharedHdrWords(metadata, metadata_fd, metadata->smpte2086_bits,
                                                    words, 10, GRALLOC_META_VALID_SMPTE2086);
    if (result == SharedHdrReadResult::kError) {
        return false;
    }
    if (result == SharedHdrReadResult::kUnset) {
        return true;
    }
    Smpte2086 v{};
    v.primaryRed.x = bitsToFloat(words[0]);
    v.primaryRed.y = bitsToFloat(words[1]);
    v.primaryGreen.x = bitsToFloat(words[2]);
    v.primaryGreen.y = bitsToFloat(words[3]);
    v.primaryBlue.x = bitsToFloat(words[4]);
    v.primaryBlue.y = bitsToFloat(words[5]);
    v.whitePoint.x = bitsToFloat(words[6]);
    v.whitePoint.y = bitsToFloat(words[7]);
    v.maxLuminance = bitsToFloat(words[8]);
    v.minLuminance = bitsToFloat(words[9]);
    *out = v;
    return true;
}

static bool writeCta861_3(gralloc_shared_metadata* metadata, int metadata_fd,
                          const std::optional<Cta861_3>& value) {
    uint32_t words[2] = {};
    if (value.has_value()) {
        words[0] = floatToBits(value->maxContentLightLevel);
        words[1] = floatToBits(value->maxFrameAverageLightLevel);
    }
    return writeSharedHdrWords(metadata, metadata_fd, GRALLOC_META_VALID_CTA861_3,
                               metadata->cta861_3_bits, words, 2, value.has_value());
}

static bool readCta861_3(gralloc_shared_metadata* metadata, int metadata_fd,
                         std::optional<Cta861_3>* out) {
    *out = std::nullopt;
    uint32_t words[2] = {};
    SharedHdrReadResult result = readSharedHdrWords(metadata, metadata_fd, metadata->cta861_3_bits,
                                                    words, 2, GRALLOC_META_VALID_CTA861_3);
    if (result == SharedHdrReadResult::kError) {
        return false;
    }
    if (result == SharedHdrReadResult::kUnset) {
        return true;
    }
    Cta861_3 v{};
    v.maxContentLightLevel = bitsToFloat(words[0]);
    v.maxFrameAverageLightLevel = bitsToFloat(words[1]);
    *out = v;
    return true;
}

class GbmMesaMapperV5 final : public vendor::mapper::IMapperV5Impl {
  private:
    bool mInitialized = false;

  public:
    GbmMesaMapperV5() {
        if (gralloc_gbm_device_init() > 0) {
            mInitialized = true;
        } else {
            log_e("Failed to initialize GBM device (Mapper V5)");
        }
    }

    ~GbmMesaMapperV5() override = default;

    AIMapper_Error importBuffer(const native_handle_t* _Nonnull handle,
                                buffer_handle_t _Nullable* _Nonnull outBufferHandle) override;

    AIMapper_Error freeBuffer(buffer_handle_t _Nonnull buffer) override;

    AIMapper_Error getTransportSize(buffer_handle_t _Nonnull buffer, uint32_t* _Nonnull outNumFds,
                                    uint32_t* _Nonnull outNumInts) override;

    AIMapper_Error lock(buffer_handle_t _Nonnull buffer, uint64_t cpuUsage, ARect accessRegion,
                        int acquireFence, void* _Nullable* _Nonnull outData) override;

    AIMapper_Error unlock(buffer_handle_t _Nonnull buffer, int* _Nonnull releaseFence) override;

    AIMapper_Error flushLockedBuffer(buffer_handle_t _Nonnull buffer) override;

    AIMapper_Error rereadLockedBuffer(buffer_handle_t _Nonnull buffer) override;

    int32_t getMetadata(buffer_handle_t _Nonnull buffer, AIMapper_MetadataType metadataType,
                        void* _Nonnull outData, size_t outDataSize) override;

    int32_t getStandardMetadata(buffer_handle_t _Nonnull buffer, int64_t standardMetadataType,
                                void* _Nonnull outData, size_t outDataSize) override;

    AIMapper_Error setMetadata(const native_handle_t* buffer, AIMapper_MetadataType metadataType,
                               const void* _Nonnull metadata, size_t metadataSize) override;

    AIMapper_Error setStandardMetadata(buffer_handle_t _Nonnull buffer,
                                       int64_t standardMetadataType, const void* _Nonnull metadata,
                                       size_t metadataSize) override;

    AIMapper_Error listSupportedMetadataTypes(
            const AIMapper_MetadataTypeDescription* _Nullable* _Nonnull outDescriptionList,
            size_t* _Nonnull outNumberOfDescriptions) override;

    AIMapper_Error dumpBuffer(buffer_handle_t _Nonnull bufferHandle,
                              AIMapper_DumpBufferCallback _Nonnull dumpBufferCallback,
                              void* _Null_unspecified context) override;

    AIMapper_Error dumpAllBuffers(AIMapper_BeginDumpBufferCallback _Nonnull beginDumpBufferCallback,
                                  AIMapper_DumpBufferCallback _Nonnull dumpBufferCallback,
                                  void* _Null_unspecified context) override;

    AIMapper_Error getReservedRegion(buffer_handle_t _Nonnull buffer,
                                     void* _Nullable* _Nonnull outReservedRegion,
                                     uint64_t* _Nonnull outReservedSize) override;

  private:
    template <typename F, StandardMetadataType TYPE>
    int32_t getStandardMetadata(buffer_handle_t handle, F&& provide,
                                StandardMetadata<TYPE>);

    template <StandardMetadataType TYPE>
    AIMapper_Error setStandardMetadata(buffer_handle_t handle,
                                       typename StandardMetadata<TYPE>::value_type&& value);

    void dumpBuffer(
            buffer_handle_t handle,
            std::function<void(AIMapper_MetadataType, const std::vector<uint8_t>&)> callback);
};

void GbmMesaMapperV5::dumpBuffer(
        buffer_handle_t handle,
        std::function<void(AIMapper_MetadataType, const std::vector<uint8_t>&)> callback) {
    // TODO: Finish this function
}

AIMapper_Error GbmMesaMapperV5::importBuffer(
        const native_handle_t* _Nonnull bufferHandle,
        buffer_handle_t _Nullable* _Nonnull outBufferHandle) {
    REQUIRE_DRIVER()

    if (!validateHandle(bufferHandle)) {
        log_e("Failed to importBuffer. Bad handle.");
        return AIMAPPER_ERROR_BAD_BUFFER;
    }

    native_handle_t* importedBufferHandle = native_handle_clone(bufferHandle);
    if (!importedBufferHandle) {
        log_e("Failed to importBuffer. Handle clone failed: %s.", strerror(errno));
        return AIMAPPER_ERROR_NO_RESOURCES;
    }

    gralloc_handle_t* importedHandle = gralloc_handle(importedBufferHandle);
    auto metadata = mapSharedMetadata(importedHandle->metadata_fd);
    if (!metadata) {
        log_e("Failed to importBuffer. Shared metadata is invalid.");
        closeHandleFds(importedBufferHandle);
        native_handle_delete(importedBufferHandle);
        return AIMAPPER_ERROR_BAD_BUFFER;
    }

    // Import buffer into GBM
    log_v("Importing buffer to GBM...");
    int ret = gralloc_gm_buffer_import(importedBufferHandle);
    if (ret) {
        log_i("do gralloc_gm_buffer_import failed, ret=%d", ret);
        metadata.reset();
        closeHandleFds(importedBufferHandle);
        native_handle_delete(importedBufferHandle);
        return AIMAPPER_ERROR_NO_RESOURCES;
    }

    {
        std::lock_guard<std::mutex> lock(gralloc_metadata_mutex);
        gralloc_metadata_map[importedBufferHandle] = std::move(metadata);
    }

    *outBufferHandle = importedBufferHandle;
    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::freeBuffer(buffer_handle_t _Nonnull buffer) {
    VALIDATE_DRIVER_AND_BUFFER_HANDLE(buffer)

    std::shared_ptr<gralloc_shared_metadata> metadata;
    bool owned = false;
    {
        std::lock_guard<std::mutex> lock(gralloc_metadata_mutex);
        auto it_meta = gralloc_metadata_map.find(buffer);
        if (it_meta != gralloc_metadata_map.end()) {
            owned = true;
            metadata = std::move(it_meta->second);
            gralloc_metadata_map.erase(it_meta);
        }
    }
    // Drop the map lock before unmapping metadata and destroying the BO.
    metadata.reset();

    int ret = gralloc_gm_buffer_free(buffer);
    if (owned || ret == 0) {
        closeHandleFds(buffer);
        native_handle_delete(const_cast<native_handle_t*>(buffer));
    }
    if (ret) {
        return AIMAPPER_ERROR_BAD_BUFFER;
    }
    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::getTransportSize(buffer_handle_t _Nonnull bufferHandle,
                                                     uint32_t* _Nonnull outNumFds,
                                                     uint32_t* _Nonnull outNumInts) {
    VALIDATE_DRIVER_AND_BUFFER_HANDLE(bufferHandle)
    *outNumFds = bufferHandle->numFds;
    *outNumInts = bufferHandle->numInts;
    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::lock(buffer_handle_t _Nonnull bufferHandle, uint64_t cpuUsage,
                                         ARect region, int acquireFenceRawFd,
                                         void* _Nullable* _Nonnull outData) {
    unique_fd acquireFence(acquireFenceRawFd);
    VALIDATE_DRIVER_AND_BUFFER_HANDLE(bufferHandle)
    
    if (cpuUsage == 0) {
        log_e("Failed to lock. Bad cpu usage: %" PRIu64 ".", cpuUsage);
        return AIMAPPER_ERROR_BAD_VALUE;
    }

    int usage = static_cast<int>(cpuUsage);
    int ret = gralloc_gbm_bo_lock(bufferHandle, usage, 
                                 region.left, region.top, 
                                 region.right - region.left, 
                                 region.bottom - region.top, 
                                 outData);
    if (ret) {
        log_e("Failed to lock buffer: %d", ret);
        return AIMAPPER_ERROR_BAD_VALUE;
    }

    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::unlock(buffer_handle_t _Nonnull buffer,
                                           int* _Nonnull releaseFence) {
    VALIDATE_DRIVER_AND_BUFFER_HANDLE(buffer)
    int ret = gralloc_gbm_bo_unlock(buffer);
    if (ret) {
        log_e("Failed to unlock buffer: %d", ret);
        return AIMAPPER_ERROR_BAD_BUFFER;
    }
    
    *releaseFence = -1; // Fences not supported
    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::flushLockedBuffer(buffer_handle_t _Nonnull buffer) {
    log_w("flushLockedBuffer() required, but not implemented");
    // No-op for GBM Mesa
    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::rereadLockedBuffer(buffer_handle_t _Nonnull buffer) {
    log_w("rereadLockedBuffer() required, but not implemented");
    // No-op for GBM Mesa
    return AIMAPPER_ERROR_NONE;
}

int32_t GbmMesaMapperV5::getMetadata(buffer_handle_t _Nonnull buffer,
                                         AIMapper_MetadataType metadataType, void* _Nonnull outData,
                                         size_t outDataSize) {
    if (isStandardMetadata(metadataType)) {
        return getStandardMetadata(buffer, metadataType.value, outData, outDataSize);
    }
    return -AIMAPPER_ERROR_UNSUPPORTED;
}

int32_t GbmMesaMapperV5::getStandardMetadata(buffer_handle_t _Nonnull bufferHandle,
                                                 int64_t standardType, void* _Nonnull outData,
                                                 size_t outDataSize) {
    if (!mInitialized) {
        log_e("Failed to %s. Driver is uninitialized.", __func__);
        return -AIMAPPER_ERROR_NO_RESOURCES;
    }
    if (!bufferHandle) {
        log_e("Failed to %s. Null buffer_handle_t.", __func__);
        return -AIMAPPER_ERROR_BAD_BUFFER;
    }

    if (!validateHandle(bufferHandle)) {
        log_e("Failed to get gralloc handle");
        return -AIMAPPER_ERROR_BAD_BUFFER;
    }

    auto provider = [&]<StandardMetadataType T>(auto&& provide) -> int32_t {
        return getStandardMetadata(bufferHandle, provide, StandardMetadata<T>{});
    };
    
    return provideStandardMetadata(static_cast<StandardMetadataType>(standardType), 
                                  outData, outDataSize, provider);
}

template <typename F, StandardMetadataType metadataType>
int32_t GbmMesaMapperV5::getStandardMetadata(buffer_handle_t handle, F&& provide,
                                                 StandardMetadata<metadataType>) {
    gralloc_handle_t *hnd = gralloc_handle(handle);

    if (!hnd) return -AIMAPPER_ERROR_BAD_BUFFER;

    if constexpr (metadataType == StandardMetadataType::BUFFER_ID) {
        return provide(reinterpret_cast<uint64_t>(handle));
    }
    if constexpr (metadataType == StandardMetadataType::WIDTH) {
        return provide(static_cast<int32_t>(hnd->width));
    }
    if constexpr (metadataType == StandardMetadataType::HEIGHT) {
        return provide(static_cast<int32_t>(hnd->height));
    }
    if constexpr (metadataType == StandardMetadataType::LAYER_COUNT) {
        return provide(1);
    }
    if constexpr (metadataType == StandardMetadataType::PIXEL_FORMAT_REQUESTED) {
        return provide(static_cast<PixelFormat>(hnd->format));
    }
    if constexpr (metadataType == StandardMetadataType::PIXEL_FORMAT_FOURCC) {
        if (hnd->format == HAL_PIXEL_FORMAT_YV12) {
            return provide(static_cast<uint32_t>(GBM_FORMAT_YVU420));
        }
        if (hnd->format == HAL_PIXEL_FORMAT_YCrCb_420_SP) {
            return provide(static_cast<uint32_t>(GBM_FORMAT_NV21));
        }
        auto forcc_format = static_cast<uint32_t>(gralloc_gm_android_format_to_gbm_format(hnd->format));
        if (forcc_format > 0)
            return provide(forcc_format);
        return -AIMAPPER_ERROR_UNSUPPORTED;
    }
    if constexpr (metadataType == StandardMetadataType::PIXEL_FORMAT_MODIFIER) {
        return provide(hnd->modifier);
    }
    if constexpr (metadataType == StandardMetadataType::USAGE) {
        return provide(static_cast<BufferUsage>(hnd->usage));
    }
    if constexpr (metadataType == StandardMetadataType::ALLOCATION_SIZE) {
        size_t size = 0;
        struct gbm_bo* bo = gralloc_get_gbm_bo_from_handle(handle);
        if (bo) size = gbm_priv_ops.gbm_bo_get_stride(bo) * gbm_priv_ops.gbm_bo_get_height(bo);
        return provide(static_cast<uint64_t>(size));
    }
    if constexpr (metadataType == StandardMetadataType::PROTECTED_CONTENT) {
        uint64_t hasProtectedContent =
                (hnd->usage & static_cast<int64_t>(BufferUsage::PROTECTED)) ? 1 : 0;
        return provide(hasProtectedContent);
    }
    if constexpr (metadataType == StandardMetadataType::COMPRESSION) {
        return provide(android::gralloc4::Compression_None);
    }
    if constexpr (metadataType == StandardMetadataType::INTERLACED) {
        return provide(android::gralloc4::Interlaced_None);
    }
    if constexpr (metadataType == StandardMetadataType::CHROMA_SITING) {
        return provide(android::gralloc4::ChromaSiting_None);
    }
    if constexpr (metadataType == StandardMetadataType::PLANE_LAYOUTS) {
        std::vector<PlaneLayout> planeLayouts;
        uint32_t yuvWidth, yuvHeight;
        if (gralloc_gm_get_yuv420_backing_size(hnd->format, hnd->width, hnd->height, &yuvWidth,
                                               &yuvHeight)) {
            const int64_t stride = hnd->stride;
            const int64_t chromaRows = DIV_ROUND_UP(hnd->height, 2);
            if (gralloc_gm_use_ycbcr_420_888_nv12()) {
                // Semi-planar NV12 (Y + interleaved CbCr) in one linear R8 buffer.
                const int64_t ySize = stride * hnd->height;
                const int64_t chromaSize = stride * chromaRows;
                planeLayouts.push_back({
                        .components = {{.type = android::gralloc4::PlaneLayoutComponentType_Y,
                                        .offsetInBits = 0,
                                        .sizeInBits = 8}},
                        .offsetInBytes = 0,
                        .sampleIncrementInBits = 8,
                        .strideInBytes = stride,
                        .widthInSamples = static_cast<int64_t>(hnd->width),
                        .heightInSamples = static_cast<int64_t>(hnd->height),
                        .totalSizeInBytes = ySize,
                        .horizontalSubsampling = 1,
                        .verticalSubsampling = 1,
                });
                planeLayouts.push_back({
                        .components = {{.type = android::gralloc4::PlaneLayoutComponentType_CB,
                                        .offsetInBits = 0,
                                        .sizeInBits = 8},
                                       {.type = android::gralloc4::PlaneLayoutComponentType_CR,
                                        .offsetInBits = 8,
                                        .sizeInBits = 8}},
                        .offsetInBytes = ySize,
                        .sampleIncrementInBits = 16,
                        .strideInBytes = stride,
                        .widthInSamples = static_cast<int64_t>(DIV_ROUND_UP(hnd->width, 2)),
                        .heightInSamples = chromaRows,
                        .totalSizeInBytes = chromaSize,
                        .horizontalSubsampling = 2,
                        .verticalSubsampling = 2,
                });
            } else {
                // Planar I420 (Y, Cb and Cr) in one R8 buffer.
                const int64_t chromaStride = stride / 2;
                const int64_t chromaSize = chromaStride * chromaRows;
                const int64_t offsets[] = {0, stride * hnd->height,
                                           stride * hnd->height + chromaSize};
                const int64_t sizes[] = {stride * hnd->height, chromaSize, chromaSize};
                const ExtendableType types[] = {android::gralloc4::PlaneLayoutComponentType_Y,
                                                android::gralloc4::PlaneLayoutComponentType_CB,
                                                android::gralloc4::PlaneLayoutComponentType_CR};
                for (size_t plane = 0; plane < 3; plane++) {
                    const int32_t subsampling = plane == 0 ? 1 : 2;
                    planeLayouts.push_back({
                            .components = {{.type = types[plane],
                                            .offsetInBits = 0,
                                            .sizeInBits = 8}},
                            .offsetInBytes = offsets[plane],
                            .sampleIncrementInBits = 8,
                            .strideInBytes = plane == 0 ? stride : chromaStride,
                            .widthInSamples =
                                    static_cast<int64_t>(DIV_ROUND_UP(hnd->width, subsampling)),
                            .heightInSamples =
                                    static_cast<int64_t>(DIV_ROUND_UP(hnd->height, subsampling)),
                            .totalSizeInBytes = sizes[plane],
                            .horizontalSubsampling = subsampling,
                            .verticalSubsampling = subsampling,
                    });
                }
            }
            return provide(planeLayouts);
        }
        uint32_t p010Width, p010Height;
        if (gralloc_gm_get_p010_backing_size(hnd->format, hnd->width, hnd->height, &p010Width,
                                             &p010Height)) {
            // Semi-planar P010 (Y + interleaved CbCr) in one linear R8 backing buffer.
            const int64_t stride = hnd->stride;
            const int64_t ySize = stride * hnd->height;
            const int64_t chromaRows = DIV_ROUND_UP(hnd->height, 2);
            const int64_t chromaSize = stride * chromaRows;
            planeLayouts.push_back({
                    .components = {{.type = android::gralloc4::PlaneLayoutComponentType_Y,
                                    .offsetInBits = 6,
                                    .sizeInBits = 10}},
                    .offsetInBytes = 0,
                    .sampleIncrementInBits = 16,
                    .strideInBytes = stride,
                    .widthInSamples = static_cast<int64_t>(hnd->width),
                    .heightInSamples = static_cast<int64_t>(hnd->height),
                    .totalSizeInBytes = ySize,
                    .horizontalSubsampling = 1,
                    .verticalSubsampling = 1,
            });
            planeLayouts.push_back({
                    .components = {{.type = android::gralloc4::PlaneLayoutComponentType_CB,
                                    .offsetInBits = 6,
                                    .sizeInBits = 10},
                                   {.type = android::gralloc4::PlaneLayoutComponentType_CR,
                                    .offsetInBits = 22,
                                    .sizeInBits = 10}},
                    .offsetInBytes = ySize,
                    .sampleIncrementInBits = 32,
                    .strideInBytes = stride,
                    .widthInSamples = static_cast<int64_t>(DIV_ROUND_UP(hnd->width, 2)),
                    .heightInSamples = chromaRows,
                    .totalSizeInBytes = chromaSize,
                    .horizontalSubsampling = 2,
                    .verticalSubsampling = 2,
            });
            return provide(planeLayouts);
        }
        if (hnd->format == HAL_PIXEL_FORMAT_YV12) {
            // Planar YV12 in one linear GR88 buffer, matching gralloc_gbm_bo_lock_ycbcr().
            const int64_t yStride = static_cast<int64_t>(hnd->stride);
            const int64_t cStride = yStride / 2;
            const int64_t chromaRows = DIV_ROUND_UP(static_cast<int64_t>(hnd->height), 2);
            const int64_t ySize = yStride * static_cast<int64_t>(hnd->height);
            const int64_t chromaSize = cStride * chromaRows;
            planeLayouts.push_back({
                    .components = {{.type = android::gralloc4::PlaneLayoutComponentType_Y,
                                    .offsetInBits = 0,
                                    .sizeInBits = 8}},
                    .offsetInBytes = 0,
                    .sampleIncrementInBits = 8,
                    .strideInBytes = yStride,
                    .widthInSamples = static_cast<int64_t>(hnd->width),
                    .heightInSamples = static_cast<int64_t>(hnd->height),
                    .totalSizeInBytes = ySize,
                    .horizontalSubsampling = 1,
                    .verticalSubsampling = 1,
            });
            planeLayouts.push_back({
                    .components = {{.type = android::gralloc4::PlaneLayoutComponentType_CR,
                                    .offsetInBits = 0,
                                    .sizeInBits = 8}},
                    .offsetInBytes = ySize,
                    .sampleIncrementInBits = 8,
                    .strideInBytes = cStride,
                    .widthInSamples = static_cast<int64_t>(DIV_ROUND_UP(hnd->width, 2)),
                    .heightInSamples = chromaRows,
                    .totalSizeInBytes = chromaSize,
                    .horizontalSubsampling = 2,
                    .verticalSubsampling = 2,
            });
            planeLayouts.push_back({
                    .components = {{.type = android::gralloc4::PlaneLayoutComponentType_CB,
                                    .offsetInBits = 0,
                                    .sizeInBits = 8}},
                    .offsetInBytes = ySize + chromaSize,
                    .sampleIncrementInBits = 8,
                    .strideInBytes = cStride,
                    .widthInSamples = static_cast<int64_t>(DIV_ROUND_UP(hnd->width, 2)),
                    .heightInSamples = chromaRows,
                    .totalSizeInBytes = chromaSize,
                    .horizontalSubsampling = 2,
                    .verticalSubsampling = 2,
            });
            return provide(planeLayouts);
        }
        if (hnd->format == HAL_PIXEL_FORMAT_YCrCb_420_SP) {
            // Semi-planar NV21 in one linear buffer, matching gralloc_gbm_bo_lock_ycbcr().
            const int64_t yStride = static_cast<int64_t>(hnd->stride);
            const int64_t cStride = yStride;
            const int64_t chromaRows = DIV_ROUND_UP(static_cast<int64_t>(hnd->height), 2);
            const int64_t ySize = yStride * static_cast<int64_t>(hnd->height);
            const int64_t chromaSize = cStride * chromaRows;
            planeLayouts.push_back({
                    .components = {{.type = android::gralloc4::PlaneLayoutComponentType_Y,
                                    .offsetInBits = 0,
                                    .sizeInBits = 8}},
                    .offsetInBytes = 0,
                    .sampleIncrementInBits = 8,
                    .strideInBytes = yStride,
                    .widthInSamples = static_cast<int64_t>(hnd->width),
                    .heightInSamples = static_cast<int64_t>(hnd->height),
                    .totalSizeInBytes = ySize,
                    .horizontalSubsampling = 1,
                    .verticalSubsampling = 1,
            });
            planeLayouts.push_back({
                    .components = {{.type = android::gralloc4::PlaneLayoutComponentType_CR,
                                    .offsetInBits = 0,
                                    .sizeInBits = 8},
                                   {.type = android::gralloc4::PlaneLayoutComponentType_CB,
                                    .offsetInBits = 8,
                                    .sizeInBits = 8}},
                    .offsetInBytes = ySize,
                    .sampleIncrementInBits = 16,
                    .strideInBytes = cStride,
                    .widthInSamples = static_cast<int64_t>(DIV_ROUND_UP(hnd->width, 2)),
                    .heightInSamples = chromaRows,
                    .totalSizeInBytes = chromaSize,
                    .horizontalSubsampling = 2,
                    .verticalSubsampling = 2,
            });
            return provide(planeLayouts);
        }
        getPlaneLayouts(gralloc_gm_android_format_to_gbm_format(hnd->format), &planeLayouts);

        for (size_t plane = 0; plane < planeLayouts.size(); plane++) {
            PlaneLayout& planeLayout = planeLayouts[plane];
            planeLayout.offsetInBytes = 0;
            planeLayout.strideInBytes = hnd->stride;
            // FIXME: vertical_subsampling=1 for now
            planeLayout.totalSizeInBytes = hnd->stride * DIV_ROUND_UP(hnd->height, 1);
            planeLayout.widthInSamples =
                    hnd->width / planeLayout.horizontalSubsampling;
            planeLayout.heightInSamples =
                    hnd->height / planeLayout.verticalSubsampling;
        }

        return provide(planeLayouts);
    }
    if constexpr (metadataType == StandardMetadataType::CROP) {
        const uint32_t numPlanes = 1; // We only support 1 currently
        const uint32_t w = hnd->width;
        const uint32_t h = hnd->height;
        std::vector<aidl::android::hardware::graphics::common::Rect> crops;
        for (uint32_t plane = 0; plane < numPlanes; plane++) {
            aidl::android::hardware::graphics::common::Rect crop;
            crop.left = 0;
            crop.top = 0;
            crop.right = w;
            crop.bottom = h;
            crops.push_back(crop);
        }

        return provide(crops);
    }
    if constexpr (metadataType == StandardMetadataType::DATASPACE) {
        auto metadata = getSharedMetadata(handle);
        if (!metadata) return -AIMAPPER_ERROR_BAD_BUFFER;
        uint32_t raw = __atomic_load_n(&metadata->dataspace, __ATOMIC_ACQUIRE);
        return provide(static_cast<Dataspace>(raw));
    }
    if constexpr (metadataType == StandardMetadataType::BLEND_MODE) {
        auto metadata = getSharedMetadata(handle);
        if (!metadata) return -AIMAPPER_ERROR_BAD_BUFFER;
        uint32_t raw = __atomic_load_n(&metadata->blend_mode, __ATOMIC_ACQUIRE);
        return provide(static_cast<BlendMode>(raw));
    }
    if constexpr (metadataType == StandardMetadataType::SMPTE2086) {
        auto metadata = getSharedMetadata(handle);
        if (!metadata) return -AIMAPPER_ERROR_BAD_BUFFER;
        std::optional<Smpte2086> value;
        if (!readSmpte2086(metadata.get(), hnd->metadata_fd, &value)) {
            return -AIMAPPER_ERROR_NO_RESOURCES;
        }
        return provide(value);
    }
    if constexpr (metadataType == StandardMetadataType::CTA861_3) {
        auto metadata = getSharedMetadata(handle);
        if (!metadata) return -AIMAPPER_ERROR_BAD_BUFFER;
        std::optional<Cta861_3> value;
        if (!readCta861_3(metadata.get(), hnd->metadata_fd, &value)) {
            return -AIMAPPER_ERROR_NO_RESOURCES;
        }
        return provide(value);
    }
    if constexpr (metadataType == StandardMetadataType::STRIDE) {
        // This stride should be the same value of AllocationResult of Allocator.
        // This stride will be used in validateBufferSize(), and unit is pixels.
        // A BLOB has the stride of its size, whatever the rows of its backing buffer.
        uint32_t blobWidth, blobHeight;
        if (gralloc_gm_get_blob_backing_size(hnd->format, hnd->width, hnd->height, &blobWidth,
                                             &blobHeight)) {
            return provide(static_cast<int32_t>(hnd->width));
        }
        return provide(static_cast<int32_t>(gralloc_gm_android_caculate_pixel_stride(hnd->format, hnd->stride)));
    }

    return -AIMAPPER_ERROR_UNSUPPORTED;
}

AIMapper_Error GbmMesaMapperV5::setMetadata(const native_handle_t* buffer,
                                            AIMapper_MetadataType metadataType,
                                            const void* _Nonnull metadata,
                                            size_t metadataSize) {
    if (!isStandardMetadata(metadataType)) {
        return AIMAPPER_ERROR_UNSUPPORTED; // It is acceptable to non-standard metadata type.
    }

    buffer_handle_t bufferHandle = reinterpret_cast<buffer_handle_t>(buffer);
    return setStandardMetadata(bufferHandle, metadataType.value, metadata, metadataSize);
}

AIMapper_Error GbmMesaMapperV5::setStandardMetadata(buffer_handle_t _Nonnull buffer,
                                                    int64_t standardMetadataType,
                                                    const void* _Nonnull metadata,
                                                    size_t metadataSize) {
    REQUIRE_DRIVER()
    VALIDATE_BUFFER_HANDLE(buffer)

    if (!validateHandle(buffer)) {
        log_e("Failed to get gralloc handle");
        return AIMAPPER_ERROR_BAD_BUFFER;
    }
    gralloc_handle_t* handle = gralloc_handle(buffer);

    StandardMetadataType metadataTypeEnum = static_cast<StandardMetadataType>(standardMetadataType);
    std::string metadataTypeName = toString(metadataTypeEnum);
    log_v("Setting metadata type: %s (%" PRId64 "), size: %zu", metadataTypeName.c_str(),
          standardMetadataType, metadataSize);

    auto apply = [&]<StandardMetadataType T>(auto&& value) -> AIMapper_Error {
        if constexpr (T == StandardMetadataType::DATASPACE) {
            auto metadata = getSharedMetadata(buffer);
            if (!metadata) return AIMAPPER_ERROR_BAD_BUFFER;
            __atomic_store_n(&metadata->dataspace, static_cast<uint32_t>(value), __ATOMIC_RELEASE);
            log_d("Set dataspace to %d for handle (fd = %d)", static_cast<int>(value),
                  handle->prime_fd);
            return AIMAPPER_ERROR_NONE;
        } else if constexpr (T == StandardMetadataType::BLEND_MODE) {
            auto metadata = getSharedMetadata(buffer);
            if (!metadata) return AIMAPPER_ERROR_BAD_BUFFER;
            __atomic_store_n(&metadata->blend_mode, static_cast<uint32_t>(value), __ATOMIC_RELEASE);
            log_d("Set blend_mode to %d for handle (fd = %d)", static_cast<int>(value),
                  handle->prime_fd);
            return AIMAPPER_ERROR_NONE;
        } else if constexpr (T == StandardMetadataType::SMPTE2086) {
            auto metadata = getSharedMetadata(buffer);
            if (!metadata) return AIMAPPER_ERROR_BAD_BUFFER;
            return writeSmpte2086(metadata.get(), handle->metadata_fd, value)
                           ? AIMAPPER_ERROR_NONE
                           : AIMAPPER_ERROR_NO_RESOURCES;
        } else if constexpr (T == StandardMetadataType::CTA861_3) {
            auto metadata = getSharedMetadata(buffer);
            if (!metadata) return AIMAPPER_ERROR_BAD_BUFFER;
            return writeCta861_3(metadata.get(), handle->metadata_fd, value)
                           ? AIMAPPER_ERROR_NONE
                           : AIMAPPER_ERROR_NO_RESOURCES;
        } else if constexpr (T == StandardMetadataType::BUFFER_ID ||
                             T == StandardMetadataType::NAME || T == StandardMetadataType::WIDTH ||
                             T == StandardMetadataType::HEIGHT ||
                             T == StandardMetadataType::LAYER_COUNT ||
                             T == StandardMetadataType::PIXEL_FORMAT_REQUESTED ||
                             T == StandardMetadataType::USAGE) {
            log_w("Metadata type %s is read-only", metadataTypeName.c_str());
            return AIMAPPER_ERROR_BAD_VALUE;
        } else {
            log_i("Metadata type %s is not supported for set", metadataTypeName.c_str());
            return AIMAPPER_ERROR_UNSUPPORTED;
        }
    };
    return applyStandardMetadata(metadataTypeEnum, metadata, metadataSize, apply);
}

constexpr AIMapper_MetadataTypeDescription describeStandard(StandardMetadataType type,
                                                            bool isGettable, bool isSettable) {
    return {{STANDARD_METADATA_NAME, static_cast<int64_t>(type)},
            nullptr,
            isGettable,
            isSettable,
            {0}};
}

AIMapper_Error GbmMesaMapperV5::listSupportedMetadataTypes(
        const AIMapper_MetadataTypeDescription* _Nullable* _Nonnull outDescriptionList,
        size_t* _Nonnull outNumberOfDescriptions) {
    static constexpr std::array<AIMapper_MetadataTypeDescription, 14> sSupportedMetadataTypes{
            describeStandard(StandardMetadataType::BUFFER_ID, true, false),
            describeStandard(StandardMetadataType::NAME, false, false),
            describeStandard(StandardMetadataType::WIDTH, true, false),
            describeStandard(StandardMetadataType::HEIGHT, true, false),
            describeStandard(StandardMetadataType::LAYER_COUNT, true, false),
            describeStandard(StandardMetadataType::PIXEL_FORMAT_REQUESTED, true, false),
            describeStandard(StandardMetadataType::USAGE, true, false),
            describeStandard(StandardMetadataType::ALLOCATION_SIZE, true, false),
            describeStandard(StandardMetadataType::STRIDE, true, false),
            describeStandard(StandardMetadataType::PROTECTED_CONTENT, false, false),
            describeStandard(StandardMetadataType::DATASPACE, true, true),
            describeStandard(StandardMetadataType::BLEND_MODE, true, true),
            describeStandard(StandardMetadataType::SMPTE2086, true, true),
            describeStandard(StandardMetadataType::CTA861_3, true, true)};
    *outDescriptionList = sSupportedMetadataTypes.data();
    *outNumberOfDescriptions = sSupportedMetadataTypes.size();
    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::dumpBuffer(
        buffer_handle_t _Nonnull bufferHandle,
        AIMapper_DumpBufferCallback _Nonnull dumpBufferCallback, void* context) {
    VALIDATE_DRIVER_AND_BUFFER_HANDLE(bufferHandle)
    
    auto callback = [&](AIMapper_MetadataType type, const std::vector<uint8_t>& buffer) {
        dumpBufferCallback(context, type, buffer.data(), buffer.size());
    };
    
    dumpBuffer(bufferHandle, callback);
    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::dumpAllBuffers(
        AIMapper_BeginDumpBufferCallback _Nonnull beginDumpBufferCallback,
        AIMapper_DumpBufferCallback _Nonnull dumpBufferCallback, void* context) {
    REQUIRE_DRIVER()
    
    auto callback = [&](AIMapper_MetadataType type, const std::vector<uint8_t>& buffer) {
        dumpBufferCallback(context, type, buffer.data(), buffer.size());
    };

    return AIMAPPER_ERROR_NONE;
}

AIMapper_Error GbmMesaMapperV5::getReservedRegion(buffer_handle_t _Nonnull buffer,
                                                      void* _Nullable* _Nonnull outReservedRegion,
                                                      uint64_t* _Nonnull outReservedSize) {
    VALIDATE_DRIVER_AND_BUFFER_HANDLE(buffer)
    *outReservedRegion = nullptr;
    *outReservedSize = 0;
    return AIMAPPER_ERROR_NONE; // Not supported
}

extern "C" uint32_t ANDROID_HAL_MAPPER_VERSION = AIMAPPER_VERSION_5;

extern "C" AIMapper_Error AIMapper_loadIMapper(AIMapper* _Nullable* _Nonnull outImplementation) {
    static vendor::mapper::IMapperProvider<GbmMesaMapperV5> provider;
    return provider.load(outImplementation);
}

const std::unordered_map<uint32_t, std::vector<PlaneLayout>>& GetPlaneLayoutsMap() {
    static const auto* kPlaneLayoutsMap =
            new std::unordered_map<uint32_t, std::vector<PlaneLayout>>({
                    {GBM_FORMAT_ABGR8888,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 8,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 16,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_A,
                                             .offsetInBits = 24,
                                             .sizeInBits = 8}},
                             .sampleIncrementInBits = 32,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_ABGR2101010,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 10},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 10,
                                             .sizeInBits = 10},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 20,
                                             .sizeInBits = 10},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_A,
                                             .offsetInBits = 30,
                                             .sizeInBits = 2}},
                             .sampleIncrementInBits = 32,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_ABGR16161616F,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 16},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 16,
                                             .sizeInBits = 16},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 32,
                                             .sizeInBits = 16},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_A,
                                             .offsetInBits = 48,
                                             .sizeInBits = 16}},
                             .sampleIncrementInBits = 64,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_ARGB8888,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 0,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 8,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 16,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_A,
                                             .offsetInBits = 24,
                                             .sizeInBits = 8}},
                             .sampleIncrementInBits = 32,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_NV12,
                     {{
                              .components = {{.type = android::gralloc4::PlaneLayoutComponentType_Y,
                                              .offsetInBits = 0,
                                              .sizeInBits = 8}},
                              .sampleIncrementInBits = 8,
                              .horizontalSubsampling = 1,
                              .verticalSubsampling = 1,
                      },
                      {
                              .components =
                                      {{.type = android::gralloc4::PlaneLayoutComponentType_CB,
                                        .offsetInBits = 0,
                                        .sizeInBits = 8},
                                       {.type = android::gralloc4::PlaneLayoutComponentType_CR,
                                        .offsetInBits = 8,
                                        .sizeInBits = 8}},
                              .sampleIncrementInBits = 16,
                              .horizontalSubsampling = 2,
                              .verticalSubsampling = 2,
                      }}},

                    {GBM_FORMAT_NV21,
                     {{
                              .components = {{.type = android::gralloc4::PlaneLayoutComponentType_Y,
                                              .offsetInBits = 0,
                                              .sizeInBits = 8}},
                              .sampleIncrementInBits = 8,
                              .horizontalSubsampling = 1,
                              .verticalSubsampling = 1,
                      },
                      {
                              .components =
                                      {{.type = android::gralloc4::PlaneLayoutComponentType_CR,
                                        .offsetInBits = 0,
                                        .sizeInBits = 8},
                                       {.type = android::gralloc4::PlaneLayoutComponentType_CB,
                                        .offsetInBits = 8,
                                        .sizeInBits = 8}},
                              .sampleIncrementInBits = 16,
                              .horizontalSubsampling = 2,
                              .verticalSubsampling = 2,
                      }}},

                    {GBM_FORMAT_R8,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 8}},
                             .sampleIncrementInBits = 8,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_R16,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 16}},
                             .sampleIncrementInBits = 16,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_RGB565,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 0,
                                             .sizeInBits = 5},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 5,
                                             .sizeInBits = 6},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 11,
                                             .sizeInBits = 5}},
                             .sampleIncrementInBits = 16,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_BGR888,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 8,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 16,
                                             .sizeInBits = 8}},
                             .sampleIncrementInBits = 24,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_XBGR8888,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 8,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 16,
                                             .sizeInBits = 8}},
                             .sampleIncrementInBits = 32,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_YVU420,
                     {
                             {
                                     .components = {{.type = android::gralloc4::
                                                             PlaneLayoutComponentType_Y,
                                                     .offsetInBits = 0,
                                                     .sizeInBits = 8}},
                                     .sampleIncrementInBits = 8,
                                     .horizontalSubsampling = 1,
                                     .verticalSubsampling = 1,
                             },
                             {
                                     .components = {{.type = android::gralloc4::
                                                             PlaneLayoutComponentType_CR,
                                                     .offsetInBits = 0,
                                                     .sizeInBits = 8}},
                                     .sampleIncrementInBits = 8,
                                     .horizontalSubsampling = 2,
                                     .verticalSubsampling = 2,
                             },
                             {
                                     .components = {{.type = android::gralloc4::
                                                             PlaneLayoutComponentType_CB,
                                                     .offsetInBits = 0,
                                                     .sizeInBits = 8}},
                                     .sampleIncrementInBits = 8,
                                     .horizontalSubsampling = 2,
                                     .verticalSubsampling = 2,
                             },
                     }},

                    {GBM_FORMAT_RGBX8888,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 16,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 8,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 8}},
                             .sampleIncrementInBits = 32,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    {GBM_FORMAT_XRGB8888,
                     {{
                             .components = {{.type = android::gralloc4::PlaneLayoutComponentType_B,
                                             .offsetInBits = 16,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_G,
                                             .offsetInBits = 8,
                                             .sizeInBits = 8},
                                            {.type = android::gralloc4::PlaneLayoutComponentType_R,
                                             .offsetInBits = 0,
                                             .sizeInBits = 8}},
                             .sampleIncrementInBits = 32,
                             .horizontalSubsampling = 1,
                             .verticalSubsampling = 1,
                     }}},

                    // TODO: Add support for more pixel format.
            });
    return *kPlaneLayoutsMap;
}

int getPlaneLayouts(uint32_t gbmFormat, std::vector<PlaneLayout>* outPlaneLayouts) {
    const auto& planeLayoutsMap = GetPlaneLayoutsMap();
    const auto it = planeLayoutsMap.find(gbmFormat);
    if (it == planeLayoutsMap.end()) {
        log_e("Unknown plane layout for format %d", gbmFormat);
        return -EINVAL;
    }

    *outPlaneLayouts = it->second;
    return 0;
}

#endif // GRALLOC_GBM_MESA_STABLEC_MAPPER_MAPPER_CPP_