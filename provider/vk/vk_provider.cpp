// SPDX-License-Identifier: MIT
// Per-context Vulkan FFX FSR 4.1.1 / 4.1.2 provider: feature contract check,
// persistent compute pipeline pre-creation (SPIR-V OpEntryPoint driven),
// 6-slot ringed UBO/descriptor setup, weight-table uploads, and internal
// device-local resource allocation.
#include "vk_provider.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "pass_table.h"
#include "cas_variants.h"
#include "prepost_colorspace_blobs.h"
#include "ae_blob.inc"

#if FSR411_LITE_1080
#include "reuse_blobs.h"
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER
#include "checker_blobs.h"
#endif
#if FSR411_LITE_1080 && FSR411_VEGA_FAST
#include "grid_blobs.h"
#endif

#ifndef FSR411_VEGA_OPT
#define FSR411_VEGA_OPT 0
#endif

namespace fsr411::vk {
namespace {

#if !FSR411_LITE_1080
constexpr uint32_t kUltraPerformance1080H = 1080;
constexpr uint32_t kUltraPerformance4kH = 2160;
constexpr int kPassCount2160Full = 27;  // PRE + 12 neurals + 13 epis + POST
constexpr int kPassCount4320Full = 27;  // PRE + 12 neurals + 13 epis + POST
#endif

void SetErr(std::string* err, const char* msg)
{
    if (err)
        *err = msg;
}

std::string ResultErr(const char* what, VkResult res)
{
    return std::string("vk_provider: ") + what + " failed (" +
           std::to_string(static_cast<int>(res)) + ")";
}

// Parses the SPIR-V OpEntryPoint (opcode 15) directly from the blob so
// VkPipelineShaderStageCreateInfo::pName always matches the compiled shader.
bool ExtractSpirvEntryName(const uint8_t* spv, uint32_t size, std::string* name,
                           std::string* err)
{
    if (!name) {
        SetErr(err, "vk_provider: null entry name output");
        return false;
    }
    name->clear();
    if (!spv || size < 20u || (size & 3u) != 0u) {
        SetErr(err, "vk_provider: invalid SPIR-V blob");
        return false;
    }
    auto ReadWord = [&](uint32_t wordIndex) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, spv + static_cast<size_t>(wordIndex) * 4u, sizeof(v));
        return v;
    };
    if (ReadWord(0) != 0x07230203u) {
        SetErr(err, "vk_provider: bad SPIR-V magic");
        return false;
    }
    const uint32_t wordCount = size / 4u;
    uint32_t i = 5u;
    while (i < wordCount) {
        const uint32_t head = ReadWord(i);
        const uint32_t wc = head >> 16;
        const uint32_t op = head & 0xffffu;
        if (wc == 0u)
            break;
        if (i + wc > wordCount) {
            SetErr(err, "vk_provider: truncated SPIR-V instruction");
            return false;
        }
        if (op == 15u) {  // OpEntryPoint: word1 model, word2 id, word3+ name
            if (wc < 4u) {
                SetErr(err, "vk_provider: malformed OpEntryPoint");
                return false;
            }
            const size_t nbytes = static_cast<size_t>(wc - 3u) * 4u;
            const uint8_t* bytes = spv + static_cast<size_t>(i + 3u) * 4u;
            size_t n = 0;
            while (n < nbytes && bytes[n] != 0u)
                ++n;
            name->assign(reinterpret_cast<const char*>(bytes), n);
            if (name->empty()) {
                SetErr(err, "vk_provider: empty SPIR-V entry point name");
                return false;
            }
            return true;
        }
        i += wc;
    }
    SetErr(err, "vk_provider: SPIR-V has no OpEntryPoint");
    return false;
}

const fsr411_pass_entry* FindEntry(const fsr411_pass_entry* table, int count,
                                   const char* pixPass)
{
    if (!table || !pixPass)
        return nullptr;
    for (int i = 0; i < count; ++i) {
        if (table[i].pix_pass && std::strcmp(table[i].pix_pass, pixPass) == 0)
            return &table[i];
    }
    return nullptr;
}

}  // namespace

VkProvider::~VkProvider()
{
    Destroy();
}

VkDeviceSize VkProvider::AlignUbo(VkDeviceSize sz, VkDeviceSize align) const
{
    if (align < vk_.minUboAlign)
        align = vk_.minUboAlign;
    if (align < 16)
        align = 16;
    return ((sz + align - 1) / align) * align;
}

bool VkProvider::CreateComputePipe(const uint8_t* spv, uint32_t spvSize, RoleLayout role,
                                   VkPipeline* out, std::string* err)
{
    if (!out) {
        SetErr(err, "vk_provider: null pipeline output");
        return false;
    }
    *out = VK_NULL_HANDLE;
    if (!spv || spvSize <= 4u || (spvSize & 3u) != 0u) {
        SetErr(err, "vk_provider: empty or misaligned shader blob");
        return false;
    }
    std::string entry;
    if (!ExtractSpirvEntryName(spv, spvSize, &entry, err))
        return false;

    std::vector<uint32_t> code(static_cast<size_t>(spvSize / 4u));
    std::memcpy(code.data(), spv, spvSize);

    VkShaderModuleCreateInfo smi = {};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spvSize;
    smi.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult res = vk_.CreateShaderModule(vk_.device, &smi, nullptr, &mod);
    if (res != VK_SUCCESS) {
        if (err)
            *err = ResultErr("CreateShaderModule", res);
        return false;
    }

    VkComputePipelineCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = entry.c_str();
    ci.stage.pSpecializationInfo = nullptr;
    ci.layout = ring_.PipeLayout(role);
    if (ci.layout == VK_NULL_HANDLE) {
        vk_.DestroyShaderModule(vk_.device, mod, nullptr);
        SetErr(err, "vk_provider: missing pipeline layout for role");
        return false;
    }

    VkPipeline pipe = VK_NULL_HANDLE;
    res = vk_.CreateComputePipelines(vk_.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe);
    vk_.DestroyShaderModule(vk_.device, mod, nullptr);
    if (res != VK_SUCCESS) {
        if (err)
            *err = ResultErr("CreateComputePipelines", res);
        return false;
    }
    *out = pipe;
    return true;
}

bool VkProvider::Init(VkDevice device, VkPhysicalDevice physDevice, PFN_vkGetDeviceProcAddr gdpa,
                      const VkProviderConfig& cfg,
                      const uint8_t* t18Bytes, size_t t18Size,
                      const uint8_t* const* t18Slots, int t18SlotCount,
                      std::string* err)
{
    Destroy();
    if (err)
        err->clear();

    auto Fail = [&](const std::string& msg) -> bool {
        if (err)
            *err = msg;
        Destroy();
        return false;
    };

    if (!vk_.Load(device, physDevice, gdpa, err)) {
        Destroy();
        return false;
    }

    // ---- Feature contract check ----
    if (!vk_.hwFloat16)
        return Fail("vk_provider: device lacks shaderFloat16 (required by Lite/4.1.1 SPIR-V)");
    if (!vk_.hwInt8)
        return Fail("vk_provider: device lacks shaderInt8 (required by pack_clamp_s8/unpack_s8s32)");
    if (!vk_.hwStorageWriteNoFmt)
        return Fail("vk_provider: device lacks shaderStorageImageWriteWithoutFormat (required for caller-owned output storage images)");
#if FSR411_VEGA_FAST
    if (!vk_.hwInt16)
        return Fail("vk_provider: vega-fast build requires shaderInt16 (weights use uint16_t)");
#endif
#if !FSR411_VEGA_FAST && !FSR411_VEGA_OPT
    if (!vk_.hwIntDotProduct)
        return Fail("vk_provider: build requires shaderIntegerDotProduct (SPV_KHR_integer_dot_product)");
#endif

    auto CheckStorageFormat = [&](VkFormat fmt, const char* name) -> bool {
        if (vk_.FormatSupportsStorageImage(fmt))
            return true;
        if (err)
            *err = std::string("vk_provider: internal format ") + name +
                   " does not support storage images";
        return false;
    };
    bool formatsOk = CheckStorageFormat(VK_FORMAT_R16G16B16A16_SFLOAT, "VK_FORMAT_R16G16B16A16_SFLOAT") &&
                     CheckStorageFormat(VK_FORMAT_R8G8B8A8_UNORM, "VK_FORMAT_R8G8B8A8_UNORM") &&
                     CheckStorageFormat(VK_FORMAT_R32_SFLOAT, "VK_FORMAT_R32_SFLOAT") &&
                     CheckStorageFormat(VK_FORMAT_R32_UINT, "VK_FORMAT_R32_UINT");
#if FSR411_VEGA_FAST
    if (formatsOk)
        formatsOk = CheckStorageFormat(VK_FORMAT_A2B10G10R10_UNORM_PACK32, "VK_FORMAT_A2B10G10R10_UNORM_PACK32");
#endif
    if (!formatsOk) {
        Destroy();
        return false;
    }

    // ---- Create-time class / preset selection ----
    cfg_ = cfg;
    isDrs_ = cfg_.isDrs;
    isUltraPerformance_ = cfg_.isUltraPerformance;
    if (cfg_.maxUpscaleW == 0u || cfg_.maxUpscaleH == 0u)
        return Fail("vk_provider: maxUpscale must be non-zero");
    if (cfg_.maxRenderW == 0u || cfg_.maxRenderH == 0u)
        return Fail("vk_provider: maxRender must be non-zero");
    if (cfg_.maxUpscaleW > policy::kMaxUpscale4320W || cfg_.maxUpscaleH > policy::kMaxUpscale4320H)
        return Fail("vk_provider: upscale above 7680x4320 refused (fail-closed)");
    if (isDrs_ && isUltraPerformance_)
        return Fail("vk_provider: DRS and Ultra Performance selects are mutually exclusive");

    imgClass_ = policy::SelectImgClass(cfg_.maxUpscaleW, cfg_.maxUpscaleH);
    scratchSize_ = policy::ScratchSizeForClass(imgClass_, (FSR411_LITE_1080 != 0));
    if (scratchSize_ == 0)
        return Fail("vk_provider: zero scratch size");

    if (imgClass_ == policy::ImgClass::C1080) {
#if !FSR411_LITE_1080
        const bool up1080 = isUltraPerformance_ &&
                            cfg_.maxUpscaleH == kUltraPerformance1080H;
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs
                     : up1080 ? ::fsr411_pass_table_up_1080
                     : isUltraPerformance_ ? ::fsr411_pass_table_up
                                           : ::fsr411_pass_table;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs
                     : up1080 ? ::fsr411_pass_count_up_1080
                     : isUltraPerformance_ ? ::fsr411_pass_count_up
                                           : ::fsr411_pass_count;
#else
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs
                     : isUltraPerformance_ ? ::fsr411_pass_table_up
                                           : ::fsr411_pass_table;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs
                     : isUltraPerformance_ ? ::fsr411_pass_count_up
                                           : ::fsr411_pass_count;
#endif
    } else if (imgClass_ == policy::ImgClass::C2160) {
#if !FSR411_LITE_1080
        const bool up2160_4k = isUltraPerformance_ &&
                               cfg_.maxUpscaleH == kUltraPerformance4kH;
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs_2160
                     : up2160_4k ? ::fsr411_pass_table_up_2160_4k
                     : isUltraPerformance_ ? ::fsr411_pass_table_up_2160
                                           : ::fsr411_pass_table_2160;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs_2160
                     : up2160_4k ? ::fsr411_pass_count_up_2160_4k
                     : isUltraPerformance_ ? ::fsr411_pass_count_up_2160
                                           : ::fsr411_pass_count_2160;
#else
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs_2160
                     : isUltraPerformance_ ? ::fsr411_pass_table_up_2160
                                           : ::fsr411_pass_table_2160;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs_2160
                     : isUltraPerformance_ ? ::fsr411_pass_count_up_2160
                                           : ::fsr411_pass_count_2160;
#endif
    } else {
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs_4320
                     : isUltraPerformance_ ? ::fsr411_pass_table_up_4320
                                           : ::fsr411_pass_table_4320;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs_4320
                     : isUltraPerformance_ ? ::fsr411_pass_count_up_4320
                                           : ::fsr411_pass_count_4320;
    }
    if (!activeTable_ || activeCount_ <= 0 || activeCount_ > kMaxPasses)
        return Fail("vk_provider: invalid active pass table");
#if !FSR411_LITE_1080
    // Class completeness gates (mirror DX CheckClassComplete): 2160/4320
    // dispatch only with the full proven set; anything less refuses.
    if (imgClass_ == policy::ImgClass::C2160 && activeCount_ != kPassCount2160Full)
        return Fail("vk_provider: 2160 class pass table incomplete (fail-closed)");
    if (imgClass_ == policy::ImgClass::C4320 && activeCount_ != kPassCount4320Full)
        return Fail("vk_provider: 4320 class pass table incomplete (fail-closed)");
#endif

    // ---- Descriptor ring ----
    if (!ring_.Init(vk_, err)) {
        Destroy();
        return false;
    }

    // ---- Linear clamp sampler (never anisotropy) ----
    {
        VkSamplerCreateInfo sci = {};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.mipLodBias = 0.0f;
        sci.anisotropyEnable = VK_FALSE;
        sci.maxAnisotropy = 1.0f;
        sci.compareEnable = VK_FALSE;
        sci.compareOp = VK_COMPARE_OP_ALWAYS;
        sci.minLod = 0.0f;
        sci.maxLod = 0.0f;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        sci.unnormalizedCoordinates = VK_FALSE;
        const VkResult res = vk_.CreateSampler(vk_.device, &sci, nullptr, &sampler_);
        if (res != VK_SUCCESS)
            return Fail(ResultErr("CreateSampler", res));
    }

    // ---- 6-slot ringed UBO buffer ----
    {
        UboSlot layout = {};
        layout.mlsrPre = 0;
        layout.mlsrPost = AlignUbo(layout.mlsrPre + kMlsrUboSize, 256);
        layout.tensor = AlignUbo(layout.mlsrPost + kMlsrUboSize, 512);
        layout.ae = AlignUbo(layout.tensor + kTensorUboSize, 64);
        layout.cas = AlignUbo(layout.ae + kAeUboSize, 64);
        uboSlotStride_ = AlignUbo(layout.cas + kCasUboSize, 256);
        for (uint32_t i = 0; i < kRingSlots; ++i) {
            const VkDeviceSize base = static_cast<VkDeviceSize>(i) * uboSlotStride_;
            uboSlots_[i].mlsrPre = base + layout.mlsrPre;
            uboSlots_[i].mlsrPost = base + layout.mlsrPost;
            uboSlots_[i].tensor = base + layout.tensor;
            uboSlots_[i].ae = base + layout.ae;
            uboSlots_[i].cas = base + layout.cas;
        }
        const VkDeviceSize total = uboSlotStride_ * static_cast<VkDeviceSize>(kRingSlots);
        if (!CreateBuffer(vk_, total, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          true, &uboRing_, err)) {
            Destroy();
            return false;
        }
        if (!uboRing_.mapped)
            return Fail("vk_provider: UBO ring buffer is not host-mapped");
    }

    // ---- Scratch arena ----
    if (!CreateBuffer(vk_, static_cast<VkDeviceSize>(scratchSize_),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false,
                      &scratchBuf_, err)) {
        Destroy();
        return false;
    }

    // ---- Weight tables (device-local + host staging prefilled at Init) ----
    if (!t18Bytes || t18Size == 0)
        return Fail("vk_provider: t18 weight bytes missing");
    weightSlotCount_ = 1;
    if (t18Slots && t18SlotCount > 1) {
        if (t18SlotCount > kMaxWeightSlots)
            return Fail("vk_provider: too many weight slots");
        for (int s = 1; s < t18SlotCount; ++s) {
            if (!t18Slots[s])
                return Fail("vk_provider: null weight slot pointer");
        }
        weightSlotCount_ = t18SlotCount;
    }
    activeWeightSlot_ = 0;
    weightsUploaded_ = false;
    for (int s = 0; s < weightSlotCount_; ++s) {
        const uint8_t* src = (s == 0) ? t18Bytes : t18Slots[s];
        if (!src)
            return Fail("vk_provider: null weight slot data");
        if (!CreateBuffer(vk_, static_cast<VkDeviceSize>(t18Size),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false,
                          &weightBufs_[s], err)) {
            Destroy();
            return false;
        }
        if (!CreateBuffer(vk_, static_cast<VkDeviceSize>(t18Size),
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          true, &weightStageBufs_[s], err)) {
            Destroy();
            return false;
        }
        if (!weightStageBufs_[s].mapped)
            return Fail("vk_provider: weight staging buffer is not host-mapped");
        std::memcpy(weightStageBufs_[s].mapped, src, t18Size);
        if (!weightStageBufs_[s].coherent && vk_.FlushMappedMemoryRanges) {
            VkMappedMemoryRange mr = {};
            mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            mr.memory = weightStageBufs_[s].mem;
            mr.offset = 0;
            mr.size = VK_WHOLE_SIZE;
            if (vk_.FlushMappedMemoryRanges(vk_.device, 1, &mr) != VK_SUCCESS)
                return Fail("vk_provider: FlushMappedMemoryRanges failed for weight staging");
        }
    }

    // ---- Internal device-local images ----
    const VkImageUsageFlags imgUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    auto mkImg = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImg* out) -> bool {
        if (CreateImage2D(vk_, w, h, fmt, imgUsage, out, err))
            return true;
        if (err && err->empty())
            *err = "vk_provider: failed to create internal image";
        return false;
    };
    if (!mkImg(cfg_.maxUpscaleW, cfg_.maxUpscaleH, VK_FORMAT_R16G16B16A16_SFLOAT, &histTex_) ||
        !mkImg(cfg_.maxUpscaleW, cfg_.maxUpscaleH, VK_FORMAT_R16G16B16A16_SFLOAT, &hist2Tex_) ||
        !mkImg(cfg_.maxUpscaleW, cfg_.maxUpscaleH, VK_FORMAT_R8G8B8A8_UNORM, &recTex_) ||
        !mkImg(cfg_.maxUpscaleW, cfg_.maxUpscaleH, VK_FORMAT_R8G8B8A8_UNORM, &rec2Tex_) ||
        !mkImg(cfg_.maxUpscaleW, cfg_.maxUpscaleH, VK_FORMAT_R16G16B16A16_SFLOAT, &reprojTex_) ||
        !mkImg(cfg_.maxUpscaleW, cfg_.maxUpscaleH, VK_FORMAT_R16G16B16A16_SFLOAT, &casTemp_) ||
        !mkImg(2u, 1u, VK_FORMAT_R32_SFLOAT, &expoOnesTex_) ||
        !mkImg(1u, 1u, VK_FORMAT_R32_UINT, &aeAtomic_) ||
        !mkImg(80u, 45u, VK_FORMAT_R32_SFLOAT, &aeMip5_) ||
        !mkImg(2u, 1u, VK_FORMAT_R32_SFLOAT, &aeTex_)) {
        Destroy();
        return false;
    }

    // ---- Optional debug plane readback (ORACLE_DUMPPLANE env) ----
    {
        const char* dumpPlaneDir = std::getenv("ORACLE_DUMPPLANE");
        if (dumpPlaneDir && *dumpPlaneDir) {
            const VkDeviceSize plane16 =
                static_cast<VkDeviceSize>(cfg_.maxUpscaleW) * cfg_.maxUpscaleH * 8u;
            const VkDeviceSize plane8 =
                static_cast<VkDeviceSize>(cfg_.maxUpscaleW) * cfg_.maxUpscaleH * 4u;
            if (!CreateBuffer(vk_, plane16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true,
                              &dbgPlaneBuf_[0], err) ||
                !CreateBuffer(vk_, plane16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true,
                              &dbgPlaneBuf_[1], err) ||
                !CreateBuffer(vk_, plane8, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true,
                              &dbgPlaneBuf_[2], err)) {
                Destroy();
                return false;
            }
            dbgPlaneEnabled_ = true;
        }
    }

    // ---- Optional scratch-arena stage readback (ORACLE_STAGES / ORACLE_DUMPSTAGE) ----
    {
        const char* dumpStageDir = std::getenv("ORACLE_DUMPSTAGE");
        const char* stagesEnv = std::getenv("ORACLE_STAGES");
        const bool wantStages = (dumpStageDir && *dumpStageDir) ||
                                (stagesEnv && *stagesEnv);
        if (wantStages) {
            for (int i = 0; i < 11; ++i) {
                if (!CreateBuffer(vk_, static_cast<VkDeviceSize>(scratchSize_),
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true,
                                  &dbgStageBuf_[i], err)) {
                    Destroy();
                    return false;
                }
            }
            dbgStageEnabled_ = true;
        }
    }

#if FSR411_LITE_1080 && FSR411_CHECKER
    if (!CreateBuffer(vk_, 16u,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, &guardOut_, err)) {
        Destroy();
        return false;
    }
    for (uint32_t s = 0; s < kRingSlots; ++s) {
        if (!CreateBuffer(vk_, 16u, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          true, &guardRb_[s], err)) {
            Destroy();
            return false;
        }
        if (guardRb_[s].mapped)
            std::memset(guardRb_[s].mapped, 0, 16u);
    }
#endif

    // ---- Persistent compute pipelines ----
    auto mkPipe = [&](const unsigned char* dxbc, uint32_t size, RoleLayout role,
                      VkPipeline* out) -> bool {
        if (CreateComputePipe(reinterpret_cast<const uint8_t*>(dxbc), size, role, out, err))
            return true;
        Destroy();
        return false;
    };

    bool haveAe = false;
    bool havePre = false;
    bool havePost = false;
    for (int i = 0; i < activeCount_; ++i) {
        const fsr411_pass_entry& e = activeTable_[i];
        if (!e.dxbc || e.dxbc_size <= 4u)
            return Fail("vk_provider: empty shader blob for " + std::string(e.pix_pass ? e.pix_pass : "?"));
        if (e.pix_pass && std::strcmp(e.pix_pass, "FFX_FSR4_SPD_AUTOEXPOSURE_PASS") == 0) {
            if (!mkPipe(e.dxbc, e.dxbc_size, RoleLayout::Ae, &aePipe_))
                return false;
            haveAe = true;
            continue;
        }
        if (e.pix_pass && std::strcmp(e.pix_pass, "FFX_FSR4_PASS_0") == 0) {
            if (!mkPipe(e.dxbc, e.dxbc_size, RoleLayout::Pre, &prePipes_[0]))
                return false;
            passPipes_[i] = prePipes_[0];
            havePre = true;
            continue;
        }
        if (e.pix_pass && std::strcmp(e.pix_pass, "FFX_FSR4_PASS_26") == 0) {
            if (!mkPipe(e.dxbc, e.dxbc_size, RoleLayout::Post, &postPipes_[0]))
                return false;
            passPipes_[i] = postPipes_[0];
            havePost = true;
            continue;
        }
        RoleLayout role = RoleLayout::Middle;
        if (e.root == FSR411_ROOT_PRE)
            role = RoleLayout::Pre;
        else if (e.root == FSR411_ROOT_POST)
            role = RoleLayout::Post;
        if (!mkPipe(e.dxbc, e.dxbc_size, role, &passPipes_[i]))
            return false;
    }
    // The 2160/4320 Full tables (27 rows) omit the AE row; DX always
    // creates its AE PSO from the embedded kAeDxbc, so fall back to that.
    if (!haveAe) {
        if (!mkPipe(kAeDxbc, kAeDxbcSize, RoleLayout::Ae, &aePipe_))
            return false;
        haveAe = true;
    }
    if (!haveAe || !havePre || !havePost)
        return Fail("vk_provider: active pass table missing AE/PRE/POST");

    preEntry_ = FindEntry(activeTable_, activeCount_, "FFX_FSR4_PASS_0");
    postEntry_ = FindEntry(activeTable_, activeCount_, "FFX_FSR4_PASS_26");
    if (!preEntry_ || !postEntry_)
        return Fail("vk_provider: PRE/POST pass entries missing");

    // ---- Runtime latch defaults ----
    frameSeq_ = 0;
    stateInitialized_ = false;
    lastReset_ = false;
    skipCount_ = 0;
    colorspace_ = 0;
    reuseMode_ = false;
    reuseCount_ = 0;
    checkerMode_ = false;
    checkerActive_ = false;
    checkerAdapt_ = false;
    checkerAdaptLog_ = false;
    checkerAdaptThr_ = 0.0125f;
    checkerFeather_ = 0;
    checkerParity_ = 0;
    checkerFrame_ = 0;
    checkerFrames_ = 0;
    checkerFullCount_ = 0;
    neuralGridMode_ = 0;
    ghostGuardMode_ = 0;
    gridActive_ = false;
    gridW_ = gridH_ = steerW_ = steerH_ = 0;
    liteOutW_ = cfg_.maxUpscaleW;
    liteOutH_ = cfg_.maxUpscaleH;
    drsOutW_ = cfg_.maxUpscaleW;
    drsOutH_ = cfg_.maxUpscaleH;
    upOutW_ = cfg_.maxUpscaleW;
    upOutH_ = cfg_.maxUpscaleH;
    expoMirrorFmt_ = VK_FORMAT_UNDEFINED;
    expoMirrorCur_ = 0;
    expoMirrorValid_ = false;
#if FSR411_LITE_1080 && FSR411_CHECKER
    guardHave_ = false;
#endif
#if FSR411_LITE_1080 && FSR411_VEGA_FAST
    gridShellsBuilt_ = false;
#endif
    return true;
}

VkPipeline VkProvider::EnsurePrePipe(int cs, std::string* err)
{
    if (cs < 0 || cs > 3) {
        SetErr(err, "vk_provider: PRE colorspace out of range");
        return VK_NULL_HANDLE;
    }
    if (prePipes_[cs] != VK_NULL_HANDLE)
        return prePipes_[cs];
    if (cs == 0 || !preEntry_ || !preEntry_->dxbc) {
        SetErr(err, "vk_provider: PRE pipeline entry missing");
        return VK_NULL_HANDLE;
    }
    const fsr411_prepost_blob* pb =
        ::fsr411_prepost_variant(preEntry_->dxbc, static_cast<unsigned>(cs));
    if (!pb || !pb->dxbc || pb->size <= 4u) {
        if (err)
            *err = "vk_provider: missing PRE colorspace variant " + std::to_string(cs);
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(pb->dxbc), pb->size,
                           RoleLayout::Pre, &pipe, err))
        return VK_NULL_HANDLE;
    prePipes_[cs] = pipe;
    return pipe;
}

VkPipeline VkProvider::EnsurePostPipe(int cs, std::string* err)
{
    if (cs < 0 || cs > 3) {
        SetErr(err, "vk_provider: POST colorspace out of range");
        return VK_NULL_HANDLE;
    }
    if (postPipes_[cs] != VK_NULL_HANDLE)
        return postPipes_[cs];
    if (cs == 0 || !postEntry_ || !postEntry_->dxbc) {
        SetErr(err, "vk_provider: POST pipeline entry missing");
        return VK_NULL_HANDLE;
    }
    const fsr411_prepost_blob* pb =
        ::fsr411_prepost_variant(postEntry_->dxbc, static_cast<unsigned>(cs));
    if (!pb || !pb->dxbc || pb->size <= 4u) {
        if (err)
            *err = "vk_provider: missing POST colorspace variant " + std::to_string(cs);
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(pb->dxbc), pb->size,
                           RoleLayout::Post, &pipe, err))
        return VK_NULL_HANDLE;
    postPipes_[cs] = pipe;
    return pipe;
}

VkPipeline VkProvider::EnsureCasPipe(int cs, bool ae, std::string* err)
{
    if (cs < 0 || cs > 3) {
        SetErr(err, "vk_provider: CAS colorspace out of range");
        return VK_NULL_HANDLE;
    }
    if (ae) {
        if (cs > 1) {
            SetErr(err, "vk_provider: CAS AE variant out of range");
            return VK_NULL_HANDLE;
        }
        if (casAePipes_[cs] != VK_NULL_HANDLE)
            return casAePipes_[cs];
        const fsr411_cas_blob& bl = ::fsr411_cas_variant_by_ae[cs];
        if (!bl.dxbc || bl.size <= 4u) {
            SetErr(err, "vk_provider: missing CAS AE variant");
            return VK_NULL_HANDLE;
        }
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(bl.dxbc), bl.size,
                               RoleLayout::Cas, &pipe, err))
            return VK_NULL_HANDLE;
        casAePipes_[cs] = pipe;
        return pipe;
    }
    if (cs < 1) {
        SetErr(err, "vk_provider: CAS colorspace variant out of range");
        return VK_NULL_HANDLE;
    }
    if (casCsPipes_[cs] != VK_NULL_HANDLE)
        return casCsPipes_[cs];
    const fsr411_cas_blob& bl = ::fsr411_cas_variant_by_cs[cs];
    if (!bl.dxbc || bl.size <= 4u) {
        if (err)
            *err = "vk_provider: missing CAS colorspace variant " + std::to_string(cs);
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(bl.dxbc), bl.size,
                           RoleLayout::Cas, &pipe, err))
        return VK_NULL_HANDLE;
    casCsPipes_[cs] = pipe;
    return pipe;
}

#if FSR411_LITE_1080
VkPipeline VkProvider::EnsureReusePipe(int cs, std::string* err)
{
    if (cs < 0 || cs > 3) {
        SetErr(err, "vk_provider: reuse colorspace out of range");
        return VK_NULL_HANDLE;
    }
    if (reusePipes_[cs] != VK_NULL_HANDLE)
        return reusePipes_[cs];
    const fsr411_reuse_blob& bl = ::fsr411_reuse_blobs[cs];
    if (!bl.dxbc || bl.size <= 4u) {
        if (err)
            *err = "vk_provider: missing reuse blob " + std::to_string(cs);
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(bl.dxbc), bl.size,
                           RoleLayout::Reuse, &pipe, err))
        return VK_NULL_HANDLE;
    reusePipes_[cs] = pipe;
    return pipe;
}
#endif

#if FSR411_LITE_1080 && FSR411_CHECKER
VkPipeline VkProvider::EnsureCheckerPassPipe(int idx, int parity, std::string* err)
{
#if FSR411_VEGA_FAST
    const fsr411_checker_blob* passBlobs[5] = {
        ::fsr411_checker_pass1, ::fsr411_checker_pass2, ::fsr411_checker_pass3a,
        ::fsr411_checker_pass3b, ::fsr411_checker_posta,
    };
    const RoleLayout passRoles[5] = {
        RoleLayout::Middle, RoleLayout::Middle, RoleLayout::Middle,
        RoleLayout::Middle, RoleLayout::Post,
    };
    const int passCount = 5;
#else
    const fsr411_checker_blob* passBlobs[3] = {
        ::fsr411_checker_pass1, ::fsr411_checker_pass2, ::fsr411_checker_pass3,
    };
    const RoleLayout passRoles[3] = {
        RoleLayout::Middle, RoleLayout::Middle, RoleLayout::Middle,
    };
    const int passCount = 3;
#endif
    if (idx < 0 || idx >= passCount || parity < 0 || parity > 1) {
        SetErr(err, "vk_provider: checker pass index out of range");
        return VK_NULL_HANDLE;
    }
    if (checkerPassPipes_[idx][parity] != VK_NULL_HANDLE)
        return checkerPassPipes_[idx][parity];
    const fsr411_checker_blob& bl = passBlobs[idx][parity];
    if (!bl.dxbc || bl.size <= 4u) {
        SetErr(err, "vk_provider: missing checker pass blob");
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(bl.dxbc), bl.size,
                           passRoles[idx], &pipe, err))
        return VK_NULL_HANDLE;
    checkerPassPipes_[idx][parity] = pipe;
    return pipe;
}

VkPipeline VkProvider::EnsureCheckerPostPipe(int cs, int parity, std::string* err)
{
    if (cs < 0 || cs > 3 || parity < 0 || parity > 1) {
        SetErr(err, "vk_provider: checker POST index out of range");
        return VK_NULL_HANDLE;
    }
    if (checkerPostPipes_[cs][parity] != VK_NULL_HANDLE)
        return checkerPostPipes_[cs][parity];
#if FSR411_VEGA_FAST
    const fsr411_checker_blob& pb = ::fsr411_checker_postb_blobs[cs][parity];
#else
    const fsr411_checker_blob& pb = ::fsr411_checker_post_blobs[cs][parity];
#endif
    if (!pb.dxbc || pb.size <= 4u) {
        SetErr(err, "vk_provider: missing checker POST blob");
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(pb.dxbc), pb.size,
                           RoleLayout::Post, &pipe, err))
        return VK_NULL_HANDLE;
    checkerPostPipes_[cs][parity] = pipe;
    return pipe;
}

VkPipeline VkProvider::EnsureCheckerWarpPipe(int cs, int parity, int seam, std::string* err)
{
    if (cs < 0 || cs > 3 || parity < 0 || parity > 1 || seam < 0 || seam > 3) {
        SetErr(err, "vk_provider: checker warp index out of range");
        return VK_NULL_HANDLE;
    }
    if (checkerWarpPipes_[cs][parity][seam] != VK_NULL_HANDLE)
        return checkerWarpPipes_[cs][parity][seam];
    const fsr411_checker_blob& wb = ::fsr411_checker_warp_blobs[cs][parity][seam];
    if (!wb.dxbc || wb.size <= 4u) {
        SetErr(err, "vk_provider: missing checker warp blob");
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(wb.dxbc), wb.size,
                           RoleLayout::Reuse, &pipe, err))
        return VK_NULL_HANDLE;
    checkerWarpPipes_[cs][parity][seam] = pipe;
    return pipe;
}

VkPipeline VkProvider::EnsureGuardPipe(std::string* err)
{
    if (guardPipe_ != VK_NULL_HANDLE)
        return guardPipe_;
    if (!::fsr411_checker_guard.dxbc || ::fsr411_checker_guard.size <= 4u) {
        SetErr(err, "vk_provider: missing checker guard blob");
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(::fsr411_checker_guard.dxbc),
                           ::fsr411_checker_guard.size, RoleLayout::CheckerGuard, &pipe, err))
        return VK_NULL_HANDLE;
    guardPipe_ = pipe;
    return pipe;
}
#endif

#if FSR411_LITE_1080 && FSR411_VEGA_FAST
VkPipeline VkProvider::EnsureGridPrePipe(int cs, std::string* err)
{
    if (cs < 0 || cs > 3) {
        SetErr(err, "vk_provider: grid PRE colorspace out of range");
        return VK_NULL_HANDLE;
    }
    if (gridPrePipes_[cs] != VK_NULL_HANDLE)
        return gridPrePipes_[cs];
    const int kIdx = (imgClass_ == policy::ImgClass::C4320) ? 2
                   : (imgClass_ == policy::ImgClass::C2160) ? 1 : 0;
    const fsr411_grid_blob& bl = ::fsr411_grid_pre_blobs[kIdx][cs];
    if (!bl.dxbc || bl.size <= 4u) {
        SetErr(err, "vk_provider: missing grid PRE blob");
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(bl.dxbc), bl.size,
                           RoleLayout::Pre, &pipe, err))
        return VK_NULL_HANDLE;
    gridPrePipes_[cs] = pipe;
    return pipe;
}

VkPipeline VkProvider::EnsureGridPostAPipe(std::string* err)
{
    if (gridPostAPipe_ != VK_NULL_HANDLE)
        return gridPostAPipe_;
    const int kIdx = (imgClass_ == policy::ImgClass::C4320) ? 2
                   : (imgClass_ == policy::ImgClass::C2160) ? 1 : 0;
    const fsr411_grid_blob& bl = ::fsr411_grid_posta_blobs[kIdx];
    if (!bl.dxbc || bl.size <= 4u) {
        SetErr(err, "vk_provider: missing grid POST_A blob");
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(bl.dxbc), bl.size,
                           RoleLayout::PostAGrid, &pipe, err))
        return VK_NULL_HANDLE;
    gridPostAPipe_ = pipe;
    return pipe;
}

VkPipeline VkProvider::EnsureGridPostBPipe(int cs, bool gg, std::string* err)
{
    if (cs < 0 || cs > 3) {
        SetErr(err, "vk_provider: grid POST_B colorspace out of range");
        return VK_NULL_HANDLE;
    }
    if (gg) {
        if (gridPostBGgPipes_[cs] != VK_NULL_HANDLE)
            return gridPostBGgPipes_[cs];
        const fsr411_grid_blob& bl = ::fsr411_grid_postb_gg_blobs[cs];
        if (!bl.dxbc || bl.size <= 4u) {
            SetErr(err, "vk_provider: missing grid POST_B ghost-guard blob");
            return VK_NULL_HANDLE;
        }
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(bl.dxbc), bl.size,
                               RoleLayout::PostBGrid, &pipe, err))
            return VK_NULL_HANDLE;
        gridPostBGgPipes_[cs] = pipe;
        return pipe;
    }
    if (gridPostBPipes_[cs] != VK_NULL_HANDLE)
        return gridPostBPipes_[cs];
    const fsr411_grid_blob& bl = ::fsr411_grid_postb_blobs[cs];
    if (!bl.dxbc || bl.size <= 4u) {
        SetErr(err, "vk_provider: missing grid POST_B blob");
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!CreateComputePipe(reinterpret_cast<const uint8_t*>(bl.dxbc), bl.size,
                           RoleLayout::PostBGrid, &pipe, err))
        return VK_NULL_HANDLE;
    gridPostBPipes_[cs] = pipe;
    return pipe;
}
#endif

void VkProvider::Destroy()
{
    if (vk_.device != VK_NULL_HANDLE) {
        auto destroyPipe = [&](VkPipeline& p) {
            if (p != VK_NULL_HANDLE && vk_.DestroyPipeline)
                vk_.DestroyPipeline(vk_.device, p, nullptr);
            p = VK_NULL_HANDLE;
        };
        for (int i = 0; i < kMaxPasses; ++i) {
            // PASS_0 / PASS_26 entries alias prePipes_[0] / postPipes_[0];
            // destroy those once below to avoid a double vkDestroyPipeline.
            if (passPipes_[i] != VK_NULL_HANDLE && passPipes_[i] != prePipes_[0] &&
                passPipes_[i] != postPipes_[0]) {
                destroyPipe(passPipes_[i]);
            }
            passPipes_[i] = VK_NULL_HANDLE;
        }
        for (int i = 0; i < 4; ++i)
            destroyPipe(prePipes_[i]);
        for (int i = 0; i < 4; ++i)
            destroyPipe(postPipes_[i]);
        destroyPipe(aePipe_);
        for (int i = 0; i < 2; ++i)
            destroyPipe(casAePipes_[i]);
        for (int i = 0; i < 4; ++i)
            destroyPipe(casCsPipes_[i]);
#if FSR411_LITE_1080
        for (int i = 0; i < 4; ++i)
            destroyPipe(reusePipes_[i]);
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER
        for (int i = 0; i < 5; ++i)
            for (int p = 0; p < 2; ++p)
                destroyPipe(checkerPassPipes_[i][p]);
        for (int cs = 0; cs < 4; ++cs)
            for (int p = 0; p < 2; ++p) {
                destroyPipe(checkerPostPipes_[cs][p]);
                for (int s = 0; s < 4; ++s)
                    destroyPipe(checkerWarpPipes_[cs][p][s]);
            }
        destroyPipe(guardPipe_);
#endif
#if FSR411_LITE_1080 && FSR411_VEGA_FAST
        for (int i = 0; i < 4; ++i)
            destroyPipe(gridPrePipes_[i]);
        destroyPipe(gridPostAPipe_);
        for (int i = 0; i < 4; ++i) {
            destroyPipe(gridPostBPipes_[i]);
            destroyPipe(gridPostBGgPipes_[i]);
        }
#endif
        if (sampler_ != VK_NULL_HANDLE && vk_.DestroySampler)
            vk_.DestroySampler(vk_.device, sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
    }

    ring_.Destroy(vk_);
    DestroyBuffer(vk_, &uboRing_);
    DestroyBuffer(vk_, &scratchBuf_);
    for (int i = 0; i < kMaxWeightSlots; ++i) {
        DestroyBuffer(vk_, &weightBufs_[i]);
        DestroyBuffer(vk_, &weightStageBufs_[i]);
    }
    DestroyImage2D(vk_, &histTex_);
    DestroyImage2D(vk_, &hist2Tex_);
    DestroyImage2D(vk_, &recTex_);
    DestroyImage2D(vk_, &rec2Tex_);
    DestroyImage2D(vk_, &reprojTex_);
    DestroyImage2D(vk_, &casTemp_);
    DestroyImage2D(vk_, &expoOnesTex_);
    DestroyImage2D(vk_, &aeAtomic_);
    DestroyImage2D(vk_, &aeMip5_);
    DestroyImage2D(vk_, &aeTex_);
    DestroyImage2D(vk_, &expoMirror_[0]);
    DestroyImage2D(vk_, &expoMirror_[1]);
    for (int i = 0; i < 3; ++i)
        DestroyBuffer(vk_, &dbgPlaneBuf_[i]);
    dbgPlaneEnabled_ = false;
    for (int i = 0; i < 16; ++i)
        DestroyBuffer(vk_, &dbgStageBuf_[i]);
    dbgStageEnabled_ = false;
#if FSR411_LITE_1080 && FSR411_VEGA_FAST
    DestroyImage2D(vk_, &steerTex_);
    DestroyImage2D(vk_, &recGridTex_);
    DestroyImage2D(vk_, &recGrid2Tex_);
    DestroyImage2D(vk_, &gridHistTex_);
    DestroyImage2D(vk_, &gridHist2Tex_);
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER
    DestroyBuffer(vk_, &guardOut_);
    for (uint32_t s = 0; s < kRingSlots; ++s)
        DestroyBuffer(vk_, &guardRb_[s]);
#endif

    vk_ = VkFuncs{};
    cfg_ = VkProviderConfig{};
    imgClass_ = policy::ImgClass::C1080;
    scratchSize_ = 0;
    isDrs_ = false;
    isUltraPerformance_ = false;
    activeTable_ = nullptr;
    activeCount_ = 0;
    preEntry_ = nullptr;
    postEntry_ = nullptr;
    weightSlotCount_ = 0;
    activeWeightSlot_ = 0;
    weightsUploaded_ = false;
    uboSlotStride_ = 0;
    for (uint32_t i = 0; i < kRingSlots; ++i)
        uboSlots_[i] = UboSlot{};
    expoMirrorFmt_ = VK_FORMAT_UNDEFINED;
    expoMirrorCur_ = 0;
    expoMirrorValid_ = false;
    frameSeq_ = 0;
    stateInitialized_ = false;
    lastReset_ = false;
    skipCount_ = 0;
    colorspace_ = 0;
    reuseMode_ = false;
    reuseCount_ = 0;
    checkerMode_ = false;
    checkerActive_ = false;
    checkerAdapt_ = false;
    checkerAdaptLog_ = false;
    checkerAdaptThr_ = 0.0125f;
    checkerFeather_ = 0;
    checkerParity_ = 0;
    checkerFrame_ = 0;
    checkerFrames_ = 0;
    checkerFullCount_ = 0;
    neuralGridMode_ = 0;
    ghostGuardMode_ = 0;
    gridActive_ = false;
    gridW_ = gridH_ = steerW_ = steerH_ = 0;
    liteOutW_ = liteOutH_ = drsOutW_ = drsOutH_ = upOutW_ = upOutH_ = 0;
#if FSR411_LITE_1080 && FSR411_CHECKER
    guardHave_ = false;
#endif
#if FSR411_LITE_1080 && FSR411_VEGA_FAST
    gridShellsBuilt_ = false;
#endif
}

}  // namespace fsr411::vk
