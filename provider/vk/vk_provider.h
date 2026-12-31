// SPDX-License-Identifier: MIT
// Per-context Vulkan FFX FSR 4.1.1 / 4.1.2 provider: persistent compute
// pipelines, 6-slot descriptor/UBO ring, internal device-local resources, and
// per-frame command recording for the full pass graph.
#ifndef FSR411_VK_PROVIDER_H
#define FSR411_VK_PROVIDER_H

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "vk_descriptors.h"
#include "vk_formats.h"
#include "vk_loader.h"

#include "../common/frame_policy.h"

#ifndef FSR411_LITE_1080
#define FSR411_LITE_1080 0
#endif
#ifndef FSR411_VEGA_FAST
#define FSR411_VEGA_FAST 0
#endif
#ifndef FSR411_NEURAL_GRID
#define FSR411_NEURAL_GRID 0
#endif
#ifndef FSR411_CHECKER
#define FSR411_CHECKER 0
#endif

struct fsr411_pass_entry;

namespace fsr411::vk {

struct VkProviderConfig {
    uint32_t maxRenderW = 1280;
    uint32_t maxRenderH = 720;
    uint32_t maxUpscaleW = 1920;
    uint32_t maxUpscaleH = 1080;
    bool isDrs = false;
    bool isUltraPerformance = false;
    bool autoExposure = false;
    bool depthInverted = true;
    bool enableMvjc = false;
};

struct VkExternalImage {
    VkImage image = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t ffxFormat = 0;
    uint32_t ffxUsage = 0;
    uint32_t ffxState = 0;
};

struct VkFrameDispatch {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkExternalImage color;
    VkExternalImage depth;
    VkExternalImage mv;
    VkExternalImage output;
    VkExternalImage exposure; // optional: image == VK_NULL_HANDLE when absent
    uint32_t renderW = 0, renderH = 0;
    uint32_t upscaleW = 0, upscaleH = 0;
    float jx = 0.0f, jy = 0.0f;
    float mvx = 1.0f, mvy = 1.0f;
    float mvjcx = 0.0f, mvjcy = 0.0f;
    bool reset = false;
    float preExposure = 1.0f;
    float prevPreExposure = 1.0f;
    bool autoExposure = false;
    bool sharpen = false;
    float sharpness = 0.0f;
    int colorspace = 0;  // 0=LINEAR, 1=NON_LINEAR, 2=SRGB, 3=PQ
};

class VkProvider {
public:
    VkProvider() = default;
    ~VkProvider();
    VkProvider(const VkProvider&) = delete;
    VkProvider& operator=(const VkProvider&) = delete;

    bool Init(VkDevice device, VkPhysicalDevice physDevice, PFN_vkGetDeviceProcAddr gdpa,
              const VkProviderConfig& cfg,
              const uint8_t* t18Bytes, size_t t18Size,
              const uint8_t* const* t18Slots, int t18SlotCount,
              std::string* err);
    void Destroy();

    bool RecordFrameDispatch(const VkFrameDispatch& d, std::string* err);
    // Debug readback of internal planes (0=reproj, 1=history, 2=recurrent);
    // copies are recorded at the end of each frame when ORACLE_DUMPPLANE is set.
    bool DebugSavePlane(int which, const char* path);
    // Debug readback of scratch-arena snapshots after PRE / middle passes / POST
    // (idx 0 = post-PRE, 1..8 = post pass num, 9 = post POST_A, 10 = post POST_B);
    // copies are recorded during the frame when ORACLE_DUMPSTAGE is set.
    bool DebugSaveStage(int idx, const char* path);
    // Record a scratch-arena snapshot copy (called after PRE / middle / POST).
    void RecordDebugStageCopy(VkCommandBuffer cmd, int idx);

    fsr411::policy::ImgClass img_class() const { return imgClass_; }
    uint64_t scratch_size() const { return scratchSize_; }
    bool is_drs() const { return isDrs_; }
    bool is_ultra_performance() const { return isUltraPerformance_; }
    int weight_slot_count() const { return weightSlotCount_; }
    int active_weight_slot() const { return activeWeightSlot_; }
    const VkFuncs& funcs() const { return vk_; }

private:
    static constexpr int kMaxPasses = 32;
    static constexpr int kMaxWeightSlots = 16;
    static constexpr uint32_t kRingSlots = DescriptorRing::kRingSlots;

    static constexpr VkDeviceSize kMlsrUboSize = 256;
    static constexpr VkDeviceSize kTensorUboSize = 512;
    static constexpr VkDeviceSize kAeUboSize = 64;
    static constexpr VkDeviceSize kCasUboSize = 64;

    struct UboSlot {
        VkDeviceSize mlsrPre = 0;
        VkDeviceSize mlsrPost = 0;
        VkDeviceSize tensor = 0;
        VkDeviceSize ae = 0;
        VkDeviceSize cas = 0;
    };

    bool CreateComputePipe(const uint8_t* spv, uint32_t spvSize, RoleLayout role,
                           VkPipeline* out, std::string* err);
    bool ResolvePassDispatch(int passNum, const fsr411_pass_entry& e,
                             uint32_t dx[3], std::string* err) const;
    VkDeviceSize AlignUbo(VkDeviceSize sz, VkDeviceSize align) const;
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    bool EnsureGridShells(VkCommandBuffer cmd, std::string* err);
#endif
    VkPipeline EnsurePrePipe(int cs, std::string* err);
    VkPipeline EnsurePostPipe(int cs, std::string* err);
    VkPipeline EnsureCasPipe(int cs, bool ae, std::string* err);
#if FSR411_LITE_1080
    VkPipeline EnsureReusePipe(int cs, std::string* err);
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER
    VkPipeline EnsureCheckerPassPipe(int idx, int parity, std::string* err);
    VkPipeline EnsureCheckerPostPipe(int cs, int parity, std::string* err);
    VkPipeline EnsureCheckerWarpPipe(int cs, int parity, int seam, std::string* err);
    VkPipeline EnsureGuardPipe(std::string* err);
#endif
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    VkPipeline EnsureGridPrePipe(int cs, std::string* err);
    VkPipeline EnsureGridPostAPipe(std::string* err);
    VkPipeline EnsureGridPostBPipe(int cs, bool gg, bool lap5, std::string* err);
#endif

    VkProviderConfig cfg_;
    VkFuncs vk_;
    DescriptorRing ring_;
    VkSampler sampler_ = VK_NULL_HANDLE;

    fsr411::policy::ImgClass imgClass_ = fsr411::policy::ImgClass::C1080;
    uint64_t scratchSize_ = 0;
    bool isDrs_ = false;
    bool isUltraPerformance_ = false;
    const fsr411_pass_entry* activeTable_ = nullptr;
    int activeCount_ = 0;
    const fsr411_pass_entry* preEntry_ = nullptr;
    const fsr411_pass_entry* postEntry_ = nullptr;

    // Compute pipelines: the core linear pass table (AE/PRE/POST/middle) is
    // eager at Init; optional and secondary variants are created lazily on
    // first use.
    VkPipeline passPipes_[kMaxPasses] = {};
    VkPipeline prePipes_[4] = {};
    VkPipeline postPipes_[4] = {};
    VkPipeline aePipe_ = VK_NULL_HANDLE;
    VkPipeline casAePipes_[2] = {};
    VkPipeline casCsPipes_[4] = {};
#if FSR411_LITE_1080
    VkPipeline reusePipes_[4] = {};
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER
    VkPipeline checkerPassPipes_[5][2] = {};
    VkPipeline checkerPostPipes_[4][2] = {};
    VkPipeline checkerWarpPipes_[4][2][4] = {};
    VkPipeline guardPipe_ = VK_NULL_HANDLE;
#endif
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    VkPipeline gridPrePipes_[4] = {};
    VkPipeline gridPostAPipe_ = VK_NULL_HANDLE;
    VkPipeline gridPostBPipes_[4] = {};
    VkPipeline gridPostBGgPipes_[4] = {};
    VkPipeline gridPostBLap5Pipes_[4] = {};
    VkPipeline gridPostBGgLap5Pipes_[4] = {};
#endif

    // Weight tables: device-local slots + host-visible staging prefilled at Init.
    VkBuf weightBufs_[kMaxWeightSlots] = {};
    VkBuf weightStageBufs_[kMaxWeightSlots] = {};
    int weightSlotCount_ = 0;
    int activeWeightSlot_ = 0;
    bool weightsUploaded_ = false;

    // 6-slot ringed UBO buffer.
    VkBuf uboRing_;
    UboSlot uboSlots_[kRingSlots] = {};
    VkDeviceSize uboSlotStride_ = 0;

    // Device-local scratch arena.
    VkBuf scratchBuf_;

    // Internal persistent images (layout-tracked).
    VkImg histTex_;
    VkImg hist2Tex_;
    VkImg recTex_;
    VkImg rec2Tex_;
    VkImg reprojTex_;
    bool dbgPlaneEnabled_ = false;
    VkBuf dbgPlaneBuf_[3];
    bool dbgStageEnabled_ = false;
    VkBuf dbgStageBuf_[16];
    VkImg casTemp_;
    VkImg expoOnesTex_;
    VkImg aeAtomic_;
    VkImg aeMip5_;
    VkImg aeTex_;

    // Lazily created 2x1 caller-exposure mirror ([0,0]=current, [1,0]=previous).
    VkImg expoMirror_[2];
    VkFormat expoMirrorFmt_ = VK_FORMAT_UNDEFINED;
    int expoMirrorCur_ = 0;
    bool expoMirrorValid_ = false;

#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    VkImg steerTex_;
    VkImg recGridTex_;
    VkImg recGrid2Tex_;
    VkImg gridHistTex_;
    VkImg gridHist2Tex_;
    bool gridShellsBuilt_ = false;
#endif

#if FSR411_LITE_1080 && FSR411_CHECKER
    VkBuf guardOut_;
    VkBuf guardRb_[kRingSlots];
    bool guardHave_ = false;
#endif

    // Frame/latch state.
    uint32_t frameSeq_ = 0;
    bool stateInitialized_ = false;
    bool lastReset_ = false;
    uint32_t skipCount_ = 0;

    int colorspace_ = 0;
    bool reuseMode_ = false;
    uint32_t reuseCount_ = 0;
    bool checkerMode_ = false;
    bool checkerActive_ = false;
    bool checkerAdapt_ = false;
    bool checkerAdaptLog_ = false;
    float checkerAdaptThr_ = 0.0125f;
    uint32_t checkerFeather_ = 0;
    uint32_t checkerParity_ = 0;
    uint32_t checkerFrame_ = 0;
    uint32_t checkerFrames_ = 0;
    uint32_t checkerFullCount_ = 0;
    int neuralGridMode_ = 0;
    int ghostGuardMode_ = 0;
    int histFilterMode_ = 0;
    bool gridActive_ = false;
    uint32_t gridW_ = 0, gridH_ = 0, steerW_ = 0, steerH_ = 0;

    uint32_t liteOutW_ = 0, liteOutH_ = 0;
    uint32_t drsOutW_ = 0, drsOutH_ = 0;
    uint32_t upOutW_ = 0, upOutH_ = 0;
};

}  // namespace fsr411::vk

#endif  // FSR411_VK_PROVIDER_H
