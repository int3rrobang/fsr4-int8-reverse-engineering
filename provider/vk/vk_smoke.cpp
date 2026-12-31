// SPDX-License-Identifier: MIT
// CPU-only smoke test for the FSR 4.1.x Vulkan FFX provider DLL.
//
// Loads the built provider DLL, verifies the five FFX exports by name and
// ordinal (@1..@5) plus the optional OptiPluginInit @6, exercises every
// context-less ffxQuery path (including effect filtering for GET_VERSIONS,
// the GPU memory estimate and the resource-requirements fix), and checks the
// fail-closed ffxCreateContext error paths. No GPU or Vulkan device is
// required and the executable links no Vulkan loader (zero vulkan-1.lib).
//
// The FFX ABI structures are mirrored locally instead of including
// ffx_api.h: the SDK header decorates the provider entry points with
// __declspec(dllexport), which a consumer executable must not re-export.

#include <windows.h>

#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>

namespace {

typedef void* ffxContext;
typedef uint32_t ffxReturnCode_t;

struct FfxApiHeader {
    uint64_t type;
    FfxApiHeader* pNext;
};
typedef FfxApiHeader FfxCreateContextDescHeader;
typedef FfxApiHeader FfxQueryDescHeader;

// FfxApiReturnCodes values (ffx_api.h, SDK 2.0 and 2.4).
enum FfxReturnCodes {
    FFX_API_RETURN_OK = 0,
    FFX_API_RETURN_ERROR = 1,
    FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE = 2,
    FFX_API_RETURN_ERROR_RUNTIME_ERROR = 3,
    FFX_API_RETURN_NO_PROVIDER = 4,
    FFX_API_RETURN_ERROR_MEMORY = 5,
    FFX_API_RETURN_ERROR_PARAMETER = 6,
    FFX_API_RETURN_PROVIDER_NO_SUPPORT_NEW_DESCTYPE = 7
};

// Descriptor / query type IDs (ffx_api.h, ffx_upscale.h, ffx_api_vk_compat.h).
constexpr uint64_t kQueryDescTypeGetVersions = 4ull;
constexpr uint64_t kDescTypeOverrideVersion = 5ull;
constexpr uint64_t kCreateDescTypeUpscale = 0x00010000ull;
constexpr uint64_t kCreateDescTypeBackendVk = 0x01000003ull;  // FFX_API_MAKE_BACKEND_SUB_ID(VK, 0x03)
constexpr uint64_t kQueryDescTypeUpscaleRatio = 0x00010002ull;
constexpr uint64_t kQueryDescTypeUpscaleRenderRes = 0x00010003ull;
constexpr uint64_t kQueryDescTypeUpscaleJitterPhaseCount = 0x00010004ull;
constexpr uint64_t kQueryDescTypeUpscaleJitterOffset = 0x00010005ull;
constexpr uint64_t kQueryDescTypeUpscaleGpuMemUsageV2 = 0x00010009ull;
constexpr uint64_t kQueryDescTypeUpscaleResourceRequirements = 0x0001000aull;

constexpr uint32_t kQualityNativeAA = 0;
constexpr uint32_t kQualityQuality = 1;
constexpr uint32_t kQualityBalanced = 2;
constexpr uint32_t kQualityPerformance = 3;
constexpr uint32_t kQualityUltraPerformance = 4;

constexpr uint32_t kCreateFlagDisplayResolutionMotionVectors = 1u << 1;

// Provider version id tag: 0xF5A5CA1E in the upper 32 bits.
constexpr uint64_t kProviderVersionTag = 0xF5A5CA1Eull;

struct FfxApiDimensions2D {
    uint32_t width;
    uint32_t height;
};

struct FfxApiEffectMemoryUsage {
    uint64_t totalUsageInBytes;
    uint64_t aliasableUsageInBytes;
};

typedef void (*FfxApiMessage)(uint32_t type, const wchar_t* message);

struct FfxAllocationCallbacks {
    void* pUserData;
    void* alloc;
    void* dealloc;
};

struct FfxCreateContextDescUpscale {
    FfxCreateContextDescHeader header;
    uint32_t flags;
    FfxApiDimensions2D maxRenderSize;
    FfxApiDimensions2D maxUpscaleSize;
    FfxApiMessage fpMessage;
};

struct FfxVkDeviceContext {
    void* vkDevice;
    void* vkPhysicalDevice;
    void* vkDeviceProcAddr;
};

struct FfxCreateBackendVKDesc {
    FfxCreateContextDescHeader header;
    FfxVkDeviceContext deviceContext;
};

struct FfxOverrideVersion {
    FfxApiHeader header;
    uint64_t versionId;
};

struct FfxQueryDescGetVersions {
    FfxQueryDescHeader header;
    uint64_t createDescType;
    void* device;
    uint64_t* outputCount;
    uint64_t* versionIds;
    const char** versionNames;
};

struct FfxQueryDescUpscaleRatio {
    FfxQueryDescHeader header;
    uint32_t qualityMode;
    float* pOutUpscaleRatio;
};

struct FfxQueryDescUpscaleRenderResolution {
    FfxQueryDescHeader header;
    uint32_t displayWidth;
    uint32_t displayHeight;
    uint32_t qualityMode;
    uint32_t* pOutRenderWidth;
    uint32_t* pOutRenderHeight;
};

struct FfxQueryDescUpscaleJitterPhaseCount {
    FfxQueryDescHeader header;
    uint32_t renderWidth;
    uint32_t displayWidth;
    int32_t* pOutPhaseCount;
};

struct FfxQueryDescUpscaleJitterOffset {
    FfxQueryDescHeader header;
    int32_t index;
    int32_t phaseCount;
    float* pOutX;
    float* pOutY;
};

struct FfxQueryDescUpscaleGpuMemoryUsageV2 {
    FfxQueryDescHeader header;
    void* device;
    FfxApiDimensions2D maxRenderSize;
    FfxApiDimensions2D maxUpscaleSize;
    uint32_t flags;
    FfxApiEffectMemoryUsage* gpuMemoryUsageUpscaler;
};

struct FfxQueryDescUpscaleResourceRequirements {
    FfxQueryDescHeader header;
    uint64_t required_resources;
    uint64_t optional_resources;
};

typedef ffxReturnCode_t (*PfnFfxQuery)(ffxContext* context, FfxQueryDescHeader* desc);
typedef ffxReturnCode_t (*PfnFfxCreateContext)(ffxContext* context,
                                               FfxCreateContextDescHeader* desc,
                                               const FfxAllocationCallbacks* memCb);

struct SmokeReporter {
    int failures = 0;

    void check(bool ok, const char* fmt, ...) {
        char msg[512];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(msg, sizeof(msg), fmt, ap);
        va_end(ap);
        std::printf("[%s] %s\n", ok ? "ok" : "FAIL", msg);
        if (!ok) ++failures;
    }
};

bool ContainsVk(const char* s) {
    if (!s) return false;
    for (const char* p = s; *p; ++p) {
        if (std::tolower(static_cast<unsigned char>(p[0])) == 'v' &&
            std::tolower(static_cast<unsigned char>(p[1])) == 'k')
            return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    const char* dllPath = (argc > 1) ? argv[1] : "amd_fidelityfx_upscaler_vk.dll";
    HMODULE h = LoadLibraryA(dllPath);
    if (!h) {
        std::printf("[fatal] LoadLibrary %s failed (%lu)\n", dllPath, GetLastError());
        return 2;
    }
    std::printf("[ok] loaded %s\n", dllPath);

    SmokeReporter rep;

    // 1. FFX exports by name and by ordinal @1..@5.
    const char* kExportNames[5] = {
        "ffxConfigure", "ffxCreateContext", "ffxDestroyContext", "ffxDispatch", "ffxQuery"
    };
    for (int i = 0; i < 5; ++i) {
        FARPROC byName = GetProcAddress(h, kExportNames[i]);
        FARPROC byOrd = GetProcAddress(h, (LPCSTR)(uintptr_t)(i + 1));
        const bool ok = byName != nullptr && byOrd != nullptr && byName == byOrd;
        rep.check(ok, "export %s @%d (name=%p ord=%p)", kExportNames[i], i + 1,
                  (void*)byName, (void*)byOrd);
    }

    // Lite builds also export the OptiScaler plugin entry point at @6.
    // Full 4.1.1 keeps its historical @1..@5 FFX export table only.
    {
        FARPROC opti = GetProcAddress(h, "OptiPluginInit");
        if (opti) {
            FARPROC opti6 = GetProcAddress(h, (LPCSTR)(uintptr_t)6);
            rep.check(opti6 != nullptr && opti == opti6,
                      "export OptiPluginInit @6 (name=%p ord=%p)",
                      (void*)opti, (void*)opti6);
        } else {
            std::printf("[info] OptiPluginInit not exported (full 4.1.1 build)\n");
        }
    }

    if (rep.failures != 0) {
        FreeLibrary(h);
        std::printf("=== ffx411 VK smoke: FAIL (%d) ===\n", rep.failures);
        return 2;
    }

    PfnFfxQuery pQuery = reinterpret_cast<PfnFfxQuery>(GetProcAddress(h, "ffxQuery"));
    PfnFfxCreateContext pCreate =
        reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(h, "ffxCreateContext"));
    if (!pQuery || !pCreate) {
        std::printf("[fatal] failed to resolve ffxQuery/ffxCreateContext\n");
        FreeLibrary(h);
        return 2;
    }

    // 2. Context-less ffxQuery paths.
    //
    // Dummy non-null VkDeviceContext: GET_VERSIONS must never dereference
    // desc->device (a DX12 provider reads it as ID3D12Device*; VK must not).
    FfxVkDeviceContext dummyDevice{};
    dummyDevice.vkDevice = reinterpret_cast<void*>(static_cast<uintptr_t>(1));
    dummyDevice.vkPhysicalDevice = reinterpret_cast<void*>(static_cast<uintptr_t>(1));
    dummyDevice.vkDeviceProcAddr = reinterpret_cast<void*>(static_cast<uintptr_t>(1));
    void* dummyDevicePtr = &dummyDevice;

    // GET_VERSIONS(upscale): count query with capacity 0 and non-null arrays.
    {
        const char* sentinel = "sentinel";
        uint64_t count = 0;
        uint64_t ids[4] = {0x1111ull, 0x2222ull, 0x3333ull, 0x4444ull};
        const char* names[4] = {sentinel, sentinel, sentinel, sentinel};

        FfxQueryDescGetVersions q{};
        q.header.type = kQueryDescTypeGetVersions;
        q.header.pNext = nullptr;
        q.createDescType = kCreateDescTypeUpscale;
        q.device = dummyDevicePtr;
        q.outputCount = &count;
        q.versionIds = ids;
        q.versionNames = names;

        ffxReturnCode_t rc = pQuery(nullptr, &q.header);
        rep.check(rc == FFX_API_RETURN_OK && count == 1,
                  "GET_VERSIONS(upscale) count query: rc=%u count=%llu",
                  (unsigned)rc, (unsigned long long)count);
        rep.check(ids[0] == 0x1111ull && names[0] == sentinel,
                  "GET_VERSIONS(upscale) count query leaves output arrays untouched");
    }

    // GET_VERSIONS(upscale): full query.
    {
        uint64_t count = 4;
        uint64_t ids[4] = {0, 0, 0, 0};
        const char* names[4] = {nullptr, nullptr, nullptr, nullptr};

        FfxQueryDescGetVersions q{};
        q.header.type = kQueryDescTypeGetVersions;
        q.header.pNext = nullptr;
        q.createDescType = kCreateDescTypeUpscale;
        q.device = dummyDevicePtr;
        q.outputCount = &count;
        q.versionIds = ids;
        q.versionNames = names;

        ffxReturnCode_t rc = pQuery(nullptr, &q.header);
        const bool tagOk = (ids[0] >> 32) == kProviderVersionTag;
        const bool nameOk = names[0] != nullptr && ContainsVk(names[0]);
        rep.check(rc == FFX_API_RETURN_OK && count == 1 && ids[0] != 0 && tagOk && nameOk,
                  "GET_VERSIONS(upscale) full query: rc=%u count=%llu id=0x%016llx name=%s",
                  (unsigned)rc, (unsigned long long)count,
                  (unsigned long long)ids[0],
                  names[0] ? names[0] : "(null)");
    }

    // GET_VERSIONS(wildcard createDescType = 0).
    {
        uint64_t count = 4;
        uint64_t ids[4] = {0, 0, 0, 0};
        const char* names[4] = {nullptr, nullptr, nullptr, nullptr};

        FfxQueryDescGetVersions q{};
        q.header.type = kQueryDescTypeGetVersions;
        q.header.pNext = nullptr;
        q.createDescType = 0;
        q.device = dummyDevicePtr;
        q.outputCount = &count;
        q.versionIds = ids;
        q.versionNames = names;

        ffxReturnCode_t rc = pQuery(nullptr, &q.header);
        rep.check(rc == FFX_API_RETURN_OK && count == 1,
                  "GET_VERSIONS(wildcard): rc=%u count=%llu",
                  (unsigned)rc, (unsigned long long)count);
    }

    // GET_VERSIONS(FrameGeneration): must advertise zero versions.
    {
        uint64_t count = 4;
        uint64_t ids[4] = {0, 0, 0, 0};
        const char* names[4] = {nullptr, nullptr, nullptr, nullptr};

        FfxQueryDescGetVersions q{};
        q.header.type = kQueryDescTypeGetVersions;
        q.header.pNext = nullptr;
        q.createDescType = 0x00020000ull;  // FrameGeneration
        q.device = dummyDevicePtr;
        q.outputCount = &count;
        q.versionIds = ids;
        q.versionNames = names;

        ffxReturnCode_t rc = pQuery(nullptr, &q.header);
        rep.check(rc == FFX_API_RETURN_OK && count == 0,
                  "GET_VERSIONS(FrameGeneration 0x00020000): rc=%u count=%llu",
                  (unsigned)rc, (unsigned long long)count);
    }

    // GETUPSCALERATIOFROMQUALITYMODE.
    {
        struct RatioCase {
            uint32_t mode;
            float want;
            const char* name;
        };
        const RatioCase cases[] = {
            {kQualityQuality, 1.5f, "Quality"},
            {kQualityBalanced, 1.7f, "Balanced"},
            {kQualityPerformance, 2.0f, "Performance"},
            {kQualityUltraPerformance, 3.0f, "UltraPerformance"},
            {kQualityNativeAA, 1.0f, "NativeAA"},
        };
        for (const RatioCase& c : cases) {
            float ratio = -1.0f;
            FfxQueryDescUpscaleRatio q{};
            q.header.type = kQueryDescTypeUpscaleRatio;
            q.header.pNext = nullptr;
            q.qualityMode = c.mode;
            q.pOutUpscaleRatio = &ratio;

            ffxReturnCode_t rc = pQuery(nullptr, &q.header);
            const bool ok = rc == FFX_API_RETURN_OK && std::fabs(ratio - c.want) < 1e-6f;
            rep.check(ok, "ratio(%s): %.3f (want %.3f, rc=%u)",
                      c.name, ratio, c.want, (unsigned)rc);
        }
        {
            float ratio = 0.0f;
            FfxQueryDescUpscaleRatio q{};
            q.header.type = kQueryDescTypeUpscaleRatio;
            q.header.pNext = nullptr;
            q.qualityMode = 5;  // out of range
            q.pOutUpscaleRatio = &ratio;

            ffxReturnCode_t rc = pQuery(nullptr, &q.header);
            rep.check(rc == FFX_API_RETURN_ERROR_PARAMETER,
                      "ratio(invalid mode 5) refused: rc=%u (want %u)",
                      (unsigned)rc, (unsigned)FFX_API_RETURN_ERROR_PARAMETER);
        }
    }

    // GETRENDERRESOLUTIONFROMQUALITYMODE.
    {
        uint32_t rw = 0, rh = 0;
        FfxQueryDescUpscaleRenderResolution q{};
        q.header.type = kQueryDescTypeUpscaleRenderRes;
        q.header.pNext = nullptr;
        q.displayWidth = 1920;
        q.displayHeight = 1080;
        q.qualityMode = kQualityQuality;
        q.pOutRenderWidth = &rw;
        q.pOutRenderHeight = &rh;

        ffxReturnCode_t rc = pQuery(nullptr, &q.header);
        rep.check(rc == FFX_API_RETURN_OK && rw == 1280 && rh == 720,
                  "render resolution 1920x1080 Quality: %ux%u (want 1280x720, rc=%u)",
                  rw, rh, (unsigned)rc);
    }

    // GETJITTERPHASECOUNT + GETJITTEROFFSET.
    {
        int32_t phaseCount = 0;
        FfxQueryDescUpscaleJitterPhaseCount q{};
        q.header.type = kQueryDescTypeUpscaleJitterPhaseCount;
        q.header.pNext = nullptr;
        q.renderWidth = 1280;
        q.displayWidth = 1920;
        q.pOutPhaseCount = &phaseCount;

        ffxReturnCode_t rc = pQuery(nullptr, &q.header);
        rep.check(rc == FFX_API_RETURN_OK && phaseCount == 18,
                  "jitter phase count 1280->1920: %d (want 18, rc=%u)",
                  (int)phaseCount, (unsigned)rc);

        if (rc == FFX_API_RETURN_OK && phaseCount > 0 && phaseCount <= 256) {
            bool allOk = true;
            int32_t badIndex = -1;
            float badX = 0.0f, badY = 0.0f;
            for (int32_t i = 0; i < phaseCount; ++i) {
                float x = 0.0f, y = 0.0f;
                FfxQueryDescUpscaleJitterOffset jo{};
                jo.header.type = kQueryDescTypeUpscaleJitterOffset;
                jo.header.pNext = nullptr;
                jo.index = i;
                jo.phaseCount = phaseCount;
                jo.pOutX = &x;
                jo.pOutY = &y;

                ffxReturnCode_t orc = pQuery(nullptr, &jo.header);
                if (orc != FFX_API_RETURN_OK || !std::isfinite(x) || !std::isfinite(y) ||
                    x < -0.5f || x > 0.5f || y < -0.5f || y > 0.5f) {
                    allOk = false;
                    badIndex = i;
                    badX = x;
                    badY = y;
                    break;
                }
            }
            if (allOk) {
                rep.check(true, "GETJITTEROFFSET: %d finite offsets in [-0.5, 0.5]",
                          (int)phaseCount);
            } else {
                rep.check(false, "GETJITTEROFFSET: bad offset at index %d x=%.4f y=%.4f",
                          (int)badIndex, badX, badY);
            }
        }
    }

    // GPU_MEMORY_USAGE_V2 with context == nullptr: 2160p must cost more than 1080p.
    {
        auto queryMem = [&](uint32_t upscaleW, uint32_t upscaleH,
                            uint64_t* outBytes) -> ffxReturnCode_t {
            FfxApiEffectMemoryUsage usage{};
            FfxQueryDescUpscaleGpuMemoryUsageV2 q{};
            q.header.type = kQueryDescTypeUpscaleGpuMemUsageV2;
            q.header.pNext = nullptr;
            q.device = nullptr;
            q.maxRenderSize.width = (upscaleW * 2u) / 3u;
            q.maxRenderSize.height = (upscaleH * 2u) / 3u;
            q.maxUpscaleSize.width = upscaleW;
            q.maxUpscaleSize.height = upscaleH;
            q.flags = 0;
            q.gpuMemoryUsageUpscaler = &usage;

            ffxReturnCode_t rc = pQuery(nullptr, &q.header);
            *outBytes = usage.totalUsageInBytes;
            return rc;
        };

        uint64_t mem1080 = 0, mem2160 = 0;
        ffxReturnCode_t rc1080 = queryMem(1920, 1080, &mem1080);
        ffxReturnCode_t rc2160 = queryMem(3840, 2160, &mem2160);
        rep.check(rc1080 == FFX_API_RETURN_OK && rc2160 == FFX_API_RETURN_OK &&
                  mem1080 > 0 && mem2160 > mem1080,
                  "GPU_MEMORY_USAGE_V2: 1080p=%llu 2160p=%llu (2160 > 1080, rc=%u/%u)",
                  (unsigned long long)mem1080, (unsigned long long)mem2160,
                  (unsigned)rc1080, (unsigned)rc2160);
    }

    // UPSCALE_GET_RESOURCE_REQUIREMENTS: COLOR|DEPTH|MV required, EXPOSURE optional.
    {
        FfxQueryDescUpscaleResourceRequirements q{};
        q.header.type = kQueryDescTypeUpscaleResourceRequirements;
        q.header.pNext = nullptr;
        q.required_resources = 0;
        q.optional_resources = 0;

        ffxReturnCode_t rc = pQuery(nullptr, &q.header);
        const uint64_t wantReq = (1ull << 0) | (1ull << 1) | (1ull << 2);
        const uint64_t wantOpt = (1ull << 3);
        rep.check(rc == FFX_API_RETURN_OK && q.required_resources == wantReq &&
                  q.optional_resources == wantOpt,
                  "GET_RESOURCE_REQUIREMENTS: required=0x%llx optional=0x%llx "
                  "(want 0x%llx/0x%llx, rc=%u)",
                  (unsigned long long)q.required_resources,
                  (unsigned long long)q.optional_resources,
                  (unsigned long long)wantReq, (unsigned long long)wantOpt,
                  (unsigned)rc);
    }

    // Unknown query descriptor.
    {
        FfxApiHeader bad{};
        bad.type = 0xdeadbeefull;
        bad.pNext = nullptr;
        ffxReturnCode_t rc = pQuery(nullptr, &bad);
        rep.check(rc == FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE,
                  "unknown query 0xdeadbeef refused: rc=%u (want %u)",
                  (unsigned)rc, (unsigned)FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE);
    }

    // 3. Fail-closed ffxCreateContext error paths (no GPU work).
    {
        ffxContext ctx = nullptr;
        ffxReturnCode_t rc = pCreate(&ctx, nullptr, nullptr);
        rep.check(rc == FFX_API_RETURN_ERROR_PARAMETER && ctx == nullptr,
                  "create null desc refused: rc=%u (want %u)",
                  (unsigned)rc, (unsigned)FFX_API_RETURN_ERROR_PARAMETER);
    }

    FfxCreateContextDescUpscale upscale{};
    upscale.header.type = kCreateDescTypeUpscale;
    upscale.header.pNext = nullptr;
    upscale.flags = 0;
    upscale.maxRenderSize.width = 1280;
    upscale.maxRenderSize.height = 720;
    upscale.maxUpscaleSize.width = 1920;
    upscale.maxUpscaleSize.height = 1080;
    upscale.fpMessage = nullptr;

    {
        // Missing backend descriptor.
        ffxContext ctx = nullptr;
        ffxReturnCode_t rc = pCreate(&ctx, &upscale.header, nullptr);
        rep.check(rc != FFX_API_RETURN_OK && ctx == nullptr,
                  "create missing VK backend desc refused: rc=%u", (unsigned)rc);
    }

    FfxCreateBackendVKDesc backend{};
    backend.header.type = kCreateDescTypeBackendVk;
    backend.header.pNext = nullptr;
    backend.deviceContext.vkDevice = reinterpret_cast<void*>(static_cast<uintptr_t>(1));
    backend.deviceContext.vkPhysicalDevice = reinterpret_cast<void*>(static_cast<uintptr_t>(1));
    backend.deviceContext.vkDeviceProcAddr = reinterpret_cast<void*>(static_cast<uintptr_t>(1));

    {
        // Wrong override version must be refused before any device use.
        FfxOverrideVersion overrideDesc{};
        overrideDesc.header.type = kDescTypeOverrideVersion;
        overrideDesc.header.pNext = nullptr;
        overrideDesc.versionId = 0x12345678ull;

        upscale.header.pNext = &backend.header;
        backend.header.pNext = &overrideDesc.header;

        ffxContext ctx = nullptr;
        ffxReturnCode_t rc = pCreate(&ctx, &upscale.header, nullptr);
        rep.check(rc == FFX_API_RETURN_NO_PROVIDER && ctx == nullptr,
                  "create wrong OVERRIDE_VERSION 0x12345678 refused: rc=%u "
                  "(want NO_PROVIDER=%u)",
                  (unsigned)rc, (unsigned)FFX_API_RETURN_NO_PROVIDER);

        backend.header.pNext = nullptr;
        upscale.header.pNext = nullptr;
    }

    {
        // Display-resolution motion vectors are outside the measured contract.
        backend.header.pNext = nullptr;
        upscale.header.pNext = &backend.header;
        upscale.flags = kCreateFlagDisplayResolutionMotionVectors;

        ffxContext ctx = nullptr;
        ffxReturnCode_t rc = pCreate(&ctx, &upscale.header, nullptr);
        rep.check(rc != FFX_API_RETURN_OK && ctx == nullptr,
                  "create ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS refused: rc=%u",
                  (unsigned)rc);

        upscale.header.pNext = nullptr;
        upscale.flags = 0;
    }

    FreeLibrary(h);

    if (rep.failures != 0) {
        std::printf("=== ffx411 VK smoke: FAIL (%d failure%s) ===\n",
                    rep.failures, rep.failures == 1 ? "" : "s");
        return 2;
    }
    std::printf("=== ffx411 VK smoke: PASS ===\n");
    return 0;
}
