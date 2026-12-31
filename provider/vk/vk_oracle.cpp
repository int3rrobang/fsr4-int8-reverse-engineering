// SPDX-License-Identifier: MIT
// ffx_vk_oracle: standalone headless Vulkan 1.3 synthetic-input verifier for
// FFX-compatible Vulkan upscaler provider DLLs.
//
// Dynamically loads vulkan-1.dll and the provider DLL (zero link dependency on
// vulkan-1.lib), creates a headless Vulkan 1.3 device, generates deterministic
// synthetic inputs (gradients + moving checkerboard/edge pattern, finite depth
// in [0.01, 0.99], non-zero motion vectors, Halton jitter), dispatches frames
// through the FFX C API, and verifies finite, non-zero output plus a 64-bit
// FNV-1a hash. --matrix runs the FFX 2.4 Vulkan compatibility matrix (legacy
// and new backend descriptors, surface formats, resource states, colorspaces,
// and the SDK 2.4 provider vtable ABI). --clip-dir reads byte-identical
// inputs exported from the D3D12 ffx_oracle for cross-backend comparison.
//
// Exit codes: 0 = all checks passed; 2 = usage, setup or verification failure.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include "ffx_api_vk_compat.h"
#include "ffx_provider_vk_compat.h"
#include "vk_formats.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

// Fallback constants for older SDK 2.0 headers (values mirror ffx_upscale.h).
#ifndef FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE
#define FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE 0x1u
#endif
#ifndef FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION
#define FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION 0x4u
#endif
#ifndef FFX_UPSCALE_ENABLE_DEPTH_INVERTED
#define FFX_UPSCALE_ENABLE_DEPTH_INVERTED 0x8u
#endif
#ifndef FFX_UPSCALE_ENABLE_AUTO_EXPOSURE
#define FFX_UPSCALE_ENABLE_AUTO_EXPOSURE 0x20u
#endif
#ifndef FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION
#define FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION 0x40u
#endif
#ifndef FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE
#define FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE 0x100u
#endif
#ifndef FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB
#define FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB 0x2u
#endif
#ifndef FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_PQ
#define FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_PQ 0x4u
#endif

namespace {

// ---------------------------------------------------------------------------
// FFX API entry point types loaded from the provider DLL.
// ---------------------------------------------------------------------------

typedef ffxReturnCode_t (*PfnFfxCreateContext)(ffxContext*, ffxCreateContextDescHeader*, const ffxAllocationCallbacks*);
typedef ffxReturnCode_t (*PfnFfxDestroyContext)(ffxContext*, const ffxAllocationCallbacks*);
typedef ffxReturnCode_t (*PfnFfxConfigure)(ffxContext*, const ffxConfigureDescHeader*);
typedef ffxReturnCode_t (*PfnFfxDispatch)(ffxContext*, const ffxDispatchDescHeader*);
typedef ffxReturnCode_t (*PfnFfxQuery)(ffxContext*, ffxQueryDescHeader*);

// ---------------------------------------------------------------------------
// Options, test case and result types.
// ---------------------------------------------------------------------------

struct Options {
    std::string dll = "amd_fidelityfx_upscaler_vk.dll";
    std::string ref;
    std::string adapter;
    bool warp = false;
    uint32_t renderW = 1280, renderH = 720;
    uint32_t upscaleW = 1920, upscaleH = 1080;
    int frames = 4;
    int warmup = 0;
    bool stablePower = false;
    bool validate = false;
    bool matrix = false;
    bool json = false;
    bool reportDiff = false;
    bool stages = false;
    bool drs = false;
    bool ae = false;
    bool hdr = false;
    std::string colorFormat = "r11g11b10";  // r11g11b10 | rgba16f
    std::string exposureFormat;             // empty | r32f | r16f | rgba16f | r8unorm
    bool exposure1x1 = false;
    float exposureValue = 1.0f;
    std::string dumpOut;
    std::string dumpDir;
    std::string clipDir;
    int colorspace = 0;
    bool hasSharpen = false;
    float sharpen = 0.0f;
    float mvx = 0.0f, mvy = 0.0f;
    uint32_t seed = 0;
    std::string archetype = "stress";
    std::string gitSha;
    std::string releaseTag;
    std::string targetId;
    uint64_t versionOverride = 0;  // ffxOverrideVersion.versionId (0 = provider default)
    bool nonInvertedDepth = false;
    bool legacyDesc = false;
    bool help = false;
};

struct TestCase {
    std::string name;
    bool legacyDesc = false;      // BACKEND_VK_DEPRECATED (0x3) vs BACKEND_VK (0x01000003)
    bool useVersionDesc = false;  // chain UPSCALE_VERSION (0x1000b)
    bool drs = false;             // ENABLE_DYNAMIC_RESOLUTION
    bool hdr = false;             // ENABLE_HIGH_DYNAMIC_RANGE
    bool depthInverted = true;    // ENABLE_DEPTH_INVERTED
    bool autoExposure = false;
    bool mvjc = false;
    bool hasSharpen = false;
    float sharpen = 0.0f;
    int colorspace = 0;  // 0=LINEAR 1=NON_LINEAR 2=SRGB 3=PQ
    uint32_t colorFfxFormat = FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT;
    uint32_t depthFfxFormat = FFX_API_SURFACE_FORMAT_R32_FLOAT;
    uint32_t depthFfxUsage = static_cast<uint32_t>(FFX_API_RESOURCE_USAGE_DEPTHTARGET);
    uint32_t mvFfxFormat = FFX_API_SURFACE_FORMAT_R16G16_FLOAT;
    uint32_t outputFfxFormat = FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT;
    uint32_t colorState = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_COMPUTE_READ);
    uint32_t depthState = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_COMPUTE_READ);
    uint32_t mvState = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_COMPUTE_READ);
    uint32_t outputState = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
    bool mutableOutput = false;
    bool vtableCheck = false;  // SDK 2.4 provider vtable ABI check
};

struct FrameResult {
    int frame = 0;
    uint32_t rc = 0;
    uint32_t removed = 0;
    uint64_t fnv = 0;
    double nz_ratio = 0.0;
    uint64_t badexp = 0;
    double d_temp = 0.0;
    double wall_ms = 0.0;
    bool readback_ok = false;
    std::vector<uint8_t> bytes;
    std::vector<double> passes_us;
};

struct RunResult {
    bool setup_error = false;
    bool validation_failed = false;
    std::string error;
    std::string dll_name;
    std::string adapter;
    std::string pci_id;
    std::string driver_version;
    std::string provider_version;
    uint64_t provider_version_id = 0;
    uint32_t create_rc = 0;
    uint64_t vram_mb = 0;
    bool uma = false;
    bool stable_power_active = false;
    int warmup_frames = 0;
    int measured_frames = 0;
    std::vector<FrameResult> frames;
};

struct RefFrameCmp {
    uint64_t mismatch_bytes = 0;
    bool exact = false;
    double max_abs_diff = 0.0;
    double rmse = 0.0;
    double psnr_db = 999.0;
    double signed_bias = 0.0;
    double p999_abs_diff = 0.0;
    double q_corr = 1.0;
    double q_resid = 0.0;
    double border_max_abs_diff = 0.0;
    double border_p99_rel = 0.0;
    double border_p99_mulaw = 0.0;
    double border_rmse = 0.0;
    double interior_rmse = 0.0;
    double border_max_rel = 0.0;
    uint64_t nan_inf_count = 0;
};

struct ClipFrameParam {
    float jx = 0.0f;
    float jy = 0.0f;
    float preExposure = 1.0f;
};

struct CaseOutcome {
    bool ok = true;
    std::string error;
    uint64_t lastFnv = 0;
};

struct FrameStats {
    uint64_t nonZero = 0;
    uint64_t nanInf = 0;
    double minVal = 0.0;
    double maxVal = 0.0;
    double meanVal = 0.0;
    uint64_t fnv = 0;
};

struct ValidationCounter {
    uint32_t errors = 0;
    uint32_t warnings = 0;
};

// ---------------------------------------------------------------------------
// Deterministic math / encoding helpers (shared with host/oracle.cpp).
// ---------------------------------------------------------------------------

static float Halton(int index, int base)
{
    float f = 1.0f, r = 0.0f;
    while (index > 0) {
        f /= (float)base;
        r += f * (float)(index % base);
        index /= base;
    }
    return r;
}

static uint16_t FloatToHalf(float v)
{
    uint32_t b;
    memcpy(&b, &v, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int32_t e = (int32_t)((b >> 23) & 0xFFu) - 112;
    uint32_t m = b & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static float HalfToFloat(uint16_t h)
{
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) {
            uint32_t bits = s;
            float f;
            memcpy(&f, &bits, 4);
            return f;
        }
        const float v = (float)m * (1.0f / 16777216.0f);  // 2^-24
        return s ? -v : v;
    }
    if (e == 31) {
        uint32_t bits = s | 0x7F800000u | (m << 13);
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    uint32_t bits = s | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// Pack one unsigned float into a 5-bit-exponent, mantBits-mantissa field
// (R11G11B10: R/G have 6 mantissa bits, B has 5).
static uint32_t EncodeUnsignedSmall(float v, int mantBits)
{
    if (!(v > 0.0f)) return 0;
    uint32_t bits;
    memcpy(&bits, &v, 4);
    if (bits & 0x80000000u) return 0;
    int exp32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant32 = bits & 0x7FFFFFu;
    if (exp32 > 15) return (30u << mantBits) | ((1u << mantBits) - 1u);
    if (exp32 < -14) {
        double val = (1.0 + (double)mant32 / 8388608.0) * std::ldexp(1.0, exp32);
        double scaled = val * std::ldexp(1.0, 14) * (double)(1u << mantBits);
        uint32_t m = (uint32_t)(scaled + 0.5);
        if (m >= (1u << mantBits)) return (1u << mantBits);
        return m;
    }
    uint32_t expField = (uint32_t)(exp32 + 15);
    uint32_t mant = mant32 >> (23 - mantBits);
    return (expField << mantBits) | mant;
}

static uint32_t EncodeR11G11B10(float r, float g, float b)
{
    return EncodeUnsignedSmall(r, 6) | (EncodeUnsignedSmall(g, 6) << 11) |
           (EncodeUnsignedSmall(b, 5) << 22);
}

static float DecodeUnsignedSmall(uint32_t v, int mantBits)
{
    uint32_t exp = v >> mantBits;
    uint32_t mant = v & ((1u << mantBits) - 1u);
    if (exp == 0) return (float)((double)mant / (double)(1u << mantBits) * std::ldexp(1.0, -14));
    if (exp == 31) return mant ? NAN : INFINITY;
    return (float)((1.0 + (double)mant / (double)(1u << mantBits)) *
                   std::ldexp(1.0, (int)exp - 15));
}

struct RGB {
    float r, g, b;
};

static RGB DecodeR11G11B10(uint32_t w)
{
    RGB c;
    c.r = DecodeUnsignedSmall(w & 0x7FFu, 6);
    c.g = DecodeUnsignedSmall((w >> 11) & 0x7FFu, 6);
    c.b = DecodeUnsignedSmall((w >> 22) & 0x3FFu, 5);
    return c;
}

// 64-bit FNV-1a; constants match host/oracle.cpp so hashes compare directly.
static uint64_t Fnv1a(const uint8_t* p, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static std::string Hex64(uint64_t v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%016llx", (unsigned long long)v);
    return std::string(buf);
}

static std::string BaseName(const std::string& path)
{
    size_t pos = path.find_last_of("\\/");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

static std::string Lower(std::string s)
{
    for (char& c : s)
        c = (char)tolower((unsigned char)c);
    return s;
}

static std::string FormatPciId(uint32_t vendorId, uint32_t deviceId)
{
    char buf[32];
    snprintf(buf, sizeof buf, "0x%04x:0x%04x",
             (unsigned)vendorId, (unsigned)deviceId);
    return std::string(buf);
}

static double LumOfWord(uint32_t w)
{
    RGB c = DecodeR11G11B10(w);
    const double r = std::isfinite(c.r) ? (double)c.r : 0.0;
    const double g = std::isfinite(c.g) ? (double)c.g : 0.0;
    const double b = std::isfinite(c.b) ? (double)c.b : 0.0;
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

// Mean absolute per-pixel luminance change between two consecutive frames.
static double ComputeTempDiff(const std::vector<uint8_t>& prev,
                              const std::vector<uint8_t>& cur)
{
    const size_t npix = std::min(prev.size(), cur.size()) / 4;
    if (npix == 0) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < npix; ++i) {
        uint32_t wa, wb;
        memcpy(&wa, prev.data() + i * 4, 4);
        memcpy(&wb, cur.data() + i * 4, 4);
        sum += std::fabs(LumOfWord(wa) - LumOfWord(wb));
    }
    return sum / (double)npix;
}

static uint64_t SplitMix64(uint64_t& s)
{
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double Rand01(uint64_t& s)
{
    return (double)(SplitMix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static uint64_t MixHash(uint64_t a, uint64_t b)
{
    uint64_t z = a ^ (b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2));
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static float ClampColor(float v)
{
    if (!(v >= 0.01f)) return 0.01f;
    if (v > 4.0f) return 4.0f;
    return v;
}

static bool ParseMV(const char* s, float& x, float& y)
{
    if (!s) return false;
    char* end = nullptr;
    float vx = strtof(s, &end);
    if (end == s || *end != ',') return false;
    char* end2 = nullptr;
    float vy = strtof(end + 1, &end2);
    if (end2 == end + 1 || *end2 != '\0') return false;
    x = vx;
    y = vy;
    return true;
}

static bool ParseWH(const char* s, uint32_t& w, uint32_t& h)
{
    if (!s) return false;
    char* end = nullptr;
    unsigned long a = strtoul(s, &end, 10);
    if (end == s || (*end != 'x' && *end != 'X')) return false;
    const char* p = end + 1;
    char* end2 = nullptr;
    unsigned long b = strtoul(p, &end2, 10);
    if (end2 == p || *end2 != '\0') return false;
    if (a == 0 || b == 0 || a > 16384 || b > 16384) return false;
    w = (uint32_t)a;
    h = (uint32_t)b;
    return true;
}

static bool ParseFloatStrict(const char* s, float& out)
{
    if (!s) return false;
    char* end = nullptr;
    float v = strtof(s, &end);
    if (end == s || *end != '\0') return false;
    out = v;
    return true;
}

static bool ParseIntStrict(const char* s, int& out)
{
    if (!s) return false;
    char* end = nullptr;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    out = (int)v;
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic Vulkan API.
// ---------------------------------------------------------------------------

struct VulkanApi {
    HMODULE module = nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;

    // Global entry points.
    PFN_vkCreateInstance CreateInstance = nullptr;
    PFN_vkEnumerateInstanceLayerProperties EnumerateInstanceLayerProperties = nullptr;
    PFN_vkEnumerateInstanceExtensionProperties EnumerateInstanceExtensionProperties = nullptr;
    PFN_vkEnumerateInstanceVersion EnumerateInstanceVersion = nullptr;
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr = nullptr;

    // Instance entry points.
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkCreateDebugUtilsMessengerEXT CreateDebugUtilsMessengerEXT = nullptr;
    PFN_vkDestroyDebugUtilsMessengerEXT DestroyDebugUtilsMessengerEXT = nullptr;

    // Device entry points.
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers FreeCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
    PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
    PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
};

template <typename Fn>
static bool LoadGlobalFn(HMODULE module, PFN_vkGetInstanceProcAddr gipa, const char* name, Fn* out)
{
    PFN_vkVoidFunction p = gipa ? gipa(VK_NULL_HANDLE, name) : nullptr;
    if (!p && module) p = reinterpret_cast<PFN_vkVoidFunction>(GetProcAddress(module, name));
    if (!p) return false;
    *out = reinterpret_cast<Fn>(p);
    return true;
}

template <typename Fn>
static bool LoadInstanceFn(PFN_vkGetInstanceProcAddr gipa, VkInstance inst, const char* name, Fn* out)
{
    PFN_vkVoidFunction p = gipa ? gipa(inst, name) : nullptr;
    if (!p) return false;
    *out = reinterpret_cast<Fn>(p);
    return true;
}

template <typename Fn>
static bool LoadDeviceFn(PFN_vkGetDeviceProcAddr gdpa, PFN_vkGetInstanceProcAddr gipa,
                         VkInstance inst, VkDevice dev, const char* name, Fn* out)
{
    PFN_vkVoidFunction p = gdpa ? gdpa(dev, name) : nullptr;
    if (!p && gipa) p = gipa(inst, name);
    if (!p) return false;
    *out = reinterpret_cast<Fn>(p);
    return true;
}

template <typename Fn>
static bool LoadProcFn(HMODULE mod, const char* name, Fn* out)
{
    FARPROC p = GetProcAddress(mod, name);
    if (!p) return false;
    *out = reinterpret_cast<Fn>(p);
    return true;
}

static bool HasInstanceLayer(PFN_vkEnumerateInstanceLayerProperties fn, const char* name)
{
    uint32_t count = 0;
    if (!fn || fn(&count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkLayerProperties> props(count);
    if (fn(&count, props.data()) != VK_SUCCESS) return false;
    for (const auto& lp : props) {
        if (strcmp(lp.layerName, name) == 0) return true;
    }
    return false;
}

static bool HasInstanceExtension(PFN_vkEnumerateInstanceExtensionProperties fn, const char* name)
{
    uint32_t count = 0;
    if (!fn || fn(nullptr, &count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkExtensionProperties> exts(count);
    if (fn(nullptr, &count, exts.data()) != VK_SUCCESS) return false;
    for (const auto& e : exts) {
        if (strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

static bool HasDeviceExtension(PFN_vkEnumerateDeviceExtensionProperties fn,
                               VkPhysicalDevice phys, const char* name)
{
    uint32_t count = 0;
    if (!fn || fn(phys, nullptr, &count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkExtensionProperties> exts(count);
    if (fn(phys, nullptr, &count, exts.data()) != VK_SUCCESS) return false;
    for (const auto& e : exts) {
        if (strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Validation debug messenger.
// ---------------------------------------------------------------------------

static VKAPI_ATTR VkBool32 VKAPI_CALL DebugUtilsCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*types*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* userData)
{
    auto* counter = static_cast<ValidationCounter*>(userData);
    if (!counter || !data || !data->pMessage) return VK_FALSE;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        ++counter->errors;
        fprintf(stderr, "[vk-validation ERROR] %s\n", data->pMessage);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        ++counter->warnings;
        fprintf(stderr, "[vk-validation WARN] %s\n", data->pMessage);
    }
    return VK_FALSE;
}

// ---------------------------------------------------------------------------
// Vulkan resource helpers.
// ---------------------------------------------------------------------------

struct VkImageRes {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t bpp = 0;
    VkImageAspectFlags fullAspect = VK_IMAGE_ASPECT_COLOR_BIT;
    bool isDepth = false;
};

struct VkBufferRes {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    bool coherent = true;
};

static uint32_t FormatTexelSize(VkFormat f)
{
    switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
        return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return 8;
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_R16_SFLOAT:
        return 2;
    case VK_FORMAT_R8_UNORM:
        return 1;
    default:
        return 0;
    }
}

static bool FormatHasStencil(VkFormat f)
{
    return f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

static VkImageAspectFlags FullAspectFor(VkFormat f, bool isDepth)
{
    if (!isDepth) return VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageAspectFlags a = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (FormatHasStencil(f)) a |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return a;
}

static uint32_t FindMemoryType(const VkPhysicalDeviceMemoryProperties& mp, uint32_t typeBits,
                               VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred)
{
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (!(typeBits & (1u << i))) continue;
        const VkMemoryPropertyFlags flags = mp.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        if ((flags & preferred) == preferred) return i;
        if (fallback == UINT32_MAX) fallback = i;
    }
    return fallback;
}

// ---------------------------------------------------------------------------
// Synthetic / clip input generation and conversion.
// ---------------------------------------------------------------------------

// Generates deterministic per-frame color (R11G11B10), inverted depth (R32F),
// and motion vectors (R16G16F, prev_uv - curr_uv in [0,1] screen units).
// Matches host/oracle.cpp byte-for-byte for stress, archetypes 0..5, random,
// --seed, --mv, and --clip-dir.
static bool GenFrameInputs(const Options& o, int frame, uint32_t rw, uint32_t rh,
                           std::vector<uint8_t>& color, std::vector<uint8_t>& depth,
                           std::vector<uint8_t>& mv, std::string* err)
{
    const size_t npix = (size_t)rw * rh;
    color.assign(npix * 4, 0);
    depth.assign(npix * 4, 0);
    mv.assign(npix * 4, 0);

    if (!o.clipDir.empty()) {
        const char* kinds[3] = {"color", "depth", "mv"};
        std::vector<uint8_t>* dsts[3] = {&color, &depth, &mv};
        for (int k = 0; k < 3; ++k) {
            char name[64];
            snprintf(name, sizeof name, "f%02d_%s.bin", frame, kinds[k]);
            std::filesystem::path p = std::filesystem::path(o.clipDir) / name;
            std::ifstream in(p, std::ios::binary);
            if (!in) {
                *err = "clip-dir: cannot open " + p.string();
                return false;
            }
            in.read(reinterpret_cast<char*>(dsts[k]->data()),
                    (std::streamsize)dsts[k]->size());
            if (!in || (size_t)in.gcount() != dsts[k]->size()) {
                *err = "clip-dir: short read " + p.string();
                return false;
            }
        }
        return true;
    }

    const uint16_t mvHalfX = FloatToHalf(o.mvx);
    const uint16_t mvHalfY = FloatToHalf(o.mvy);
    const bool constMv = (o.mvx != 0.0f || o.mvy != 0.0f);

    const bool isStress = (o.archetype.empty() || o.archetype == "stress");
    const bool isRandom = (o.archetype == "random");
    int arch = 0;
    if (!isStress && !isRandom) arch = atoi(o.archetype.c_str());

    if (isStress) {
        // Legacy static gradient + checkerboard + bars + speculars.
        for (uint32_t y = 0; y < rh; ++y) {
            for (uint32_t x = 0; x < rw; ++x) {
                const double u = ((double)x + 0.5) / (double)rw;
                const double v = ((double)y + 0.5) / (double)rh;
                float cr = (float)(0.05 + 1.50 * u + 0.35 * v);
                float cg = (float)(0.05 + 1.20 * v + 0.25 * (1.0 - u));
                float cb = (float)(0.10 + 0.80 * 0.5 * (u + v));
                if ((((x >> 2) + (y >> 2)) & 1u) != 0) {
                    cr += 0.40f;
                    cg += 0.25f;
                    cb += 0.15f;
                } else {
                    cr += 0.05f;
                    cg += 0.05f;
                    cb += 0.05f;
                }
                if ((x % 37u) < 3u) cr += 0.60f;
                if ((y % 53u) < 3u) cg += 0.50f;
                {
                    const double dx = u - 0.73, dy = v - 0.31;
                    if (dx * dx + dy * dy < 0.0009) {
                        cr += 2.0f;
                        cg += 2.0f;
                        cb += 2.0f;
                    }
                }
                {
                    const double dx = u - 0.21, dy = v - 0.77;
                    if (dx * dx + dy * dy < 0.0004) {
                        cr += 1.5f;
                        cg += 1.8f;
                        cb += 2.0f;
                    }
                }
                cr = cr < 0.01f ? 0.01f : (cr > 4.0f ? 4.0f : cr);
                cg = cg < 0.01f ? 0.01f : (cg > 4.0f ? 4.0f : cg);
                cb = cb < 0.01f ? 0.01f : (cb > 4.0f ? 4.0f : cb);
                const uint32_t packed = EncodeR11G11B10(cr, cg, cb);
                const size_t idx = ((size_t)y * rw + x) * 4;
                memcpy(color.data() + idx, &packed, 4);

                const bool fg = x >= rw / 4 && x < (3u * rw) / 4 &&
                                y >= rh / 4 && y < (3u * rh) / 4;
                const float dep = fg ? 0.85f : 0.5f;
                memcpy(depth.data() + idx, &dep, 4);

                memcpy(mv.data() + idx, &mvHalfX, 2);
                memcpy(mv.data() + idx + 2, &mvHalfY, 2);
            }
        }
        return true;
    }

    // Dev archetypes 0..5 (optionally randomized from seed).
    double angle = 0.0, speed = 0.25, lo = 0.01, hi = 4.0, exposure = 1.0;
    uint64_t noiseSeed = o.seed;
    if (isRandom) {
        uint64_t st = (uint64_t)o.seed ^ 0xD1B54A32D192ED03ull;
        arch = (int)(o.seed % 6u);
        const double r1 = Rand01(st), r2 = Rand01(st), r3 = Rand01(st), r4 = Rand01(st);
        angle = r1 * 6.283185307179586;
        if (arch == 2) {
            speed = 5.0 + 35.0 * r2;
            lo = 0.01 + 0.04 * r3;
            hi = 2.0 + 2.0 * r4;
        } else if (arch == 5) {
            speed = 0.1 + 0.5 * r2;
            lo = 0.01 + 0.01 * r3;
            hi = 0.08 + 0.10 * r4;
        } else {
            speed = 0.1 + 0.5 * r2;
            lo = 0.01 + 0.04 * r3;
            hi = 1.5 + 2.5 * r4;
        }
        exposure = 0.75 + 0.5 * Rand01(st);
        noiseSeed = SplitMix64(st) ^ ((uint64_t)o.seed * 0x9E3779B97F4A7C15ull);
    } else {
        if (arch == 0) speed = 0.25;
        else if (arch == 2) speed = 24.0;
        else if (arch == 3) speed = 0.3;
        else speed = 0.25;
        if (arch == 5) hi = 0.15;
    }

    double dxPx = 0.0, dyPx = 0.0;
    double objW = std::max(8.0, (double)rw * 0.25);
    double objH = std::max(8.0, (double)rh * 0.35);
    double objBaseX = (double)rw * 0.72;
    double objBaseY = (double)rh * 0.32;
    if (arch == 2) {
        if (isRandom) {
            dxPx = speed * std::cos(angle);
            dyPx = speed * std::sin(angle);
            objBaseX = (double)rw * 0.5 - objW * 0.5;
            objBaseY = (double)rh * 0.5 - objH * 0.5;
        } else {
            dxPx = 24.0;
            dyPx = 0.0;
        }
    }
    const uint16_t objMvHX = FloatToHalf((float)(-dxPx / (double)rw));
    const uint16_t objMvHY = FloatToHalf((float)(-dyPx / (double)rh));

    static const double kAngles[3] = {0.7853981634, 0.5235987756, -1.0471975512};
    static const double kSpecX[3] = {0.25, 0.55, 0.80};
    static const double kSpecY[3] = {0.30, 0.68, 0.42};
    const uint16_t mvZero = FloatToHalf(0.0f);

    for (uint32_t y = 0; y < rh; ++y) {
        for (uint32_t x = 0; x < rw; ++x) {
            const double u = ((double)x + 0.5) / (double)rw;
            const double v = ((double)y + 0.5) / (double)rh;
            float cr = 0.5f, cg = 0.5f, cb = 0.5f;
            float dep = 0.5f;
            uint16_t mx = mvZero, my = mvZero;

            switch (arch) {
                case 0: {
                    const double drift = (double)frame * speed;
                    const int ix = (int)std::floor((double)x + drift);
                    const int iy = (int)std::floor((double)y + drift * 0.5);
                    const bool chk = ((((ix >> 1) + (iy >> 1)) & 1) != 0);
                    const double base = (chk ? 1.1 : 0.03) * exposure;
                    cr = cg = cb = (float)base;
                    for (int k = 0; k < 3; ++k) {
                        const double a = kAngles[k] + (isRandom ? angle : 0.0);
                        const double dist = (double)x * std::cos(a) + (double)y * std::sin(a) +
                                            drift * (double)(k + 1);
                        double ph = std::fmod(dist, 29.0);
                        if (ph < 0.0) ph += 29.0;
                        if (ph < 1.0) {
                            cr = 3.0f;
                            cg = 2.2f;
                            cb = 1.4f;
                            break;
                        }
                    }
                    break;
                }
                case 1: {
                    const double g = 0.35 + 0.45 * u + 0.2 * v;
                    cr = (float)(g * 0.9);
                    cg = (float)g;
                    cb = (float)(g * 1.1);
                    const double t = (double)frame * speed * 0.5;
                    for (int k = 0; k < 3; ++k) {
                        const double ox = kSpecX[k] + 0.02 * std::sin(t * 0.7 + k) + 0.001 * frame;
                        const double oy = kSpecY[k] + 0.02 * std::cos(t * 0.5 + k);
                        const double ddx = u - ox;
                        const double ddy = v - oy;
                        const double dist = std::sqrt(ddx * ddx + ddy * ddy);
                        const double r = 0.06;
                        if (dist < r) {
                            const double f = 1.0 - dist / r;
                            const float hv = (float)(hi * (0.6 + 0.4 * f));
                            cr = hv;
                            cg = hv * 0.95f;
                            cb = hv * 0.85f;
                        } else {
                            const double sdx = u - (ox + 0.09), sdy = v - (oy + 0.04);
                            if (sdx * sdx + sdy * sdy < 0.0025) {
                                const float lv = (float)(lo * (1.0 + 2.0 * (double)k));
                                cr = lv;
                                cg = lv;
                                cb = lv * 1.2f;
                            }
                        }
                    }
                    break;
                }
                case 2: {
                    const double px0 = objBaseX + (double)frame * dxPx;
                    const double py0 = objBaseY + (double)frame * dyPx;
                    const bool fg = ((double)x >= px0 && (double)x < px0 + objW &&
                                     (double)y >= py0 && (double)y < py0 + objH);
                    const double g = 0.10 + 0.55 * u + 0.25 * v;
                    cr = (float)(g * 0.8);
                    cg = (float)g;
                    cb = (float)(g * 1.2);
                    if (fg) {
                        cr = (float)std::min(hi, 3.0);
                        cg = (float)std::min(hi, 2.2);
                        cb = (float)std::min(hi, 1.1);
                        if (((x / 4u) & 1u) != 0) {
                            cr *= 0.6f;
                            cg *= 0.6f;
                            cb *= 0.6f;
                        }
                        dep = 0.85f;
                        mx = objMvHX;
                        my = objMvHY;
                    }
                    break;
                }
                case 3: {
                    const double sx = (double)x + (double)frame * speed;
                    const double sy = (double)y;
                    const double p = std::fmod(sx, 8.0);
                    const double py = std::fmod(sy, 10.0);
                    bool white;
                    if (p < 1.5) white = true;
                    else if (p >= 4.0 && p < 5.5) white = true;
                    else if (py < 2.0) white = true;
                    else if (py >= 6.0 && py < 7.5) white = false;
                    else white = (((int)std::floor(sx / 8.0) + (int)std::floor(sy / 10.0)) & 1) != 0;
                    const float v0 = white ? (float)std::min(hi, 1.0 * exposure) : (float)lo;
                    cr = v0;
                    cg = v0;
                    cb = v0;
                    break;
                }
                case 4: {
                    const double ramp = std::pow(10.0, std::log10(lo) +
                                                         (std::log10(hi) - std::log10(lo)) * u);
                    double val = ramp;
                    const uint32_t bx = x % 64u;
                    if (bx < 6u) val = hi;
                    else if (bx >= 32u && bx < 38u) val = lo;
                    val *= 0.85 + 0.15 * std::sin(v * 6.2831853 + (double)frame * 0.1);
                    cr = (float)val;
                    cg = (float)(val * 0.98);
                    cb = (float)(val * 1.02);
                    break;
                }
                case 5: {
                    const double g = lo + (hi - lo) * (0.35 * u + 0.65 * v);
                    const uint64_t h = MixHash(noiseSeed,
                        ((uint64_t)(uint32_t)frame << 32) ^ ((uint64_t)y * 0x9E3779B1ull) ^ (uint64_t)x);
                    const double n = ((double)(h >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 0.01;
                    const float fv = (float)(g + n);
                    cr = fv;
                    cg = fv;
                    cb = fv * 1.03f;
                    break;
                }
                default:
                    break;
            }

            cr = ClampColor(cr);
            cg = ClampColor(cg);
            cb = ClampColor(cb);
            if (constMv) {
                mx = mvHalfX;
                my = mvHalfY;
            }
            const uint32_t packed = EncodeR11G11B10(cr, cg, cb);
            const size_t idx = ((size_t)y * rw + x) * 4;
            memcpy(color.data() + idx, &packed, 4);
            memcpy(depth.data() + idx, &dep, 4);
            memcpy(mv.data() + idx, &mx, 2);
            memcpy(mv.data() + idx + 2, &my, 2);
        }
    }
    return true;
}

static void BuildExposureBytes(const Options& o, uint32_t expoW, uint32_t* outFfxFmt,
                               VkFormat* outVkFmt, std::vector<uint8_t>& outBytes)
{
    const float ev = o.exposureValue;
    if (o.exposureFormat == "r32f") {
        *outFfxFmt = FFX_API_SURFACE_FORMAT_R32_FLOAT;
        *outVkFmt = VK_FORMAT_R32_SFLOAT;
        outBytes.assign((size_t)expoW * 4, 0);
        for (uint32_t c = 0; c < expoW; ++c) memcpy(outBytes.data() + c * 4, &ev, 4);
    } else if (o.exposureFormat == "r16f") {
        *outFfxFmt = FFX_API_SURFACE_FORMAT_R16_FLOAT;
        *outVkFmt = VK_FORMAT_R16_SFLOAT;
        const uint16_t hv = FloatToHalf(ev);
        outBytes.assign((size_t)expoW * 2, 0);
        for (uint32_t c = 0; c < expoW; ++c) memcpy(outBytes.data() + c * 2, &hv, 2);
    } else if (o.exposureFormat == "r8unorm") {
        *outFfxFmt = FFX_API_SURFACE_FORMAT_R8_UNORM;
        *outVkFmt = VK_FORMAT_R8_UNORM;
        const float c01 = ev < 0.0f ? 0.0f : (ev > 1.0f ? 1.0f : ev);
        const uint8_t u = (uint8_t)(c01 * 255.0f + 0.5f);
        outBytes.assign((size_t)expoW, u);
    } else {
        *outFfxFmt = FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
        *outVkFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        const uint16_t hv = FloatToHalf(ev);
        outBytes.assign((size_t)expoW * 8, 0);
        for (uint32_t c = 0; c < expoW * 4; ++c) memcpy(outBytes.data() + c * 2, &hv, 2);
    }
}

static bool ConvertColorForVkFormat(VkFormat fmt, const std::vector<uint8_t>& src, size_t npix,
                                    std::vector<uint8_t>& dst, std::string* err)
{
    const uint32_t bpp = FormatTexelSize(fmt);
    if (bpp == 0) {
        *err = "color: unsupported VkFormat " + std::to_string((int)fmt);
        return false;
    }
    dst.resize(npix * bpp);
    if (fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        memcpy(dst.data(), src.data(), npix * 4);
        return true;
    }
    const uint16_t oneHalf = FloatToHalf(1.0f);
    for (size_t i = 0; i < npix; ++i) {
        uint32_t w;
        memcpy(&w, src.data() + i * 4, 4);
        const RGB c = DecodeR11G11B10(w);
        uint8_t* d = dst.data() + i * bpp;
        switch (fmt) {
        case VK_FORMAT_R16G16B16A16_SFLOAT: {
            const uint16_t hr = FloatToHalf(c.r);
            const uint16_t hg = FloatToHalf(c.g);
            const uint16_t hb = FloatToHalf(c.b);
            memcpy(d + 0, &hr, 2);
            memcpy(d + 2, &hg, 2);
            memcpy(d + 4, &hb, 2);
            memcpy(d + 6, &oneHalf, 2);
            break;
        }
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB: {
            auto toU8 = [](float v) -> uint8_t {
                if (!(v > 0.0f)) return 0;
                if (v > 1.0f) v = 1.0f;
                const long q = std::lround((double)v * 255.0);
                return (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
            };
            d[0] = toU8(c.r);
            d[1] = toU8(c.g);
            d[2] = toU8(c.b);
            d[3] = 255;
            break;
        }
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
            auto to10 = [](float v) -> uint32_t {
                if (!(v > 0.0f)) return 0;
                if (v > 1.0f) v = 1.0f;
                const long q = std::lround((double)v * 1023.0);
                return (uint32_t)(q < 0 ? 0 : (q > 1023 ? 1023 : q));
            };
            const uint32_t packed = to10(c.r) | (to10(c.g) << 10) | (to10(c.b) << 20) | (3u << 30);
            memcpy(d, &packed, 4);
            break;
        }
        default:
            *err = "color: unsupported VkFormat " + std::to_string((int)fmt);
            return false;
        }
    }
    return true;
}

static bool ConvertDepthForVkFormat(VkFormat fmt, const std::vector<uint8_t>& src, size_t npix,
                                    std::vector<uint8_t>& dst, std::string* err)
{
    const uint32_t bpp = FormatTexelSize(fmt);
    if (bpp == 0) {
        *err = "depth: unsupported VkFormat " + std::to_string((int)fmt);
        return false;
    }
    dst.resize(npix * bpp);
    for (size_t i = 0; i < npix; ++i) {
        float d;
        memcpy(&d, src.data() + i * 4, 4);
        uint8_t* o = dst.data() + i * bpp;
        switch (fmt) {
        case VK_FORMAT_D32_SFLOAT:
            memcpy(o, &d, 4);
            break;
        case VK_FORMAT_D16_UNORM: {
            const float c = d < 0.0f ? 0.0f : (d > 1.0f ? 1.0f : d);
            const uint16_t q = (uint16_t)std::lround((double)c * 65535.0);
            memcpy(o, &q, 2);
            break;
        }
        case VK_FORMAT_D24_UNORM_S8_UINT: {
            const float c = d < 0.0f ? 0.0f : (d > 1.0f ? 1.0f : d);
            uint32_t q = (uint32_t)std::lround((double)c * 16777215.0);
            if (q > 0xFFFFFFu) q = 0xFFFFFFu;
            memcpy(o, &q, 4);  // stencil = 0 in high byte
            break;
        }
        case VK_FORMAT_D32_SFLOAT_S8_UINT: {
            memset(o, 0, 8);
            memcpy(o, &d, 4);  // stencil byte 4 = 0
            break;
        }
        case VK_FORMAT_D16_UNORM_S8_UINT: {
            memset(o, 0, 4);
            const float c = d < 0.0f ? 0.0f : (d > 1.0f ? 1.0f : d);
            const uint16_t q = (uint16_t)std::lround((double)c * 65535.0);
            memcpy(o, &q, 2);
            break;
        }
        default:
            *err = "depth: unsupported VkFormat " + std::to_string((int)fmt);
            return false;
        }
    }
    return true;
}

static bool ConvertMvForVkFormat(VkFormat fmt, const std::vector<uint8_t>& src, size_t npix,
                                 std::vector<uint8_t>& dst, std::string* err)
{
    const uint32_t bpp = FormatTexelSize(fmt);
    if (bpp == 0) {
        *err = "mv: unsupported VkFormat " + std::to_string((int)fmt);
        return false;
    }
    dst.resize(npix * bpp);
    if (fmt == VK_FORMAT_R16G16_SFLOAT) {
        memcpy(dst.data(), src.data(), npix * 4);
        return true;
    }
    if (fmt == VK_FORMAT_R32G32_SFLOAT) {
        for (size_t i = 0; i < npix; ++i) {
            uint16_t hx, hy;
            memcpy(&hx, src.data() + i * 4 + 0, 2);
            memcpy(&hy, src.data() + i * 4 + 2, 2);
            const float fx = HalfToFloat(hx);
            const float fy = HalfToFloat(hy);
            memcpy(dst.data() + i * 8 + 0, &fx, 4);
            memcpy(dst.data() + i * 8 + 4, &fy, 4);
        }
        return true;
    }
    *err = "mv: unsupported VkFormat " + std::to_string((int)fmt);
    return false;
}

static bool DecodePixelForStats(VkFormat fmt, const uint8_t* p, float rgba[4])
{
    switch (fmt) {
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: {
        uint32_t w;
        memcpy(&w, p, 4);
        rgba[0] = DecodeUnsignedSmall(w & 0x7FFu, 6);
        rgba[1] = DecodeUnsignedSmall((w >> 11) & 0x7FFu, 6);
        rgba[2] = DecodeUnsignedSmall((w >> 22) & 0x3FFu, 5);
        rgba[3] = 1.0f;
        return true;
    }
    case VK_FORMAT_R16G16B16A16_SFLOAT: {
        uint16_t h[4];
        memcpy(h, p, 8);
        rgba[0] = HalfToFloat(h[0]);
        rgba[1] = HalfToFloat(h[1]);
        rgba[2] = HalfToFloat(h[2]);
        rgba[3] = HalfToFloat(h[3]);
        return true;
    }
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
        uint32_t w;
        memcpy(&w, p, 4);
        rgba[0] = (float)(w & 0x3FFu) / 1023.0f;
        rgba[1] = (float)((w >> 10) & 0x3FFu) / 1023.0f;
        rgba[2] = (float)((w >> 20) & 0x3FFu) / 1023.0f;
        rgba[3] = (float)((w >> 30) & 0x3u) / 3.0f;
        return true;
    }
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
        rgba[0] = (float)p[0] / 255.0f;
        rgba[1] = (float)p[1] / 255.0f;
        rgba[2] = (float)p[2] / 255.0f;
        rgba[3] = (float)p[3] / 255.0f;
        return true;
    default:
        return false;
    }
}

static bool ComputeFrameStats(VkFormat fmt, const uint8_t* bytes, uint32_t w, uint32_t h,
                              FrameStats* out, std::string* err)
{
    const uint32_t bpp = FormatTexelSize(fmt);
    if (bpp == 0) {
        *err = "stats: unsupported output VkFormat " + std::to_string((int)fmt);
        return false;
    }
    const size_t npix = (size_t)w * h;
    uint64_t nonZero = 0;
    uint64_t nanInf = 0;
    uint64_t samples = 0;
    double mn = 0.0, mx = 0.0, sum = 0.0;
    bool have = false;
    for (size_t i = 0; i < npix; ++i) {
        const uint8_t* p = bytes + i * bpp;
        float rgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        if (!DecodePixelForStats(fmt, p, rgba)) {
            *err = "stats: unsupported output VkFormat " + std::to_string((int)fmt);
            return false;
        }
        bool anyColor = false;
        for (int c = 0; c < 3; ++c) {
            if (rgba[c] != 0.0f) anyColor = true;
        }
        if (anyColor) ++nonZero;
        bool bad = false;
        for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(rgba[c])) bad = true;
        }
        if (bad) ++nanInf;
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(rgba[c])) continue;
            if (!have) {
                mn = mx = (double)rgba[c];
                have = true;
            } else {
                if ((double)rgba[c] < mn) mn = (double)rgba[c];
                if ((double)rgba[c] > mx) mx = (double)rgba[c];
            }
            sum += (double)rgba[c];
            ++samples;
        }
    }
    out->nonZero = nonZero;
    out->nanInf = nanInf;
    out->minVal = have ? mn : 0.0;
    out->maxVal = have ? mx : 0.0;
    out->meanVal = samples ? sum / (double)samples : 0.0;
    out->fnv = Fnv1a(bytes, npix * bpp);
    return true;
}

// ---------------------------------------------------------------------------
// Clip-dir validation and frame_params.txt parsing.
// ---------------------------------------------------------------------------

static bool LoadClipParams(const Options& o, std::vector<ClipFrameParam>& out, std::string* err)
{
    if (o.clipDir.empty()) return true;
    const size_t expected = (size_t)o.renderW * (size_t)o.renderH * 4;
    for (int f = 0; f < o.frames; ++f) {
        for (const char* kind : {"color", "depth", "mv"}) {
            char name[64];
            snprintf(name, sizeof name, "f%02d_%s.bin", f, kind);
            const std::filesystem::path p = std::filesystem::path(o.clipDir) / name;
            std::error_code ec;
            if (!std::filesystem::exists(p, ec) || ec) {
                *err = "clip-dir: missing file " + p.string();
                return false;
            }
            const std::uintmax_t sz = std::filesystem::file_size(p, ec);
            if (ec || sz != expected) {
                *err = "clip-dir: wrong-size file " + p.string();
                return false;
            }
        }
    }
    const std::filesystem::path fpPath = std::filesystem::path(o.clipDir) / "frame_params.txt";
    std::error_code ec;
    if (std::filesystem::exists(fpPath, ec) && !ec) {
        std::ifstream fpin(fpPath);
        std::string line;
        while (std::getline(fpin, line)) {
            const size_t pos = line.find_first_not_of(" \t\r\n");
            if (pos == std::string::npos || line[pos] == '#') continue;
            ClipFrameParam fp{};
            if (sscanf(line.c_str() + pos, "%f %f %f", &fp.jx, &fp.jy, &fp.preExposure) >= 2) {
                if (!(fp.preExposure > 0.0f)) fp.preExposure = 1.0f;
                out.push_back(fp);
            }
        }
    }
    return true;
}

static bool WriteFileBytes(const std::string& path, const uint8_t* data, size_t n, std::string* err)
{
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) {
        *err = "cannot open " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(data), (std::streamsize)n);
    if (!out) {
        *err = "write failed " + path;
        return false;
    }
    return true;
}

static std::string DumpPathForCase(const std::string& base, const std::string& caseName)
{
    std::string safe = caseName;
    for (char& c : safe) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        if (!ok) c = '_';
    }
    const size_t slash = base.find_last_of("\\/");
    const size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        return base.substr(0, dot) + "_" + safe + base.substr(dot);
    }
    return base + "_" + safe;
}

static FfxApiResource MakeFfxResource(VkImage image, uint32_t ffxFormat, uint32_t w, uint32_t h,
                                      uint32_t state, uint32_t usage)
{
    FfxApiResource r{};
    r.resource = reinterpret_cast<void*>(image);
    r.description.type = static_cast<decltype(r.description.type)>(2);  // TEXTURE2D
    r.description.format = static_cast<decltype(r.description.format)>(ffxFormat);
    r.description.width = w;
    r.description.height = h;
    r.description.depth = 1;
    r.description.mipCount = 1;
    r.description.flags = static_cast<decltype(r.description.flags)>(0);
    r.description.usage = static_cast<decltype(r.description.usage)>(usage);
    r.state = static_cast<decltype(r.state)>(state);
    return r;
}

// ---------------------------------------------------------------------------
// Oracle harness.
// ---------------------------------------------------------------------------

static constexpr uint32_t kMaxTimedDispatches = 64;
struct DispatchTsHook {
    PFN_vkGetDeviceProcAddr realGdpa = nullptr;
    PFN_vkCmdDispatch realCmdDispatch = nullptr;
    PFN_vkCmdWriteTimestamp cmdWriteTs = nullptr;
    VkCommandBuffer targetCmd = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    uint32_t count = 0;
    bool active = false;
};
static DispatchTsHook g_tsHook;

static void VKAPI_CALL HookedCmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
    const bool record = (g_tsHook.active && cmd == g_tsHook.targetCmd &&
                         g_tsHook.cmdWriteTs && g_tsHook.queryPool != VK_NULL_HANDLE &&
                         g_tsHook.count < kMaxTimedDispatches);
    uint32_t slot = 0;
    if (record) {
        slot = g_tsHook.count++;
        g_tsHook.cmdWriteTs(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_tsHook.queryPool, slot * 2u);
    }
    g_tsHook.realCmdDispatch(cmd, x, y, z);
    if (record) {
        g_tsHook.cmdWriteTs(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_tsHook.queryPool, slot * 2u + 1u);
    }
}

static PFN_vkVoidFunction VKAPI_CALL HookedGetDeviceProcAddr(VkDevice dev, const char* name)
{
    if (name && std::strcmp(name, "vkCmdDispatch") == 0 && g_tsHook.realCmdDispatch) {
        return reinterpret_cast<PFN_vkVoidFunction>(&HookedCmdDispatch);
    }
    return g_tsHook.realGdpa ? g_tsHook.realGdpa(dev, name) : nullptr;
}

class OracleHarness {
public:
    Options opts_;
    VulkanApi vk_;
    PfnFfxCreateContext pCreate_ = nullptr;
    PfnFfxDestroyContext pDestroy_ = nullptr;
    PfnFfxConfigure pConfigure_ = nullptr;
    PfnFfxDispatch pDispatch_ = nullptr;
    PfnFfxQuery pQuery_ = nullptr;
    HMODULE providerModule_ = nullptr;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = 0;
    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool queryPool_ = VK_NULL_HANDLE;
    uint32_t timestampValidBits_ = 0;
    bool hasQueryPool_ = false;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    ValidationCounter validation_;
    VkPhysicalDeviceProperties props_{};
    VkPhysicalDeviceMemoryProperties memProps_{};
    std::string driverInfo_;
    std::string pciId_;
    std::string driverVer_;
    uint64_t vramMb_ = 0;
    bool uma_ = false;
    bool validationActive_ = false;
    bool hasSurfaceExt_ = false;
    bool swapchainEnabled_ = false;
    bool hwFloat16_ = false;
    bool hwInt16_ = false;
    bool hwInt8_ = false;
    bool hwStorageWriteNoFmt_ = false;
    bool hwStorageReadNoFmt_ = false;
    bool hwStorageExtFormats_ = false;
    bool hwIntDotProduct_ = false;
    bool hwSeparateDepthStencil_ = false;
    fsr411::vk::VkFuncs vkf_;
    std::vector<ClipFrameParam> clipParams_;

    OracleHarness() = default;
    ~OracleHarness() { Cleanup(); }
    OracleHarness(const OracleHarness&) = delete;
    OracleHarness& operator=(const OracleHarness&) = delete;

    bool InitVulkan(std::string* err);
    bool InitProvider(std::string* err);
    void Cleanup();
    bool RunCase(const TestCase& tc, const std::string& dumpPath, CaseOutcome* out);
    bool RunSingleCaseProvider(const std::string& dllPath, const char* dumpTag,
                               const TestCase& tc, RunResult* out);

private:
    bool CreateImageRes(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                        VkImageCreateFlags createFlags, bool isDepth, VkImageRes* out,
                        std::string* err);
    bool CreateBufferRes(VkDeviceSize size, VkBufferUsageFlags usage, VkBufferRes* out,
                         std::string* err);
    void DestroyImageRes(VkImageRes* img);
    void DestroyBufferRes(VkBufferRes* buf);
    void CmdUploadImage(VkCommandBuffer cmd, const VkImageRes& img, const VkBufferRes& stage,
                        uint32_t w, uint32_t h, uint32_t state, bool firstFrame);
    void CmdLayoutCheck(VkCommandBuffer cmd, const VkImageRes& img, uint32_t state);
};

// ---------------------------------------------------------------------------
// OracleHarness implementation.
// ---------------------------------------------------------------------------

bool OracleHarness::InitVulkan(std::string* err)
{
    vk_.module = LoadLibraryA("vulkan-1.dll");
    if (!vk_.module) {
        *err = "failed to load vulkan-1.dll (GetLastError=" +
               std::to_string((unsigned long)GetLastError()) + ")";
        return false;
    }
    {
        PFN_vkVoidFunction raw =
            reinterpret_cast<PFN_vkVoidFunction>(GetProcAddress(vk_.module, "vkGetInstanceProcAddr"));
        if (!raw) {
            *err = "vulkan-1.dll missing vkGetInstanceProcAddr";
            return false;
        }
        vk_.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(raw);
    }

    if (!LoadGlobalFn(vk_.module, vk_.gipa, "vkCreateInstance", &vk_.CreateInstance)) {
        *err = "missing vkCreateInstance";
        return false;
    }
    if (!LoadGlobalFn(vk_.module, vk_.gipa, "vkEnumerateInstanceLayerProperties",
                      &vk_.EnumerateInstanceLayerProperties)) {
        *err = "missing vkEnumerateInstanceLayerProperties";
        return false;
    }
    if (!LoadGlobalFn(vk_.module, vk_.gipa, "vkEnumerateInstanceExtensionProperties",
                      &vk_.EnumerateInstanceExtensionProperties)) {
        *err = "missing vkEnumerateInstanceExtensionProperties";
        return false;
    }
    LoadGlobalFn(vk_.module, vk_.gipa, "vkEnumerateInstanceVersion", &vk_.EnumerateInstanceVersion);
    if (!LoadGlobalFn(vk_.module, vk_.gipa, "vkGetDeviceProcAddr", &vk_.GetDeviceProcAddr)) {
        *err = "missing vkGetDeviceProcAddr";
        return false;
    }

    hasSurfaceExt_ =
        HasInstanceExtension(vk_.EnumerateInstanceExtensionProperties, VK_KHR_SURFACE_EXTENSION_NAME);
    const bool hasDebugUtilsExt =
        HasInstanceExtension(vk_.EnumerateInstanceExtensionProperties, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    std::vector<const char*> layers;
    if (opts_.validate) {
        if (HasInstanceLayer(vk_.EnumerateInstanceLayerProperties, "VK_LAYER_KHRONOS_validation")) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            validationActive_ = true;
        } else {
            fprintf(stderr, "warning: VK_LAYER_KHRONOS_validation is not installed; "
                            "continuing without validation\n");
        }
    }

    std::vector<const char*> instExts;
    if (hasSurfaceExt_) instExts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
    if (validationActive_ && hasDebugUtilsExt) instExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ffx_vk_oracle";
    app.applicationVersion = 1;
    app.pEngineName = "fsr411";
    app.engineVersion = 1;
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = (uint32_t)layers.size();
    ici.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
    ici.enabledExtensionCount = (uint32_t)instExts.size();
    ici.ppEnabledExtensionNames = instExts.empty() ? nullptr : instExts.data();

    VkResult vr = vk_.CreateInstance(&ici, nullptr, &instance_);
    if (vr != VK_SUCCESS) {
        *err = "vkCreateInstance failed (" + std::to_string((int)vr) + ")";
        return false;
    }

#define LOAD_INST(field) do { \
        if (!LoadInstanceFn(vk_.gipa, instance_, "vk" #field, &vk_.field)) { \
            *err = std::string("missing instance function vk") + #field; \
            return false; \
        } \
    } while (0)
    LOAD_INST(DestroyInstance);
    LOAD_INST(EnumeratePhysicalDevices);
    LOAD_INST(GetPhysicalDeviceProperties);
    LOAD_INST(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(GetPhysicalDeviceFeatures);
    LOAD_INST(GetPhysicalDeviceMemoryProperties);
    LOAD_INST(EnumerateDeviceExtensionProperties);
    LOAD_INST(CreateDevice);
    LOAD_INST(DestroyDevice);
#undef LOAD_INST

    LoadInstanceFn(vk_.gipa, instance_, "vkGetPhysicalDeviceFeatures2", &vk_.GetPhysicalDeviceFeatures2);
    LoadInstanceFn(vk_.gipa, instance_, "vkGetPhysicalDeviceProperties2", &vk_.GetPhysicalDeviceProperties2);
    if (validationActive_ && hasDebugUtilsExt) {
        LoadInstanceFn(vk_.gipa, instance_, "vkCreateDebugUtilsMessengerEXT",
                       &vk_.CreateDebugUtilsMessengerEXT);
        LoadInstanceFn(vk_.gipa, instance_, "vkDestroyDebugUtilsMessengerEXT",
                       &vk_.DestroyDebugUtilsMessengerEXT);
    }
    if (validationActive_ && vk_.CreateDebugUtilsMessengerEXT) {
        VkDebugUtilsMessengerCreateInfoEXT mci{};
        mci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        mci.pfnUserCallback = DebugUtilsCallback;
        mci.pUserData = &validation_;
        vr = vk_.CreateDebugUtilsMessengerEXT(instance_, &mci, nullptr, &debugMessenger_);
        if (vr != VK_SUCCESS) {
            debugMessenger_ = VK_NULL_HANDLE;
            fprintf(stderr, "warning: vkCreateDebugUtilsMessengerEXT failed (%d)\n", (int)vr);
        }
    }

    uint32_t devCount = 0;
    vr = vk_.EnumeratePhysicalDevices(instance_, &devCount, nullptr);
    if (vr != VK_SUCCESS || devCount == 0) {
        *err = "no Vulkan physical devices found";
        return false;
    }
    std::vector<VkPhysicalDevice> devs(devCount);
    vr = vk_.EnumeratePhysicalDevices(instance_, &devCount, devs.data());
    if (vr != VK_SUCCESS) {
        *err = "vkEnumeratePhysicalDevices failed (" + std::to_string((int)vr) + ")";
        return false;
    }
    std::string adapterFilter = opts_.adapter;
    if (adapterFilter.empty()) {
        char envBuf[256] = {0};
        if (GetEnvironmentVariableA("FSR411_ADAPTER", envBuf, (DWORD)sizeof envBuf) > 0)
            adapterFilter = envBuf;
    }
    const std::string wantAdapter = Lower(adapterFilter);
    const bool wantWarp = opts_.warp || (wantAdapter == "warp");

    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties pdProps{};
        vk_.GetPhysicalDeviceProperties(pd, &pdProps);
        if (wantWarp) {
            if (pdProps.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        } else if (!wantAdapter.empty()) {
            const std::string name = Lower(pdProps.deviceName);
            if (name.find(wantAdapter) == std::string::npos) continue;
        }

        uint32_t qCount = 0;
        vk_.GetPhysicalDeviceQueueFamilyProperties(pd, &qCount, nullptr);
        if (qCount == 0) continue;
        std::vector<VkQueueFamilyProperties> qfs(qCount);
        vk_.GetPhysicalDeviceQueueFamilyProperties(pd, &qCount, qfs.data());
        int graphicsCompute = -1, computeOnly = -1;
        for (uint32_t i = 0; i < qCount; ++i) {
            const VkQueueFlags fl = qfs[i].queueFlags;
            if (!(fl & VK_QUEUE_COMPUTE_BIT)) continue;
            if (fl & VK_QUEUE_GRAPHICS_BIT) {
                graphicsCompute = (int)i;
                break;
            }
            if (computeOnly < 0) computeOnly = (int)i;
        }
        const int best = graphicsCompute >= 0 ? graphicsCompute : computeOnly;
        if (best >= 0) {
            phys_ = pd;
            queueFamily_ = (uint32_t)best;
            timestampValidBits_ = qfs[best].timestampValidBits;
            break;
        }
    }
    if (phys_ == VK_NULL_HANDLE) {
        if (wantWarp)
            *err = "no CPU/WARP Vulkan physical device found";
        else if (!adapterFilter.empty())
            *err = "no Vulkan physical device matching adapter filter '" + adapterFilter + "'";
        else
            *err = "no physical device with a compute-capable queue family";
        return false;
    }

    vk_.GetPhysicalDeviceProperties(phys_, &props_);
    vk_.GetPhysicalDeviceMemoryProperties(phys_, &memProps_);

    driverInfo_.clear();
    if (props_.apiVersion >= VK_API_VERSION_1_2 && vk_.GetPhysicalDeviceProperties2) {
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        VkPhysicalDeviceDriverProperties drv{};
        drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        p2.pNext = &drv;
        vk_.GetPhysicalDeviceProperties2(phys_, &p2);
        driverInfo_.assign(drv.driverInfo);
    }
    pciId_ = FormatPciId(props_.vendorID, props_.deviceID);
    if (!driverInfo_.empty()) {
        driverVer_ = driverInfo_;
    } else {
        char buf[32];
        snprintf(buf, sizeof buf, "0x%08x", (unsigned)props_.driverVersion);
        driverVer_ = buf;
    }
    uint64_t devLocalBytes = 0;
    for (uint32_t i = 0; i < memProps_.memoryHeapCount; ++i) {
        if (memProps_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            devLocalBytes += (uint64_t)memProps_.memoryHeaps[i].size;
    }
    vramMb_ = devLocalBytes / (1024ull * 1024ull);
    uma_ = (props_.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);

    // Query hardware features and enable the subset this provider can use.
    VkPhysicalDeviceFeatures baseFeatures{};
    vk_.GetPhysicalDeviceFeatures(phys_, &baseFeatures);
    hwInt16_ = baseFeatures.shaderInt16 != VK_FALSE;
    hwStorageWriteNoFmt_ = baseFeatures.shaderStorageImageWriteWithoutFormat != VK_FALSE;
    hwStorageReadNoFmt_ = baseFeatures.shaderStorageImageReadWithoutFormat != VK_FALSE;
    hwStorageExtFormats_ = baseFeatures.shaderStorageImageExtendedFormats != VK_FALSE;

    VkPhysicalDeviceFeatures2 devF2{};
    devF2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan12Features dev12{};
    dev12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features dev13{};
    dev13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR devDot{};
    devDot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
    bool enableIntDotExt = false;

    if (props_.apiVersion >= VK_API_VERSION_1_1) {
        if (!vk_.GetPhysicalDeviceFeatures2) {
            *err = "missing vkGetPhysicalDeviceFeatures2 for Vulkan 1.1+ device";
            return false;
        }
        VkPhysicalDeviceFeatures2 q2{};
        q2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        VkPhysicalDeviceVulkan12Features q12{};
        q12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan13Features q13{};
        q13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR qdot{};
        qdot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;

        void* chain = nullptr;
        if (props_.apiVersion >= VK_API_VERSION_1_3) {
            q13.pNext = chain;
            chain = &q13;
        } else if (props_.apiVersion >= VK_API_VERSION_1_2) {
            qdot.pNext = chain;
            chain = &qdot;
        }
        if (props_.apiVersion >= VK_API_VERSION_1_2) {
            q12.pNext = chain;
            chain = &q12;
        }
        q2.pNext = chain;
        vk_.GetPhysicalDeviceFeatures2(phys_, &q2);

        if (props_.apiVersion >= VK_API_VERSION_1_2) {
            hwFloat16_ = q12.shaderFloat16 != VK_FALSE;
            hwInt8_ = q12.shaderInt8 != VK_FALSE;
            hwSeparateDepthStencil_ = q12.separateDepthStencilLayouts != VK_FALSE;
        }
        if (props_.apiVersion >= VK_API_VERSION_1_3) {
            hwIntDotProduct_ = q13.shaderIntegerDotProduct != VK_FALSE;
        } else if (props_.apiVersion >= VK_API_VERSION_1_2) {
            hwIntDotProduct_ = qdot.shaderIntegerDotProduct != VK_FALSE;
        }

        devF2.features.shaderInt16 = hwInt16_ ? VK_TRUE : VK_FALSE;
        devF2.features.shaderStorageImageWriteWithoutFormat = hwStorageWriteNoFmt_ ? VK_TRUE : VK_FALSE;
        devF2.features.shaderStorageImageReadWithoutFormat = hwStorageReadNoFmt_ ? VK_TRUE : VK_FALSE;
        devF2.features.shaderStorageImageExtendedFormats = hwStorageExtFormats_ ? VK_TRUE : VK_FALSE;
        if (props_.apiVersion >= VK_API_VERSION_1_2) {
            dev12.shaderFloat16 = hwFloat16_ ? VK_TRUE : VK_FALSE;
            dev12.shaderInt8 = hwInt8_ ? VK_TRUE : VK_FALSE;
            dev12.separateDepthStencilLayouts = hwSeparateDepthStencil_ ? VK_TRUE : VK_FALSE;
            devF2.pNext = &dev12;
            if (props_.apiVersion >= VK_API_VERSION_1_3) {
                dev13.shaderIntegerDotProduct = hwIntDotProduct_ ? VK_TRUE : VK_FALSE;
                dev12.pNext = &dev13;
            } else if (hwIntDotProduct_ &&
                       HasDeviceExtension(vk_.EnumerateDeviceExtensionProperties, phys_,
                                          VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
                // 1.2: integer dot product is provided by the KHR extension.
                enableIntDotExt = true;
                devDot.shaderIntegerDotProduct = VK_TRUE;
                dev12.pNext = &devDot;
            } else {
                hwIntDotProduct_ = false;
            }
        }
    }

    bool enableSwapchain = false;
    if (hasSurfaceExt_) {
        enableSwapchain = HasDeviceExtension(vk_.EnumerateDeviceExtensionProperties, phys_,
                                             VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    swapchainEnabled_ = enableSwapchain;

    std::vector<const char*> devExts;
    if (enableSwapchain) devExts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (enableIntDotExt) devExts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);

    const float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queueFamily_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &queuePriority;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)devExts.size();
    dci.ppEnabledExtensionNames = devExts.empty() ? nullptr : devExts.data();
    if (props_.apiVersion >= VK_API_VERSION_1_1) {
        dci.pNext = &devF2;
        dci.pEnabledFeatures = nullptr;
    } else {
        baseFeatures.shaderInt16 = hwInt16_ ? VK_TRUE : VK_FALSE;
        baseFeatures.shaderStorageImageWriteWithoutFormat = hwStorageWriteNoFmt_ ? VK_TRUE : VK_FALSE;
        baseFeatures.shaderStorageImageReadWithoutFormat = hwStorageReadNoFmt_ ? VK_TRUE : VK_FALSE;
        baseFeatures.shaderStorageImageExtendedFormats = hwStorageExtFormats_ ? VK_TRUE : VK_FALSE;
        dci.pEnabledFeatures = &baseFeatures;
    }

    vr = vk_.CreateDevice(phys_, &dci, nullptr, &device_);
    if (vr != VK_SUCCESS) {
        *err = "vkCreateDevice failed (" + std::to_string((int)vr) + ")";
        return false;
    }

#define LOAD_DEV(field) do { \
        if (!LoadDeviceFn(vk_.GetDeviceProcAddr, vk_.gipa, instance_, device_, "vk" #field, &vk_.field)) { \
            *err = std::string("missing device function vk") + #field; \
            return false; \
        } \
    } while (0)
    LOAD_DEV(GetDeviceQueue);
    LOAD_DEV(CreateCommandPool);
    LOAD_DEV(DestroyCommandPool);
    LOAD_DEV(AllocateCommandBuffers);
    LOAD_DEV(FreeCommandBuffers);
    LOAD_DEV(ResetCommandBuffer);
    LOAD_DEV(BeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer);
    LOAD_DEV(QueueSubmit);
    LOAD_DEV(CreateFence);
    LOAD_DEV(DestroyFence);
    LOAD_DEV(WaitForFences);
    LOAD_DEV(ResetFences);
    LOAD_DEV(CreateImage);
    LOAD_DEV(DestroyImage);
    LOAD_DEV(GetImageMemoryRequirements);
    LOAD_DEV(BindImageMemory);
    LOAD_DEV(CreateBuffer);
    LOAD_DEV(DestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements);
    LOAD_DEV(BindBufferMemory);
    LOAD_DEV(AllocateMemory);
    LOAD_DEV(FreeMemory);
    LOAD_DEV(MapMemory);
    LOAD_DEV(UnmapMemory);
    LOAD_DEV(FlushMappedMemoryRanges);
    LOAD_DEV(InvalidateMappedMemoryRanges);
    LOAD_DEV(CmdPipelineBarrier);
    LOAD_DEV(CmdCopyBufferToImage);
    LOAD_DEV(CmdCopyImageToBuffer);
#undef LOAD_DEV

    LoadDeviceFn(vk_.GetDeviceProcAddr, vk_.gipa, instance_, device_,
                 "vkCreateQueryPool", &vk_.CreateQueryPool);
    LoadDeviceFn(vk_.GetDeviceProcAddr, vk_.gipa, instance_, device_,
                 "vkDestroyQueryPool", &vk_.DestroyQueryPool);
    LoadDeviceFn(vk_.GetDeviceProcAddr, vk_.gipa, instance_, device_,
                 "vkCmdResetQueryPool", &vk_.CmdResetQueryPool);
    LoadDeviceFn(vk_.GetDeviceProcAddr, vk_.gipa, instance_, device_,
                 "vkCmdWriteTimestamp", &vk_.CmdWriteTimestamp);
    LoadDeviceFn(vk_.GetDeviceProcAddr, vk_.gipa, instance_, device_,
                 "vkGetQueryPoolResults", &vk_.GetQueryPoolResults);
    LoadDeviceFn(vk_.GetDeviceProcAddr, vk_.gipa, instance_, device_,
                 "vkDeviceWaitIdle", &vk_.DeviceWaitIdle);

    vkf_.CmdPipelineBarrier = vk_.CmdPipelineBarrier;

    vk_.GetDeviceQueue(device_, queueFamily_, 0, &queue_);

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = queueFamily_;
    vr = vk_.CreateCommandPool(device_, &pci, nullptr, &cmdPool_);
    if (vr != VK_SUCCESS) {
        *err = "vkCreateCommandPool failed (" + std::to_string((int)vr) + ")";
        return false;
    }
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = cmdPool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    vr = vk_.AllocateCommandBuffers(device_, &cai, &cmd_);
    if (vr != VK_SUCCESS) {
        *err = "vkAllocateCommandBuffers failed (" + std::to_string((int)vr) + ")";
        return false;
    }
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vr = vk_.CreateFence(device_, &fci, nullptr, &fence_);
    if (vr != VK_SUCCESS) {
        *err = "vkCreateFence failed (" + std::to_string((int)vr) + ")";
        return false;
    }
    if (opts_.stages && props_.limits.timestampPeriod > 0.0f && timestampValidBits_ > 0 &&
        vk_.CreateQueryPool && vk_.DestroyQueryPool && vk_.CmdResetQueryPool &&
        vk_.CmdWriteTimestamp && vk_.GetQueryPoolResults) {
        VkQueryPoolCreateInfo qpi{};
        qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = kMaxTimedDispatches * 2u + 2u;
        if (vk_.CreateQueryPool(device_, &qpi, nullptr, &queryPool_) == VK_SUCCESS) {
            hasQueryPool_ = true;
        } else {
            queryPool_ = VK_NULL_HANDLE;
            hasQueryPool_ = false;
        }
    }
    return true;
}

bool OracleHarness::InitProvider(std::string* err)
{
    providerModule_ = LoadLibraryA(opts_.dll.c_str());
    if (!providerModule_) {
        *err = "failed to load provider DLL '" + opts_.dll + "' (GetLastError=" +
               std::to_string((unsigned long)GetLastError()) + ")";
        return false;
    }
    if (!LoadProcFn(providerModule_, "ffxCreateContext", &pCreate_)) {
        *err = "provider DLL missing ffxCreateContext";
        return false;
    }
    if (!LoadProcFn(providerModule_, "ffxDestroyContext", &pDestroy_)) {
        *err = "provider DLL missing ffxDestroyContext";
        return false;
    }
    if (!LoadProcFn(providerModule_, "ffxConfigure", &pConfigure_)) {
        *err = "provider DLL missing ffxConfigure";
        return false;
    }
    if (!LoadProcFn(providerModule_, "ffxDispatch", &pDispatch_)) {
        *err = "provider DLL missing ffxDispatch";
        return false;
    }
    if (!LoadProcFn(providerModule_, "ffxQuery", &pQuery_)) {
        *err = "provider DLL missing ffxQuery";
        return false;
    }
    return true;
}

void OracleHarness::Cleanup()
{
    if (device_ != VK_NULL_HANDLE) {
        if (queryPool_ != VK_NULL_HANDLE && vk_.DestroyQueryPool) {
            vk_.DestroyQueryPool(device_, queryPool_, nullptr);
            queryPool_ = VK_NULL_HANDLE;
            hasQueryPool_ = false;
        }
        if (fence_ != VK_NULL_HANDLE && vk_.DestroyFence) {
            vk_.DestroyFence(device_, fence_, nullptr);
        }
        if (cmdPool_ != VK_NULL_HANDLE && vk_.DestroyCommandPool) {
            vk_.DestroyCommandPool(device_, cmdPool_, nullptr);
        }
        if (vk_.DestroyDevice) vk_.DestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
        queue_ = VK_NULL_HANDLE;
        cmdPool_ = VK_NULL_HANDLE;
        cmd_ = VK_NULL_HANDLE;
        fence_ = VK_NULL_HANDLE;
    }
    if (providerModule_) {
        FreeLibrary(providerModule_);
        providerModule_ = nullptr;
    }
    pCreate_ = nullptr;
    pDestroy_ = nullptr;
    pConfigure_ = nullptr;
    pDispatch_ = nullptr;
    pQuery_ = nullptr;
    if (debugMessenger_ != VK_NULL_HANDLE && vk_.DestroyDebugUtilsMessengerEXT &&
        instance_ != VK_NULL_HANDLE) {
        vk_.DestroyDebugUtilsMessengerEXT(instance_, debugMessenger_, nullptr);
        debugMessenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE && vk_.DestroyInstance) {
        vk_.DestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    if (vk_.module) {
        FreeLibrary(vk_.module);
        vk_.module = nullptr;
    }
}

bool OracleHarness::CreateImageRes(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                                   VkImageCreateFlags createFlags, bool isDepth, VkImageRes* out,
                                   std::string* err)
{
    *out = VkImageRes{};
    const uint32_t bpp = FormatTexelSize(fmt);
    if (bpp == 0) {
        *err = "unsupported VkFormat " + std::to_string((int)fmt);
        return false;
    }
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.flags = createFlags;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult vr = vk_.CreateImage(device_, &ci, nullptr, &out->image);
    if (vr != VK_SUCCESS) {
        *err = "vkCreateImage failed (" + std::to_string((int)vr) + ") for format " +
               std::to_string((int)fmt);
        out->image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vk_.GetImageMemoryRequirements(device_, out->image, &req);
    const uint32_t memType = FindMemoryType(memProps_, req.memoryTypeBits, 0,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType == UINT32_MAX) {
        *err = "no suitable image memory type";
        vk_.DestroyImage(device_, out->image, nullptr);
        out->image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memType;
    vr = vk_.AllocateMemory(device_, &ai, nullptr, &out->mem);
    if (vr != VK_SUCCESS) {
        *err = "vkAllocateMemory (image) failed (" + std::to_string((int)vr) + ")";
        vk_.DestroyImage(device_, out->image, nullptr);
        out->image = VK_NULL_HANDLE;
        return false;
    }
    vr = vk_.BindImageMemory(device_, out->image, out->mem, 0);
    if (vr != VK_SUCCESS) {
        *err = "vkBindImageMemory failed (" + std::to_string((int)vr) + ")";
        vk_.FreeMemory(device_, out->mem, nullptr);
        vk_.DestroyImage(device_, out->image, nullptr);
        out->mem = VK_NULL_HANDLE;
        out->image = VK_NULL_HANDLE;
        return false;
    }
    out->format = fmt;
    out->width = w;
    out->height = h;
    out->bpp = bpp;
    out->isDepth = isDepth;
    out->fullAspect = FullAspectFor(fmt, isDepth);
    return true;
}

bool OracleHarness::CreateBufferRes(VkDeviceSize size, VkBufferUsageFlags usage, VkBufferRes* out,
                                    std::string* err)
{
    *out = VkBufferRes{};
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult vr = vk_.CreateBuffer(device_, &ci, nullptr, &out->buffer);
    if (vr != VK_SUCCESS) {
        *err = "vkCreateBuffer failed (" + std::to_string((int)vr) + ")";
        out->buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vk_.GetBufferMemoryRequirements(device_, out->buffer, &req);
    const uint32_t memType = FindMemoryType(memProps_, req.memoryTypeBits,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memType == UINT32_MAX) {
        *err = "no host-visible buffer memory type";
        vk_.DestroyBuffer(device_, out->buffer, nullptr);
        out->buffer = VK_NULL_HANDLE;
        return false;
    }
    out->coherent = (memProps_.memoryTypes[memType].propertyFlags &
                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memType;
    vr = vk_.AllocateMemory(device_, &ai, nullptr, &out->mem);
    if (vr != VK_SUCCESS) {
        *err = "vkAllocateMemory (buffer) failed (" + std::to_string((int)vr) + ")";
        vk_.DestroyBuffer(device_, out->buffer, nullptr);
        out->buffer = VK_NULL_HANDLE;
        return false;
    }
    vr = vk_.BindBufferMemory(device_, out->buffer, out->mem, 0);
    if (vr != VK_SUCCESS) {
        *err = "vkBindBufferMemory failed (" + std::to_string((int)vr) + ")";
        vk_.FreeMemory(device_, out->mem, nullptr);
        vk_.DestroyBuffer(device_, out->buffer, nullptr);
        out->mem = VK_NULL_HANDLE;
        out->buffer = VK_NULL_HANDLE;
        return false;
    }
    vr = vk_.MapMemory(device_, out->mem, 0, VK_WHOLE_SIZE, 0, &out->mapped);
    if (vr != VK_SUCCESS || !out->mapped) {
        *err = "vkMapMemory failed (" + std::to_string((int)vr) + ")";
        vk_.FreeMemory(device_, out->mem, nullptr);
        vk_.DestroyBuffer(device_, out->buffer, nullptr);
        out->mapped = nullptr;
        out->mem = VK_NULL_HANDLE;
        out->buffer = VK_NULL_HANDLE;
        return false;
    }
    out->size = size;
    return true;
}

void OracleHarness::DestroyImageRes(VkImageRes* img)
{
    if (!img) return;
    if (img->image != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE && vk_.DestroyImage) {
        vk_.DestroyImage(device_, img->image, nullptr);
        img->image = VK_NULL_HANDLE;
    }
    if (img->mem != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE && vk_.FreeMemory) {
        vk_.FreeMemory(device_, img->mem, nullptr);
        img->mem = VK_NULL_HANDLE;
    }
}

void OracleHarness::DestroyBufferRes(VkBufferRes* buf)
{
    if (!buf) return;
    if (buf->mapped && device_ != VK_NULL_HANDLE && vk_.UnmapMemory) {
        vk_.UnmapMemory(device_, buf->mem);
        buf->mapped = nullptr;
    }
    if (buf->buffer != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE && vk_.DestroyBuffer) {
        vk_.DestroyBuffer(device_, buf->buffer, nullptr);
        buf->buffer = VK_NULL_HANDLE;
    }
    if (buf->mem != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE && vk_.FreeMemory) {
        vk_.FreeMemory(device_, buf->mem, nullptr);
        buf->mem = VK_NULL_HANDLE;
    }
    buf->size = 0;
    buf->coherent = true;
}

void OracleHarness::CmdUploadImage(VkCommandBuffer cmd, const VkImageRes& img,
                                   const VkBufferRes& stage, uint32_t w, uint32_t h,
                                   uint32_t state, bool firstFrame)
{
    const fsr411::vk::VkStateInfo declared = fsr411::vk::FfxStateToVk(state, img.isDepth);
    if (firstFrame) {
        fsr411::vk::CmdImageBarrier(vkf_, cmd, img.image, img.fullAspect,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_ACCESS_TRANSFER_WRITE_BIT);
    } else {
        const fsr411::vk::VkStateInfo src = fsr411::vk::FfxStateToVkSrc(state, img.isDepth);
        fsr411::vk::CmdImageBarrier(vkf_, cmd, img.image, img.fullAspect,
                                    src.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    src.stageMask, src.accessMask,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;    // tightly packed
    region.bufferImageHeight = 0;  // tightly packed
    region.imageSubresource.aspectMask = img.fullAspect;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {w, h, 1};
    vk_.CmdCopyBufferToImage(cmd, stage.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             1, &region);
    fsr411::vk::CmdImageBarrier(vkf_, cmd, img.image, img.fullAspect,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, declared.layout,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                declared.stageMask, declared.accessMask);
}

void OracleHarness::CmdLayoutCheck(VkCommandBuffer cmd, const VkImageRes& img, uint32_t state)
{
    // Same-layout barrier with non-zero access masks: CmdImageBarrier skips
    // no-op barriers, so this forces validation to verify the provider
    // restored the caller's declared layout before we reuse the image.
    const fsr411::vk::VkStateInfo st = fsr411::vk::FfxStateToVkSrc(state, img.isDepth);
    fsr411::vk::CmdImageBarrier(vkf_, cmd, img.image, img.fullAspect,
                                st.layout, st.layout,
                                st.stageMask, st.accessMask,
                                st.stageMask, st.accessMask);
}

bool OracleHarness::RunCase(const TestCase& tc, const std::string& dumpPath, CaseOutcome* out)
{
    out->ok = true;
    out->error.clear();
    out->lastFnv = 0;

    const uint32_t rw = opts_.renderW, rh = opts_.renderH;
    const uint32_t ow = opts_.upscaleW, oh = opts_.upscaleH;
    const size_t rPixels = (size_t)rw * rh;
    const size_t oPixels = (size_t)ow * oh;
    const uint32_t vErrStart = validation_.errors;

    fsr411::vk::ResolvedFormat colorFmt, depthFmt, mvFmt, outFmt;
    std::string ferr;
    if (!fsr411::vk::ResolveFfxFormat(tc.colorFfxFormat, 0, false, hwSeparateDepthStencil_,
                                      &colorFmt, &ferr)) {
        out->ok = false;
        out->error = "color format: " + ferr;
        return false;
    }
    if (!fsr411::vk::ResolveDepthFormat(tc.depthFfxFormat, tc.depthFfxUsage,
                                        hwSeparateDepthStencil_, &depthFmt, &ferr)) {
        out->ok = false;
        out->error = "depth format: " + ferr;
        return false;
    }
    if (!fsr411::vk::ResolveFfxFormat(tc.mvFfxFormat, 0, false, hwSeparateDepthStencil_,
                                      &mvFmt, &ferr)) {
        out->ok = false;
        out->error = "mv format: " + ferr;
        return false;
    }
    if (!fsr411::vk::ResolveFfxFormat(tc.outputFfxFormat, 0, true, hwSeparateDepthStencil_,
                                      &outFmt, &ferr)) {
        out->ok = false;
        out->error = "output format: " + ferr;
        return false;
    }

    VkImageRes colorImg{}, depthImg{}, mvImg{}, outImg{};
    VkBufferRes colorStage{}, depthStage{}, mvStage{}, readback{};
    ffxContext ctx = nullptr;
    bool ctxCreated = false;
    ffxProvider* vtableProvider = nullptr;
    bool vtableDestroyed = false;

    auto cleanup = [&]() {
        if (ctxCreated) {
            if (!(vtableProvider && vtableDestroyed) && pDestroy_) {
                ffxContext c = ctx;
                const ffxReturnCode_t rc = pDestroy_(&c, nullptr);
                if (rc != FFX_API_RETURN_OK && out->ok) {
                    out->ok = false;
                    out->error = "ffxDestroyContext failed rc=" + std::to_string((unsigned)rc);
                }
                if (c != nullptr && out->ok) {
                    out->ok = false;
                    out->error = "ffxDestroyContext left *ctx non-null";
                }
                ctx = c;
            }
            ctxCreated = false;
        }
        DestroyBufferRes(&readback);
        DestroyBufferRes(&mvStage);
        DestroyBufferRes(&depthStage);
        DestroyBufferRes(&colorStage);
        DestroyImageRes(&outImg);
        DestroyImageRes(&mvImg);
        DestroyImageRes(&depthImg);
        DestroyImageRes(&colorImg);
    };

    auto bail = [&](const std::string& why) -> bool {
        if (out->ok) {
            out->ok = false;
            out->error = why;
        }
        cleanup();
        return false;
    };

    const VkImageUsageFlags colorUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags outputUsage = colorUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    const VkImageUsageFlags depthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                         VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    std::string ierr;
    if (!CreateImageRes(rw, rh, colorFmt.imageFormat, colorUsage, 0, false, &colorImg, &ierr)) {
        return bail("color image: " + ierr);
    }
    if (!CreateImageRes(rw, rh, depthFmt.imageFormat, depthUsage, 0, true, &depthImg, &ierr)) {
        return bail("depth image: " + ierr);
    }
    if (!CreateImageRes(rw, rh, mvFmt.imageFormat, colorUsage, 0, false, &mvImg, &ierr)) {
        return bail("mv image: " + ierr);
    }
    const VkImageCreateFlags outCreateFlags =
        (tc.mutableOutput || outFmt.isSrgb)
            ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)
            : static_cast<VkImageCreateFlags>(0);
    if (!CreateImageRes(ow, oh, outFmt.imageFormat, outputUsage, outCreateFlags, false,
                        &outImg, &ierr)) {
        return bail("output image: " + ierr);
    }

    const uint32_t colorBpp = FormatTexelSize(colorFmt.imageFormat);
    const uint32_t depthBpp = FormatTexelSize(depthFmt.imageFormat);
    const uint32_t mvBpp = FormatTexelSize(mvFmt.imageFormat);
    const uint32_t outBpp = FormatTexelSize(outFmt.imageFormat);
    if (!colorBpp || !depthBpp || !mvBpp || !outBpp) {
        return bail("unsupported image texel size");
    }

    if (!CreateBufferRes((VkDeviceSize)rPixels * colorBpp, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         &colorStage, &ierr)) {
        return bail("color staging: " + ierr);
    }
    if (!CreateBufferRes((VkDeviceSize)rPixels * depthBpp, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         &depthStage, &ierr)) {
        return bail("depth staging: " + ierr);
    }
    if (!CreateBufferRes((VkDeviceSize)rPixels * mvBpp, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         &mvStage, &ierr)) {
        return bail("mv staging: " + ierr);
    }
    if (!CreateBufferRes((VkDeviceSize)oPixels * outBpp, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         &readback, &ierr)) {
        return bail("readback buffer: " + ierr);
    }

    // For the SDK 2.4 vtable ABI case, ask the provider for its version id
    // before creating a context so we can compare provider->GetId().
    uint64_t expectedProviderId = 0;
    if (tc.vtableCheck) {
        uint64_t count = 0;
        ffxQueryDescGetVersions qv{};
        qv.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        qv.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        qv.outputCount = &count;
        qv.versionIds = nullptr;
        qv.versionNames = nullptr;
        ffxReturnCode_t qrc = pQuery_(nullptr, &qv.header);
        if (qrc == FFX_API_RETURN_OK && count > 0) {
            std::vector<uint64_t> ids(count, 0);
            std::vector<const char*> names(count, nullptr);
            qv.outputCount = &count;
            qv.versionIds = ids.data();
            qv.versionNames = names.data();
            qrc = pQuery_(nullptr, &qv.header);
            if (qrc == FFX_API_RETURN_OK && count > 0) expectedProviderId = ids[0];
        }
    }

    // Build the create descriptor chain.
    uint32_t createFlags = 0;
    if (tc.depthInverted) createFlags |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
    if (tc.autoExposure) createFlags |= FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    if (tc.mvjc) createFlags |= FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION;
    if (tc.colorspace == 1) createFlags |= FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;

    uint32_t dispatchFlags = 0;
    if (tc.colorspace == 2) dispatchFlags |= FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB;
    else if (tc.colorspace == 3) dispatchFlags |= FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_PQ;

    ffxCreateContextDescUpscale upscaleDesc{};
    upscaleDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    upscaleDesc.header.pNext = nullptr;
    upscaleDesc.flags = createFlags;
    upscaleDesc.maxRenderSize = {rw, rh};
    upscaleDesc.maxUpscaleSize = {ow, oh};
    upscaleDesc.fpMessage = nullptr;

    ffxCreateContextDescUpscaleVersion versionDesc{};
    versionDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
    versionDesc.header.pNext = nullptr;
    versionDesc.version = FFX_UPSCALER_VERSION;

    ffxCreateBackendVKDesc newBackend{};
    newBackend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    newBackend.header.pNext = nullptr;
    newBackend.deviceContext.vkDevice = device_;
    newBackend.deviceContext.vkPhysicalDevice = phys_;
    newBackend.deviceContext.vkDeviceProcAddr = vk_.GetDeviceProcAddr;

    ffxCreateBackendVKDesc_DEPRECATED legacyBackend{};
    legacyBackend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED;
    legacyBackend.header.pNext = nullptr;
    legacyBackend.vkDevice = device_;
    legacyBackend.vkPhysicalDevice = phys_;
    legacyBackend.vkDeviceProcAddr = vk_.GetDeviceProcAddr;

    ffxCreateContextDescHeader* backendHeader =
        tc.legacyDesc ? &legacyBackend.header : &newBackend.header;
    if (tc.useVersionDesc) {
        versionDesc.header.pNext = backendHeader;
        upscaleDesc.header.pNext = &versionDesc.header;
    } else {
        upscaleDesc.header.pNext = backendHeader;
    }

    const ffxReturnCode_t crc = pCreate_(&ctx, &upscaleDesc.header, nullptr);
    if (crc != FFX_API_RETURN_OK || ctx == nullptr) {
        return bail("ffxCreateContext failed rc=" + std::to_string((unsigned)crc) +
                    (ctx == nullptr ? " (null context)" : ""));
    }
    ctxCreated = true;

    if (validation_.errors > vErrStart) {
        return bail("validation layer reported errors after context creation");
    }

    bool useVtable = false;
    if (tc.vtableCheck) {
        if (expectedProviderId == 0) {
            // Retry the version query now that a context exists.
            uint64_t count = 0;
            ffxQueryDescGetVersions qv{};
            qv.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
            qv.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
            qv.outputCount = &count;
            ffxReturnCode_t qrc = pQuery_(&ctx, &qv.header);
            if (qrc == FFX_API_RETURN_OK && count > 0) {
                std::vector<uint64_t> ids(count, 0);
                std::vector<const char*> names(count, nullptr);
                qv.outputCount = &count;
                qv.versionIds = ids.data();
                qv.versionNames = names.data();
                qrc = pQuery_(&ctx, &qv.header);
                if (qrc == FFX_API_RETURN_OK && count > 0) expectedProviderId = ids[0];
            }
        }
        if (expectedProviderId == 0) {
            fprintf(stderr, "warning: ffxQuery GET_VERSIONS returned no version id; "
                            "skipping exact GetId compare\n");
        }
        InternalContextHeader* ich = reinterpret_cast<InternalContextHeader*>(ctx);
        ffxProvider* p = ich ? ich->provider : nullptr;
        if (!p) return bail("vtable: InternalContextHeader::provider is null");
        const uint64_t id = p->GetId();
        const char* vn = p->GetVersionName();
        printf("  provider vtable: id=0x%s version=%s\n", Hex64(id).c_str(), vn ? vn : "(null)");
        if (expectedProviderId != 0 && id != expectedProviderId) {
            return bail("vtable: provider->GetId() mismatch (expected 0x" +
                        Hex64(expectedProviderId) + ", got 0x" + Hex64(id) + ")");
        }
        if (id == 0) return bail("vtable: provider->GetId() is zero");
        if (!vn || !vn[0]) return bail("vtable: provider->GetVersionName() is null/empty");
        if (!p->CanProvide(FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE)) {
            return bail("vtable: provider->CanProvide(UPSCALE) returned false");
        }
        vtableProvider = p;
        useVtable = true;
    }

    std::vector<uint8_t> colorCanon, depthCanon, mvCanon;
    std::vector<uint8_t> colorUpload, depthUpload, mvUpload;

    auto flushStage = [&](const VkBufferRes& b) {
        if (b.coherent) return;
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = b.mem;
        r.offset = 0;
        r.size = VK_WHOLE_SIZE;
        vk_.FlushMappedMemoryRanges(device_, 1, &r);
    };

    for (int f = 0; f < opts_.frames; ++f) {
        std::string gerr;
        if (!GenFrameInputs(opts_, f, rw, rh, colorCanon, depthCanon, mvCanon, &gerr)) {
            return bail(gerr);
        }
        std::string cerr;
        if (!ConvertColorForVkFormat(colorFmt.imageFormat, colorCanon, rPixels, colorUpload, &cerr)) {
            return bail(cerr);
        }
        if (!ConvertDepthForVkFormat(depthFmt.imageFormat, depthCanon, rPixels, depthUpload, &cerr)) {
            return bail(cerr);
        }
        if (!ConvertMvForVkFormat(mvFmt.imageFormat, mvCanon, rPixels, mvUpload, &cerr)) {
            return bail(cerr);
        }

        memcpy(colorStage.mapped, colorUpload.data(), colorUpload.size());
        memcpy(depthStage.mapped, depthUpload.data(), depthUpload.size());
        memcpy(mvStage.mapped, mvUpload.data(), mvUpload.size());
        flushStage(colorStage);
        flushStage(depthStage);
        flushStage(mvStage);

        VkResult vr = vk_.ResetCommandBuffer(cmd_, 0);
        if (vr != VK_SUCCESS) {
            return bail("vkResetCommandBuffer failed (" + std::to_string((int)vr) + ")");
        }
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vr = vk_.BeginCommandBuffer(cmd_, &cbi);
        if (vr != VK_SUCCESS) {
            return bail("vkBeginCommandBuffer failed (" + std::to_string((int)vr) + ")");
        }

        CmdUploadImage(cmd_, colorImg, colorStage, rw, rh, tc.colorState, f == 0);
        CmdUploadImage(cmd_, depthImg, depthStage, rw, rh, tc.depthState, f == 0);
        CmdUploadImage(cmd_, mvImg, mvStage, rw, rh, tc.mvState, f == 0);

        if (f == 0) {
            const fsr411::vk::VkStateInfo odst = fsr411::vk::FfxStateToVk(tc.outputState, false);
            fsr411::vk::CmdImageBarrier(vkf_, cmd_, outImg.image, outImg.fullAspect,
                                        VK_IMAGE_LAYOUT_UNDEFINED, odst.layout,
                                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                                        odst.stageMask, odst.accessMask);
        }

        ffxDispatchDescUpscale dd{};
        dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        dd.header.pNext = nullptr;
        dd.commandList = reinterpret_cast<void*>(cmd_);
        dd.color = MakeFfxResource(colorImg.image, tc.colorFfxFormat, rw, rh, tc.colorState, 0);
        dd.depth = MakeFfxResource(depthImg.image, tc.depthFfxFormat, rw, rh, tc.depthState,
                                   tc.depthFfxUsage);
        dd.motionVectors = MakeFfxResource(mvImg.image, tc.mvFfxFormat, rw, rh, tc.mvState, 0);
        dd.exposure = FfxApiResource{};
        dd.reactive = FfxApiResource{};
        dd.transparencyAndComposition = FfxApiResource{};
        dd.output = MakeFfxResource(outImg.image, tc.outputFfxFormat, ow, oh, tc.outputState, 0);
        dd.renderSize = {rw, rh};
        dd.upscaleSize = {ow, oh};
        float jx = -(Halton(f + 1, 2) - 0.5f);
        float jy = -(Halton(f + 1, 3) - 0.5f);
        float preExposure = 1.0f;
        if (f >= 0 && (size_t)f < clipParams_.size()) {
            jx = clipParams_[(size_t)f].jx;
            jy = clipParams_[(size_t)f].jy;
            preExposure = clipParams_[(size_t)f].preExposure;
        }
        dd.jitterOffset = {jx, jy};
        dd.motionVectorScale = {(float)rw, (float)rh};
        dd.enableSharpening = tc.hasSharpen;
        dd.sharpness = tc.hasSharpen ? tc.sharpen : 0.0f;
        dd.frameTimeDelta = 16.666f;
        dd.preExposure = preExposure;
        dd.reset = (f == 0);
        dd.cameraNear = 0.1f;
        dd.cameraFar = 1000.0f;
        dd.cameraFovAngleVertical = 1.047f;
        dd.viewSpaceToMetersFactor = 1.0f;
        dd.flags = dispatchFlags;

        const ffxReturnCode_t drc = useVtable ? vtableProvider->Dispatch(&ctx, &dd.header)
                                              : pDispatch_(&ctx, &dd.header);
        if (drc != FFX_API_RETURN_OK) {
            // Finish the open command buffer so the device stays consistent.
            vk_.EndCommandBuffer(cmd_);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd_;
            vk_.ResetFences(device_, 1, &fence_);
            if (vk_.QueueSubmit(queue_, 1, &si, fence_) == VK_SUCCESS) {
                vk_.WaitForFences(device_, 1, &fence_, VK_TRUE, ~0ull);
            }
            return bail("ffxDispatch failed rc=" + std::to_string((unsigned)drc));
        }

        // Verify the provider restored every input to its declared state.
        CmdLayoutCheck(cmd_, colorImg, tc.colorState);
        CmdLayoutCheck(cmd_, depthImg, tc.depthState);
        CmdLayoutCheck(cmd_, mvImg, tc.mvState);

        // Read back the output, transitioning FROM the caller's declared state.
        const fsr411::vk::VkStateInfo osrc = fsr411::vk::FfxStateToVkSrc(tc.outputState, false);
        fsr411::vk::CmdImageBarrier(vkf_, cmd_, outImg.image, outImg.fullAspect,
                                    osrc.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    osrc.stageMask, osrc.accessMask,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy rcopy{};
        rcopy.bufferOffset = 0;
        rcopy.bufferRowLength = 0;
        rcopy.bufferImageHeight = 0;
        rcopy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        rcopy.imageSubresource.mipLevel = 0;
        rcopy.imageSubresource.baseArrayLayer = 0;
        rcopy.imageSubresource.layerCount = 1;
        rcopy.imageOffset = {0, 0, 0};
        rcopy.imageExtent = {ow, oh, 1};
        vk_.CmdCopyImageToBuffer(cmd_, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 readback.buffer, 1, &rcopy);
        const fsr411::vk::VkStateInfo odst = fsr411::vk::FfxStateToVk(tc.outputState, false);
        fsr411::vk::CmdImageBarrier(vkf_, cmd_, outImg.image, outImg.fullAspect,
                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, odst.layout,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                    odst.stageMask, odst.accessMask);

        vr = vk_.EndCommandBuffer(cmd_);
        if (vr != VK_SUCCESS) {
            return bail("vkEndCommandBuffer failed (" + std::to_string((int)vr) + ")");
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        vr = vk_.ResetFences(device_, 1, &fence_);
        if (vr != VK_SUCCESS) {
            return bail("vkResetFences failed (" + std::to_string((int)vr) + ")");
        }
        vr = vk_.QueueSubmit(queue_, 1, &si, fence_);
        if (vr != VK_SUCCESS) {
            return bail("vkQueueSubmit failed (" + std::to_string((int)vr) + ")");
        }
        vr = vk_.WaitForFences(device_, 1, &fence_, VK_TRUE, ~0ull);
        if (vr != VK_SUCCESS) {
            return bail("vkWaitForFences failed (" + std::to_string((int)vr) + ")");
        }

        const VkDeviceSize outBytes = (VkDeviceSize)oPixels * outBpp;
        if (!readback.coherent) {
            VkMappedMemoryRange r{};
            r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            r.memory = readback.mem;
            r.offset = 0;
            r.size = VK_WHOLE_SIZE;
            vk_.InvalidateMappedMemoryRanges(device_, 1, &r);
        }
        const uint8_t* rb = static_cast<const uint8_t*>(readback.mapped);
        FrameStats st{};
        std::string serr;
        if (!ComputeFrameStats(outFmt.imageFormat, rb, ow, oh, &st, &serr)) {
            return bail(serr);
        }
        out->lastFnv = st.fnv;
        printf("  frame %d: rc=%u fnv=%016llx nz=%llu/%llu (%.4f) naninf=%llu "
               "min=%.6g max=%.6g mean=%.6g\n",
               f, (unsigned)drc, (unsigned long long)st.fnv,
               (unsigned long long)st.nonZero, (unsigned long long)oPixels,
               (double)st.nonZero / (double)oPixels, (unsigned long long)st.nanInf,
               st.minVal, st.maxVal, st.meanVal);
        if (st.nanInf > 0) {
            return bail("frame " + std::to_string(f) + ": output contains " +
                        std::to_string((unsigned long long)st.nanInf) + " NaN/Inf pixels");
        }
        if (st.nonZero == 0) {
            return bail("frame " + std::to_string(f) + ": output is all black/zero");
        }
        if (validation_.errors > vErrStart) {
            return bail("validation layer reported errors on frame " + std::to_string(f));
        }
        if (f == opts_.frames - 1 && !dumpPath.empty()) {
            std::string werr;
            if (!WriteFileBytes(dumpPath, rb, (size_t)outBytes, &werr)) {
                return bail("dump-out: " + werr);
            }
            printf("  dumped %s (%llu bytes, VkFormat %d)\n", dumpPath.c_str(),
                   (unsigned long long)outBytes, (int)outFmt.imageFormat);
        }
    }

    if (tc.vtableCheck) {
        ffxQueryDescUpscaleGetResourceRequirements qreq{};
        qreq.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS;
        const ffxReturnCode_t qrc = vtableProvider->Query(&ctx, &qreq.header);
        if (qrc != FFX_API_RETURN_OK) {
            return bail("vtable: provider->Query(GET_RESOURCE_REQUIREMENTS) failed rc=" +
                        std::to_string((unsigned)qrc));
        }
        if (qreq.required_resources == 0) {
            return bail("vtable: provider->Query returned required_resources=0");
        }
        printf("  provider query: required_resources=0x%llx optional_resources=0x%llx\n",
               (unsigned long long)qreq.required_resources,
               (unsigned long long)qreq.optional_resources);

        Allocator alloc{nullptr};
        const ffxReturnCode_t drc = vtableProvider->DestroyContext(&ctx, alloc);
        if (drc != FFX_API_RETURN_OK) {
            return bail("vtable: provider->DestroyContext failed rc=" +
                        std::to_string((unsigned)drc));
        }
        if (ctx != nullptr) {
            return bail("vtable: provider->DestroyContext left *ctx non-null");
        }
        vtableDestroyed = true;
    }

    cleanup();
    if (out->ok && validation_.errors > vErrStart) {
        out->ok = false;
        out->error = "validation layer reported errors (" +
                     std::to_string(validation_.errors - vErrStart) + ")";
    }
    return out->ok;
}

bool OracleHarness::RunSingleCaseProvider(const std::string& dllPath, const char* dumpTag,
                                          const TestCase& tc, RunResult* out)
{
    *out = RunResult{};
    out->dll_name = BaseName(dllPath);
    out->adapter = props_.deviceName;
    out->pci_id = pciId_;
    out->driver_version = driverVer_;
    out->vram_mb = vramMb_;
    out->uma = uma_;
    out->stable_power_active = false;
    out->warmup_frames = opts_.warmup;

    if (!opts_.dumpDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(opts_.dumpDir), ec);
        if (ec) {
            out->setup_error = true;
            out->error = "dump-dir: cannot create directory " + opts_.dumpDir;
            return false;
        }
    }

    HMODULE mod = LoadLibraryA(dllPath.c_str());
    if (!mod) {
        out->setup_error = true;
        out->error = "LoadLibrary failed (GetLastError=" +
                     std::to_string((unsigned long)GetLastError()) + ")";
        return false;
    }

    PfnFfxCreateContext pCreate = nullptr;
    PfnFfxDestroyContext pDestroy = nullptr;
    PfnFfxDispatch pDispatch = nullptr;
    PfnFfxQuery pQuery = nullptr;
    LoadProcFn(mod, "ffxCreateContext", &pCreate);
    LoadProcFn(mod, "ffxDestroyContext", &pDestroy);
    LoadProcFn(mod, "ffxDispatch", &pDispatch);
    LoadProcFn(mod, "ffxQuery", &pQuery);
    typedef int (*PfnDebugSavePlane)(int, const char*);
    PfnDebugSavePlane pSavePlane = nullptr;
    LoadProcFn(mod, "fsr411_debug_save_plane", &pSavePlane);
    typedef int (*PfnDebugSaveStage)(int, const char*);
    PfnDebugSaveStage pSaveStage = nullptr;
    LoadProcFn(mod, "fsr411_debug_save_stage", &pSaveStage);
    if (!pCreate || !pDestroy || !pDispatch || !pQuery) {
        out->setup_error = true;
        out->error = "provider DLL is missing required FFX exports";
        FreeLibrary(mod);
        return false;
    }

    // Provider version (GET_VERSIONS query).
    {
        uint64_t count = 0;
        ffxQueryDescGetVersions qv{};
        qv.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        qv.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        qv.outputCount = &count;
        ffxReturnCode_t qrc = pQuery(nullptr, &qv.header);
        if (qrc == FFX_API_RETURN_OK && count > 0 && count < 64) {
            std::vector<uint64_t> ids((size_t)count, 0);
            std::vector<const char*> names((size_t)count, nullptr);
            qv.outputCount = &count;
            qv.versionIds = ids.data();
            qv.versionNames = names.data();
            qrc = pQuery(nullptr, &qv.header);
            if (qrc == FFX_API_RETURN_OK && count > 0) {
                out->provider_version_id = ids[0];
                if (names[0]) out->provider_version = names[0];
            }
        }
    }

    const uint32_t rw = opts_.renderW, rh = opts_.renderH;
    const uint32_t ow = opts_.upscaleW, oh = opts_.upscaleH;
    const size_t rPixels = (size_t)rw * rh;
    const size_t oPixels = (size_t)ow * oh;
    const uint32_t vErrStart = validation_.errors;

    fsr411::vk::ResolvedFormat colorFmt, depthFmt, mvFmt, outFmt;
    std::string ferr;
    if (!fsr411::vk::ResolveFfxFormat(tc.colorFfxFormat, 0, false, hwSeparateDepthStencil_,
                                      &colorFmt, &ferr) ||
        !fsr411::vk::ResolveDepthFormat(tc.depthFfxFormat, tc.depthFfxUsage,
                                        hwSeparateDepthStencil_, &depthFmt, &ferr) ||
        !fsr411::vk::ResolveFfxFormat(tc.mvFfxFormat, 0, false, hwSeparateDepthStencil_,
                                      &mvFmt, &ferr) ||
        !fsr411::vk::ResolveFfxFormat(tc.outputFfxFormat, 0, true, hwSeparateDepthStencil_,
                                      &outFmt, &ferr)) {
        out->setup_error = true;
        out->error = "format resolution failed: " + ferr;
        FreeLibrary(mod);
        return false;
    }

    VkImageRes colorImg{}, depthImg{}, mvImg{}, outImg{}, expoImg{};
    VkBufferRes colorStage{}, depthStage{}, mvStage{}, expoStage{}, readback{};
    uint32_t expoFfxFmt = 0;
    uint32_t expoW = opts_.exposure1x1 ? 1u : 2u;
    bool haveExpo = !opts_.exposureFormat.empty();
    ffxContext ctx = nullptr;
    bool ctxCreated = false;

    auto cleanup = [&]() {
        if (ctxCreated) {
            ffxContext c = ctx;
            pDestroy(&c, nullptr);
            ctxCreated = false;
        }
        if (vk_.DeviceWaitIdle) vk_.DeviceWaitIdle(device_);
        DestroyBufferRes(&readback);
        DestroyBufferRes(&expoStage);
        DestroyBufferRes(&mvStage);
        DestroyBufferRes(&depthStage);
        DestroyBufferRes(&colorStage);
        DestroyImageRes(&expoImg);
        DestroyImageRes(&outImg);
        DestroyImageRes(&mvImg);
        DestroyImageRes(&depthImg);
        DestroyImageRes(&colorImg);
        FreeLibrary(mod);
    };

    const VkImageUsageFlags colorUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags outputUsage = colorUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    const VkImageUsageFlags depthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                         VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    std::string ierr;
    if (!CreateImageRes(rw, rh, colorFmt.imageFormat, colorUsage, 0, false, &colorImg, &ierr) ||
        !CreateImageRes(rw, rh, depthFmt.imageFormat, depthUsage, 0, true, &depthImg, &ierr) ||
        !CreateImageRes(rw, rh, mvFmt.imageFormat, colorUsage, 0, false, &mvImg, &ierr) ||
        !CreateImageRes(ow, oh, outFmt.imageFormat, outputUsage, 0, false, &outImg, &ierr)) {
        out->setup_error = true;
        out->error = "image creation failed: " + ierr;
        cleanup();
        return false;
    }

    const uint32_t colorBpp = FormatTexelSize(colorFmt.imageFormat);
    const uint32_t depthBpp = FormatTexelSize(depthFmt.imageFormat);
    const uint32_t mvBpp = FormatTexelSize(mvFmt.imageFormat);
    const uint32_t outBpp = FormatTexelSize(outFmt.imageFormat);
    if (!colorBpp || !depthBpp || !mvBpp || !outBpp ||
        !CreateBufferRes((VkDeviceSize)rPixels * colorBpp, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         &colorStage, &ierr) ||
        !CreateBufferRes((VkDeviceSize)rPixels * depthBpp, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         &depthStage, &ierr) ||
        !CreateBufferRes((VkDeviceSize)rPixels * mvBpp, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         &mvStage, &ierr) ||
        !CreateBufferRes((VkDeviceSize)oPixels * outBpp, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         &readback, &ierr)) {
        out->setup_error = true;
        out->error = "staging/readback buffer creation failed: " + ierr;
        cleanup();
        return false;
    }

    auto flushStage = [&](const VkBufferRes& b) {
        if (b.coherent) return;
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = b.mem;
        r.offset = 0;
        r.size = VK_WHOLE_SIZE;
        vk_.FlushMappedMemoryRanges(device_, 1, &r);
    };

    if (haveExpo) {
        VkFormat expoVkFmt = VK_FORMAT_UNDEFINED;
        std::vector<uint8_t> expoBytes;
        BuildExposureBytes(opts_, expoW, &expoFfxFmt, &expoVkFmt, expoBytes);
        const VkImageUsageFlags expoUsage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (!CreateImageRes(expoW, 1, expoVkFmt, expoUsage, 0, false, &expoImg, &ierr) ||
            !CreateBufferRes((VkDeviceSize)expoBytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             &expoStage, &ierr)) {
            out->setup_error = true;
            out->error = "exposure image creation failed: " + ierr;
            cleanup();
            return false;
        }
        memcpy(expoStage.mapped, expoBytes.data(), expoBytes.size());
        flushStage(expoStage);

        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk_.ResetCommandBuffer(cmd_, 0) != VK_SUCCESS ||
            vk_.BeginCommandBuffer(cmd_, &cbi) != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "exposure upload command buffer begin failed";
            cleanup();
            return false;
        }
        CmdUploadImage(cmd_, expoImg, expoStage, expoW, 1,
                       static_cast<uint32_t>(FFX_API_RESOURCE_STATE_COMPUTE_READ), true);
        if (vk_.EndCommandBuffer(cmd_) != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "exposure upload command buffer end failed";
            cleanup();
            return false;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        if (vk_.ResetFences(device_, 1, &fence_) != VK_SUCCESS ||
            vk_.QueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS ||
            vk_.WaitForFences(device_, 1, &fence_, VK_TRUE, ~0ull) != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "exposure upload submit/wait failed";
            cleanup();
            return false;
        }
    }

    // Build create descriptor chain.
    uint32_t createFlags = 0;
    if (tc.hdr) createFlags |= FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE;
    if (tc.depthInverted) createFlags |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
    if (tc.autoExposure) createFlags |= FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    if (tc.drs) createFlags |= FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION;
    if (tc.mvjc) createFlags |= FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION;
    if (tc.colorspace == 1) createFlags |= FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;

    uint32_t dispatchFlags = 0;
    if (tc.colorspace == 2) dispatchFlags |= FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB;
    else if (tc.colorspace == 3) dispatchFlags |= FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_PQ;

    const uint32_t maxRw = tc.drs ? ow : rw;
    const uint32_t maxRh = tc.drs ? oh : rh;

    ffxCreateContextDescUpscale upscaleDesc{};
    upscaleDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    upscaleDesc.header.pNext = nullptr;
    upscaleDesc.flags = createFlags;
    upscaleDesc.maxRenderSize = {maxRw, maxRh};
    upscaleDesc.maxUpscaleSize = {ow, oh};
    upscaleDesc.fpMessage = nullptr;

    PFN_vkGetDeviceProcAddr providerGdpa = vk_.GetDeviceProcAddr;
    if (hasQueryPool_ && queryPool_ != VK_NULL_HANDLE && vk_.GetDeviceProcAddr) {
        PFN_vkCmdDispatch realDispatch =
            reinterpret_cast<PFN_vkCmdDispatch>(vk_.GetDeviceProcAddr(device_, "vkCmdDispatch"));
        if (realDispatch) {
            g_tsHook = DispatchTsHook{};
            g_tsHook.realGdpa = vk_.GetDeviceProcAddr;
            g_tsHook.realCmdDispatch = realDispatch;
            g_tsHook.cmdWriteTs = vk_.CmdWriteTimestamp;
            providerGdpa = &HookedGetDeviceProcAddr;
        }
    }

    ffxOverrideVersion ovVer{};
    ovVer.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
    ovVer.header.pNext = nullptr;
    ovVer.versionId = opts_.versionOverride;

    ffxCreateBackendVKDesc newBackend{};
    newBackend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    newBackend.header.pNext = opts_.versionOverride ? &ovVer.header : nullptr;
    newBackend.deviceContext.vkDevice = device_;
    newBackend.deviceContext.vkPhysicalDevice = phys_;
    newBackend.deviceContext.vkDeviceProcAddr = providerGdpa;

    ffxCreateBackendVKDesc_DEPRECATED legacyBackend{};
    legacyBackend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED;
    legacyBackend.header.pNext = opts_.versionOverride ? &ovVer.header : nullptr;
    legacyBackend.vkDevice = device_;
    legacyBackend.vkPhysicalDevice = phys_;
    legacyBackend.vkDeviceProcAddr = providerGdpa;

    upscaleDesc.header.pNext = tc.legacyDesc ? &legacyBackend.header : &newBackend.header;

    out->create_rc = pCreate(&ctx, &upscaleDesc.header, nullptr);
    if (out->create_rc != FFX_API_RETURN_OK || !ctx) {
        if (validation_.errors > vErrStart) out->validation_failed = true;
        cleanup();
        return true;
    }
    ctxCreated = true;

    // Query active provider version for this context (FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION = 6).
    {
        struct QProvVer {
            ffxQueryDescHeader header;
            uint64_t versionId;
            const char* versionName;
        };
        QProvVer pv{};
        pv.header.type = 6ull;
        pv.header.pNext = nullptr;
        if (pQuery(&ctx, &pv.header) == FFX_API_RETURN_OK && pv.versionName) {
            out->provider_version_id = pv.versionId;
            out->provider_version = pv.versionName;
        }
    }

    const int jitterPhase = (opts_.archetype == "random") ? (int)(opts_.seed % 16u) : 0;
    std::vector<uint8_t> colorCanon, depthCanon, mvCanon;
    std::vector<uint8_t> colorUpload, depthUpload, mvUpload;
    const uint32_t stateRead = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_COMPUTE_READ);
    const uint32_t stateUa = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);

    LARGE_INTEGER qpf{};
    QueryPerformanceFrequency(&qpf);

    for (int f = -opts_.warmup; f < opts_.frames; ++f) {
        const bool isWarm = (f < 0);
        const int logical = isWarm ? 0 : f;
        FrameResult fr;
        fr.frame = f;

        std::string gerr;
        if (!GenFrameInputs(opts_, logical, rw, rh, colorCanon, depthCanon, mvCanon, &gerr)) {
            out->setup_error = true;
            out->error = gerr;
            break;
        }
        std::string cerr;
        if (!ConvertColorForVkFormat(colorFmt.imageFormat, colorCanon, rPixels, colorUpload, &cerr) ||
            !ConvertDepthForVkFormat(depthFmt.imageFormat, depthCanon, rPixels, depthUpload, &cerr) ||
            !ConvertMvForVkFormat(mvFmt.imageFormat, mvCanon, rPixels, mvUpload, &cerr)) {
            out->setup_error = true;
            out->error = cerr;
            break;
        }

        memcpy(colorStage.mapped, colorUpload.data(), colorUpload.size());
        memcpy(depthStage.mapped, depthUpload.data(), depthUpload.size());
        memcpy(mvStage.mapped, mvUpload.data(), mvUpload.size());
        flushStage(colorStage);
        flushStage(depthStage);
        flushStage(mvStage);

        VkResult vr = vk_.ResetCommandBuffer(cmd_, 0);
        if (vr != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "vkResetCommandBuffer failed (" + std::to_string((int)vr) + ")";
            break;
        }
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vr = vk_.BeginCommandBuffer(cmd_, &cbi);
        if (vr != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "vkBeginCommandBuffer failed (" + std::to_string((int)vr) + ")";
            break;
        }

        const bool firstDispatch = (f == -opts_.warmup);
        CmdUploadImage(cmd_, colorImg, colorStage, rw, rh, tc.colorState, firstDispatch);
        CmdUploadImage(cmd_, depthImg, depthStage, rw, rh, tc.depthState, firstDispatch);
        CmdUploadImage(cmd_, mvImg, mvStage, rw, rh, tc.mvState, firstDispatch);
        if (firstDispatch) {
            const fsr411::vk::VkStateInfo odst = fsr411::vk::FfxStateToVk(tc.outputState, false);
            fsr411::vk::CmdImageBarrier(vkf_, cmd_, outImg.image, outImg.fullAspect,
                                        VK_IMAGE_LAYOUT_UNDEFINED, odst.layout,
                                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                                        odst.stageMask, odst.accessMask);
        }

        const bool wantTimestamps = (!isWarm && f == opts_.frames - 1 && hasQueryPool_ &&
                                     queryPool_ != VK_NULL_HANDLE);
        const uint32_t fallbackBase = kMaxTimedDispatches * 2u;
        if (wantTimestamps) {
            vk_.CmdResetQueryPool(cmd_, queryPool_, 0, fallbackBase + 2u);
            vk_.CmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool_, fallbackBase);
            g_tsHook.targetCmd = cmd_;
            g_tsHook.queryPool = queryPool_;
            g_tsHook.count = 0;
            g_tsHook.active = true;
        }

        ffxDispatchDescUpscale dd{};
        dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        dd.header.pNext = nullptr;
        dd.commandList = reinterpret_cast<void*>(cmd_);
        dd.color = MakeFfxResource(colorImg.image, tc.colorFfxFormat, rw, rh, tc.colorState, 0);
        dd.depth = MakeFfxResource(depthImg.image, tc.depthFfxFormat, rw, rh, tc.depthState,
                                   tc.depthFfxUsage);
        dd.motionVectors = MakeFfxResource(mvImg.image, tc.mvFfxFormat, rw, rh, tc.mvState, 0);
        dd.exposure = haveExpo
                          ? MakeFfxResource(expoImg.image, expoFfxFmt, expoW, 1, stateRead, 0)
                          : FfxApiResource{};
        dd.reactive = FfxApiResource{};
        dd.transparencyAndComposition = FfxApiResource{};
        dd.output = MakeFfxResource(outImg.image, tc.outputFfxFormat, ow, oh, tc.outputState, 0);
        dd.renderSize = {rw, rh};
        dd.upscaleSize = {ow, oh};
        const int jitterIndex = logical + 1 + jitterPhase;
        dd.jitterOffset = {-(Halton(jitterIndex, 2) - 0.5f),
                           -(Halton(jitterIndex, 3) - 0.5f)};
        dd.preExposure = 1.0f;
        if (logical >= 0 && (size_t)logical < clipParams_.size()) {
            dd.jitterOffset = {clipParams_[(size_t)logical].jx,
                               clipParams_[(size_t)logical].jy};
            dd.preExposure = clipParams_[(size_t)logical].preExposure;
        }
        dd.motionVectorScale = {(float)rw, (float)rh};
        dd.enableSharpening = tc.hasSharpen;
        dd.sharpness = tc.hasSharpen ? tc.sharpen : 0.0f;
        dd.frameTimeDelta = 16.666f;
        dd.reset = isWarm ? (f == -opts_.warmup) : (f == 0);
        dd.cameraNear = 0.1f;
        dd.cameraFar = 1000.0f;
        dd.cameraFovAngleVertical = 1.047f;
        dd.viewSpaceToMetersFactor = 1.0f;
        dd.flags = dispatchFlags;

        fr.rc = pDispatch(&ctx, &dd.header);
        g_tsHook.active = false;
        if (fr.rc != FFX_API_RETURN_OK) {
            vk_.EndCommandBuffer(cmd_);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd_;
            vk_.ResetFences(device_, 1, &fence_);
            if (vk_.QueueSubmit(queue_, 1, &si, fence_) == VK_SUCCESS) {
                vk_.WaitForFences(device_, 1, &fence_, VK_TRUE, ~0ull);
            }
            if (isWarm) {
                out->setup_error = true;
                out->error = "provider dispatch failed during warmup rc=" + std::to_string((unsigned)fr.rc);
            } else {
                out->frames.push_back(fr);
            }
            break;
        }

        if (wantTimestamps) {
            vk_.CmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, fallbackBase + 1u);
        }

        CmdLayoutCheck(cmd_, colorImg, tc.colorState);
        CmdLayoutCheck(cmd_, depthImg, tc.depthState);
        CmdLayoutCheck(cmd_, mvImg, tc.mvState);
        if (haveExpo) CmdLayoutCheck(cmd_, expoImg, stateRead);

        if (!isWarm) {
            const fsr411::vk::VkStateInfo osrc = fsr411::vk::FfxStateToVkSrc(stateUa, false);
            fsr411::vk::CmdImageBarrier(vkf_, cmd_, outImg.image, outImg.fullAspect,
                                        osrc.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        osrc.stageMask, osrc.accessMask,
                                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy rcopy{};
            rcopy.bufferOffset = 0;
            rcopy.bufferRowLength = 0;
            rcopy.bufferImageHeight = 0;
            rcopy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            rcopy.imageSubresource.mipLevel = 0;
            rcopy.imageSubresource.baseArrayLayer = 0;
            rcopy.imageSubresource.layerCount = 1;
            rcopy.imageOffset = {0, 0, 0};
            rcopy.imageExtent = {ow, oh, 1};
            vk_.CmdCopyImageToBuffer(cmd_, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     readback.buffer, 1, &rcopy);
            const fsr411::vk::VkStateInfo odst = fsr411::vk::FfxStateToVk(stateUa, false);
            fsr411::vk::CmdImageBarrier(vkf_, cmd_, outImg.image, outImg.fullAspect,
                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, odst.layout,
                                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                        odst.stageMask, odst.accessMask);
        }

        vr = vk_.EndCommandBuffer(cmd_);
        if (vr != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "vkEndCommandBuffer failed (" + std::to_string((int)vr) + ")";
            break;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        vr = vk_.ResetFences(device_, 1, &fence_);
        if (vr != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "vkResetFences failed (" + std::to_string((int)vr) + ")";
            break;
        }

        LARGE_INTEGER qp0{}, qp1{};
        QueryPerformanceCounter(&qp0);
        vr = vk_.QueueSubmit(queue_, 1, &si, fence_);
        if (vr != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "vkQueueSubmit failed (" + std::to_string((int)vr) + ")";
            break;
        }
        vr = vk_.WaitForFences(device_, 1, &fence_, VK_TRUE, ~0ull);
        QueryPerformanceCounter(&qp1);
        if (vr != VK_SUCCESS) {
            out->setup_error = true;
            out->error = "vkWaitForFences failed (" + std::to_string((int)vr) + ")";
            break;
        }

        if (isWarm) continue;

        if (qpf.QuadPart > 0)
            fr.wall_ms = (double)(qp1.QuadPart - qp0.QuadPart) * 1000.0 / (double)qpf.QuadPart;

        const VkDeviceSize outBytes = (VkDeviceSize)oPixels * outBpp;
        if (!readback.coherent) {
            VkMappedMemoryRange r{};
            r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            r.memory = readback.mem;
            r.offset = 0;
            r.size = VK_WHOLE_SIZE;
            vk_.InvalidateMappedMemoryRanges(device_, 1, &r);
        }
        const uint8_t* rb = static_cast<const uint8_t*>(readback.mapped);
        FrameStats st{};
        std::string serr;
        if (!ComputeFrameStats(outFmt.imageFormat, rb, ow, oh, &st, &serr)) {
            out->setup_error = true;
            out->error = serr;
            break;
        }

        fr.bytes.assign(rb, rb + (size_t)outBytes);
        fr.readback_ok = true;
        fr.fnv = st.fnv;
        fr.nz_ratio = oPixels ? (double)st.nonZero / (double)oPixels : 0.0;
        fr.badexp = st.nanInf;

        if (pSavePlane) {
            const char* dumpPlaneDir = std::getenv("ORACLE_DUMPPLANE");
            if (dumpPlaneDir && *dumpPlaneDir) {
                for (int w = 0; w < 3; ++w) {
                    char pname[160];
                    snprintf(pname, sizeof pname, "%s/plane%d_f%02d.bin",
                             dumpPlaneDir, w, f);
                    pSavePlane(w, pname);
                }
            }
        }
        if (pSaveStage) {
            const char* dumpStageDir = std::getenv("ORACLE_DUMPSTAGE");
            if (dumpStageDir && *dumpStageDir) {
                for (int st = 0; st <= 10; ++st) {
                    char sname[160];
                    snprintf(sname, sizeof sname, "%s/stage%d_f%02d.bin",
                             dumpStageDir, st, f);
                    pSaveStage(st, sname);
                }
            }
        }
        if (!opts_.dumpDir.empty()) {
            char dname[64];
            snprintf(dname, sizeof dname, "%s_f%02d.bin", dumpTag, f);
            std::string werr;
            WriteFileBytes((std::filesystem::path(opts_.dumpDir) / dname).string(),
                           fr.bytes.data(), fr.bytes.size(), &werr);
        }
        if (f == opts_.frames - 1 && !opts_.dumpOut.empty() && strcmp(dumpTag, "primary") == 0) {
            std::string werr;
            if (!WriteFileBytes(opts_.dumpOut, fr.bytes.data(), fr.bytes.size(), &werr)) {
                out->setup_error = true;
                out->error = "dump-out: " + werr;
                break;
            }
        }

        if (f > 0 && fr.readback_ok && !out->frames.empty() && out->frames.back().readback_ok &&
            outFmt.imageFormat == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            fr.d_temp = ComputeTempDiff(out->frames.back().bytes, fr.bytes);
        }

        if (wantTimestamps) {
            const uint64_t mask = (timestampValidBits_ >= 64)
                                      ? ~0ull
                                      : ((1ull << timestampValidBits_) - 1ull);
            if (g_tsHook.count > 0) {
                std::vector<uint64_t> ts((size_t)g_tsHook.count * 2u, 0);
                const VkResult qvr = vk_.GetQueryPoolResults(
                    device_, queryPool_, 0, g_tsHook.count * 2u,
                    ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                if (qvr == VK_SUCCESS) {
                    for (uint32_t pi = 0; pi < g_tsHook.count; ++pi) {
                        const uint64_t t0 = ts[(size_t)pi * 2u] & mask;
                        const uint64_t t1 = ts[(size_t)pi * 2u + 1u] & mask;
                        const double us = (t1 >= t0)
                            ? (double)(t1 - t0) * (double)props_.limits.timestampPeriod / 1000.0
                            : 0.0;
                        fr.passes_us.push_back(std::isfinite(us) ? us : 0.0);
                    }
                }
            } else {
                uint64_t ts[2] = {0, 0};
                const VkResult qvr = vk_.GetQueryPoolResults(
                    device_, queryPool_, fallbackBase, 2, sizeof(ts), ts, sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                if (qvr == VK_SUCCESS) {
                    const uint64_t t0 = ts[0] & mask;
                    const uint64_t t1 = ts[1] & mask;
                    if (t1 >= t0) {
                        const double us = (double)(t1 - t0) * (double)props_.limits.timestampPeriod / 1000.0;
                        if (std::isfinite(us)) fr.passes_us.push_back(us);
                    }
                }
            }
        }

        out->frames.push_back(std::move(fr));
    }

    out->measured_frames = (int)out->frames.size();
    if (validation_.errors > vErrStart) out->validation_failed = true;
    cleanup();
    return !out->setup_error;
}

// ---------------------------------------------------------------------------
// Reference comparison and JSON helpers (exact parity with host/oracle.cpp).
// ---------------------------------------------------------------------------

static void JsonString(FILE* f, const std::string& s)
{
    fputc('"', f);
    for (unsigned char c : s) {
        switch (c) {
            case '"': fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\b': fputs("\\b", f); break;
            case '\f': fputs("\\f", f); break;
            case '\n': fputs("\\n", f); break;
            case '\r': fputs("\\r", f); break;
            case '\t': fputs("\\t", f); break;
            default:
                if (c < 0x20) fprintf(f, "\\u%04x", (unsigned)c);
                else fputc((int)c, f);
        }
    }
    fputc('"', f);
}

static double FiniteOrZero(double v)
{
    return std::isfinite(v) ? v : 0.0;
}

static void JsonPassArray(FILE* f, const std::vector<double>& passes)
{
    fputc('[', f);
    for (size_t i = 0; i < passes.size(); ++i) {
        if (i) fputs(", ", f);
        fprintf(f, "%.3f", passes[i]);
    }
    fputc(']', f);
}

static bool RunOk(const RunResult& r, int frames)
{
    if (r.setup_error || r.validation_failed || r.create_rc != 0) return false;
    if ((int)r.frames.size() != frames) return false;
    for (const FrameResult& fr : r.frames) {
        if (fr.rc != 0 || fr.removed != 0 || fr.badexp != 0 || !fr.readback_ok) return false;
    }
    return true;
}

static std::vector<RefFrameCmp> ComputeRefCmp(const RunResult& primary, const RunResult& ref,
                                              uint32_t ow, uint32_t oh)
{
    const size_t n = std::max(primary.frames.size(), ref.frames.size());
    std::vector<RefFrameCmp> cmp(n);
    auto fabsdiff = [](double x, double y) {
        const double d = std::fabs(x - y);
        return std::isfinite(d) ? d : 1e30;
    };
    auto lumOf = [](const RGB& c) {
        const double r = std::isfinite(c.r) ? (double)c.r : 0.0;
        const double g = std::isfinite(c.g) ? (double)c.g : 0.0;
        const double b = std::isfinite(c.b) ? (double)c.b : 0.0;
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    auto mulawCh = [](float v) {
        const double x = std::isfinite((double)v) ? std::min(std::max((double)v, 0.0), 10.0) : 0.0;
        return std::log1p(150.0 * x) / std::log1p(150.0 * 4.0);
    };
    auto relCh = [](float av, float bv) {
        const double aD = (double)av, bD = (double)bv;
        if (!std::isfinite(aD) || !std::isfinite(bD)) return 1e30;
        const double d = std::fabs(aD - bD);
        if (!std::isfinite(d)) return 1e30;
        return d / (std::fabs(bD) + 0.25);
    };

    for (size_t i = 0; i < n; ++i) {
        RefFrameCmp c;
        const bool haveA = i < primary.frames.size() && primary.frames[i].readback_ok;
        const bool haveB = i < ref.frames.size() && ref.frames[i].readback_ok;
        if (haveA && haveB) {
            const std::vector<uint8_t>& a = primary.frames[i].bytes;
            const std::vector<uint8_t>& b = ref.frames[i].bytes;
            const size_t common = std::min(a.size(), b.size());
            uint64_t mism = (uint64_t)(a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
            for (size_t j = 0; j < common; ++j)
                if (a[j] != b[j]) ++mism;
            c.mismatch_bytes = mism;
            c.exact = (mism == 0 && a.size() == b.size());

            const size_t npix = common / 4;
            std::vector<double> abs_diffs;
            abs_diffs.reserve(npix);
            std::vector<double> lum_a, lum_b;
            lum_a.reserve(npix);
            lum_b.reserve(npix);
            double maxd = 0.0, border_max = 0.0;
            double sq = 0.0, signed_sum = 0.0, ref_peak = 0.0;
            uint64_t channel_count = 0;
            std::vector<double> border_rel;
            std::vector<double> border_mulaw;
            double border_sq = 0.0, interior_sq = 0.0, border_max_rel = 0.0;
            uint64_t border_n = 0, interior_n = 0, nan_inf = 0;

            for (size_t j = 0; j < npix; ++j) {
                uint32_t wa, wb;
                memcpy(&wa, a.data() + j * 4, 4);
                memcpy(&wb, b.data() + j * 4, 4);
                RGB ca = DecodeR11G11B10(wa);
                RGB cb = DecodeR11G11B10(wb);
                if (!std::isfinite(ca.r)) ++nan_inf;
                if (!std::isfinite(ca.g)) ++nan_inf;
                if (!std::isfinite(ca.b)) ++nan_inf;
                if (!std::isfinite(cb.r)) ++nan_inf;
                if (!std::isfinite(cb.g)) ++nan_inf;
                if (!std::isfinite(cb.b)) ++nan_inf;
                const double la = lumOf(ca);
                const double lb = lumOf(cb);
                lum_a.push_back(la);
                lum_b.push_back(lb);
                if (std::isfinite(cb.r)) ref_peak = std::max(ref_peak, (double)cb.r);
                if (std::isfinite(cb.g)) ref_peak = std::max(ref_peak, (double)cb.g);
                if (std::isfinite(cb.b)) ref_peak = std::max(ref_peak, (double)cb.b);
                channel_count += 3;

                const double dr = fabsdiff(ca.r, cb.r);
                const double dg = fabsdiff(ca.g, cb.g);
                const double db = fabsdiff(ca.b, cb.b);
                double rel = std::max(relCh(ca.r, cb.r),
                                      std::max(relCh(ca.g, cb.g), relCh(ca.b, cb.b)));
                if (!std::isfinite(rel)) rel = 1e30;
                const size_t x = j % ow;
                const size_t y = j / ow;
                const bool isBorder = (x < 4 || x + 4 >= ow || y < 4 || y + 4 >= oh);
                const double d2 = dr * dr + dg * dg + db * db;
                if (isBorder) {
                    border_rel.push_back(relCh(ca.r, cb.r));
                    border_rel.push_back(relCh(ca.g, cb.g));
                    border_rel.push_back(relCh(ca.b, cb.b));
                    const double mrel = std::max(std::fabs(mulawCh(ca.r) - mulawCh(cb.r)),
                                                 std::max(std::fabs(mulawCh(ca.g) - mulawCh(cb.g)),
                                                          std::fabs(mulawCh(ca.b) - mulawCh(cb.b))));
                    border_mulaw.push_back(std::isfinite(mrel) ? mrel : 1e30);
                    if (rel > border_max_rel) border_max_rel = rel;
                    border_sq += d2;
                    ++border_n;
                } else {
                    interior_sq += d2;
                    ++interior_n;
                }

                if (wa == wb) {
                    abs_diffs.push_back(0.0);
                    continue;
                }
                const double dp = std::max(dr, std::max(dg, db));
                if (dp > maxd) maxd = dp;
                sq += dr * dr + dg * dg + db * db;
                const double sr = std::isfinite((double)ca.r - (double)cb.r) ? (double)ca.r - (double)cb.r : 1e30;
                const double sg = std::isfinite((double)ca.g - (double)cb.g) ? (double)ca.g - (double)cb.g : 1e30;
                const double sb = std::isfinite((double)ca.b - (double)cb.b) ? (double)ca.b - (double)cb.b : 1e30;
                signed_sum += sr + sg + sb;
                abs_diffs.push_back(dp);
                if (isBorder && dp > border_max) border_max = dp;
            }
            c.max_abs_diff = std::isfinite(maxd) ? maxd : 1e30;
            c.rmse = channel_count ? std::sqrt(sq / (double)channel_count) : 0.0;
            c.psnr_db = (c.rmse > 0.0 && std::isfinite(c.rmse))
                            ? 20.0 * std::log10(std::max(1.0, ref_peak) / c.rmse)
                            : 999.0;
            c.signed_bias = channel_count ? signed_sum / (double)channel_count : 0.0;
            c.border_max_abs_diff = border_max;
            c.nan_inf_count = nan_inf;
            c.border_max_rel = std::isfinite(border_max_rel) ? border_max_rel : 1e30;
            c.border_rmse = border_n ? std::sqrt(border_sq / (3.0 * (double)border_n)) : 0.0;
            c.interior_rmse = interior_n ? std::sqrt(interior_sq / (3.0 * (double)interior_n)) : 0.0;
            if (!border_rel.empty()) {
                std::sort(border_rel.begin(), border_rel.end());
                size_t idx = (size_t)std::floor(0.99 * (double)(border_rel.size() - 1));
                if (idx >= border_rel.size()) idx = border_rel.size() - 1;
                c.border_p99_rel = border_rel[idx];
            }
            if (!border_mulaw.empty()) {
                std::sort(border_mulaw.begin(), border_mulaw.end());
                size_t idx = (size_t)std::floor(0.99 * (double)(border_mulaw.size() - 1));
                if (idx >= border_mulaw.size()) idx = border_mulaw.size() - 1;
                c.border_p99_mulaw = border_mulaw[idx];
            }
            if (!abs_diffs.empty()) {
                std::sort(abs_diffs.begin(), abs_diffs.end());
                size_t idx = (size_t)std::floor(0.999 * (double)(abs_diffs.size() - 1));
                if (idx >= abs_diffs.size()) idx = abs_diffs.size() - 1;
                c.p999_abs_diff = abs_diffs[idx];
            }
            if (!lum_a.empty()) {
                std::sort(lum_a.begin(), lum_a.end());
                std::sort(lum_b.begin(), lum_b.end());
                const int Q = 64;
                const size_t last = lum_a.size() - 1;
                std::vector<double> qc(Q), qr(Q), rel(Q);
                for (int q = 0; q < Q; ++q) {
                    size_t idx = (size_t)std::llround((double)q * (double)last / (double)(Q - 1));
                    if (idx > last) idx = last;
                    qc[q] = lum_a[idx];
                    qr[q] = lum_b[idx];
                }
                double mc = 0.0, mr = 0.0;
                for (int q = 0; q < Q; ++q) { mc += qc[q]; mr += qr[q]; }
                mc /= (double)Q;
                mr /= (double)Q;
                double cov = 0.0, vc = 0.0, vr = 0.0;
                for (int q = 0; q < Q; ++q) {
                    const double x = qc[q] - mc, y = qr[q] - mr;
                    cov += x * y;
                    vc += x * x;
                    vr += y * y;
                }
                if (vc <= 0.0 || vr <= 0.0) {
                    c.q_corr = (vc <= 0.0 && vr <= 0.0 && std::fabs(mc - mr) <= 1e-12) ? 1.0 : 0.0;
                } else {
                    c.q_corr = cov / std::sqrt(vc * vr);
                }
                for (int q = 0; q < Q; ++q)
                    rel[q] = std::fabs(qc[q] - qr[q]) / std::max(std::fabs(qr[q]), 1e-4);
                std::sort(rel.begin(), rel.end());
                c.q_resid = (Q % 2) ? rel[Q / 2] : 0.5 * (rel[Q / 2 - 1] + rel[Q / 2]);
            }
        } else {
            c.exact = false;
            c.mismatch_bytes = haveA ? (uint64_t)primary.frames[i].bytes.size() : 0;
            c.max_abs_diff = 0.0;
        }
        cmp[i] = c;
    }
    return cmp;
}

// ---------------------------------------------------------------------------
// Test case construction.
// ---------------------------------------------------------------------------

static TestCase BuildSingleCase(const Options& o)
{
    TestCase tc;
    tc.name = "single";
    tc.legacyDesc = o.legacyDesc;
    tc.drs = o.drs;
    tc.hdr = o.hdr;
    tc.depthInverted = !o.nonInvertedDepth;
    tc.autoExposure = o.ae;
    tc.hasSharpen = o.hasSharpen;
    tc.sharpen = o.sharpen;
    tc.colorspace = o.colorspace;
    tc.colorFfxFormat = (o.colorFormat == "rgba16f")
                            ? FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT
                            : FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT;
    tc.outputFfxFormat = FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT;
    return tc;
}

static std::vector<TestCase> BuildMatrixCases()
{
    std::vector<TestCase> cases;
    const uint32_t depthTarget =
        static_cast<uint32_t>(FFX_API_RESOURCE_USAGE_DEPTHTARGET);
    const uint32_t depthStencil =
        depthTarget | static_cast<uint32_t>(FFX_API_RESOURCE_USAGE_STENCILTARGET);
    const uint32_t stateComputeRead =
        static_cast<uint32_t>(FFX_API_RESOURCE_STATE_COMPUTE_READ);
    const uint32_t stateUa =
        static_cast<uint32_t>(FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);

    // 1. Legacy BACKEND_VK_DEPRECATED (0x3), R11G11B10 color/output,
    //    D32_SFLOAT depth in DEPTH_ATTACHMENT state, R16G16_SFLOAT MV,
    //    linear/no-AE.
    {
        TestCase tc;
        tc.name = "1_legacy_deprecated_r11g11b10_d32f_depth_attachment";
        tc.legacyDesc = true;
        tc.colorFfxFormat = FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT;
        tc.outputFfxFormat = FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT;
        tc.depthFfxFormat = FFX_API_SURFACE_FORMAT_R32_FLOAT;
        tc.depthFfxUsage = depthTarget;
        tc.mvFfxFormat = FFX_API_SURFACE_FORMAT_R16G16_FLOAT;
        tc.depthState = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT);
        tc.outputState = stateUa;
        tc.depthInverted = true;
        tc.autoExposure = false;
        tc.colorspace = 0;
        cases.push_back(tc);
    }
    // 2. New BACKEND_VK (0x01000003) + UPSCALE_VERSION (0x1000b),
    //    RGBA16F color/output, D32_SFLOAT_S8_UINT depth, R32G32_SFLOAT MV,
    //    AUTO_EXPOSURE, sharpen=0.8.
    {
        TestCase tc;
        tc.name = "2_new_backend_rgba16f_d32s8_r32g32_ae_sharpen";
        tc.useVersionDesc = true;
        tc.colorFfxFormat = FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
        tc.outputFfxFormat = FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
        tc.depthFfxFormat = FFX_API_SURFACE_FORMAT_R32_FLOAT;
        tc.depthFfxUsage = depthStencil;
        tc.mvFfxFormat = FFX_API_SURFACE_FORMAT_R32G32_FLOAT;
        tc.colorState = stateComputeRead;
        tc.depthState = stateComputeRead;
        tc.mvState = stateComputeRead;
        tc.outputState = stateUa;
        tc.autoExposure = true;
        tc.hasSharpen = true;
        tc.sharpen = 0.8f;
        cases.push_back(tc);
    }
    // 3. Non-inverted depth (ENABLE_DEPTH_INVERTED == 0), D16_UNORM depth,
    //    R10G10B10A2_UNORM output in RENDER_TARGET state.
    {
        TestCase tc;
        tc.name = "3_non_inverted_d16_r10g10b10a2_render_target";
        tc.depthInverted = false;
        tc.depthFfxFormat = FFX_API_SURFACE_FORMAT_R16_UNORM;
        tc.depthFfxUsage = depthTarget;
        tc.outputFfxFormat = FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM;
        tc.outputState = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_RENDER_TARGET);
        cases.push_back(tc);
    }
    // 4. R8G8B8A8_UNORM color / mutable R8G8B8A8_SRGB output, D24_UNORM_S8_UINT
    //    depth, PRESENT output state, MVJC create flag.
    {
        TestCase tc;
        tc.name = "4_srgb_mutable_d24s8_present_mvjc";
        tc.mvjc = true;
        tc.colorFfxFormat = FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
        tc.outputFfxFormat = FFX_API_SURFACE_FORMAT_R8G8B8A8_SRGB;
        tc.mutableOutput = true;
        tc.depthFfxFormat = FFX_API_SURFACE_FORMAT_R32_UINT;
        tc.depthFfxUsage = depthStencil;
        tc.outputState = static_cast<uint32_t>(FFX_API_RESOURCE_STATE_PRESENT);
        cases.push_back(tc);
    }
    // 5. All four colorspaces (LINEAR, NON_LINEAR, SRGB, PQ).
    {
        static const char* kNames[4] = {"linear", "non_linear", "srgb", "pq"};
        for (int cs = 0; cs < 4; ++cs) {
            TestCase tc;
            tc.name = std::string("5_colorspace_") + kNames[cs];
            tc.colorspace = cs;
            cases.push_back(tc);
        }
    }
    // 6. SDK 2.4 provider vtable ABI check.
    {
        TestCase tc;
        tc.name = "6_sdk24_vtable_abi";
        tc.vtableCheck = true;
        cases.push_back(tc);
    }
    return cases;
}

// ---------------------------------------------------------------------------
// CLI.
// ---------------------------------------------------------------------------

static void PrintUsage(FILE* f)
{
    fprintf(f,
        "usage: ffx_vk_oracle [<dll>] [options]\n"
        "  --dll <path>            provider DLL to test (default amd_fidelityfx_upscaler_vk.dll)\n"
        "  --ref <path>            reference Vulkan provider DLL for byte comparison\n"
        "  --render WxH            render size (default 1280x720)\n"
        "  --output WxH            output size (alias for --upscale, default 1920x1080)\n"
        "  --upscale WxH           upscale output size (default 1920x1080)\n"
        "  --frames N              frames per case (default 4, 1..512)\n"
        "  --warmup N              unmeasured warmup dispatches before frame 0 (default 0)\n"
        "  --stable-power          accepted for CLI parity (no-op on Vulkan)\n"
        "  --drs                   enable dynamic resolution create flag\n"
        "  --ae                    enable AUTO_EXPOSURE create flag\n"
        "  --hdr                   enable HDR create flag\n"
        "  --color-format <f>      r11g11b10 (default) | rgba16f\n"
        "  --exposure-format <f>   none (default) | r32f | r16f | rgba16f | r8unorm\n"
        "  --exposure-1x1          make exposure texture 1x1 instead of 2x1\n"
        "  --exposure-value <f>    value written into exposure texture (default 1.0)\n"
        "  --colorspace 0|1|2|3    0=LINEAR 1=NON_LINEAR 2=SRGB 3=PQ\n"
        "  --sharpen <val>         enable RCAS sharpening with the given sharpness\n"
        "  --mv x,y                constant motion vector (default 0,0)\n"
        "  --seed <N>              seed for archetype \"random\" (default 0)\n"
        "  --archetype <name>      stress|0..5|random (default stress)\n"
        "  --clip-dir <dir>        read fNN_color/depth/mv.bin + frame_params.txt\n"
        "  --dump-dir <dir>        write primary_fNN.bin / ref_fNN.bin raw outputs\n"
        "  --dump-out <path>       write final output frame readback\n"
        "  --adapter <substr>      case-insensitive physical device name filter\n"
        "  --warp                  select CPU/WARP Vulkan device if available\n"
        "  --stages                read dispatch GPU timestamp on the last frame\n"
        "  --report-diff           report reference diffs without failing exit code\n"
        "  --git-sha <sha>         optional git SHA echoed into JSON\n"
        "  --release-tag <tag>     optional release tag echoed into JSON\n"
        "  --target-id <id>        optional target id echoed into JSON\n"
        "  --json                  print a single ffx_oracle_v1 JSON object to stdout\n"
        "  --validate              enable VK_LAYER_KHRONOS_validation if installed\n"
        "  --matrix                run the full FFX 2.4 Vulkan compatibility matrix\n"
        "  --non-inverted-depth    omit ENABLE_DEPTH_INVERTED\n"
        "  --legacy-desc           use BACKEND_VK_DEPRECATED create desc\n");
}

static bool ParseArgs(int argc, char** argv, Options* o, std::string* err)
{
    bool dllSet = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nextValue = [&](const char* flag, const char*& outVal) -> bool {
            if (i + 1 >= argc) {
                *err = std::string(flag) + " requires a value";
                return false;
            }
            outVal = argv[++i];
            return true;
        };
        if (a == "--help" || a == "-h") {
            o->help = true;
        } else if (a == "--dll") {
            const char* v = nullptr;
            if (!nextValue("--dll", v)) return false;
            o->dll = v;
            dllSet = true;
        } else if (a == "--ref") {
            const char* v = nullptr;
            if (!nextValue("--ref", v)) return false;
            o->ref = v;
        } else if (a == "--render") {
            const char* v = nullptr;
            if (!nextValue("--render", v)) return false;
            if (!ParseWH(v, o->renderW, o->renderH)) {
                *err = "invalid --render (expected WxH)";
                return false;
            }
        } else if (a == "--upscale" || a == "--output") {
            const char* v = nullptr;
            if (!nextValue(a.c_str(), v)) return false;
            if (!ParseWH(v, o->upscaleW, o->upscaleH)) {
                *err = "invalid " + a + " (expected WxH)";
                return false;
            }
        } else if (a == "--frames") {
            const char* v = nullptr;
            if (!nextValue("--frames", v)) return false;
            int n = 0;
            if (!ParseIntStrict(v, n) || n < 1 || n > 512) {
                *err = "invalid --frames (expected 1..512)";
                return false;
            }
            o->frames = n;
        } else if (a == "--warmup") {
            const char* v = nullptr;
            if (!nextValue("--warmup", v)) return false;
            int n = 0;
            if (!ParseIntStrict(v, n) || n < 0 || n > 512) {
                *err = "invalid --warmup (expected 0..512)";
                return false;
            }
            o->warmup = n;
        } else if (a == "--stable-power") {
            o->stablePower = true;
        } else if (a == "--git-sha") {
            const char* v = nullptr;
            if (!nextValue("--git-sha", v)) return false;
            o->gitSha = v;
        } else if (a == "--release-tag") {
            const char* v = nullptr;
            if (!nextValue("--release-tag", v)) return false;
            o->releaseTag = v;
        } else if (a == "--target-id") {
            const char* v = nullptr;
            if (!nextValue("--target-id", v)) return false;
            o->targetId = v;
        } else if (a == "--drs") {
            o->drs = true;
        } else if (a == "--hdr") {
            o->hdr = true;
        } else if (a == "--exposure-1x1") {
            o->exposure1x1 = true;
        } else if (a == "--exposure-value") {
            const char* v = nullptr;
            if (!nextValue("--exposure-value", v)) return false;
            float ev = 1.0f;
            if (!ParseFloatStrict(v, ev)) {
                *err = "invalid --exposure-value (expected float)";
                return false;
            }
            o->exposureValue = ev;
        } else if (a == "--color-format") {
            const char* v = nullptr;
            if (!nextValue("--color-format", v)) return false;
            o->colorFormat = v;
            if (o->colorFormat != "r11g11b10" && o->colorFormat != "rgba16f") {
                *err = "invalid --color-format (expected r11g11b10|rgba16f)";
                return false;
            }
        } else if (a == "--exposure-format") {
            const char* v = nullptr;
            if (!nextValue("--exposure-format", v)) return false;
            o->exposureFormat = v;
            if (o->exposureFormat != "r32f" && o->exposureFormat != "r16f" &&
                o->exposureFormat != "rgba16f" && o->exposureFormat != "r8unorm" &&
                o->exposureFormat != "none") {
                *err = "invalid --exposure-format (expected none|r32f|r16f|rgba16f|r8unorm)";
                return false;
            }
            if (o->exposureFormat == "none") o->exposureFormat.clear();
        } else if (a == "--mv") {
            const char* v = nullptr;
            if (!nextValue("--mv", v)) return false;
            if (!ParseMV(v, o->mvx, o->mvy)) {
                *err = "invalid --mv (expected x,y)";
                return false;
            }
        } else if (a == "--seed") {
            const char* sv = nullptr;
            if (!nextValue("--seed", sv)) return false;
            char* end = nullptr;
            const unsigned long long longV = strtoull(sv, &end, 10);
            if (sv[0] == '-' || !end || *end || longV > 0xFFFFFFFFull) {
                *err = "invalid --seed (expected uint32)";
                return false;
            }
            o->seed = (uint32_t)longV;
        } else if (a == "--archetype") {
            const char* v = nullptr;
            if (!nextValue("--archetype", v)) return false;
            const std::string av = v;
            bool okArch = (av == "stress" || av == "random");
            if (!okArch && av.size() == 1 && av[0] >= '0' && av[0] <= '5') okArch = true;
            if (!okArch) {
                *err = "invalid --archetype (expected stress|0..5|random)";
                return false;
            }
            o->archetype = av;
        } else if (a == "--version-id") {
            const char* sv = nullptr;
            if (!nextValue("--version-id", sv)) return false;
            char* end = nullptr;
            const unsigned long long vid = strtoull(sv, &end, 16);
            if (!sv[0] || !end || *end || vid == 0) {
                *err = "invalid --version-id (expected nonzero hex uint64)";
                return false;
            }
            o->versionOverride = (uint64_t)vid;
        } else if (a == "--adapter") {
            const char* v = nullptr;
            if (!nextValue("--adapter", v)) return false;
            o->adapter = v;
        } else if (a == "--warp") {
            o->warp = true;
        } else if (a == "--stages") {
            o->stages = true;
        } else if (a == "--report-diff") {
            o->reportDiff = true;
        } else if (a == "--json") {
            o->json = true;
        } else if (a == "--validate") {
            o->validate = true;
        } else if (a == "--matrix") {
            o->matrix = true;
        } else if (a == "--dump-out") {
            const char* v = nullptr;
            if (!nextValue("--dump-out", v)) return false;
            o->dumpOut = v;
        } else if (a == "--dump-dir") {
            const char* v = nullptr;
            if (!nextValue("--dump-dir", v)) return false;
            o->dumpDir = v;
        } else if (a == "--clip-dir") {
            const char* v = nullptr;
            if (!nextValue("--clip-dir", v)) return false;
            o->clipDir = v;
        } else if (a == "--ae") {
            o->ae = true;
        } else if (a == "--sharpen") {
            const char* v = nullptr;
            if (!nextValue("--sharpen", v)) return false;
            float s = 0.0f;
            if (!ParseFloatStrict(v, s)) {
                *err = "invalid --sharpen (expected float)";
                return false;
            }
            o->hasSharpen = true;
            o->sharpen = s;
        } else if (a == "--colorspace") {
            const char* v = nullptr;
            if (!nextValue("--colorspace", v)) return false;
            int cs = 0;
            if (!ParseIntStrict(v, cs) || cs < 0 || cs > 3) {
                *err = "invalid --colorspace (expected 0..3)";
                return false;
            }
            o->colorspace = cs;
        } else if (a == "--non-inverted-depth") {
            o->nonInvertedDepth = true;
        } else if (a == "--legacy-desc") {
            o->legacyDesc = true;
        } else if (!a.empty() && a[0] != '-') {
            if (dllSet) {
                *err = "unexpected positional argument: " + a;
                return false;
            }
            o->dll = a;
            dllSet = true;
        } else {
            *err = "unknown option: " + a;
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    Options o;
    std::string err;
    if (!ParseArgs(argc, argv, &o, &err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        PrintUsage(stderr);
        return 2;
    }
    if (o.help) {
        PrintUsage(stdout);
        return 0;
    }
    if (o.renderW > o.upscaleW || o.renderH > o.upscaleH) {
        fprintf(stderr, "[fatal] render size exceeds output size\n");
        return 2;
    }
    if (o.matrix && (o.json || !o.ref.empty())) {
        fprintf(stderr, "[fatal] --matrix cannot be combined with --json or --ref\n");
        return 2;
    }

    std::vector<ClipFrameParam> clipParams;
    if (!LoadClipParams(o, clipParams, &err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }

    OracleHarness h;
    h.opts_ = o;
    h.clipParams_ = std::move(clipParams);

    if (!h.InitVulkan(&err)) {
        fprintf(stderr, "setup error: %s\n", err.c_str());
        h.Cleanup();
        return 2;
    }

    if (o.matrix) {
        if (!h.InitProvider(&err)) {
            fprintf(stderr, "setup error: %s\n", err.c_str());
            h.Cleanup();
            return 2;
        }

        char apiVer[32];
        snprintf(apiVer, sizeof apiVer, "%u.%u.%u",
                 VK_API_VERSION_MAJOR(h.props_.apiVersion),
                 VK_API_VERSION_MINOR(h.props_.apiVersion),
                 VK_API_VERSION_PATCH(h.props_.apiVersion));
        printf("ffx_vk_oracle: dll=%s\n", o.dll.c_str());
        printf("GPU: %s\n", h.props_.deviceName);
        printf("  apiVersion=%s driverVersion=0x%08x vendorId=0x%04x deviceId=0x%04x\n",
               apiVer, h.props_.driverVersion, h.props_.vendorID, h.props_.deviceID);
        if (!h.driverInfo_.empty()) printf("  driverInfo=%s\n", h.driverInfo_.c_str());
        printf("  queueFamily=%u\n", h.queueFamily_);
        printf("  features: float16=%d int16=%d int8=%d storageNoFmtW=%d storageNoFmtR=%d "
               "storageExtFmt=%d intDotProduct=%d separateDepthStencil=%d\n",
               (int)h.hwFloat16_, (int)h.hwInt16_, (int)h.hwInt8_,
               (int)h.hwStorageWriteNoFmt_, (int)h.hwStorageReadNoFmt_,
               (int)h.hwStorageExtFormats_, (int)h.hwIntDotProduct_,
               (int)h.hwSeparateDepthStencil_);
        printf("  validation=%s swapchainExt=%s render=%ux%u upscale=%ux%u frames=%d\n",
               h.validationActive_ ? "ON" : "off", h.swapchainEnabled_ ? "on" : "off",
               o.renderW, o.renderH, o.upscaleW, o.upscaleH, o.frames);

        std::vector<TestCase> cases = BuildMatrixCases();
        int failed = 0;
        for (const auto& tc : cases) {
            printf("== case %s ==\n", tc.name.c_str());
            std::string dumpPath;
            if (!o.dumpOut.empty()) dumpPath = DumpPathForCase(o.dumpOut, tc.name);
            CaseOutcome outcome;
            h.RunCase(tc, dumpPath, &outcome);
            if (outcome.ok) {
                printf("case %s: PASS (last fnv=%016llx)\n", tc.name.c_str(),
                       (unsigned long long)outcome.lastFnv);
            } else {
                printf("case %s: FAIL: %s\n", tc.name.c_str(), outcome.error.c_str());
                ++failed;
            }
        }

        const uint32_t vErrorsBeforeCleanup = h.validation_.errors;
        h.Cleanup();
        if (h.validation_.errors > vErrorsBeforeCleanup) {
            printf("validation errors during cleanup: %u\n",
                   h.validation_.errors - vErrorsBeforeCleanup);
            ++failed;
        }

        if (failed == 0) {
            printf("RESULT: PASS (%llu cases)\n", (unsigned long long)cases.size());
            return 0;
        }
        printf("RESULT: FAIL (%d/%llu cases failed)\n", failed, (unsigned long long)cases.size());
        return 1;
    }

    const TestCase tc = BuildSingleCase(o);
    RunResult primary;
    h.RunSingleCaseProvider(o.dll, "primary", tc, &primary);
    if (primary.setup_error) {
        fprintf(stderr, "[fatal] %s: %s\n", primary.dll_name.c_str(), primary.error.c_str());
        h.Cleanup();
        return 2;
    }

    RunResult ref;
    const bool haveRef = !o.ref.empty();
    if (haveRef) {
        h.RunSingleCaseProvider(o.ref, "ref", tc, &ref);
        if (ref.setup_error) {
            fprintf(stderr, "[fatal] %s: %s\n", ref.dll_name.c_str(), ref.error.c_str());
            h.Cleanup();
            return 2;
        }
    }

    const uint32_t vErrorsBeforeCleanup = h.validation_.errors;
    h.Cleanup();
    const bool cleanupValidationErr = (h.validation_.errors > vErrorsBeforeCleanup);

    std::vector<RefFrameCmp> cmp;
    if (haveRef) cmp = ComputeRefCmp(primary, ref, o.upscaleW, o.upscaleH);

    bool ok = RunOk(primary, o.frames) && !cleanupValidationErr;
    bool exact_ok = true;
    if (haveRef) {
        if (!RunOk(ref, o.frames)) ok = false;
        if (cmp.size() != (size_t)o.frames) ok = false;
        for (const RefFrameCmp& c : cmp)
            if (!c.exact) exact_ok = false;
    }
    if (!o.reportDiff && !exact_ok) ok = false;

    const std::vector<double>* lastPasses = nullptr;
    if (!primary.frames.empty()) lastPasses = &primary.frames.back().passes_us;

    if (o.json) {
        FILE* f = stdout;
        fputs("{\n", f);
        fprintf(f, "  \"report_schema_version\": 1,\n");
        fprintf(f, "  \"schema\": \"ffx_oracle_v1\",\n");
        fprintf(f, "  \"ok\": %s,\n", ok ? "true" : "false");
        fprintf(f, "  \"adapter\": "); JsonString(f, primary.adapter); fputs(",\n", f);
        fprintf(f, "  \"pci_id\": "); JsonString(f, primary.pci_id); fputs(",\n", f);
        fprintf(f, "  \"driver_version\": "); JsonString(f, primary.driver_version); fputs(",\n", f);
        fprintf(f, "  \"vram_mb\": %llu,\n", (unsigned long long)primary.vram_mb);
        fprintf(f, "  \"uma\": %s,\n", primary.uma ? "true" : "false");
        fprintf(f, "  \"stable_power_active\": %s,\n",
                primary.stable_power_active ? "true" : "false");
        fprintf(f, "  \"warmup_frames\": %d,\n", primary.warmup_frames);
        fprintf(f, "  \"measured_frames\": %d,\n", primary.measured_frames);
        fprintf(f, "  \"git_sha\": "); JsonString(f, o.gitSha); fputs(",\n", f);
        fprintf(f, "  \"release_tag\": "); JsonString(f, o.releaseTag); fputs(",\n", f);
        fprintf(f, "  \"target_id\": "); JsonString(f, o.targetId); fputs(",\n", f);
        fprintf(f, "  \"dll\": "); JsonString(f, primary.dll_name); fputs(",\n", f);
        fprintf(f, "  \"provider_version\": "); JsonString(f, primary.provider_version); fputs(",\n", f);
        fprintf(f, "  \"provider_version_id\": %llu,\n", (unsigned long long)primary.provider_version_id);
        fprintf(f, "  \"create_rc\": %u,\n", primary.create_rc);
        fprintf(f, "  \"config\": {\n");
        fprintf(f, "    \"render_width\": %u, \"render_height\": %u,\n", o.renderW, o.renderH);
        fprintf(f, "    \"output_width\": %u, \"output_height\": %u,\n", o.upscaleW, o.upscaleH);
        fprintf(f, "    \"frames\": %d, \"warmup\": %d, \"drs\": %s, \"ae\": %s, \"colorspace\": %d,\n",
                o.frames, o.warmup, o.drs ? "true" : "false", o.ae ? "true" : "false", o.colorspace);
        if (o.hasSharpen) fprintf(f, "    \"sharpen\": %.6g,\n", o.sharpen);
        else fprintf(f, "    \"sharpen\": null,\n");
        fprintf(f, "    \"mv_x\": %.6g, \"mv_y\": %.6g, \"stages\": %s\n",
                o.mvx, o.mvy, o.stages ? "true" : "false");
        fprintf(f, "  },\n");
        fprintf(f, "  \"frames\": [\n");
        for (size_t i = 0; i < primary.frames.size(); ++i) {
            const FrameResult& fr = primary.frames[i];
            fprintf(f, "    {\"frame\": %d, \"reset\": %s, \"rc\": %u, \"removed\": %u, "
                       "\"fnv\": \"%016llx\", \"nz_ratio\": %.6f, \"badexp\": %llu, \"d_temp\": %.9g, \"wall_ms\": %.5f, \"passes_us\": ",
                    fr.frame, fr.frame == 0 ? "true" : "false", fr.rc, fr.removed,
                    (unsigned long long)fr.fnv, FiniteOrZero(fr.nz_ratio),
                    (unsigned long long)fr.badexp, FiniteOrZero(fr.d_temp), FiniteOrZero(fr.wall_ms));
            JsonPassArray(f, fr.passes_us);
            fprintf(f, "}%s\n", i + 1 < primary.frames.size() ? "," : "");
        }
        fprintf(f, "  ],\n");
        fprintf(f, "  \"passes_us\": ");
        if (lastPasses) JsonPassArray(f, *lastPasses);
        else fputs("[]", f);
        if (haveRef) {
            fprintf(f, ",\n  \"ref\": {\n");
            fprintf(f, "    \"dll\": "); JsonString(f, ref.dll_name); fputs(",\n", f);
            fprintf(f, "    \"provider_version\": "); JsonString(f, ref.provider_version); fputs(",\n", f);
            fprintf(f, "    \"create_rc\": %u,\n", ref.create_rc);
            fprintf(f, "    \"ok\": %s,\n", RunOk(ref, o.frames) ? "true" : "false");
            fprintf(f, "    \"frames\": [\n");
            for (size_t i = 0; i < cmp.size(); ++i) {
                const RefFrameCmp& c = cmp[i];
                const bool haveRefFrame = i < ref.frames.size();
                fprintf(f, "      {\"frame\": %zu, \"rc\": %u, \"removed\": %u, \"fnv\": \"%016llx\", "
                           "\"badexp\": %llu, \"mismatch_bytes\": %llu, \"exact\": %s, "
                           "\"max_abs_diff\": %.9g, \"rmse\": %.9g, \"psnr_db\": %.9g, "
                           "\"signed_bias\": %.9g, \"p999_abs_diff\": %.9g, \"q_corr\": %.9g, "
                           "\"q_resid\": %.9g, \"border_max_abs_diff\": %.9g, "
                           "\"border_p99_rel\": %.9g, \"border_p99_mulaw\": %.9g, "
                           "\"border_rmse\": %.9g, "
                           "\"interior_rmse\": %.9g, \"border_max_rel\": %.9g, "
                           "\"nan_inf_count\": %llu}%s\n",
                        i,
                        haveRefFrame ? ref.frames[i].rc : 0,
                        haveRefFrame ? ref.frames[i].removed : 0,
                        (unsigned long long)(haveRefFrame ? ref.frames[i].fnv : 0),
                        (unsigned long long)(haveRefFrame ? ref.frames[i].badexp : 0),
                        (unsigned long long)c.mismatch_bytes,
                        c.exact ? "true" : "false",
                        FiniteOrZero(c.max_abs_diff),
                        FiniteOrZero(c.rmse),
                        FiniteOrZero(c.psnr_db),
                        FiniteOrZero(c.signed_bias),
                        FiniteOrZero(c.p999_abs_diff),
                        FiniteOrZero(c.q_corr),
                        FiniteOrZero(c.q_resid),
                        FiniteOrZero(c.border_max_abs_diff),
                        FiniteOrZero(c.border_p99_rel),
                        FiniteOrZero(c.border_p99_mulaw),
                        FiniteOrZero(c.border_rmse),
                        FiniteOrZero(c.interior_rmse),
                        FiniteOrZero(c.border_max_rel),
                        (unsigned long long)c.nan_inf_count,
                        i + 1 < cmp.size() ? "," : "");
            }
            fprintf(f, "    ]\n  }\n");
        } else {
            fprintf(f, "\n");
        }
        fputs("}\n", f);
    } else {
        printf("adapter: %s  pci_id: %s  driver_version: %s\n",
               primary.adapter.c_str(), primary.pci_id.c_str(),
               primary.driver_version.c_str());
        printf("dll: %s  provider_version: %s  create_rc: %u\n",
               primary.dll_name.c_str(), primary.provider_version.c_str(), primary.create_rc);
        for (const FrameResult& fr : primary.frames) {
            printf("frame %d: rc=%u removed=0x%x fnv=%016llx nz=%.6f badexp=%llu d_temp=%.6g",
                   fr.frame, fr.rc, fr.removed, (unsigned long long)fr.fnv,
                   FiniteOrZero(fr.nz_ratio), (unsigned long long)fr.badexp,
                   FiniteOrZero(fr.d_temp));
            for (size_t p = 0; p < fr.passes_us.size(); ++p)
                printf(" pass%zu=%.1fus", p, fr.passes_us[p]);
            printf("\n");
        }
        if (haveRef) {
            printf("ref: %s  provider_version: %s  create_rc: %u  ok=%s\n",
                   ref.dll_name.c_str(), ref.provider_version.c_str(), ref.create_rc,
                   RunOk(ref, o.frames) ? "yes" : "no");
            for (size_t i = 0; i < cmp.size(); ++i) {
                const RefFrameCmp& c = cmp[i];
                const uint64_t rfnv = i < ref.frames.size() ? ref.frames[i].fnv : 0;
                printf("ref frame %zu: fnv=%016llx mismatch_bytes=%llu exact=%s max_abs_diff=%.9g "
                       "rmse=%.9g psnr_db=%.9g signed_bias=%.9g p999_abs_diff=%.9g "
                       "q_corr=%.9g q_resid=%.9g border_max_abs_diff=%.9g "
                       "border_p99_rel=%.9g border_p99_mulaw=%.9g border_rmse=%.9g interior_rmse=%.9g "
                       "border_max_rel=%.9g nan_inf_count=%llu\n",
                       i, (unsigned long long)rfnv, (unsigned long long)c.mismatch_bytes,
                       c.exact ? "yes" : "no", FiniteOrZero(c.max_abs_diff),
                       FiniteOrZero(c.rmse), FiniteOrZero(c.psnr_db),
                       FiniteOrZero(c.signed_bias), FiniteOrZero(c.p999_abs_diff),
                       FiniteOrZero(c.q_corr), FiniteOrZero(c.q_resid),
                       FiniteOrZero(c.border_max_abs_diff),
                       FiniteOrZero(c.border_p99_rel), FiniteOrZero(c.border_p99_mulaw),
                       FiniteOrZero(c.border_rmse),
                       FiniteOrZero(c.interior_rmse), FiniteOrZero(c.border_max_rel),
                       (unsigned long long)c.nan_inf_count);
            }
        }
        if (cleanupValidationErr)
            printf("validation errors during cleanup: %u\n", h.validation_.errors - vErrorsBeforeCleanup);
        printf("result: %s\n", ok ? "PASS" : "FAIL");
    }
    return ok ? 0 : 1;
}
