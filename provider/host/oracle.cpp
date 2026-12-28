// SPDX-License-Identifier: MIT
//
// ffx_oracle: standalone Windows D3D12 synthetic-input verifier for
// FFX-compatible upscaler provider DLLs.
//
// Drives a provider with deterministic synthetic textures, hashes the
// per-frame output, checks for NaN/Inf in the R11G11B10 output, and
// optionally compares byte-for-byte against a reference provider DLL on
// identical inputs. No external SDK headers are required: the minimal FFX
// C structs are defined inline below (ABI-compatible with ffx_api_types.h,
// ffx_upscale.h, and dx12/ffx_api_dx12.h).
//
// Exit codes: 0 = all checks passed; 1 = verification failure; 2 = usage or
// setup error.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include "com_ptr.h"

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
#include <vector>

// ---------------------------------------------------------------------------
// Minimal FFX API ABI (values mirror the FFX API headers).
// ---------------------------------------------------------------------------

typedef void* ffxContext;
typedef uint32_t ffxReturnCode_t;
typedef uint64_t ffxStructType_t;

struct Hdr {
    ffxStructType_t type;
    Hdr* pNext;
};

static constexpr uint64_t kCreateBackendDX12 = 0x00000002ull;
static constexpr uint64_t kCreateUpscale = 0x00010000ull;
static constexpr uint64_t kDispatchUpscale = 0x00010001ull;
static constexpr uint64_t kQueryGetVersions = 4ull;

// FfxApiSurfaceFormat
static constexpr uint32_t kFormatR16G16B16A16Float = 4;
static constexpr uint32_t kFormatR11G11B10Float = 16;
static constexpr uint32_t kFormatR16G16Float = 18;
static constexpr uint32_t kFormatR16Float = 21;
static constexpr uint32_t kFormatR8Unorm = 25;
static constexpr uint32_t kFormatR32Float = 28;

// FfxApiResourceType / FfxApiResourceState
static constexpr uint32_t kResourceTypeTexture2D = 2;
static constexpr uint32_t kStateUnorderedAccess = 2;  // 1 << 1
static constexpr uint32_t kStateComputeRead = 4;      // 1 << 2

// FfxApiCreateContextUpscaleFlags
static constexpr uint32_t kCreateEnableHdr = 0x1;                 // 1 << 0
static constexpr uint32_t kCreateEnableAutoExposure = 0x20;       // 1 << 5
static constexpr uint32_t kCreateEnableDynamicResolution = 0x40;  // 1 << 6
static constexpr uint32_t kCreateEnableNonLinearColorspace = 0x100;  // 1 << 8

// FfxApiDispatchFsrUpscaleFlags
static constexpr uint32_t kDispatchNonLinearSrgb = 0x2;  // 1 << 1
static constexpr uint32_t kDispatchNonLinearPq = 0x4;    // 1 << 2

struct Dims {
    uint32_t width;
    uint32_t height;
};

struct FCoords {
    float x;
    float y;
};

struct ResDesc {
    uint32_t type;
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mipCount;
    uint32_t flags;
    uint32_t usage;
};

struct Res {
    void* resource;
    ResDesc description;
    uint32_t state;
};

struct CreateB {
    Hdr h;
    ID3D12Device* device;
};

struct CreateU {
    Hdr h;
    uint32_t flags;
    Dims maxRenderSize;
    Dims maxUpscaleSize;
    void* fpMessage;
};

struct DispU {
    Hdr h;
    void* commandList;
    Res color, depth, motionVectors, exposure, reactive, transparencyAndComposition, output;
    FCoords jitterOffset, motionVectorScale;
    Dims renderSize, upscaleSize;
    bool enableSharpening;
    float sharpness;
    float frameTimeDelta;
    float preExposure;
    bool reset;
    float cameraNear;
    float cameraFar;
    float cameraFovAngleVertical;
    float viewSpaceToMetersFactor;
    uint32_t flags;
};

struct QVer {
    Hdr h;
    uint64_t createDescType;
    void* device;
    uint64_t* outputCount;
    uint64_t* versionIds;
    const char** versionNames;
};

// ---------------------------------------------------------------------------
// Options and results.
// ---------------------------------------------------------------------------

struct Options {
    std::string dll;
    std::string ref;
    std::string adapter;
    bool warp = false;
    uint32_t renderW = 1280, renderH = 720;
    uint32_t outputW = 1920, outputH = 1080;
    int frames = 2;
    bool drs = false;
    bool ae = false;
    bool hdr = false;
    std::string colorFormat = "r11g11b10";  // r11g11b10 | rgba16f
    std::string exposureFormat;             // empty | r32f | r16f | rgba16f
    bool exposure1x1 = false;               // 1x1 exposure texture (OptiScaler AE layout) instead of 2x1
    float exposureValue = 1.0f;             // value written into the exposure texture
    bool stages = false;
    bool json = false;
    bool reportDiff = false;
    int colorspace = 0;
    bool hasSharpen = false;
    float sharpen = 0.0f;
    float mvx = 0.0f, mvy = 0.0f;
    uint32_t seed = 0;
    std::string archetype = "stress";
    std::string clipDir;
    std::string dumpDir;
    int warmup = 0;            // unmeasured warmup dispatches before frame 0
    bool stablePower = false;  // request ID3D12Device::SetStablePowerState(TRUE)
    std::string gitSha;        // optional report metadata echoed to JSON
    std::string releaseTag;
    std::string targetId;
};

struct FrameResult {
    int frame = 0;
    uint32_t rc = 0;
    uint32_t removed = 0;
    uint64_t fnv = 0;
    double nz_ratio = 0.0;
    uint64_t badexp = 0;
    double d_temp = 0.0;
    double wall_ms = 0.0;   // submit->GPU-complete wall time for this frame
    bool readback_ok = false;
    std::vector<uint8_t> bytes;
    std::vector<double> passes_us;
};

struct RunResult {
    bool setup_error = false;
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

// ---------------------------------------------------------------------------
// Small helpers.
// ---------------------------------------------------------------------------

static uint64_t Fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static std::string BaseName(const std::string& path) {
    size_t pos = path.find_last_of("\\/");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

static std::string Lower(std::string s) {
    for (char& c : s)
        c = (char)tolower((unsigned char)c);
    return s;
}

static std::string WideToUtf8(const wchar_t* w) {
    if (!w) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return std::string();
    std::string s((size_t)(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    return s;
}

// "0xVVVV:0xDDDD" from DXGI_ADAPTER_DESC1 (VendorId:DeviceId).
static std::string FormatPciId(const DXGI_ADAPTER_DESC1& d) {
    char buf[32];
    snprintf(buf, sizeof buf, "0x%04x:0x%04x",
             (unsigned)d.VendorId, (unsigned)d.DeviceId);
    return std::string(buf);
}

// Driver UMD version packed in a LARGE_INTEGER as four 16-bit fields (a.b.c.d).
static std::string FormatUmdVersion(LONGLONG v) {
    char buf[48];
    snprintf(buf, sizeof buf, "%u.%u.%u.%u",
             (unsigned)((v >> 48) & 0xffff), (unsigned)((v >> 32) & 0xffff),
             (unsigned)((v >> 16) & 0xffff), (unsigned)(v & 0xffff));
    return std::string(buf);
}

// IDXGIAdapter::CheckInterfaceSupport(__uuidof(IDXGIDevice), &umdVersion),
// written with GUID literals instead of __uuidof so it compiles identically
// under MSVC and MinGW-w64. Empty when the driver refuses it (some WDDM 2.x
// drivers return DXGI_ERROR_UNSUPPORTED; WARP always does).
static std::string QueryDriverVersion(IDXGIAdapter1* a) {
    static const GUID kIID_IDXGIDevice = {
        0x54ec77fa, 0x1377, 0x4e32, {0x8c, 0x44, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c}};
    if (!a) return std::string();
    LARGE_INTEGER umd = {};
    if (FAILED(a->CheckInterfaceSupport(kIID_IDXGIDevice, &umd))) return std::string();
    return FormatUmdVersion(umd.QuadPart);
}

// Fallback when CheckInterfaceSupport returns DXGI_ERROR_UNSUPPORTED: the
// display class key stores the same a.b.c.d DriverVersion Device Manager
// shows, next to a MatchingDeviceId (PCI\VEN_xxxx&DEV_xxxx) that identifies
// the adapter by its DXGI VendorId/DeviceId.
static std::string DriverVersionFromRegistry(const DXGI_ADAPTER_DESC1& d) {
    char want[64];
    snprintf(want, sizeof want, "pci\\ven_%04x&dev_%04x",
             (unsigned)d.VendorId, (unsigned)d.DeviceId);
    const char* classPath =
        "SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
    HKEY classKey = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, classPath, 0, KEY_READ, &classKey) != ERROR_SUCCESS)
        return std::string();
    std::string out;
    for (DWORD idx = 0; out.empty(); ++idx) {
        char sub[64];
        DWORD subLen = (DWORD)sizeof sub;
        if (RegEnumKeyExA(classKey, idx, sub, &subLen, nullptr, nullptr, nullptr,
                          nullptr) != ERROR_SUCCESS)
            break;
        HKEY k = nullptr;
        if (RegOpenKeyExA(classKey, sub, 0, KEY_READ, &k) != ERROR_SUCCESS) continue;
        char match[160] = {0};
        DWORD sz = (DWORD)sizeof match, type = 0;
        if (RegQueryValueExA(k, "MatchingDeviceId", nullptr, &type,
                             (BYTE*)match, &sz) == ERROR_SUCCESS &&
            Lower(std::string(match)).find(want) != std::string::npos) {
            char ver[64] = {0};
            sz = (DWORD)sizeof ver;
            if (RegQueryValueExA(k, "DriverVersion", nullptr, &type,
                                 (BYTE*)ver, &sz) == ERROR_SUCCESS)
                out = ver;
        }
        RegCloseKey(k);
    }
    RegCloseKey(classKey);
    return out;
}

static float Halton(int index, int base) {
    float f = 1.0f, r = 0.0f;
    while (index > 0) {
        f /= (float)base;
        r += f * (float)(index % base);
        index /= base;
    }
    return r;
}

static uint16_t FloatToHalf(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int32_t e = (int32_t)((b >> 23) & 0xFFu) - 112;
    uint32_t m = b & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

// Pack one unsigned float into a 5-bit-exponent, mantBits-mantissa field
// (R11G11B10: R/G have 6 mantissa bits, B has 5).
static uint32_t EncodeUnsignedSmall(float v, int mantBits) {
    if (!(v > 0.0f)) return 0;
    uint32_t bits;
    memcpy(&bits, &v, 4);
    if (bits & 0x80000000u) return 0;  // negative
    int exp32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant32 = bits & 0x7FFFFFu;
    if (exp32 > 15) return (30u << mantBits) | ((1u << mantBits) - 1u);
    if (exp32 < -14) {
        // Denormal in the small format.
        double val = (1.0 + (double)mant32 / 8388608.0) * ldexp(1.0, exp32);
        double scaled = val * ldexp(1.0, 14) * (double)(1u << mantBits);
        uint32_t m = (uint32_t)(scaled + 0.5);
        if (m >= (1u << mantBits)) return (1u << mantBits);  // smallest normal
        return m;
    }
    uint32_t expField = (uint32_t)(exp32 + 15);
    uint32_t mant = mant32 >> (23 - mantBits);
    return (expField << mantBits) | mant;
}

static uint32_t EncodeR11G11B10(float r, float g, float b) {
    return EncodeUnsignedSmall(r, 6) | (EncodeUnsignedSmall(g, 6) << 11) |
           (EncodeUnsignedSmall(b, 5) << 22);
}

static float DecodeUnsignedSmall(uint32_t v, int mantBits) {
    uint32_t exp = v >> mantBits;
    uint32_t mant = v & ((1u << mantBits) - 1u);
    if (exp == 0) return (float)((double)mant / (double)(1u << mantBits) * ldexp(1.0, -14));
    if (exp == 31) return mant ? NAN : INFINITY;
    return (float)((1.0 + (double)mant / (double)(1u << mantBits)) *
                   ldexp(1.0, (int)exp - 15));
}

struct RGB {
    float r, g, b;
};

static RGB DecodeR11G11B10(uint32_t w) {
    RGB c;
    c.r = DecodeUnsignedSmall(w & 0x7FFu, 6);
    c.g = DecodeUnsignedSmall((w >> 11) & 0x7FFu, 6);
    c.b = DecodeUnsignedSmall((w >> 22) & 0x3FFu, 5);
    return c;
}

static double LumOfWord(uint32_t w) {
    RGB c = DecodeR11G11B10(w);
    const double r = std::isfinite(c.r) ? (double)c.r : 0.0;
    const double g = std::isfinite(c.g) ? (double)c.g : 0.0;
    const double b = std::isfinite(c.b) ? (double)c.b : 0.0;
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

// Mean absolute per-pixel luminance change between two consecutive frames.
static double ComputeTempDiff(const std::vector<uint8_t>& prev,
                              const std::vector<uint8_t>& cur) {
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

static bool ParseWH(const char* s, uint32_t& w, uint32_t& h) {
    char* e1 = nullptr;
    unsigned long sw = strtoul(s, &e1, 10);
    if (e1 == s || (*e1 != 'x' && *e1 != 'X')) return false;
    char* e2 = nullptr;
    unsigned long sh = strtoul(e1 + 1, &e2, 10);
    if (e2 == e1 + 1 || *e2) return false;
    if (!sw || !sh) return false;
    w = (uint32_t)sw;
    h = (uint32_t)sh;
    return true;
}

static bool ParseFloat(const char* s, float& out) {
    char* end = nullptr;
    float v = strtof(s, &end);
    if (end == s || *end) return false;
    out = v;
    return true;
}

static bool ParseMV(const char* s, float& x, float& y) {
    char* end = nullptr;
    float vx = strtof(s, &end);
    if (end == s || *end != ',') return false;
    char* end2 = nullptr;
    float vy = strtof(end + 1, &end2);
    if (end2 == end + 1 || *end2) return false;
    x = vx;
    y = vy;
    return true;
}

static void PrintUsage(FILE* f) {
    fprintf(f,
        "usage: ffx_oracle --dll <path> [--ref <path>] [options]\n"
        "  --dll <path>          provider DLL to test (required)\n"
        "  --ref <path>          reference provider DLL for byte comparison\n"
        "  --render WxH          render size (default 1280x720)\n"
        "  --output WxH          output size (default 1920x1080)\n"
        "  --frames N            frames to run (default 2, >= 1)\n"
        "  --warmup N            unmeasured warmup dispatches before frame 0 (default 0)\n"
        "  --stable-power        request SetStablePowerState(TRUE) (needs Developer Mode;\n"
        "                        warns and continues unlocked when unavailable)\n"
        "  --drs                 enable dynamic resolution create flag\n"
        "  --ae                  enable auto-exposure create flag\n"
        "  --hdr                 enable HDR create flag (HDR | DepthInverted, like the XeSS/DLSS path)\n"
        "  --color-format <f>    r11g11b10 (default) | rgba16f (DLSS/XeSS-style HDR float input)\n"
        "  --exposure-format <f> none (default) | r32f | r16f | rgba16f | r8unorm (exposure texture = 1.0)\n"
        "  --exposure-1x1        make the exposure texture 1x1 (OptiScaler AE layout) instead of 2x1\n"
        "  --exposure-value <f>  value written into the exposure texture (default 1.0)\n"
        "  --colorspace 0|1|2|3  0=LINEAR 1=NON_LINEAR 2=SRGB 3=PQ\n"
        "  --sharpen <float>     enable sharpening with the given sharpness\n"
        "  --mv x,y              constant motion vector (default 0,0)\n"
        "  --seed <N>            seed for archetype \"random\" (default 0)\n"
        "  --archetype <name>    stress|0..5|random (default stress)\n"
        "  --clip-dir <dir>      read fNN_color/depth/mv.bin per frame from dir\n"
        "  --dump-dir <dir>      write primary_fNN.bin / ref_fNN.bin raw outputs\n"
        "  --adapter <substr>    case-insensitive adapter description filter\n"
        "  --warp                use the Microsoft WARP software D3D12 adapter\n"
        "  --stages              read per-pass GPU timestamps on the last frame\n"
        "  --report-diff         report reference diffs without failing the exit code\n"
        "  --git-sha <sha>       optional git SHA echoed into JSON\n"
        "  --release-tag <tag>   optional release tag echoed into JSON\n"
        "  --target-id <id>      optional target id echoed into JSON\n"
        "  --json                print a single JSON object to stdout\n");
}

// ---------------------------------------------------------------------------
// Adapter selection.
// ---------------------------------------------------------------------------

static bool SelectAdapter(IDXGIFactory4* factory, const std::string& filter,
                          bool useWarp,
                          ComPtr<IDXGIAdapter1>& out, std::string& outName,
                          std::string& err) {
    const std::string want = Lower(filter);
    if (useWarp || want == "warp") {
        ComPtr<IDXGIAdapter1> a;
        if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&a))) || !a) {
            err = "EnumWarpAdapter failed";
            return false;
        }
        DXGI_ADAPTER_DESC1 d{};
        out = a;
        outName = SUCCEEDED(a->GetDesc1(&d)) ? WideToUtf8(d.Description)
                                             : "Microsoft Basic Render Driver";
        return true;
    }
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        if (!a) continue;
        DXGI_ADAPTER_DESC1 d{};
        if (FAILED(a->GetDesc1(&d))) continue;
        if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        std::string name = WideToUtf8(d.Description);
        if (!want.empty() && Lower(name).find(want) == std::string::npos) continue;
        out = a;
        outName = name;
        return true;
    }
    err = filter.empty() ? "no non-software DXGI adapter found"
                         : "no DXGI adapter matching the requested filter";
    return false;
}

// ---------------------------------------------------------------------------
// Provider run.
// ---------------------------------------------------------------------------

static Res MakeRes(ID3D12Resource* r, uint32_t fmt, uint32_t w, uint32_t h,
                   uint32_t state) {
    Res x{};
    x.resource = r;
    x.description.type = kResourceTypeTexture2D;
    x.description.format = fmt;
    x.description.width = w;
    x.description.height = h;
    x.description.depth = 1;
    x.description.mipCount = 1;
    x.description.flags = 0;
    x.description.usage = 0;
    x.state = state;
    return x;
}

static uint64_t SplitMix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double Rand01(uint64_t& s) {
    return (double)(SplitMix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static uint64_t MixHash(uint64_t a, uint64_t b) {
    uint64_t z = a ^ (b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2));
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static float ClampColor(float v) {
    if (!(v >= 0.01f)) return 0.01f;
    if (v > 4.0f) return 4.0f;
    return v;
}

// Generate deterministic per-frame color (R11G11B10), inverted depth (R32F),
// and motion vectors (R16G16F, prev_uv - curr_uv in [0,1] screen units).
static void GenFrameInputs(const Options& o, int frame, uint32_t rw, uint32_t rh,
                           std::vector<uint8_t>& colorBytes,
                           std::vector<uint8_t>& depthBytes,
                           std::vector<uint8_t>& mvBytes) {
    const size_t npix = (size_t)rw * (size_t)rh;
    colorBytes.assign(npix * 4, 0);
    depthBytes.assign(npix * 4, 0);
    mvBytes.assign(npix * 4, 0);

    if (!o.clipDir.empty()) {
        auto readOne = [&](const char* kind, std::vector<uint8_t>& dst) {
            char name[64];
            snprintf(name, sizeof name, "f%02d_%s.bin", frame, kind);
            std::ifstream in(std::filesystem::path(o.clipDir) / name, std::ios::binary);
            if (!in) return;
            in.read((char*)dst.data(), (std::streamsize)dst.size());
        };
        readOne("color", colorBytes);
        readOne("depth", depthBytes);
        readOne("mv", mvBytes);
        return;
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
                memcpy(colorBytes.data() + idx, &packed, 4);

                const bool fg = x >= rw / 4 && x < (3u * rw) / 4 &&
                                y >= rh / 4 && y < (3u * rh) / 4;
                const float dep = fg ? 0.85f : 0.5f;
                memcpy(depthBytes.data() + idx, &dep, 4);

                memcpy(mvBytes.data() + idx, &mvHalfX, 2);
                memcpy(mvBytes.data() + idx + 2, &mvHalfY, 2);
            }
        }
        return;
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
            memcpy(colorBytes.data() + idx, &packed, 4);
            memcpy(depthBytes.data() + idx, &dep, 4);
            memcpy(mvBytes.data() + idx, &mx, 2);
            memcpy(mvBytes.data() + idx + 2, &my, 2);
        }
    }
}

static RunResult RunProvider(const Options& o, const std::string& dllPath,
                             const char* dumpTag) {
    RunResult r;
    r.dll_name = BaseName(dllPath);
    r.warmup_frames = o.warmup;

    struct ClipFrameParam {
        float jx = 0.0f;
        float jy = 0.0f;
        float preExposure = 1.0f;
    };
    std::vector<ClipFrameParam> clipFrameParams;

    if (!o.clipDir.empty()) {
        const size_t expected = (size_t)o.renderW * (size_t)o.renderH * 4;
        for (int f = 0; f < o.frames; ++f) {
            for (const char* kind : {"color", "depth", "mv"}) {
                char name[64];
                snprintf(name, sizeof name, "f%02d_%s.bin", f, kind);
                std::filesystem::path p = std::filesystem::path(o.clipDir) / name;
                std::error_code ec;
                if (!std::filesystem::exists(p, ec) ||
                    std::filesystem::file_size(p, ec) != expected) {
                    r.setup_error = true;
                    r.error = "clip-dir: missing or wrong-size file " + p.string();
                    return r;
                }
            }
        }
        std::filesystem::path fpPath = std::filesystem::path(o.clipDir) / "frame_params.txt";
        std::error_code ec;
        if (std::filesystem::exists(fpPath, ec)) {
            std::ifstream fpin(fpPath);
            std::string line;
            while (std::getline(fpin, line)) {
                size_t pos = line.find_first_not_of(" \t\r\n");
                if (pos == std::string::npos || line[pos] == '#') continue;
                ClipFrameParam fp{};
                if (sscanf(line.c_str() + pos, "%f %f %f", &fp.jx, &fp.jy, &fp.preExposure) >= 2) {
                    if (!(fp.preExposure > 0.0f)) fp.preExposure = 1.0f;
                    clipFrameParams.push_back(fp);
                }
            }
        }
    }
    if (!o.dumpDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(o.dumpDir), ec);
        if (ec) {
            r.setup_error = true;
            r.error = "dump-dir: cannot create directory " + o.dumpDir;
            return r;
        }
    }

    HMODULE h = LoadLibraryA(dllPath.c_str());
    if (!h) {
        r.setup_error = true;
        r.error = "LoadLibrary failed";
        return r;
    }

    auto PQuery = (ffxReturnCode_t(*)(ffxContext*, Hdr*))GetProcAddress(h, "ffxQuery");
    auto PCreate = (ffxReturnCode_t(*)(ffxContext*, Hdr*, const void*))GetProcAddress(h, "ffxCreateContext");
    auto PDestroy = (ffxReturnCode_t(*)(ffxContext*, const void*))GetProcAddress(h, "ffxDestroyContext");
    auto PDispatch = (ffxReturnCode_t(*)(ffxContext*, const Hdr*))GetProcAddress(h, "ffxDispatch");
    if (!PQuery) PQuery = (decltype(PQuery))GetProcAddress(h, (LPCSTR)5);
    if (!PCreate) PCreate = (decltype(PCreate))GetProcAddress(h, (LPCSTR)2);
    if (!PDestroy) PDestroy = (decltype(PDestroy))GetProcAddress(h, (LPCSTR)3);
    if (!PDispatch) PDispatch = (decltype(PDispatch))GetProcAddress(h, (LPCSTR)4);
    if (!PQuery || !PCreate || !PDestroy || !PDispatch) {
        r.setup_error = true;
        r.error = "provider DLL is missing required FFX exports";
        FreeLibrary(h);
        return r;
    }

    // Provider version (GET_VERSIONS query).
    {
        uint64_t count = 0;
        QVer qv{};
        qv.h.type = kQueryGetVersions;
        qv.createDescType = kCreateUpscale;
        qv.device = nullptr;
        qv.outputCount = &count;
        ffxReturnCode_t qrc = PQuery(nullptr, &qv.h);
        if (qrc == 0 && count > 0 && count < 64) {
            std::vector<uint64_t> ids((size_t)count, 0);
            std::vector<const char*> names((size_t)count, nullptr);
            qv.outputCount = &count;
            qv.versionIds = ids.data();
            qv.versionNames = names.data();
            qrc = PQuery(nullptr, &qv.h);
            if (qrc == 0) {
                r.provider_version_id = ids[0];
                if (names[0]) r.provider_version = names[0];
            }
        }
    }

    // D3D12 setup.
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
        r.setup_error = true;
        r.error = "CreateDXGIFactory2 failed";
        FreeLibrary(h);
        return r;
    }

    std::string filter = o.adapter;
    if (filter.empty()) {
        char envBuf[256] = {0};
        if (GetEnvironmentVariableA("FSR411_ADAPTER", envBuf, (DWORD)sizeof envBuf) > 0)
            filter = envBuf;
    }
    ComPtr<IDXGIAdapter1> adapter;
    std::string adapterName;
    std::string adapterErr;
    if (!SelectAdapter(factory.Get(), filter, o.warp, adapter, adapterName, adapterErr)) {
        r.setup_error = true;
        r.error = adapterErr;
        FreeLibrary(h);
        return r;
    }
    r.adapter = adapterName;
    {
        DXGI_ADAPTER_DESC1 ad = {};
        if (SUCCEEDED(adapter->GetDesc1(&ad))) {
            r.pci_id = FormatPciId(ad);
            r.driver_version = QueryDriverVersion(adapter.Get());
            if (r.driver_version.empty())
                r.driver_version = DriverVersionFromRegistry(ad);
            r.vram_mb = (uint64_t)(ad.DedicatedVideoMemory / (1024ull * 1024ull));
        }
    }

    ComPtr<ID3D12Device> device;
    const D3D_FEATURE_LEVEL fls[3] = {static_cast<D3D_FEATURE_LEVEL>(0xc200), D3D_FEATURE_LEVEL_12_1,
                                      D3D_FEATURE_LEVEL_12_0};
    HRESULT dhr = E_FAIL;
    for (int i = 0; i < 3 && FAILED(dhr); ++i)
        dhr = D3D12CreateDevice(adapter.Get(), fls[i], IID_PPV_ARGS(&device));
    if (FAILED(dhr) || !device) {
        r.setup_error = true;
        r.error = "D3D12CreateDevice failed";
        FreeLibrary(h);
        return r;
    }

    // Unified-memory topology (failure defaults to false).
    {
        D3D12_FEATURE_DATA_ARCHITECTURE arch{};
        arch.NodeIndex = 0;
        if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch,
                                                  (UINT)sizeof(arch))))
            r.uma = arch.UMA != FALSE;
    }

    // Optional clock locking. SetStablePowerState requires Windows Developer
    // Mode; when unavailable we keep running unlocked instead of aborting.
    if (o.stablePower) {
        if (SUCCEEDED(device->SetStablePowerState(TRUE))) {
            r.stable_power_active = true;
        } else {
            r.stable_power_active = false;
            static bool warned = false;
            if (!warned) {
                warned = true;
                fprintf(stderr,
                        "[warn] --stable-power requested but unavailable (Developer Mode "
                        "off?); clocks unlocked, expect higher variance\n");
            }
        }
    }

    ComPtr<ID3D12CommandQueue> queue;
    {
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) {
            r.setup_error = true;
            r.error = "CreateCommandQueue failed";
            FreeLibrary(h);
            return r;
        }
    }
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr,
                                         IID_PPV_ARGS(&list)))) {
        r.setup_error = true;
        r.error = "command list setup failed";
        FreeLibrary(h);
        return r;
    }
    ComPtr<ID3D12Fence> fence;
    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) {
        r.setup_error = true;
        r.error = "CreateFence failed";
        FreeLibrary(h);
        return r;
    }
    UINT64 fenceValue = 0;
    HANDLE fenceEvent = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent) {
        r.setup_error = true;
        r.error = "CreateEvent failed";
        FreeLibrary(h);
        return r;
    }
    auto WaitGpu = [&]() -> bool {
        const UINT64 v = ++fenceValue;
        if (FAILED(queue->Signal(fence.Get(), v))) return false;
        if (FAILED(fence->SetEventOnCompletion(v, fenceEvent))) return false;
        return WaitForSingleObject(fenceEvent, 120000) == WAIT_OBJECT_0;
    };

    auto MakeTex = [&](DXGI_FORMAT fmt, UINT w, UINT hh, bool uav,
                       const std::vector<uint8_t>& bytes,
                       D3D12_RESOURCE_STATES finalState) -> ComPtr<ID3D12Resource> {
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = w;
        d.Height = hh;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Format = fmt;
        d.SampleDesc.Count = 1;
        if (uav) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        ComPtr<ID3D12Resource> tex;
        if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tex))))
            return nullptr;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT64 total = 0, rowBytes = 0;
        UINT nrow = 0;
        device->GetCopyableFootprints(&d, 0, 1, 0, &fp, &nrow, &rowBytes, &total);
        D3D12_HEAP_PROPERTIES up{};
        up.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = total;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> stb;
        if (FAILED(device->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&stb))))
            return nullptr;
        void* p = nullptr;
        D3D12_RANGE rng{0, 0};
        if (FAILED(stb->Map(0, &rng, &p)) || !p) return nullptr;
        const size_t bpp = (size_t)rowBytes / (size_t)w;
        for (UINT row = 0; row < hh; ++row)
            memcpy((uint8_t*)p + (size_t)fp.Footprint.RowPitch * row,
                   bytes.data() + (size_t)row * w * bpp, (size_t)w * bpp);
        stb->Unmap(0, nullptr);
        alloc->Reset();
        list->Reset(alloc.Get(), nullptr);
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = stb.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = fp;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = tex.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.SubresourceIndex = 0;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = tex.Get();
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = finalState;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        list->ResourceBarrier(1, &b);
        list->Close();
        ID3D12CommandList* ll[] = {list.Get()};
        queue->ExecuteCommandLists(1, ll);
        if (!WaitGpu()) return nullptr;
        return tex;
    };

    const UINT rw = o.renderW, rh = o.renderH, ow = o.outputW, oh = o.outputH;

    // Per-frame synthetic inputs are generated and uploaded inside the loop.
    std::vector<uint8_t> colorBytes, depthBytes, mvBytes;
    // Optional 1x1 game-style exposure texture (value 1.0) in a chosen float format.
    ComPtr<ID3D12Resource> expoTex;
    uint32_t expoFfxFmt = 0;
    if (!o.exposureFormat.empty()) {
        // 2x1 like the game's own exposure texture: texel 0 = current, texel 1 = previous
        // (the PRE shader reads [int2(1,0)] as the previous exposure).
        std::vector<uint8_t> eb(256, 0);
        DXGI_FORMAT ef = DXGI_FORMAT_R32_FLOAT;
        const float ev = o.exposureValue;
        if (o.exposureFormat == "r32f") {
            const float ones[2] = {ev, ev};
            memcpy(eb.data(), ones, sizeof(ones));
            expoFfxFmt = kFormatR32Float;
        } else if (o.exposureFormat == "r16f") {
            const uint16_t one = FloatToHalf(ev);
            for (int c = 0; c < 2; ++c) memcpy(eb.data() + c * 2, &one, 2);
            ef = DXGI_FORMAT_R16_FLOAT;
            expoFfxFmt = kFormatR16Float;
        } else if (o.exposureFormat == "r8unorm") {
            // DLSS path with the game's own exposure: 1x1 R8_UNORM (quantized).
            float c01 = ev < 0.0f ? 0.0f : (ev > 1.0f ? 1.0f : ev);
            const uint8_t u = (uint8_t)(c01 * 255.0f + 0.5f);
            eb[0] = u; eb[1] = u;
            ef = DXGI_FORMAT_R8_UNORM;
            expoFfxFmt = kFormatR8Unorm;
        } else {
            const uint16_t one = FloatToHalf(ev);
            for (int c = 0; c < 8; ++c) memcpy(eb.data() + c * 2, &one, 2);
            ef = DXGI_FORMAT_R16G16B16A16_FLOAT;
            expoFfxFmt = kFormatR16G16B16A16Float;
        }
        const UINT expoW = o.exposure1x1 ? 1u : 2u;
        expoTex = MakeTex(ef, expoW, 1, false, eb, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (!expoTex) {
            r.setup_error = true;
            r.error = "exposure texture creation failed";
            CloseHandle(fenceEvent);
            FreeLibrary(h);
            return r;
        }
    }
    std::vector<uint8_t> zeroOut((size_t)ow * oh * 4, 0);
    ComPtr<ID3D12Resource> outTex = MakeTex(DXGI_FORMAT_R11G11B10_FLOAT, ow, oh, true,
                                            zeroOut, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!outTex) {
        r.setup_error = true;
        r.error = "texture creation failed";
        CloseHandle(fenceEvent);
        FreeLibrary(h);
        return r;
    }

    // Output readback buffer.
    D3D12_RESOURCE_DESC od = outTex->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT ofp{};
    UINT64 ototal = 0, orowBytes = 0;
    UINT onrow = 0;
    device->GetCopyableFootprints(&od, 0, 1, 0, &ofp, &onrow, &orowBytes, &ototal);
    ComPtr<ID3D12Resource> rb;
    {
        D3D12_HEAP_PROPERTIES rp{};
        rp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = ototal;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(device->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) {
            r.setup_error = true;
            r.error = "readback buffer creation failed";
            CloseHandle(fenceEvent);
            FreeLibrary(h);
            return r;
        }
    }

    // Optional per-pass timestamp export.
    auto PTs = (int(*)(uint64_t*))GetProcAddress(h, "fsr411_debug_ts");
    auto PSaveStage = (int(*)(int, const char*))GetProcAddress(h, "fsr411_debug_save_stage");
    auto PSavePlane = (int(*)(int, const char*))GetProcAddress(h, "fsr411_debug_save_plane");
    const char* dumpStageDir = getenv("ORACLE_DUMPSTAGE");
    const char* dumpPlaneDir = getenv("ORACLE_DUMPPLANE");
    if (o.stages && PTs)
        _putenv("ORACLE_STAGES=1");
    else
        _putenv("ORACLE_STAGES=");

    uint32_t createFlags = 0;
    if (o.hdr) createFlags |= kCreateEnableHdr;
    if (o.ae) createFlags |= kCreateEnableAutoExposure;
    if (o.drs) createFlags |= kCreateEnableDynamicResolution;
    if (o.colorspace == 1) createFlags |= kCreateEnableNonLinearColorspace;

    uint32_t dispatchFlags = 0;
    if (o.colorspace == 2) dispatchFlags |= kDispatchNonLinearSrgb;
    if (o.colorspace == 3) dispatchFlags |= kDispatchNonLinearPq;

    const uint32_t maxRw = o.drs ? ow : rw;
    const uint32_t maxRh = o.drs ? oh : rh;

    CreateB cb{};
    cb.h.type = kCreateBackendDX12;
    cb.h.pNext = nullptr;
    cb.device = device.Get();
    CreateU cu{};
    cu.h.type = kCreateUpscale;
    cu.h.pNext = &cb.h;
    cu.flags = createFlags;
    cu.maxRenderSize = {maxRw, maxRh};
    cu.maxUpscaleSize = {ow, oh};
    cu.fpMessage = nullptr;

    ffxContext ctx = nullptr;
    r.create_rc = PCreate(&ctx, &cu.h, nullptr);
    if (r.create_rc != 0 || !ctx) {
        CloseHandle(fenceEvent);
        FreeLibrary(h);
        return r;
    }

    const int jitterPhase = (o.archetype == "random") ? (int)(o.seed % 16u) : 0;
    // Optional warmup dispatches (f < 0) ramp GPU clocks without readback or
    // measurement. The measured sequence still starts with reset=true, so its
    // outputs are identical to a run with no warmup.
    for (int f = -o.warmup; f < o.frames; ++f) {
        const bool isWarm = f < 0;
        const int logical = isWarm ? 0 : f;
        FrameResult fr;
        fr.frame = f;

        GenFrameInputs(o, logical, rw, rh, colorBytes, depthBytes, mvBytes);
        // rgba16f: decode the R11G11B10 words and store the same float values
        // as half4 (exact: R11G11B10's 6/6/5-bit mantissas fit in half).
        DXGI_FORMAT colorDxgi = DXGI_FORMAT_R11G11B10_FLOAT;
        uint32_t colorFfxFmt = kFormatR11G11B10Float;
        if (o.colorFormat == "rgba16f") {
            const size_t npix = (size_t)rw * rh;
            std::vector<uint8_t> rgba(npix * 8, 0);
            const uint16_t oneHalf = FloatToHalf(1.0f);
            for (size_t i = 0; i < npix; ++i) {
                uint32_t w;
                memcpy(&w, colorBytes.data() + i * 4, 4);
                const RGB c = DecodeR11G11B10(w);
                const uint16_t hr = FloatToHalf(c.r), hg = FloatToHalf(c.g), hb = FloatToHalf(c.b);
                uint8_t* d = rgba.data() + i * 8;
                memcpy(d + 0, &hr, 2); memcpy(d + 2, &hg, 2);
                memcpy(d + 4, &hb, 2); memcpy(d + 6, &oneHalf, 2);
            }
            colorBytes.swap(rgba);
            colorDxgi = DXGI_FORMAT_R16G16B16A16_FLOAT;
            colorFfxFmt = kFormatR16G16B16A16Float;
        }
        ComPtr<ID3D12Resource> colorTex = MakeTex(
            colorDxgi, rw, rh, false, colorBytes,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ComPtr<ID3D12Resource> depthTex = MakeTex(
            DXGI_FORMAT_R32_FLOAT, rw, rh, false, depthBytes,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ComPtr<ID3D12Resource> mvTex = MakeTex(
            DXGI_FORMAT_R16G16_FLOAT, rw, rh, false, mvBytes,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (!colorTex || !depthTex || !mvTex) {
            r.setup_error = true;
            r.error = "texture creation failed";
            break;
        }

        DispU dd{};
        dd.h.type = kDispatchUpscale;
        dd.commandList = list.Get();
        dd.color = MakeRes(colorTex.Get(), colorFfxFmt, rw, rh, kStateComputeRead);
        dd.depth = MakeRes(depthTex.Get(), kFormatR32Float, rw, rh, kStateComputeRead);
        dd.motionVectors = MakeRes(mvTex.Get(), kFormatR16G16Float, rw, rh, kStateComputeRead);
        dd.exposure = expoTex ? MakeRes(expoTex.Get(), expoFfxFmt, o.exposure1x1 ? 1u : 2u, 1, kStateComputeRead) : Res{};
        dd.reactive = Res{};
        dd.transparencyAndComposition = Res{};
        dd.output = MakeRes(outTex.Get(), kFormatR11G11B10Float, ow, oh, kStateUnorderedAccess);
        dd.renderSize = {rw, rh};
        dd.upscaleSize = {ow, oh};
        const int jitterIndex = logical + 1 + jitterPhase;
        dd.jitterOffset = {-(Halton(jitterIndex, 2) - 0.5f),
                           -(Halton(jitterIndex, 3) - 0.5f)};
        dd.motionVectorScale = {(float)rw, (float)rh};
        dd.enableSharpening = o.hasSharpen;
        dd.sharpness = o.hasSharpen ? o.sharpen : 0.0f;
        dd.frameTimeDelta = 16.666f;
        dd.preExposure = 1.0f;
        if (logical >= 0 && (size_t)logical < clipFrameParams.size()) {
            dd.jitterOffset = {clipFrameParams[(size_t)logical].jx,
                               clipFrameParams[(size_t)logical].jy};
            dd.preExposure = clipFrameParams[(size_t)logical].preExposure;
        }
        dd.reset = isWarm ? (f == -o.warmup) : (f == 0);
        dd.cameraNear = 0.1f;
        dd.cameraFar = 1000.0f;
        dd.cameraFovAngleVertical = 1.047f;
        dd.viewSpaceToMetersFactor = 1.0f;
        dd.flags = dispatchFlags;

        alloc->Reset();
        list->Reset(alloc.Get(), nullptr);
        fr.rc = PDispatch(&ctx, &dd.h);
        if (fr.rc != 0) {
            fr.removed = (uint32_t)device->GetDeviceRemovedReason();
            if (isWarm) {
                r.setup_error = true;
                r.error = "provider dispatch failed during warmup";
            } else {
                r.frames.push_back(fr);
            }
            break;
        }
        list->Close();
        ID3D12CommandList* ll[] = {list.Get()};
        if (isWarm) {
            queue->ExecuteCommandLists(1, ll);
            if (!WaitGpu()) {
                r.setup_error = true;
                r.error = "GPU fence wait failed";
                break;
            }
            if (FAILED(device->GetDeviceRemovedReason())) {
                r.setup_error = true;
                r.error = "device removed during warmup";
                break;
            }
            continue;
        }
        LARGE_INTEGER qpf, qp0, qp1;
        QueryPerformanceFrequency(&qpf);
        QueryPerformanceCounter(&qp0);
        queue->ExecuteCommandLists(1, ll);
        if (!WaitGpu()) {
            r.setup_error = true;
            r.error = "GPU fence wait failed";
            break;
        }
        QueryPerformanceCounter(&qp1);
        fr.wall_ms = (double)(qp1.QuadPart - qp0.QuadPart) * 1000.0 / (double)qpf.QuadPart;
        fr.removed = (uint32_t)device->GetDeviceRemovedReason();

        if (fr.removed == 0) {
            // Copy output to the readback buffer, then restore UAV state.
            alloc->Reset();
            list->Reset(alloc.Get(), nullptr);
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = outTex.Get();
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            list->ResourceBarrier(1, &b);
            D3D12_TEXTURE_COPY_LOCATION src{};
            src.pResource = outTex.Get();
            src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            src.SubresourceIndex = 0;
            D3D12_TEXTURE_COPY_LOCATION dst{};
            dst.pResource = rb.Get();
            dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst.PlacedFootprint = ofp;
            list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            list->ResourceBarrier(1, &b);
            list->Close();
            ID3D12CommandList* rl[] = {list.Get()};
            queue->ExecuteCommandLists(1, rl);
            if (!WaitGpu()) {
                r.setup_error = true;
                r.error = "GPU fence wait failed";
                break;
            }
            void* p = nullptr;
            D3D12_RANGE range{0, (SIZE_T)ototal};
            if (SUCCEEDED(rb->Map(0, &range, &p)) && p) {
                fr.bytes.resize((size_t)ow * oh * 4);
                for (UINT row = 0; row < oh; ++row) {
                    const uint8_t* rowPtr = (const uint8_t*)p + (size_t)ofp.Footprint.RowPitch * row;
                    memcpy(fr.bytes.data() + (size_t)row * ow * 4, rowPtr, (size_t)ow * 4);
                }
                D3D12_RANGE w0{0, 0};
                rb->Unmap(0, &w0);
                fr.readback_ok = true;
                fr.fnv = Fnv1a(fr.bytes.data(), fr.bytes.size());
                if (!o.dumpDir.empty()) {
                    char dname[64];
                    snprintf(dname, sizeof dname, "%s_f%02d.bin", dumpTag, f);
                    std::ofstream out(std::filesystem::path(o.dumpDir) / dname,
                                      std::ios::binary);
                    if (out)
                        out.write((const char*)fr.bytes.data(),
                                  (std::streamsize)fr.bytes.size());
                }
                const size_t npix = (size_t)ow * oh;
                uint64_t nzc = 0, badc = 0;
                for (size_t i = 0; i < npix; ++i) {
                    uint32_t w;
                    memcpy(&w, fr.bytes.data() + i * 4, 4);
                    if (w != 0) ++nzc;
                    if ((w & 0x7C0u) == 0x7C0u ||
                        (w & 0x0F80000u) == 0x0F80000u ||
                        (w & 0xF8000000u) == 0xF8000000u)
                        ++badc;
                }
                fr.nz_ratio = (double)nzc / (double)npix;
                fr.badexp = badc;
            }
        }

        if (dumpStageDir && *dumpStageDir && PSaveStage && fr.removed == 0) {
            for (int st = 0; st <= 10; ++st) {
                char sname[160];
                snprintf(sname, sizeof sname, "%s/stage%d_f%02d.bin", dumpStageDir, st, f);
                PSaveStage(st, sname);
            }
        }
        if (dumpPlaneDir && *dumpPlaneDir && PSavePlane && fr.removed == 0) {
            for (int w = 0; w < 3; ++w) {
                char pname[160];
                snprintf(pname, sizeof pname, "%s/plane%d_f%02d.bin", dumpPlaneDir, w, f);
                PSavePlane(w, pname);
            }
        }

        if (f > 0 && fr.readback_ok && !r.frames.empty() && r.frames.back().readback_ok)
            fr.d_temp = ComputeTempDiff(r.frames.back().bytes, fr.bytes);

        if (o.stages && PTs && fr.removed == 0 && f == o.frames - 1) {
            uint64_t ts[64] = {0};
            uint64_t freq = 0;
            if (SUCCEEDED(queue->GetTimestampFrequency(&freq)) && freq != 0 && PTs(ts) == 0) {
                for (int t = 0; t + 1 < 64; t += 2) {
                    if (ts[t] == 0 || ts[t + 1] == 0) break;
                    if (ts[t + 1] < ts[t]) break;
                    fr.passes_us.push_back((double)(ts[t + 1] - ts[t]) * 1e6 / (double)freq);
                }
            }
        }

        r.frames.push_back(fr);
        if (fr.removed != 0) break;
    }

    r.measured_frames = (int)r.frames.size();
    PDestroy(&ctx, nullptr);
    CloseHandle(fenceEvent);
    FreeLibrary(h);
    return r;
}

// ---------------------------------------------------------------------------
// JSON output.
// ---------------------------------------------------------------------------

static void JsonString(FILE* f, const std::string& s) {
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

static double FiniteOrZero(double v) {
    return std::isfinite(v) ? v : 0.0;
}

static void JsonPassArray(FILE* f, const std::vector<double>& passes) {
    fputc('[', f);
    for (size_t i = 0; i < passes.size(); ++i) {
        if (i) fputs(", ", f);
        fprintf(f, "%.3f", passes[i]);
    }
    fputc(']', f);
}

static bool RunOk(const RunResult& r, int frames) {
    if (r.setup_error || r.create_rc != 0) return false;
    if ((int)r.frames.size() != frames) return false;
    for (const FrameResult& fr : r.frames) {
        if (fr.rc != 0 || fr.removed != 0 || fr.badexp != 0 || !fr.readback_ok) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "[fatal] missing value for %s\n", what);
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--dll") {
            o.dll = need("--dll");
        } else if (a == "--ref") {
            o.ref = need("--ref");
        } else if (a == "--render") {
            if (!ParseWH(need("--render"), o.renderW, o.renderH)) {
                fprintf(stderr, "[fatal] bad --render (want WxH)\n");
                return 2;
            }
        } else if (a == "--output") {
            if (!ParseWH(need("--output"), o.outputW, o.outputH)) {
                fprintf(stderr, "[fatal] bad --output (want WxH)\n");
                return 2;
            }
        } else if (a == "--frames") {
            char* end = nullptr;
            const long n = strtol(need("--frames"), &end, 10);
            if (!end || *end || n < 1 || n > 512) {
                fprintf(stderr, "[fatal] bad --frames (want 1..512)\n");
                return 2;
            }
            o.frames = (int)n;
        } else if (a == "--warmup") {
            char* end = nullptr;
            const long n = strtol(need("--warmup"), &end, 10);
            if (!end || *end || n < 0 || n > 512) {
                fprintf(stderr, "[fatal] bad --warmup (want 0..512)\n");
                return 2;
            }
            o.warmup = (int)n;
        } else if (a == "--stable-power") {
            o.stablePower = true;
        } else if (a == "--git-sha") {
            o.gitSha = need("--git-sha");
        } else if (a == "--release-tag") {
            o.releaseTag = need("--release-tag");
        } else if (a == "--target-id") {
            o.targetId = need("--target-id");
        } else if (a == "--drs") {
            o.drs = true;
        } else if (a == "--ae") {
            o.ae = true;
        } else if (a == "--hdr") {
            o.hdr = true;
        } else if (a == "--exposure-1x1") {
            o.exposure1x1 = true;
        } else if (a == "--exposure-value") {
            if (!ParseFloat(need("--exposure-value"), o.exposureValue)) {
                fprintf(stderr, "[fatal] bad --exposure-value\n");
                return 2;
            }
        } else if (a == "--color-format") {
            o.colorFormat = need("--color-format");
            if (o.colorFormat != "r11g11b10" && o.colorFormat != "rgba16f") {
                fprintf(stderr, "[fatal] bad --color-format (want r11g11b10|rgba16f)\n");
                return 2;
            }
        } else if (a == "--exposure-format") {
            o.exposureFormat = need("--exposure-format");
            if (o.exposureFormat != "r32f" && o.exposureFormat != "r16f" &&
                o.exposureFormat != "rgba16f" && o.exposureFormat != "r8unorm" &&
                o.exposureFormat != "none") {
                fprintf(stderr, "[fatal] bad --exposure-format (want none|r32f|r16f|rgba16f|r8unorm)\n");
                return 2;
            }
            if (o.exposureFormat == "none") o.exposureFormat.clear();
        } else if (a == "--colorspace") {
            char* end = nullptr;
            const long cs = strtol(need("--colorspace"), &end, 10);
            if (!end || *end || cs < 0 || cs > 3) {
                fprintf(stderr, "[fatal] bad --colorspace (want 0..3)\n");
                return 2;
            }
            o.colorspace = (int)cs;
        } else if (a == "--sharpen") {
            if (!ParseFloat(need("--sharpen"), o.sharpen)) {
                fprintf(stderr, "[fatal] bad --sharpen\n");
                return 2;
            }
            o.hasSharpen = true;
        } else if (a == "--mv") {
            if (!ParseMV(need("--mv"), o.mvx, o.mvy)) {
                fprintf(stderr, "[fatal] bad --mv (want x,y)\n");
                return 2;
            }
        } else if (a == "--seed") {
            const char* sv = need("--seed");
            char* end = nullptr;
            const unsigned long long longV = strtoull(sv, &end, 10);
            if (sv[0] == '-' || !end || *end || longV > 0xFFFFFFFFull) {
                fprintf(stderr, "[fatal] bad --seed (want uint32)\n");
                return 2;
            }
            o.seed = (uint32_t)longV;
        } else if (a == "--archetype") {
            const std::string av = need("--archetype");
            bool okArch = (av == "stress" || av == "random");
            if (!okArch && av.size() == 1 && av[0] >= '0' && av[0] <= '5') okArch = true;
            if (!okArch) {
                fprintf(stderr, "[fatal] bad --archetype (want stress|0..5|random)\n");
                return 2;
            }
            o.archetype = av;
        } else if (a == "--clip-dir") {
            o.clipDir = need("--clip-dir");
        } else if (a == "--dump-dir") {
            o.dumpDir = need("--dump-dir");
        } else if (a == "--adapter") {
            o.adapter = need("--adapter");
        } else if (a == "--warp") {
            o.warp = true;
        } else if (a == "--stages") {
            o.stages = true;
        } else if (a == "--report-diff") {
            o.reportDiff = true;
        } else if (a == "--json") {
            o.json = true;
        } else if (a == "--help" || a == "-h") {
            PrintUsage(stdout);
            return 0;
        } else {
            fprintf(stderr, "[fatal] unknown argument: %s\n", a.c_str());
            PrintUsage(stderr);
            return 2;
        }
    }
    if (o.dll.empty()) {
        fprintf(stderr, "[fatal] --dll is required\n");
        PrintUsage(stderr);
        return 2;
    }
    if (o.renderW > o.outputW || o.renderH > o.outputH) {
        fprintf(stderr, "[fatal] render size exceeds output size\n");
        return 2;
    }

    RunResult primary = RunProvider(o, o.dll, "primary");
    if (primary.setup_error) {
        fprintf(stderr, "[fatal] %s: %s\n", primary.dll_name.c_str(), primary.error.c_str());
        return 2;
    }

    RunResult ref;
    bool haveRef = !o.ref.empty();
    if (haveRef) {
        ref = RunProvider(o, o.ref, "ref");
        if (ref.setup_error) {
            fprintf(stderr, "[fatal] %s: %s\n", ref.dll_name.c_str(), ref.error.c_str());
            return 2;
        }
    }

    std::vector<RefFrameCmp> cmp;
    if (haveRef) {
        const size_t n = std::max(primary.frames.size(), ref.frames.size());
        cmp.resize(n);
        const uint32_t ow = o.outputW, oh = o.outputH;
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
                auto mulawCh = [](float v) {
                    const double x = std::isfinite((double)v) ? std::min(std::max((double)v, 0.0), 10.0) : 0.0;
                    return std::log1p(150.0 * x) / std::log1p(150.0 * 4.0);
                };
                uint64_t border_n = 0, interior_n = 0, nan_inf = 0;
                auto relCh = [](float av, float bv) {
                    const double aD = (double)av, bD = (double)bv;
                    if (!std::isfinite(aD) || !std::isfinite(bD)) return 1e30;
                    const double d = std::fabs(aD - bD);
                    if (!std::isfinite(d)) return 1e30;
                    return d / (std::fabs(bD) + 0.25);
                };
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
                    if (isBorder) {
                        if (dp > border_max) border_max = dp;
                    }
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
    }

    bool ok = RunOk(primary, o.frames);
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
        fprintf(f, "    \"output_width\": %u, \"output_height\": %u,\n", o.outputW, o.outputH);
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
        printf("result: %s\n", ok ? "PASS" : "FAIL");
    }
    return ok ? 0 : 1;
}
