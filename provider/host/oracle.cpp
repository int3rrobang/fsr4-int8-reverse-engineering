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
#include "oracle_common.h"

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

// ---------------------------------------------------------------------------
// Small helpers.
// ---------------------------------------------------------------------------

static std::string WideToUtf8(const wchar_t* w) {
    if (!w) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return std::string();
    std::string s((size_t)(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    return s;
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

// Generate deterministic per-frame color (R11G11B10), inverted depth (R32F),
// and motion vectors (R16G16F, prev_uv - curr_uv in [0,1] screen units).
static void GenFrameInputs(const Options& o, int frame, uint32_t rw, uint32_t rh,
                           std::vector<uint8_t>& colorBytes,
                           std::vector<uint8_t>& depthBytes,
                           std::vector<uint8_t>& mvBytes) {
    std::string err;
    GenerateFrameInputs(o.clipDir, o.archetype, o.seed, o.mvx, o.mvy, frame, rw, rh,
                        colorBytes, depthBytes, mvBytes, &err);
}

static RunResult RunProvider(const Options& o, const std::string& dllPath,
                             const char* dumpTag) {
    RunResult r;
    r.dll_name = BaseName(dllPath);
    r.warmup_frames = o.warmup;

    std::vector<ClipFrameParam> clipFrameParams;
    if (!o.clipDir.empty()) {
        std::string clipErr;
        if (!LoadClipParams(o.clipDir, o.renderW, o.renderH, o.frames, clipFrameParams, &clipErr)) {
            r.setup_error = true;
            r.error = clipErr;
            return r;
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
            r.pci_id = FormatPciId(ad.VendorId, ad.DeviceId);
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
        const UINT expoW = o.exposure1x1 ? 1u : 2u;
        std::vector<uint8_t> eb;
        EncodeExposureBytes(o.exposureFormat, expoW, o.exposureValue, eb);
        DXGI_FORMAT ef = DXGI_FORMAT_R32_FLOAT;
        if (o.exposureFormat == "r32f") {
            expoFfxFmt = kFormatR32Float;
        } else if (o.exposureFormat == "r16f") {
            ef = DXGI_FORMAT_R16_FLOAT;
            expoFfxFmt = kFormatR16Float;
        } else if (o.exposureFormat == "r8unorm") {
            // DLSS path with the game's own exposure: 1x1 R8_UNORM (quantized).
            ef = DXGI_FORMAT_R8_UNORM;
            expoFfxFmt = kFormatR8Unorm;
        } else {
            ef = DXGI_FORMAT_R16G16B16A16_FLOAT;
            expoFfxFmt = kFormatR16G16B16A16Float;
        }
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
                    std::string werr;
                    WriteFileBytes((std::filesystem::path(o.dumpDir) / dname).string(),
                                   fr.bytes.data(), fr.bytes.size(), &werr);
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
            int n = 0;
            if (!ParseIntStrict(need("--frames"), n) || n < 1 || n > 512) {
                fprintf(stderr, "[fatal] bad --frames (want 1..512)\n");
                return 2;
            }
            o.frames = n;
        } else if (a == "--warmup") {
            int n = 0;
            if (!ParseIntStrict(need("--warmup"), n) || n < 0 || n > 512) {
                fprintf(stderr, "[fatal] bad --warmup (want 0..512)\n");
                return 2;
            }
            o.warmup = n;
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
            if (!NormalizeColorFormat(o.colorFormat)) {
                fprintf(stderr, "[fatal] bad --color-format (want r11g11b10|rgba16f)\n");
                return 2;
            }
        } else if (a == "--exposure-format") {
            o.exposureFormat = need("--exposure-format");
            if (!NormalizeExposureFormat(o.exposureFormat)) {
                fprintf(stderr, "[fatal] bad --exposure-format (want none|r32f|r16f|rgba16f|r8unorm)\n");
                return 2;
            }
        } else if (a == "--colorspace") {
            int cs = 0;
            if (!ParseIntStrict(need("--colorspace"), cs) || cs < 0 || cs > 3) {
                fprintf(stderr, "[fatal] bad --colorspace (want 0..3)\n");
                return 2;
            }
            o.colorspace = cs;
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
            if (!ParseU32Strict(need("--seed"), o.seed)) {
                fprintf(stderr, "[fatal] bad --seed (want uint32)\n");
                return 2;
            }
        } else if (a == "--archetype") {
            const std::string av = need("--archetype");
            if (!IsValidArchetype(av)) {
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
    if (haveRef) cmp = ComputeRefCmp(primary, ref, o.outputW, o.outputH);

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

    ReportConfig cfg;
    cfg.renderW = o.renderW; cfg.renderH = o.renderH;
    cfg.outputW = o.outputW; cfg.outputH = o.outputH;
    cfg.frames = o.frames; cfg.warmup = o.warmup;
    cfg.drs = o.drs; cfg.ae = o.ae; cfg.colorspace = o.colorspace;
    cfg.hasSharpen = o.hasSharpen; cfg.sharpen = o.sharpen;
    cfg.mvx = o.mvx; cfg.mvy = o.mvy; cfg.stages = o.stages;
    cfg.gitSha = o.gitSha; cfg.releaseTag = o.releaseTag; cfg.targetId = o.targetId;
    if (o.json) {
        WriteReportJson(stdout, cfg, primary, ref, haveRef, cmp, lastPasses, ok);
    } else {
        PrintTextReport(stdout, primary, ref, haveRef, cmp, o.frames, ok);
    }
    return ok ? 0 : 1;
}
