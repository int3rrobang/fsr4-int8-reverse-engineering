// SPDX-License-Identifier: MIT
// Standalone D3D12 benchmark & bit-exactness verifier for the FSR 4.1.1/4.1.2
// PRE pass (Global 5093 / fsr4_model_v07_fp8_no_scale_prepass) at 1080p.
//
// Binds the exact captured PRE resource set:
//   u0..u11  raw UAVs on the scratch buffer (u3 = typed 1920x1080 RGBA16F UAV)
//   t0..t18  typed SRVs (t0 RGBA16F 1920x1080, t1 RG16F 1280x720, t2 R32F 1280x720,
//            t3 R11G11B10F 1280x720, t4 RGBA8 1920x1080, t17 R32F 2x1,
//            t18 raw ByteAddressBuffer 131072 B; unused slots alias t18)
//   b1       root CBV (35584 B)
//   s0       static sampler MIN_MAG_MIP_LINEAR / CLAMP / aniso 16
// Root signature is a verbatim port of Provider::rootPre_ (26176).
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include "../../../../provider/host/com_ptr.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kScratchSize = 25027392ull;
constexpr uint64_t kActivePlane = 8342464ull;
constexpr uint32_t kWidth = 1920;
constexpr uint32_t kHeight = 1080;
constexpr uint32_t kWidthLr = 1280;
constexpr uint32_t kHeightLr = 720;
constexpr uint64_t kU3Size = 1920ull * 1080ull * 8ull;
constexpr uint64_t kCbvSize = 35584ull;
constexpr uint64_t kT18Size = 131072ull;

std::string jsonEscape(const std::string& s) {
    std::ostringstream o;
    o << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') o << '\\' << static_cast<char>(c);
        else if (c < 32) o << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c);
        else o << static_cast<char>(c);
    }
    o << '"';
    return o.str();
}

std::string hex64(uint64_t x) {
    std::ostringstream o;
    o << std::hex << std::setw(16) << std::setfill('0') << x;
    return o.str();
}

std::string wideToUtf8(const wchar_t* s) {
    char b[512];
    int n = WideCharToMultiByte(CP_UTF8, 0, s, -1, b, sizeof(b), nullptr, nullptr);
    return n > 0 ? std::string(b) : "(unnamed)";
}

std::string toLower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string getEnvStr(const char* name) {
#ifdef _MSC_VER
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
    std::string out(buf);
    free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

// ---- Deterministic synthetic fixture generators (--synthetic) ----
uint8_t sb8(int v) {
    v = std::max(-128, std::min(127, v));
    return static_cast<uint8_t>(v & 0xFF);
}

uint16_t f2h(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t e = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (e == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    int exp = static_cast<int>(e) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | (mant >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

uint32_t enc11(float v) {
    if (!(v > 0.0f)) return 0;
    int e = 0;
    float m = std::frexp(v, &e);  // v = m * 2^e, 0.5 <= m < 1
    m *= 2.0f;
    --e;
    int exp = e + 15;
    if (exp <= 0) return 0;
    if (exp >= 31) exp = 30;
    uint32_t mant = static_cast<uint32_t>((m - 1.0f) * 64.0f + 0.5f);
    if (mant >= 64) { mant = 0; ++exp; if (exp >= 31) { exp = 30; mant = 63; } }
    return (static_cast<uint32_t>(exp) << 6) | mant;
}

uint32_t enc10(float v) {
    if (!(v > 0.0f)) return 0;
    int e = 0;
    float m = std::frexp(v, &e);
    m *= 2.0f;
    --e;
    int exp = e + 15;
    if (exp <= 0) return 0;
    if (exp >= 31) exp = 30;
    uint32_t mant = static_cast<uint32_t>((m - 1.0f) * 32.0f + 0.5f);
    if (mant >= 32) { mant = 0; ++exp; if (exp >= 31) { exp = 30; mant = 31; } }
    return (static_cast<uint32_t>(exp) << 5) | mant;
}

uint32_t encR11G11B10(float r, float g, float b) {
    return (enc11(r) & 0x7FFu) | ((enc11(g) & 0x7FFu) << 11) | ((enc10(b) & 0x3FFu) << 22);
}

void wrF32(std::vector<uint8_t>& b, size_t off, float v) { memcpy(b.data() + off, &v, 4); }
void wrU32(std::vector<uint8_t>& b, size_t off, uint32_t v) { memcpy(b.data() + off, &v, 4); }
void wrH16(std::vector<uint8_t>& b, size_t off, float v) {
    uint16_t h = f2h(v);
    memcpy(b.data() + off, &h, 2);
}

std::vector<uint8_t> synthPlane() {
    const uint32_t w = 960, h = 540, ch = 16;
    const size_t stride = static_cast<size_t>(w + 2) * ch;
    std::vector<uint8_t> buf(kActivePlane, 0);
    for (uint32_t y = 0; y < h; ++y) {
        int gy = static_cast<int>((y * 255u) / (h - 1)) - 128;
        size_t rowOff = static_cast<size_t>(y + 1) * stride + ch;
        for (uint32_t x = 0; x < w; ++x) {
            int gx = static_cast<int>((x * 255u) / (w - 1)) - 128;
            int step = ((x / 64) & 1) ? 100 : -100;
            int checker = (((x / 8) + (y / 8)) & 1) ? 100 : -100;
            int extreme = (((x / 32) + (y / 32)) & 1) ? 127 : -128;
            size_t off = rowOff + static_cast<size_t>(x) * ch;
            buf[off + 0] = sb8(gx);
            buf[off + 1] = sb8(gy);
            buf[off + 2] = sb8((gx + gy) / 2);
            buf[off + 3] = sb8(gx - gy);
            for (int k = 0; k < 4; ++k) {
                buf[off + 4 + k] = sb8(step + k * 12 - 18);
                buf[off + 8 + k] = sb8(checker + k * 8 - 12);
                buf[off + 12 + k] = sb8(extreme);
            }
        }
    }
    return buf;
}

std::vector<uint8_t> synthU11Init() {
    std::vector<uint8_t> buf(kScratchSize, 0);
    auto plane = synthPlane();
    const size_t off = 2 * static_cast<size_t>(kActivePlane);  // LITE_OFF_S2
    memcpy(buf.data() + off, plane.data(), plane.size());
    return buf;
}

std::vector<uint8_t> synthHistoryRGBA16F(uint32_t w, uint32_t h) {
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 8, 0);
    for (uint32_t y = 0; y < h; ++y) {
        float fy = static_cast<float>(y) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            float fx = static_cast<float>(x) / static_cast<float>(w);
            float edge = ((x / 96) & 1) ? 1.0f : 0.0f;
            float r = 0.15f + 0.6f * fx + 0.2f * edge;
            float g = 0.10f + 0.7f * fy;
            float b = 0.20f + 0.4f * (1.0f - fx) * fy;
            float dx = fx - 0.3f, dy = fy - 0.7f;
            if (dx * dx + dy * dy < 0.0004f) { r += 1.0f; g += 1.0f; b += 1.0f; }
            size_t off = (static_cast<size_t>(y) * w + x) * 8;
            wrH16(out, off + 0, r);
            wrH16(out, off + 2, g);
            wrH16(out, off + 4, b);
            wrH16(out, off + 6, 1.0f);
        }
    }
    return out;
}

std::vector<uint8_t> synthRecurrentRGBA8(uint32_t w, uint32_t h) {
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t off = (static_cast<size_t>(y) * w + x) * 4;
            out[off + 0] = static_cast<uint8_t>((x * 255u) / (w - 1));
            out[off + 1] = static_cast<uint8_t>((y * 255u) / (h - 1));
            out[off + 2] = static_cast<uint8_t>((((x / 16) + (y / 16)) & 1) ? 200 : 55);
            out[off + 3] = 255;
        }
    }
    return out;
}

std::vector<uint8_t> synthVelocityRG16F(uint32_t w, uint32_t h) {
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4, 0);
    for (uint32_t y = 0; y < h; ++y) {
        float fy = static_cast<float>(y) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            float fx = static_cast<float>(x) / static_cast<float>(w);
            float vx = 0.0015f + 0.004f * std::sin(fy * 6.2831853f);
            float vy = -0.0008f + 0.003f * std::cos(fx * 6.2831853f);
            size_t off = (static_cast<size_t>(y) * w + x) * 4;
            wrH16(out, off + 0, vx);
            wrH16(out, off + 2, vy);
        }
    }
    return out;
}

std::vector<uint8_t> synthDepthR32F(uint32_t w, uint32_t h) {
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4, 0);
    for (uint32_t y = 0; y < h; ++y) {
        float fy = static_cast<float>(y) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            float fx = static_cast<float>(x) / static_cast<float>(w);
            float depth = 0.3f + 0.5f * fy;
            if (fx > 0.35f && fx < 0.65f && fy > 0.25f && fy < 0.75f) depth = 0.08f;
            if (fx > 0.75f && fy < 0.4f) depth = 0.95f;
            wrF32(out, (static_cast<size_t>(y) * w + x) * 4, depth);
        }
    }
    return out;
}

std::vector<uint8_t> synthColorR11G11B10(uint32_t w, uint32_t h) {
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4, 0);
    for (uint32_t y = 0; y < h; ++y) {
        float fy = static_cast<float>(y) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            float fx = static_cast<float>(x) / static_cast<float>(w);
            float edge = ((x / 40) & 1) ? 1.0f : 0.0f;
            float r = 0.05f + 0.5f * fx + 0.15f * edge;
            float g = 0.05f + 0.5f * fy;
            float b = 0.10f + 0.3f * (1.0f - fx);
            float dx = fx - 0.6f, dy = fy - 0.35f;
            if (dx * dx + dy * dy < 0.0006f) { r += 2.0f; g += 2.0f; b += 2.0f; }
            uint32_t packed = encR11G11B10(r, g, b);
            memcpy(out.data() + (static_cast<size_t>(y) * w + x) * 4, &packed, 4);
        }
    }
    return out;
}

std::vector<uint8_t> synthExposure2x1() {
    std::vector<uint8_t> out(8, 0);
    wrF32(out, 0, 1.0f);
    wrF32(out, 4, 1.0f);
    return out;
}

std::vector<uint8_t> synthT18() {
    std::vector<uint8_t> out(kT18Size, 0);
    uint32_t state = 0x12345678u;
    for (size_t i = 0; i < out.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        out[i] = sb8(static_cast<int>((state >> 24) & 0x1Fu) - 16);
    }
    return out;
}

std::vector<uint8_t> synthCbv(size_t size) {
    std::vector<uint8_t> b(size, 0);
    wrF32(b, 0, 1.0f / 1920.0f); wrF32(b, 4, 1.0f / 1080.0f);   // inv_size
    wrF32(b, 8, 1.5f); wrF32(b, 12, 1.5f);                      // scale
    wrF32(b, 16, 2.0f / 3.0f); wrF32(b, 20, 2.0f / 3.0f);       // inv_scale
    wrF32(b, 24, 0.0f); wrF32(b, 28, 0.0f);                     // jitter
    wrF32(b, 32, 1.0f); wrF32(b, 36, 1.0f);                     // mv_scale
    wrF32(b, 40, 1920.0f); wrF32(b, 44, 1080.0f);               // tex_size
    wrF32(b, 48, 1280.0f); wrF32(b, 52, 720.0f);                // max_renderSize
    wrF32(b, 56, 0.0f); wrF32(b, 60, 0.0f);                     // fMotionVectorJitterCancellation
    wrU32(b, 64, 1920); wrU32(b, 68, 1080); wrU32(b, 72, 0); wrU32(b, 76, 1280);
    wrU32(b, 80, 720); wrF32(b, 84, 1.0f); wrF32(b, 88, 1.0f); wrU32(b, 92, 0);
    wrF32(b, 96, 0.0f); wrF32(b, 100, 0.0f);                    // rcas_sharpness, pad
    return b;
}

std::vector<uint8_t> readBytes(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open binary: " + p);
    return {std::istreambuf_iterator<char>(f), {}};
}

void checkHr(HRESULT h, const char* what) {
    if (FAILED(h)) {
        std::ostringstream s;
        s << what << " failed (0x" << std::hex << static_cast<uint32_t>(h) << ")";
        throw std::runtime_error(s.str());
    }
}

bool selectAdapter(IDXGIFactory4* f, ComPtr<IDXGIAdapter1>& out, std::string& name,
                   const std::string& explicitNeedle = std::string()) {
    std::string needle = toLower(explicitNeedle.empty() ? getEnvStr("FSR411_ADAPTER") : explicitNeedle);
    ComPtr<IDXGIAdapter1> match, first;
    std::string nm, nf;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (f->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        if (FAILED(a->GetDesc1(&d)) || (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
        std::string s = wideToUtf8(d.Description);
        if (!first) { first = a; nf = s; }
        if (!match && !needle.empty() && toLower(s).find(needle) != std::string::npos) { match = a; nm = s; }
    }
    if (!needle.empty() && match) { out = match; name = nm; }
    else if (first) { out = first; name = nf; }
    return static_cast<bool>(out);
}

ComPtr<ID3D12Resource> makeBuffer(ID3D12Device* dev, uint64_t n, D3D12_HEAP_TYPE ht,
                                  D3D12_RESOURCE_STATES st,
                                  D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = ht;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = n;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    checkHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&res)),
            "CreateCommittedResource(buffer)");
    return res;
}

ComPtr<ID3D12Resource> makeTex2D(ID3D12Device* dev, DXGI_FORMAT fmt, uint32_t w, uint32_t h,
                                  D3D12_RESOURCE_STATES st, bool uav) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = fmt;
    rd.SampleDesc.Count = 1;
    if (uav) rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> res;
    checkHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&res)),
            "CreateCommittedResource(tex2d)");
    return res;
}

struct Pass {
    ComPtr<ID3D12PipelineState> pso;
    UINT x = 1, y = 1, z = 1;
};

struct Gpu {
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    uint64_t serial = 0, freq = 0;

    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12DescriptorHeap> desc;
    UINT inc = 0;

    ComPtr<ID3D12Resource> scratch, initSrc;
    ComPtr<ID3D12Resource> u3Tex, u3InitSrc;
    ComPtr<ID3D12Resource> t18Buf;
    ComPtr<ID3D12Resource> cbv1;
    ComPtr<ID3D12Resource> rbU11, rbU3;
    ComPtr<ID3D12Resource> tex[19];  // t0..t17 textures; t18Buf for index 18
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT u3Footprint{};
    uint64_t u3ReadBytes = 0;

    ~Gpu() { if (event) CloseHandle(event); }

    void wait() {
        checkHr(queue->Signal(fence.Get(), ++serial), "queue signal");
        if (fence->GetCompletedValue() < serial) {
            checkHr(fence->SetEventOnCompletion(serial, event), "fence event");
            WaitForSingleObject(event, INFINITE);
        }
    }
    void resetList() {
        checkHr(alloc->Reset(), "allocator reset");
        checkHr(list->Reset(alloc.Get(), nullptr), "list reset");
    }
    void submit() {
        checkHr(list->Close(), "list close");
        ID3D12CommandList* ls[] = {list.Get()};
        queue->ExecuteCommandLists(1, ls);
        wait();
    }

    void createRoot() {
        // Verbatim port of Provider::rootPre_ (26176): UAV12 + SRV19 + root CBV b1 + static sampler.
        D3D12_STATIC_SAMPLER_DESC samp{};
        samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samp.AddressU = samp.AddressV = samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.MipLODBias = 0.0f;
        samp.MaxAnisotropy = 16;
        samp.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        samp.BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
        samp.MinLOD = 0.0f;
        samp.MaxLOD = D3D12_FLOAT32_MAX;
        samp.ShaderRegister = 0;
        samp.RegisterSpace = 0;
        samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_DESCRIPTOR_RANGE1 rUav{};
        rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        rUav.NumDescriptors = 12;
        rUav.BaseShaderRegister = 0;
        rUav.RegisterSpace = 0;
        rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

        D3D12_DESCRIPTOR_RANGE1 rSrv{};
        rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        rSrv.NumDescriptors = 19;
        rSrv.BaseShaderRegister = 0;
        rSrv.RegisterSpace = 0;
        rSrv.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

        D3D12_ROOT_PARAMETER1 ps[3]{};
        ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[0].DescriptorTable.NumDescriptorRanges = 1;
        ps[0].DescriptorTable.pDescriptorRanges = &rUav;
        ps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[1].DescriptorTable.NumDescriptorRanges = 1;
        ps[1].DescriptorTable.pDescriptorRanges = &rSrv;
        ps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        ps[2].Descriptor.ShaderRegister = 1;
        ps[2].Descriptor.RegisterSpace = 0;
        ps[2].Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC;
        ps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC1 d1{};
        d1.NumParameters = 3;
        d1.pParameters = ps;
        d1.NumStaticSamplers = 1;
        d1.pStaticSamplers = &samp;
        d1.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

        D3D12_VERSIONED_ROOT_SIGNATURE_DESC vd{};
        vd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
        vd.Desc_1_1 = d1;
        ComPtr<ID3DBlob> blob, err;
        checkHr(D3D12SerializeVersionedRootSignature(&vd, &blob, &err), "serialize pre root");
        checkHr(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                         IID_PPV_ARGS(&root)), "create pre root");
    }

    void uploadBufferVia(ID3D12Resource* dst, const uint8_t* data, size_t n, uint64_t dstSize) {
        auto up = makeBuffer(dev.Get(), dstSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr;
        D3D12_RANGE z{0, 0};
        checkHr(up->Map(0, &z, &p), "map upload buffer");
        memset(p, 0, static_cast<size_t>(dstSize));
        if (n) memcpy(p, data, std::min(n, static_cast<size_t>(dstSize)));
        up->Unmap(0, nullptr);
        resetList();
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = dst;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list->CopyBufferRegion(dst, 0, up.Get(), 0, dstSize);
        list->ResourceBarrier(1, &b);
        submit();
    }

    void uploadTex(ID3D12Resource* dst, const uint8_t* data, size_t n, uint32_t w, uint32_t h) {
        D3D12_RESOURCE_DESC d = dst->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT nrow = 0;
        UINT64 total = 0;
        dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, &nrow, nullptr, &total);
        auto up = makeBuffer(dev.Get(), total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr;
        D3D12_RANGE z{0, 0};
        checkHr(up->Map(0, &z, &p), "map tex upload");
        const size_t bpp = n / (static_cast<size_t>(w) * h);
        for (UINT row = 0; row < h; ++row) {
            memcpy(static_cast<uint8_t*>(p) + static_cast<size_t>(fp.Footprint.RowPitch) * row,
                   data + static_cast<size_t>(row) * w * bpp, static_cast<size_t>(w) * bpp);
        }
        up->Unmap(0, nullptr);
        resetList();
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = up.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = fp;
        D3D12_TEXTURE_COPY_LOCATION dstLoc{};
        dstLoc.pResource = dst;
        dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dstLoc.SubresourceIndex = 0;
        list->CopyTextureRegion(&dstLoc, 0, 0, 0, &src, nullptr);
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = dst;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        list->ResourceBarrier(1, &b);
        submit();
    }

    void setupFromData(const std::vector<uint8_t>& bytesT0,
                       const std::vector<uint8_t>& bytesT1,
                       const std::vector<uint8_t>& bytesT2,
                       const std::vector<uint8_t>& bytesT3,
                       const std::vector<uint8_t>& bytesT4,
                       const std::vector<uint8_t>& bytesT17,
                       const std::vector<uint8_t>& t18Bytes,
                       const std::vector<uint8_t>& u11Init,
                       const std::vector<uint8_t>& cbvBytes,
                       const std::vector<uint8_t>& u3Before) {
        if (bytesT0.size() != static_cast<size_t>(kWidth) * kHeight * 8) throw std::runtime_error("t0.bin size");
        if (bytesT1.size() != static_cast<size_t>(kWidthLr) * kHeightLr * 4) throw std::runtime_error("t1.bin size");
        if (bytesT2.size() != static_cast<size_t>(kWidthLr) * kHeightLr * 4) throw std::runtime_error("t2.bin size");
        if (bytesT3.size() != static_cast<size_t>(kWidthLr) * kHeightLr * 4) throw std::runtime_error("t3.bin size");
        if (bytesT4.size() != static_cast<size_t>(kWidth) * kHeight * 4) throw std::runtime_error("t4.bin size");
        if (bytesT17.size() != 8) throw std::runtime_error("t17.bin size");
        if (t18Bytes.empty() || t18Bytes.size() > kT18Size) throw std::runtime_error("t18 size");
        if (u11Init.empty() || u11Init.size() > kScratchSize) throw std::runtime_error("u11 init size");
        if (cbvBytes.size() != kCbvSize) throw std::runtime_error("cbv1.bin must be 35584 B");
        if (u3Before.size() != kU3Size) throw std::runtime_error("u3_before.bin size");

        scratch = makeBuffer(dev.Get(), kScratchSize, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        initSrc = makeBuffer(dev.Get(), kScratchSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        u3Tex = makeTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, kWidth, kHeight,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        u3InitSrc = makeTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, kWidth, kHeight,
                              D3D12_RESOURCE_STATE_COPY_DEST, false);
        t18Buf = makeBuffer(dev.Get(), kT18Size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);

        tex[0] = makeTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, kWidth, kHeight,
                           D3D12_RESOURCE_STATE_COPY_DEST, false);
        tex[1] = makeTex2D(dev.Get(), DXGI_FORMAT_R16G16_FLOAT, kWidthLr, kHeightLr,
                           D3D12_RESOURCE_STATE_COPY_DEST, false);
        tex[2] = makeTex2D(dev.Get(), DXGI_FORMAT_R32_FLOAT, kWidthLr, kHeightLr,
                           D3D12_RESOURCE_STATE_COPY_DEST, false);
        tex[3] = makeTex2D(dev.Get(), DXGI_FORMAT_R11G11B10_FLOAT, kWidthLr, kHeightLr,
                           D3D12_RESOURCE_STATE_COPY_DEST, false);
        tex[4] = makeTex2D(dev.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, kWidth, kHeight,
                           D3D12_RESOURCE_STATE_COPY_DEST, false);
        tex[17] = makeTex2D(dev.Get(), DXGI_FORMAT_R32_FLOAT, 2, 1,
                            D3D12_RESOURCE_STATE_COPY_DEST, false);

        cbv1 = makeBuffer(dev.Get(), kCbvSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        {
            void* p = nullptr;
            D3D12_RANGE z{0, 0};
            checkHr(cbv1->Map(0, &z, &p), "map cbv1");
            memcpy(p, cbvBytes.data(), cbvBytes.size());
            cbv1->Unmap(0, nullptr);
        }

        rbU11 = makeBuffer(dev.Get(), kActivePlane, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        {
            D3D12_RESOURCE_DESC td = u3Tex->GetDesc();
            UINT nrow = 0;
            dev->GetCopyableFootprints(&td, 0, 1, 0, &u3Footprint, &nrow, nullptr, &u3ReadBytes);
            if (u3Footprint.Offset != 0 || u3Footprint.Footprint.RowPitch != kWidth * 8 ||
                u3ReadBytes != kU3Size) {
                throw std::runtime_error("unexpected u3 readback footprint");
            }
            rbU3 = makeBuffer(dev.Get(), kU3Size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        }

        // Upload all immutable inputs.
        uploadBufferVia(initSrc.Get(), u11Init.data(), u11Init.size(), kScratchSize);
        uploadBufferVia(t18Buf.Get(), t18Bytes.data(), t18Bytes.size(), kT18Size);
        uploadTex(u3InitSrc.Get(), u3Before.data(), u3Before.size(), kWidth, kHeight);
        uploadTex(tex[0].Get(), bytesT0.data(), bytesT0.size(), kWidth, kHeight);
        uploadTex(tex[1].Get(), bytesT1.data(), bytesT1.size(), kWidthLr, kHeightLr);
        uploadTex(tex[2].Get(), bytesT2.data(), bytesT2.size(), kWidthLr, kHeightLr);
        uploadTex(tex[3].Get(), bytesT3.data(), bytesT3.size(), kWidthLr, kHeightLr);
        uploadTex(tex[4].Get(), bytesT4.data(), bytesT4.size(), kWidth, kHeight);
        uploadTex(tex[17].Get(), bytesT17.data(), bytesT17.size(), 2, 1);

        // Descriptor heap: slots 0..11 UAV (u0..u11), slots 12..30 SRV (t0..t18).
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 31;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        checkHr(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&desc)), "CreateDescriptorHeap");
        inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE base = desc->GetCPUDescriptorHandleForHeapStart();

        for (int i = 0; i < 12; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE h = base;
            h.ptr += static_cast<SIZE_T>(inc) * i;
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
            if (i == 3) {
                u.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                u.Texture2D.MipSlice = 0;
                dev->CreateUnorderedAccessView(u3Tex.Get(), nullptr, &u, h);
            } else {
                u.Format = DXGI_FORMAT_R32_TYPELESS;
                u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
                u.Buffer.NumElements = static_cast<UINT>(kScratchSize / 4);
                dev->CreateUnorderedAccessView(scratch.Get(), nullptr, &u, h);
            }
        }

        auto makeTexSrv = [&](int slot, ID3D12Resource* res, DXGI_FORMAT fmt) {
            D3D12_CPU_DESCRIPTOR_HANDLE h = base;
            h.ptr += static_cast<SIZE_T>(inc) * (12 + slot);
            D3D12_SHADER_RESOURCE_VIEW_DESC s{};
            s.Format = fmt;
            s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            s.Texture2D.MipLevels = 1;
            dev->CreateShaderResourceView(res, &s, h);
        };
        auto makeRawSrv = [&](int slot) {
            D3D12_CPU_DESCRIPTOR_HANDLE h = base;
            h.ptr += static_cast<SIZE_T>(inc) * (12 + slot);
            D3D12_SHADER_RESOURCE_VIEW_DESC s{};
            s.Format = DXGI_FORMAT_R32_TYPELESS;
            s.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            s.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            s.Buffer.NumElements = static_cast<UINT>(kT18Size / 4);
            dev->CreateShaderResourceView(t18Buf.Get(), &s, h);
        };

        makeTexSrv(0, tex[0].Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        makeTexSrv(1, tex[1].Get(), DXGI_FORMAT_R16G16_FLOAT);
        makeTexSrv(2, tex[2].Get(), DXGI_FORMAT_R32_FLOAT);
        makeTexSrv(3, tex[3].Get(), DXGI_FORMAT_R11G11B10_FLOAT);
        makeTexSrv(4, tex[4].Get(), DXGI_FORMAT_R8G8B8A8_UNORM);
        for (int i = 5; i <= 16; ++i) makeRawSrv(i);
        makeTexSrv(17, tex[17].Get(), DXGI_FORMAT_R32_FLOAT);
        makeRawSrv(18);
    }

    void setup(const std::string& preDir, const std::string& t18Path,
               const std::string& u11InitPath, const std::string& cbv1Path,
               const std::string& u3BeforePath) {
        auto load = [&](const std::string& name) { return readBytes(preDir + "/" + name); };
        setupFromData(load("t0.bin"), load("t1.bin"), load("t2.bin"), load("t3.bin"),
                      load("t4.bin"), load("t17.bin"), readBytes(t18Path),
                      readBytes(u11InitPath), readBytes(cbv1Path), readBytes(u3BeforePath));
    }

    void setupSynthetic(const std::string& t18Path) {
        auto t18Bytes = t18Path.empty() ? synthT18() : readBytes(t18Path);
        setupFromData(synthHistoryRGBA16F(kWidth, kHeight),
                      synthVelocityRG16F(kWidthLr, kHeightLr),
                      synthDepthR32F(kWidthLr, kHeightLr),
                      synthColorR11G11B10(kWidthLr, kHeightLr),
                      synthRecurrentRGBA8(kWidth, kHeight),
                      synthExposure2x1(),
                      t18Bytes,
                      synthU11Init(),
                      synthCbv(kCbvSize),
                      synthHistoryRGBA16F(kWidth, kHeight));
    }

    Pass makePass(const std::string& dxbcPath, UINT x, UINT y, UINT z) {
        auto dx = readBytes(dxbcPath);
        if (dx.empty()) throw std::runtime_error("empty DXBC: " + dxbcPath);
        Pass p;
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = root.Get();
        pd.CS = {dx.data(), dx.size()};
        checkHr(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p.pso)), "CreateComputePipelineState");
        p.x = x;
        p.y = y;
        p.z = z;
        return p;
    }

    // Reset scratch (full 25 MB) and u3 (full 16.6 MB) to their captured pre-states.
    void resetState() {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.pResource = scratch.Get();
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        list->ResourceBarrier(1, &b);
        list->CopyResource(scratch.Get(), initSrc.Get());
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        list->ResourceBarrier(1, &b);

        b.Transition.pResource = u3Tex.Get();
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        list->ResourceBarrier(1, &b);
        list->CopyResource(u3Tex.Get(), u3InitSrc.Get());
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        list->ResourceBarrier(1, &b);
    }

    void dispatch(const Pass& p) {
        list->SetDescriptorHeaps(1, desc.GetAddressOf());
        D3D12_GPU_DESCRIPTOR_HANDLE gpuBase = desc->GetGPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE srvBase = gpuBase;
        srvBase.ptr += static_cast<UINT64>(12) * inc;
        list->SetPipelineState(p.pso.Get());
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRootDescriptorTable(0, gpuBase);
        list->SetComputeRootDescriptorTable(1, srvBase);
        list->SetComputeRootConstantBufferView(2, cbv1->GetGPUVirtualAddress());
        list->Dispatch(p.x, p.y, p.z);
    }

    void copyOut() {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.pResource = scratch.Get();
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list->ResourceBarrier(1, &b);
        list->CopyBufferRegion(rbU11.Get(), 0, scratch.Get(), 0, kActivePlane);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        list->ResourceBarrier(1, &b);

        b.Transition.pResource = u3Tex.Get();
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = rbU3.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = u3Footprint;
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = u3Tex.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        list->ResourceBarrier(1, &b);
    }

    std::vector<uint8_t> readBuffer(ID3D12Resource* rb, uint64_t bytes) {
        void* p = nullptr;
        D3D12_RANGE r{0, static_cast<SIZE_T>(bytes)};
        checkHr(rb->Map(0, &r, &p), "map readback");
        std::vector<uint8_t> out(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + bytes);
        D3D12_RANGE z{0, 0};
        rb->Unmap(0, &z);
        return out;
    }
};

struct LegResult {
    std::vector<uint8_t> u11, u3;
};

LegResult runOnce(Gpu& g, const Pass& p) {
    g.resetList();
    g.resetState();
    g.dispatch(p);
    g.copyOut();
    g.submit();
    LegResult r;
    r.u11 = g.readBuffer(g.rbU11.Get(), kActivePlane);
    r.u3 = g.readBuffer(g.rbU3.Get(), kU3Size);
    return r;
}

uint64_t fnv1a(const std::vector<uint8_t>& v) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t c : v) { h ^= c; h *= 1099511628211ull; }
    return h;
}

struct Stats {
    double med = 0, p05 = 0, p95 = 0, mean = 0, sd = 0;
    std::vector<double> pair;
};

double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t i = static_cast<size_t>(std::floor(q * static_cast<double>(v.size() - 1)));
    return v[i];
}

Stats computeStats(const std::vector<double>& v) {
    Stats s;
    if (v.empty()) return s;
    s.med = quantile(v, 0.50);
    s.p05 = quantile(v, 0.05);
    s.p95 = quantile(v, 0.95);
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double acc = 0.0;
    for (double x : v) acc += (x - s.mean) * (x - s.mean);
    s.sd = std::sqrt(acc / static_cast<double>(v.size()));
    return s;
}

// Records `iters` independent reset+dispatch iterations into timestamp queries.
// Reset happens before the first timestamp; nothing is copied during the window.
std::vector<double> timeLeg(Gpu& g, const Pass& p, int iters) {
    D3D12_QUERY_HEAP_DESC qd{};
    qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qd.Count = static_cast<UINT>(iters) * 2;
    ComPtr<ID3D12QueryHeap> qh;
    checkHr(g.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)), "CreateQueryHeap");
    auto rb = makeBuffer(g.dev.Get(), static_cast<uint64_t>(qd.Count) * sizeof(uint64_t),
                         D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    for (int i = 0; i < iters; ++i) {
        const UINT qbase = static_cast<UINT>(i) * 2;
        g.resetList();
        g.resetState();
        g.list->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qbase);
        g.dispatch(p);
        g.list->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qbase + 1);
        g.list->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qbase, 2,
                                 rb.Get(), static_cast<uint64_t>(qbase) * sizeof(uint64_t));
        g.submit();
    }

    void* ptr = nullptr;
    D3D12_RANGE r{0, static_cast<SIZE_T>(qd.Count) * sizeof(uint64_t)};
    checkHr(rb->Map(0, &r, &ptr), "map timestamp readback");
    const auto* t = static_cast<const uint64_t*>(ptr);
    std::vector<double> totals;
    totals.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        size_t b = static_cast<size_t>(i) * 2;
        totals.push_back(static_cast<double>(t[b + 1] - t[b]) * 1e6 / static_cast<double>(g.freq));
    }
    D3D12_RANGE z{0, 0};
    rb->Unmap(0, &z);
    return totals;
}

std::string legJson(const Stats& s, int iters) {
    std::ostringstream o;
    o << std::setprecision(10)
      << "{\"median_us\":" << s.med
      << ",\"p05_us\":" << s.p05
      << ",\"p95_us\":" << s.p95
      << ",\"mean_us\":" << s.mean
      << ",\"std_us\":" << s.sd
      << ",\"iters\":" << iters
      << ",\"pair_medians_us\":[";
    for (size_t i = 0; i < s.pair.size(); ++i) {
        if (i) o << ',';
        o << s.pair[i];
    }
    o << "]}";
    return o.str();
}

struct Options {
    std::string dxbcA, dxbcB, preDir, t18, u11Init, cbv1, u3Before, jsonOut, dumpPrefix, adapter;
    UINT ax = 120, ay = 68, az = 1;
    UINT bx = 120, by = 68, bz = 1;
    bool haveA = false, haveB = false;
    int warmup = 10, iters = 20, pairs = 5;
    bool stablePower = false, correctnessOnly = false, synthetic = false;
};

void parseDispatch(const std::string& s, UINT& x, UINT& y, UINT& z) {
    size_t p1 = s.find(','), p2 = (p1 == std::string::npos) ? std::string::npos : s.find(',', p1 + 1);
    if (p1 == std::string::npos || p2 == std::string::npos) throw std::runtime_error("dispatch must be X,Y,Z");
    x = static_cast<UINT>(std::stoul(s.substr(0, p1)));
    y = static_cast<UINT>(std::stoul(s.substr(p1 + 1, p2 - p1 - 1)));
    z = static_cast<UINT>(std::stoul(s.substr(p2 + 1)));
    if (!x || !y || !z) throw std::runtime_error("dispatch dims must be nonzero");
}

Options parseArgs(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nextVal = [&]() {
            if (++i >= argc) throw std::runtime_error("missing value for " + k);
            return std::string(argv[i]);
        };
        if (k == "--dxbc-a") { o.dxbcA = nextVal(); o.haveA = true; }
        else if (k == "--dxbc-b") { o.dxbcB = nextVal(); o.haveB = true; }
        else if (k == "--dispatch-a") parseDispatch(nextVal(), o.ax, o.ay, o.az);
        else if (k == "--dispatch-b") parseDispatch(nextVal(), o.bx, o.by, o.bz);
        else if (k == "--pre-dir") o.preDir = nextVal();
        else if (k == "--t18") o.t18 = nextVal();
        else if (k == "--u11-init") o.u11Init = nextVal();
        else if (k == "--cbv1") o.cbv1 = nextVal();
        else if (k == "--u3-before") o.u3Before = nextVal();
        else if (k == "--json-out") o.jsonOut = nextVal();
        else if (k == "--dump-prefix") o.dumpPrefix = nextVal();
        else if (k == "--adapter") o.adapter = nextVal();
        else if (k == "--synthetic") o.synthetic = true;
        else if (k == "--warmup") o.warmup = std::stoi(nextVal());
        else if (k == "--iters") o.iters = std::stoi(nextVal());
        else if (k == "--pairs") o.pairs = std::stoi(nextVal());
        else if (k == "--stable-power") o.stablePower = true;
        else if (k == "--correctness-only") o.correctnessOnly = true;
        else throw std::runtime_error("unknown option: " + k);
    }
    if (!o.haveA)
        throw std::runtime_error("required: --dxbc-a");
    if (!o.synthetic) {
        if (o.preDir.empty() || o.t18.empty())
            throw std::runtime_error("required: --dxbc-a --pre-dir --t18");
        if (o.u11Init.empty()) o.u11Init = o.preDir + "/u11_before_pre_5093.bin";
        if (o.cbv1.empty()) o.cbv1 = o.preDir + "/cbv1.bin";
        if (o.u3Before.empty()) o.u3Before = o.preDir + "/u3_before.bin";
    }
    if (o.warmup < 0 || o.iters < 1 || o.pairs < 1) throw std::runtime_error("invalid warmup/iters/pairs");
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options o = parseArgs(argc, argv);

        ComPtr<IDXGIFactory4> factory;
        checkHr(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> adapter;
        std::string adapterName;
        if (!selectAdapter(factory.Get(), adapter, adapterName, o.adapter))
            throw std::runtime_error("no hardware adapter found");

        Gpu g;
        checkHr(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&g.dev)), "D3D12CreateDevice");

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        checkHr(g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue)), "CreateCommandQueue");
        checkHr(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.alloc)),
                "CreateCommandAllocator");
        checkHr(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.alloc.Get(), nullptr,
                                         IID_PPV_ARGS(&g.list)), "CreateCommandList");
        checkHr(g.list->Close(), "close initial list");
        checkHr(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence)), "CreateFence");
        g.event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
        if (!g.event) throw std::runtime_error("CreateEvent failed");
        checkHr(g.queue->GetTimestampFrequency(&g.freq), "GetTimestampFrequency");
        g.createRoot();
        if (o.synthetic) g.setupSynthetic(o.t18);
        else g.setup(o.preDir, o.t18, o.u11Init, o.cbv1, o.u3Before);

        Pass pa = g.makePass(o.dxbcA, o.ax, o.ay, o.az);
        Pass pb;
        if (o.haveB) pb = g.makePass(o.dxbcB, o.bx, o.by, o.bz);

        bool stableOk = o.stablePower && SUCCEEDED(g.dev->SetStablePowerState(TRUE));

        LegResult ra = runOnce(g, pa);
        LegResult rb;
        if (o.haveB) rb = runOnce(g, pb);

        uint64_t u11Mismatch = 0, u3Mismatch = 0;
        if (o.haveB) {
            for (size_t i = 0; i < ra.u11.size(); ++i) if (ra.u11[i] != rb.u11[i]) ++u11Mismatch;
            for (size_t i = 0; i < ra.u3.size(); ++i) if (ra.u3[i] != rb.u3[i]) ++u3Mismatch;
        }
        const bool exact = !o.haveB || (u11Mismatch == 0 && u3Mismatch == 0);
        if (!o.dumpPrefix.empty()) {
            auto writeAll = [](const std::string& path, const std::vector<uint8_t>& v) {
                std::ofstream f(path, std::ios::binary);
                f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()));
                if (!f) throw std::runtime_error("failed writing dump: " + path);
            };
            writeAll(o.dumpPrefix + "_u11.bin", ra.u11);
            writeAll(o.dumpPrefix + "_u3.bin", ra.u3);
        }

        Stats sa, sb;
        if (!o.correctnessOnly) {
            for (int i = 0; i < o.warmup; ++i) {
                runOnce(g, pa);
                if (o.haveB) runOnce(g, pb);
            }
            if (!o.haveB) {
                auto v = timeLeg(g, pa, o.iters);
                sa = computeStats(v);
            } else {
                std::vector<double> av, bv, pairA, pairB;
                for (int p = 0; p < o.pairs; ++p) {
                    std::vector<double> x, y;
                    if ((p & 1) == 0) {
                        x = timeLeg(g, pa, o.iters);
                        y = timeLeg(g, pb, o.iters);
                    } else {
                        y = timeLeg(g, pb, o.iters);
                        x = timeLeg(g, pa, o.iters);
                    }
                    av.insert(av.end(), x.begin(), x.end());
                    bv.insert(bv.end(), y.begin(), y.end());
                    pairA.push_back(quantile(x, 0.5));
                    pairB.push_back(quantile(y, 0.5));
                }
                sa = computeStats(av);
                sb = computeStats(bv);
                sa.pair = std::move(pairA);
                sb.pair = std::move(pairB);
            }
        }

        std::ostringstream out;
        out << std::setprecision(10)
            << "{\"schema\":\"pre_bench_v1\""
            << ",\"adapter\":" << jsonEscape(adapterName)
            << ",\"timestamp_freq_hz\":" << g.freq
            << ",\"stable_power_requested\":" << (o.stablePower ? "true" : "false")
            << ",\"stable_power_enabled\":" << (stableOk ? "true" : "false")
            << ",\"device_removed_reason\":\"0x" << std::hex << static_cast<uint32_t>(g.dev->GetDeviceRemovedReason())
            << std::dec << "\""
            << ",\"mode\":" << jsonEscape(o.haveB ? "ab" : "single")
            << ",\"dispatch_a\":[" << o.ax << "," << o.ay << "," << o.az << "]"
            << ",\"dispatch_b\":[" << o.bx << "," << o.by << "," << o.bz << "]"
            << ",\"correctness\":{\"u11_compare_bytes\":" << kActivePlane
            << ",\"u11_mismatch_bytes\":" << u11Mismatch
            << ",\"a_u11_fnv1a\":" << jsonEscape(hex64(fnv1a(ra.u11)))
            << ",\"b_u11_fnv1a\":" << jsonEscape(o.haveB ? hex64(fnv1a(rb.u11)) : std::string())
            << ",\"u3_compare_bytes\":" << kU3Size
            << ",\"u3_mismatch_bytes\":" << u3Mismatch
            << ",\"a_u3_fnv1a\":" << jsonEscape(hex64(fnv1a(ra.u3)))
            << ",\"b_u3_fnv1a\":" << jsonEscape(o.haveB ? hex64(fnv1a(rb.u3)) : std::string())
            << ",\"exact\":" << (exact ? "true" : "false") << "}";
        if (!o.correctnessOnly) {
            out << ",\"leg_a\":" << legJson(sa, o.iters);
            if (o.haveB) {
                out << ",\"leg_b\":" << legJson(sb, o.iters);
                std::vector<double> deltas;
                for (size_t i = 0; i < std::min(sa.pair.size(), sb.pair.size()); ++i)
                    deltas.push_back(sb.pair[i] - sa.pair[i]);
                double mean = deltas.empty() ? 0.0
                    : std::accumulate(deltas.begin(), deltas.end(), 0.0) / static_cast<double>(deltas.size());
                double sd = 0.0;
                for (double x : deltas) sd += (x - mean) * (x - mean);
                sd = deltas.size() > 1 ? std::sqrt(sd / static_cast<double>(deltas.size() - 1)) : 0.0;
                double tStat = (sd > 0.0 && deltas.size() > 1)
                    ? (mean / (sd / std::sqrt(static_cast<double>(deltas.size())))) : 0.0;
                out << ",\"ab_summary\":{\"delta_us\":" << (sb.med - sa.med)
                    << ",\"speedup_pct\":" << (sa.med > 0.0 ? (sa.med - sb.med) / sa.med * 100.0 : 0.0)
                    << ",\"pair_deltas_us\":[";
                for (size_t i = 0; i < deltas.size(); ++i) {
                    if (i) out << ',';
                    out << deltas[i];
                }
                out << "],\"paired_t_stat\":" << tStat << "}";
            }
        }
        out << "}";
        std::string result = out.str();
        std::cout << result << "\n";
        if (!o.jsonOut.empty()) {
            std::ofstream f(o.jsonOut, std::ios::binary);
            f << result << "\n";
            if (!f) throw std::runtime_error("failed writing json-out");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "pre_bench: " << e.what() << "\n";
        return 2;
    }
}
