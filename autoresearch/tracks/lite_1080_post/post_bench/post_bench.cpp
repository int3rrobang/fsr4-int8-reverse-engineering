// SPDX-License-Identifier: MIT
// Standalone D3D12 benchmark/verifier for the FSR 4.1.2 Lite 1080p POST pass
// (fsr4_model_v07_fp8_no_scale_postpass).
//
// Mirrors the provider's POST binding contract:
//   root param 0: UAV12 descriptor table (u0..u11)
//   root param 1: SRV19 descriptor table (t0..t18)
//   root param 2: root CBV b1 (24,576 B export)
// Inputs come from a post fixture directory (t3/t9/t17/u1/u2/u6/cbv1), the
// pass-3 scratch dump (u11) and the t18 initializer buffer. Outputs compared
// bytewise across u1 (RGBA16F), u2 (R11G11B10F) and u6 (RGBA8_UNORM).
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr UINT kOutW = 1920, kOutH = 1080;
constexpr UINT kInW = 1280, kInH = 720;
constexpr UINT kU11Size = 25027392;

std::vector<uint8_t> readBytes(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open: " + p);
    return {std::istreambuf_iterator<char>(f), {}};
}

void checkHr(HRESULT h, const char* what) {
    if (FAILED(h)) {
        std::ostringstream s;
        s << what << " failed (0x" << std::hex << static_cast<uint32_t>(h) << ")";
        throw std::runtime_error(s.str());
    }
}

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
constexpr uint64_t kPlaneSize = 8342464ull;
constexpr uint64_t kPlaneOffS2 = 2ull * kPlaneSize;  // LITE_OFF_S2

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
    float m = std::frexp(v, &e);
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
    std::vector<uint8_t> buf(kPlaneSize, 0);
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

std::vector<uint8_t> synthScratchPost() {
    std::vector<uint8_t> buf(kU11Size, 0);
    auto plane = synthPlane();
    memcpy(buf.data() + kPlaneOffS2, plane.data(), plane.size());
    return buf;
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

std::vector<uint8_t> synthReprojRGBA16F(uint32_t w, uint32_t h) {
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

std::vector<uint8_t> synthExposure2x1() {
    std::vector<uint8_t> out(8, 0);
    wrF32(out, 0, 1.0f);
    wrF32(out, 4, 1.0f);
    return out;
}

std::vector<uint8_t> synthT18() {
    std::vector<uint8_t> out(131072, 0);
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

bool selectAdapter(IDXGIFactory4* f, ComPtr<IDXGIAdapter1>& out, std::string& name,
                   const std::string& explicitNeedle = std::string()) {
    std::string needle = toLower(explicitNeedle.empty() ? getEnvStr("FSR411_ADAPTER") : explicitNeedle);
    ComPtr<IDXGIAdapter1> tu, match, first;
    std::string nt, nm, nf;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (f->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        if (FAILED(a->GetDesc1(&d)) || (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
        std::string s = wideToUtf8(d.Description);
        if (!first) { first = a; nf = s; }
        if (!tu && wcsstr(d.Description, L"1650")) { tu = a; nt = s; }
        if (!match && !needle.empty() && toLower(s).find(needle) != std::string::npos) { match = a; nm = s; }
    }
    if (!needle.empty() && match) { out = match; name = nm; }
    else if (tu) { out = tu; name = nt; }
    else if (first) { out = first; name = nf; }
    return static_cast<bool>(out);
}

uint64_t fnv1a(const std::vector<uint8_t>& v) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t c : v) { h ^= c; h *= 1099511628211ull; }
    return h;
}

UINT bytesPerPixel(DXGI_FORMAT f) {
    switch (f) {
        case DXGI_FORMAT_R11G11B10_FLOAT: return 4;
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return 8;
        case DXGI_FORMAT_R8G8B8A8_UNORM: return 4;
        case DXGI_FORMAT_R32_FLOAT: return 4;
        default: throw std::runtime_error("unsupported format");
    }
}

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

    struct Tex {
        ComPtr<ID3D12Resource> res;
        ComPtr<ID3D12Resource> upload;
        DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
        UINT w = 0, h = 0, bpp = 0;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT64 uploadTotal = 0;
    };
    Tex t3, t9, t17;
    Tex u1, u2, u6;
    ComPtr<ID3D12Resource> u11;
    ComPtr<ID3D12Resource> t18A, t18B;
    ComPtr<ID3D12Resource> cbv;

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

    ComPtr<ID3D12Resource> makeBuf(uint64_t n, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_STATES st,
                                   D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = ht;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = n; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        ComPtr<ID3D12Resource> res;
        checkHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&res)),
                "CreateCommittedResource(buffer)");
        return res;
    }

    void barrier(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = r;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter = after;
        list->ResourceBarrier(1, &b);
    }

    void uavBarrier(ID3D12Resource* r) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource = r;
        list->ResourceBarrier(1, &b);
    }

    void createRoot() {
        D3D12_DESCRIPTOR_RANGE rUav{};
        rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        rUav.NumDescriptors = 12;
        rUav.BaseShaderRegister = 0;
        rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_DESCRIPTOR_RANGE rSrv{};
        rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        rSrv.NumDescriptors = 19;
        rSrv.BaseShaderRegister = 0;
        rSrv.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER ps[3]{};
        ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[0].DescriptorTable = {1, &rUav};
        ps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[1].DescriptorTable = {1, &rSrv};
        ps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        ps[2].Descriptor.ShaderRegister = 1;
        ps[2].Descriptor.RegisterSpace = 0;
        ps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d{};
        d.NumParameters = 3;
        d.pParameters = ps;
        d.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComPtr<ID3DBlob> blob, err;
        checkHr(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err),
                "SerializeRootSignature(post)");
        checkHr(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                         IID_PPV_ARGS(&root)),
                "CreateRootSignature(post)");
    }

    Tex createTex(DXGI_FORMAT fmt, UINT w, UINT h, const std::vector<uint8_t>& data,
                  D3D12_RESOURCE_STATES finalState, bool isUav) {
        Tex t;
        t.fmt = fmt; t.w = w; t.h = h;
        t.bpp = bytesPerPixel(fmt);
        const size_t expect = static_cast<size_t>(w) * h * t.bpp;
        if (data.size() != expect) {
            throw std::runtime_error("texture payload size mismatch: got " + std::to_string(data.size()) +
                                     " expected " + std::to_string(expect));
        }
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
        d.Format = fmt; d.SampleDesc.Count = 1;
        if (isUav) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        checkHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                             D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&t.res)),
                "CreateCommittedResource(tex)");
        UINT nrow = 0;
        dev->GetCopyableFootprints(&d, 0, 1, 0, &t.fp, &nrow, nullptr, &t.uploadTotal);
        t.upload = makeBuf(t.uploadTotal, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr;
        D3D12_RANGE z{0, 0};
        checkHr(t.upload->Map(0, &z, &p), "map tex upload");
        for (UINT row = 0; row < h; ++row)
            memcpy(static_cast<uint8_t*>(p) + t.fp.Footprint.RowPitch * static_cast<size_t>(row),
                   data.data() + static_cast<size_t>(row) * w * t.bpp,
                   static_cast<size_t>(w) * t.bpp);
        t.upload->Unmap(0, nullptr);

        resetList();
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = t.upload.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = t.fp;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = t.res.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.SubresourceIndex = 0;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        barrier(t.res.Get(), D3D12_RESOURCE_STATE_COPY_DEST, finalState);
        submit();
        return t;
    }

    void resetUav(Tex& t) {
        resetList();
        barrier(t.res.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = t.upload.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = t.fp;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = t.res.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.SubresourceIndex = 0;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        barrier(t.res.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        submit();
    }

    std::vector<uint8_t> readTex(Tex& t) {
        D3D12_RESOURCE_DESC d = t.res->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT nrow = 0;
        UINT64 total = 0;
        dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, &nrow, nullptr, &total);
        auto rb = makeBuf(total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        resetList();
        barrier(t.res.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = t.res.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = rb.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = fp;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        barrier(t.res.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        submit();
        void* p = nullptr;
        D3D12_RANGE r{0, static_cast<SIZE_T>(total)};
        checkHr(rb->Map(0, &r, &p), "map readback tex");
        std::vector<uint8_t> out(static_cast<size_t>(t.w) * t.h * t.bpp);
        const auto* bp = static_cast<const uint8_t*>(p);
        for (UINT row = 0; row < t.h; ++row)
            memcpy(out.data() + static_cast<size_t>(row) * t.w * t.bpp,
                   bp + fp.Footprint.RowPitch * static_cast<size_t>(row),
                   static_cast<size_t>(t.w) * t.bpp);
        D3D12_RANGE z{0, 0};
        rb->Unmap(0, &z);
        return out;
    }
};

// ---- R11G11B10F decode for PSNR ----
float decode11(uint32_t v) {
    uint32_t e = (v >> 6) & 0x1Fu, m = v & 0x3Fu;
    if (e == 0) return std::ldexp(static_cast<float>(m), -20);
    if (e == 31) return m == 0 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f + static_cast<float>(m) / 64.0f, static_cast<int>(e) - 15);
}
float decode10(uint32_t v) {
    uint32_t e = (v >> 5) & 0x1Fu, m = v & 0x1Fu;
    if (e == 0) return std::ldexp(static_cast<float>(m), -19);
    if (e == 31) return m == 0 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f + static_cast<float>(m) / 32.0f, static_cast<int>(e) - 15);
}
void decodeR11G11B10(uint32_t w, float& r, float& g, float& b) {
    r = decode11(w & 0x7FFu);
    g = decode11((w >> 11) & 0x7FFu);
    b = decode10((w >> 22) & 0x3FFu);
}

struct PSNRInfo {
    double psnr_db = 0.0;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double peak = 0.0;
    uint64_t nonfinite = 0;
    bool has_psnr = false;
};

PSNRInfo computeR11G11B10PSNR(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    PSNRInfo info;
    const size_t n = a.size() / 4;
    if (b.size() != a.size() || n == 0) return info;
    const auto* pa = reinterpret_cast<const uint32_t*>(a.data());
    const auto* pb = reinterpret_cast<const uint32_t*>(b.data());
    double peak = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float ar, ag, ab, br, bg, bb;
        decodeR11G11B10(pa[i], ar, ag, ab);
        decodeR11G11B10(pb[i], br, bg, bb);
        if (std::isfinite(ar)) peak = std::max(peak, static_cast<double>(std::fabs(ar)));
        if (std::isfinite(ag)) peak = std::max(peak, static_cast<double>(std::fabs(ag)));
        if (std::isfinite(ab)) peak = std::max(peak, static_cast<double>(std::fabs(ab)));
    }
    if (peak <= 0.0) peak = 1.0;
    double sq = 0.0, absSum = 0.0, maxAbs = 0.0;
    uint64_t nonfinite = 0;
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] == pb[i]) continue;
        float ar, ag, ab, br, bg, bb;
        decodeR11G11B10(pa[i], ar, ag, ab);
        decodeR11G11B10(pb[i], br, bg, bb);
        const float av[3] = {ar, ag, ab};
        const float bv[3] = {br, bg, bb};
        for (int c = 0; c < 3; ++c) {
            double d;
            if (!std::isfinite(av[c]) || !std::isfinite(bv[c])) {
                if (av[c] == bv[c]) d = 0.0;
                else { d = peak; ++nonfinite; }
            } else {
                d = std::fabs(static_cast<double>(av[c]) - static_cast<double>(bv[c]));
            }
            sq += d * d;
            absSum += d;
            maxAbs = std::max(maxAbs, d);
        }
    }
    const double count = static_cast<double>(n) * 3.0;
    const double mse = sq / count;
    info.peak = peak;
    info.max_abs = maxAbs;
    info.mean_abs = absSum / count;
    info.nonfinite = nonfinite;
    if (mse > 0.0) {
        info.psnr_db = 10.0 * std::log10((peak * peak) / mse);
        info.has_psnr = true;
    }
    return info;
}

struct Options {
    std::string dxbcA, dxbcB, dxbcA2, dxbcB2, t18A, t18B, postDir, u11Path, cbvPath;
    std::string t3Path, t9Path, t17Path, u1Path, u2Path, u6Path;
    std::string jsonOut, dumpPrefix, dumpU11, adapter;
    UINT dAx = 60, dAy = 34, dAz = 1;
    UINT dBx = 60, dBy = 34, dBz = 1;
    UINT dA2x = 60, dA2y = 34, dA2z = 1;
    UINT dB2x = 60, dB2y = 34, dB2z = 1;
    bool hasB = false, hasA2 = false, hasB2 = false;
    int warmup = 10, iters = 20, pairs = 5;
    bool stablePower = false, correctnessOnly = false, synthetic = false;
};

void parseDispatch(const std::string& s, UINT& x, UINT& y, UINT& z) {
    unsigned a = 0, b = 0, c = 0;
#ifdef _MSC_VER
    const int n = sscanf_s(s.c_str(), "%u,%u,%u", &a, &b, &c);
#else
    const int n = std::sscanf(s.c_str(), "%u,%u,%u", &a, &b, &c);
#endif
    if (n != 3 || !a || !b || !c)
        throw std::runtime_error("invalid dispatch triple: " + s);
    x = a; y = b; z = c;
}

Options parseArgs(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nextVal = [&]() {
            if (++i >= argc) throw std::runtime_error("missing value for " + k);
            return std::string(argv[i]);
        };
        if (k == "--dxbc-a") o.dxbcA = nextVal();
        else if (k == "--dxbc-b") { o.dxbcB = nextVal(); o.hasB = true; }
        else if (k == "--dxbc-a2") { o.dxbcA2 = nextVal(); o.hasA2 = true; }
        else if (k == "--dxbc-b2") { o.dxbcB2 = nextVal(); o.hasB2 = true; }
        else if (k == "--dispatch-a") parseDispatch(nextVal(), o.dAx, o.dAy, o.dAz);
        else if (k == "--dispatch-b") parseDispatch(nextVal(), o.dBx, o.dBy, o.dBz);
        else if (k == "--dispatch-a2") parseDispatch(nextVal(), o.dA2x, o.dA2y, o.dA2z);
        else if (k == "--dispatch-b2") parseDispatch(nextVal(), o.dB2x, o.dB2y, o.dB2z);
        else if (k == "--t18-a") o.t18A = nextVal();
        else if (k == "--t18-b") o.t18B = nextVal();
        else if (k == "--post-dir") o.postDir = nextVal();
        else if (k == "--u11") o.u11Path = nextVal();
        else if (k == "--cbv") o.cbvPath = nextVal();
        else if (k == "--t3") o.t3Path = nextVal();
        else if (k == "--t9") o.t9Path = nextVal();
        else if (k == "--t17") o.t17Path = nextVal();
        else if (k == "--u1-before") o.u1Path = nextVal();
        else if (k == "--u2-before") o.u2Path = nextVal();
        else if (k == "--u6-before") o.u6Path = nextVal();
        else if (k == "--json-out") o.jsonOut = nextVal();
        else if (k == "--dump-prefix") o.dumpPrefix = nextVal();
        else if (k == "--dump-u11") o.dumpU11 = nextVal();
        else if (k == "--adapter") o.adapter = nextVal();
        else if (k == "--synthetic") o.synthetic = true;
        else if (k == "--warmup") o.warmup = std::stoi(nextVal());
        else if (k == "--iters") o.iters = std::stoi(nextVal());
        else if (k == "--pairs") o.pairs = std::stoi(nextVal());
        else if (k == "--stable-power") o.stablePower = true;
        else if (k == "--correctness-only") o.correctnessOnly = true;
        else throw std::runtime_error("unknown option: " + k);
    }
    if (o.dxbcA.empty())
        throw std::runtime_error("--dxbc-a is required");
    if (!o.synthetic && (o.postDir.empty() || o.u11Path.empty() || o.t18A.empty()))
        throw std::runtime_error("--dxbc-a, --post-dir, --u11, --t18-a are required");
    if (o.warmup < 0 || o.iters < 1 || o.pairs < 1)
        throw std::runtime_error("invalid warmup/iters/pairs");
    if (!o.t18B.empty()) o.hasB = true;
    return o;
}

struct Stats {
    double med = 0.0, p05 = 0.0, p95 = 0.0, mean = 0.0, sd = 0.0;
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

struct Runner {
    Gpu& g;
    ComPtr<ID3D12PipelineState> psoA, psoB, psoA2, psoB2;
    bool hasB = false, hasA2 = false, hasB2 = false;

    void recordDispatch(const ComPtr<ID3D12PipelineState>& pso,
                        const ComPtr<ID3D12PipelineState>& pso2,
                        UINT srvSlot,
                        UINT dx, UINT dy, UINT dz,
                        UINT dx2, UINT dy2, UINT dz2,
                        bool timestamps,
                        ID3D12QueryHeap* q, UINT qbase) {
        D3D12_GPU_DESCRIPTOR_HANDLE uavBase = g.desc->GetGPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE srvBase = uavBase;
        srvBase.ptr += static_cast<UINT64>(srvSlot) * g.inc;
        g.list->SetComputeRootSignature(g.root.Get());
        g.list->SetComputeRootDescriptorTable(0, uavBase);
        g.list->SetComputeRootDescriptorTable(1, srvBase);
        g.list->SetComputeRootConstantBufferView(2, g.cbv->GetGPUVirtualAddress());
        g.list->SetPipelineState(pso.Get());
        if (timestamps) g.list->EndQuery(q, D3D12_QUERY_TYPE_TIMESTAMP, qbase);
        g.list->Dispatch(dx, dy, dz);
        g.uavBarrier(g.u11.Get());
        if (pso2) {
            g.list->SetPipelineState(pso2.Get());
            g.list->Dispatch(dx2, dy2, dz2);
            g.uavBarrier(g.u11.Get());
        }
        if (timestamps) g.list->EndQuery(q, D3D12_QUERY_TYPE_TIMESTAMP, qbase + 1);
    }

    struct Outputs {
        std::vector<uint8_t> u1, u2, u6;
    };

    Outputs runOnce(const ComPtr<ID3D12PipelineState>& pso,
                    const ComPtr<ID3D12PipelineState>& pso2,
                    UINT srvSlot,
                    UINT dx, UINT dy, UINT dz,
                    UINT dx2, UINT dy2, UINT dz2) {
        g.resetUav(g.u1);
        g.resetUav(g.u2);
        g.resetUav(g.u6);
        g.resetList();
        g.list->SetDescriptorHeaps(1, g.desc.GetAddressOf());
        recordDispatch(pso, pso2, srvSlot, dx, dy, dz, dx2, dy2, dz2, false, nullptr, 0);
        g.submit();
        Outputs o;
        o.u1 = g.readTex(g.u1);
        o.u2 = g.readTex(g.u2);
        o.u6 = g.readTex(g.u6);
        return o;
    }

    std::vector<double> timeLeg(const ComPtr<ID3D12PipelineState>& pso,
                                const ComPtr<ID3D12PipelineState>& pso2,
                                UINT srvSlot,
                                UINT dx, UINT dy, UINT dz,
                                UINT dx2, UINT dy2, UINT dz2,
                                int iters) {
        D3D12_QUERY_HEAP_DESC qd{};
        qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qd.Count = static_cast<UINT>(iters) * 2;
        ComPtr<ID3D12QueryHeap> qh;
        checkHr(g.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)), "CreateQueryHeap");
        auto rb = g.makeBuf(static_cast<uint64_t>(qd.Count) * sizeof(uint64_t),
                            D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        g.resetList();
        g.list->SetDescriptorHeaps(1, g.desc.GetAddressOf());
        for (int i = 0; i < iters; ++i) {
            recordDispatch(pso, pso2, srvSlot, dx, dy, dz, dx2, dy2, dz2,
                           true, qh.Get(), static_cast<UINT>(i) * 2);
        }
        g.list->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                                 static_cast<UINT>(iters) * 2, rb.Get(), 0);
        g.submit();
        void* p = nullptr;
        D3D12_RANGE r{0, static_cast<SIZE_T>(qd.Count) * sizeof(uint64_t)};
        checkHr(rb->Map(0, &r, &p), "map timestamps");
        const auto* t = static_cast<const uint64_t*>(p);
        std::vector<double> out;
        out.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            const uint64_t s = t[2 * i], e = t[2 * i + 1];
            out.push_back(static_cast<double>(e - s) * 1e6 / static_cast<double>(g.freq));
        }
        D3D12_RANGE z{0, 0};
        rb->Unmap(0, &z);
        return out;
    }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        Options o = parseArgs(argc, argv);
        const std::string& dir = o.postDir;
        auto pathOr = [&](const std::string& overridePath, const char* name) {
            return overridePath.empty() ? (dir + "/" + name) : overridePath;
        };
        const std::string t3Path = pathOr(o.t3Path, "t3.bin");
        const std::string t9Path = pathOr(o.t9Path, "t9.bin");
        const std::string t17Path = pathOr(o.t17Path, "t17.bin");
        const std::string u1Path = pathOr(o.u1Path, "u1_before.bin");
        const std::string u2Path = pathOr(o.u2Path, "u2_before.bin");
        const std::string u6Path = pathOr(o.u6Path, "u6_before.bin");
        const std::string cbvPath = pathOr(o.cbvPath, "cbv1.bin");

        ComPtr<IDXGIFactory4> factory;
        checkHr(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> adapter;
        std::string adapterName;
        if (!selectAdapter(factory.Get(), adapter, adapterName, o.adapter))
            throw std::runtime_error("no hardware adapter found");

        Gpu g;
        checkHr(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g.dev)),
                "D3D12CreateDevice");
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        checkHr(g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue)), "CreateCommandQueue");
        checkHr(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.alloc)),
                "CreateCommandAllocator");
        checkHr(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.alloc.Get(), nullptr,
                                         IID_PPV_ARGS(&g.list)),
                "CreateCommandList");
        checkHr(g.list->Close(), "close initial list");
        checkHr(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence)), "CreateFence");
        g.event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
        if (!g.event) throw std::runtime_error("CreateEvent failed");
        checkHr(g.queue->GetTimestampFrequency(&g.freq), "GetTimestampFrequency");
        g.createRoot();

        // ---- Load DXBC ----
        const auto dxA = readBytes(o.dxbcA);
        std::vector<uint8_t> dxB, dxA2, dxB2;
        if (o.hasB) dxB = readBytes(o.dxbcB);
        if (o.hasA2) dxA2 = readBytes(o.dxbcA2);
        if (o.hasB2) dxB2 = readBytes(o.dxbcB2);
        if (dxA.empty() || (o.hasB && dxB.empty()) ||
            (o.hasA2 && dxA2.empty()) || (o.hasB2 && dxB2.empty()))
            throw std::runtime_error("empty DXBC");

        Runner run{g};
        {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
            pd.pRootSignature = g.root.Get();
            pd.CS = {dxA.data(), dxA.size()};
            checkHr(g.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&run.psoA)),
                    "CreateComputePipelineState(A)");
            if (o.hasB) {
                pd.CS = {dxB.data(), dxB.size()};
                checkHr(g.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&run.psoB)),
                        "CreateComputePipelineState(B)");
            }
            if (o.hasA2) {
                pd.CS = {dxA2.data(), dxA2.size()};
                checkHr(g.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&run.psoA2)),
                        "CreateComputePipelineState(A2)");
            }
            if (o.hasB2) {
                pd.CS = {dxB2.data(), dxB2.size()};
                checkHr(g.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&run.psoB2)),
                        "CreateComputePipelineState(B2)");
            }
            run.hasB = o.hasB; run.hasA2 = o.hasA2; run.hasB2 = o.hasB2;
        }

        // ---- Load fixtures & create resources ----
        std::vector<uint8_t> bytesT3, bytesT9, bytesT17, bytesU1, bytesU2, bytesU6, bytesU11, bytesCbv;
        if (o.synthetic) {
            bytesT3 = synthColorR11G11B10(kInW, kInH);
            bytesT9 = synthReprojRGBA16F(kOutW, kOutH);
            bytesT17 = synthExposure2x1();
            bytesU1.assign(static_cast<size_t>(kOutW) * kOutH * 8, 0);
            bytesU2.assign(static_cast<size_t>(kOutW) * kOutH * 4, 0);
            bytesU6.assign(static_cast<size_t>(kOutW) * kOutH * 4, 0);
            bytesU11 = synthScratchPost();
            bytesCbv = synthCbv(24576);
        } else {
            bytesT3 = readBytes(t3Path);
            bytesT9 = readBytes(t9Path);
            bytesT17 = readBytes(t17Path);
            bytesU1 = readBytes(u1Path);
            bytesU2 = readBytes(u2Path);
            bytesU6 = readBytes(u6Path);
            bytesU11 = readBytes(o.u11Path);
            bytesCbv = readBytes(cbvPath);
        }
        g.t3 = g.createTex(DXGI_FORMAT_R11G11B10_FLOAT, kInW, kInH, bytesT3,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false);
        g.t9 = g.createTex(DXGI_FORMAT_R16G16B16A16_FLOAT, kOutW, kOutH, bytesT9,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false);
        g.t17 = g.createTex(DXGI_FORMAT_R32_FLOAT, 2, 1, bytesT17,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false);
        g.u1 = g.createTex(DXGI_FORMAT_R16G16B16A16_FLOAT, kOutW, kOutH, bytesU1,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        g.u2 = g.createTex(DXGI_FORMAT_R11G11B10_FLOAT, kOutW, kOutH, bytesU2,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        g.u6 = g.createTex(DXGI_FORMAT_R8G8B8A8_UNORM, kOutW, kOutH, bytesU6,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);

        // u11 scratch (raw buffer, read-only in POST)
        {
            const auto& bytes = bytesU11;
            if (bytes.size() != kU11Size)
                throw std::runtime_error("u11 size mismatch: " + std::to_string(bytes.size()));
            g.u11 = g.makeBuf(kU11Size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            auto up = g.makeBuf(kU11Size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            void* p = nullptr;
            D3D12_RANGE z{0, 0};
            checkHr(up->Map(0, &z, &p), "map u11 upload");
            memcpy(p, bytes.data(), kU11Size);
            up->Unmap(0, nullptr);
            g.resetList();
            g.list->CopyBufferRegion(g.u11.Get(), 0, up.Get(), 0, kU11Size);
            g.barrier(g.u11.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            g.submit();
        }

        // t18 initializer buffers (raw SRV)
        auto makeRawSrvBuf = [&](const std::vector<uint8_t>& bytes) {
            uint64_t sz = std::max<uint64_t>(4, (bytes.size() + 3) & ~size_t(3));
            auto res = g.makeBuf(sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
            auto up = g.makeBuf(sz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            void* p = nullptr;
            D3D12_RANGE z{0, 0};
            checkHr(up->Map(0, &z, &p), "map t18 upload");
            memset(p, 0, static_cast<size_t>(sz));
            memcpy(p, bytes.data(), bytes.size());
            up->Unmap(0, nullptr);
            g.resetList();
            g.list->CopyBufferRegion(res.Get(), 0, up.Get(), 0, sz);
            g.barrier(res.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            g.submit();
            return res;
        };
        std::vector<uint8_t> t18ABytes, t18BBytes;
        if (o.synthetic) {
            t18ABytes = o.t18A.empty() ? synthT18() : readBytes(o.t18A);
            if (o.hasB) t18BBytes = o.t18B.empty() ? t18ABytes : readBytes(o.t18B);
        } else {
            t18ABytes = readBytes(o.t18A);
            if (o.hasB) t18BBytes = readBytes(o.t18B.empty() ? o.t18A : o.t18B);
        }
        if (t18ABytes.empty()) throw std::runtime_error("empty t18-a");
        g.t18A = makeRawSrvBuf(t18ABytes);
        uint64_t t18BSz = 0;
        if (o.hasB) {
            t18BSz = std::max<uint64_t>(4, (t18BBytes.size() + 3) & ~size_t(3));
            if (o.t18B.empty()) {
                g.t18B = g.t18A;
            } else {
                g.t18B = makeRawSrvBuf(t18BBytes);
            }
        }
        const uint64_t t18ASz = std::max<uint64_t>(4, (t18ABytes.size() + 3) & ~size_t(3));
        (void)t18BSz;

        // cbv1 upload (24,576 B)
        {
            const auto& bytes = bytesCbv;
            if (bytes.size() != 24576)
                throw std::runtime_error("cbv1.bin must be 24576 B, got " + std::to_string(bytes.size()));
            g.cbv = g.makeBuf(bytes.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            void* p = nullptr;
            D3D12_RANGE z{0, 0};
            checkHr(g.cbv->Map(0, &z, &p), "map cbv");
            memcpy(p, bytes.data(), bytes.size());
            g.cbv->Unmap(0, nullptr);
        }

        // Descriptor heap: 0..11 UAV, 12..30 SRV A, 31..49 SRV B
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 50;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        checkHr(g.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g.desc)), "CreateDescriptorHeap");
        g.inc = g.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE base = g.desc->GetCPUDescriptorHandleForHeapStart();

        auto slot = [&](UINT i) {
            D3D12_CPU_DESCRIPTOR_HANDLE h = base;
            h.ptr += static_cast<SIZE_T>(i) * g.inc;
            return h;
        };
        auto makeUavTex = [&](UINT i, Gpu::Tex& t) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.Format = t.fmt;
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            d.Texture2D.MipSlice = 0;
            g.dev->CreateUnorderedAccessView(t.res.Get(), nullptr, &d, slot(i));
        };
        auto makeUavRaw = [&](UINT i) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.Format = DXGI_FORMAT_R32_TYPELESS;
            d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            d.Buffer.NumElements = kU11Size / 4;
            d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            g.dev->CreateUnorderedAccessView(g.u11.Get(), nullptr, &d, slot(i));
        };
        for (UINT i = 0; i < 12; ++i) {
            if (i == 1) makeUavTex(i, g.u1);
            else if (i == 2) makeUavTex(i, g.u2);
            else if (i == 6) makeUavTex(i, g.u6);
            else makeUavRaw(i);
        }
        auto makeSrvTex = [&](UINT i, Gpu::Tex& t) {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = t.fmt;
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Texture2D.MipLevels = 1;
            g.dev->CreateShaderResourceView(t.res.Get(), &d, slot(i));
        };
        auto makeSrvRaw = [&](UINT i, ID3D12Resource* res, uint64_t sz) {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = DXGI_FORMAT_R32_TYPELESS;
            d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Buffer.NumElements = static_cast<UINT>(sz / 4);
            d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            g.dev->CreateShaderResourceView(res, &d, slot(i));
        };
        for (UINT set = 0; set < (o.hasB ? 2u : 1u); ++set) {
            const UINT sbase = 12 + set * 19;
            ID3D12Resource* t18 = (set == 0) ? g.t18A.Get() : g.t18B.Get();
            const uint64_t t18Sz = (set == 0) ? t18ASz : t18BSz;
            for (UINT i = 0; i < 19; ++i) {
                const UINT dstSlot = sbase + i;
                if (i == 3) makeSrvTex(dstSlot, g.t3);
                else if (i == 9) makeSrvTex(dstSlot, g.t9);
                else if (i == 17) makeSrvTex(dstSlot, g.t17);
                else if (i == 18) makeSrvRaw(dstSlot, t18, t18Sz);
                else makeSrvRaw(dstSlot, t18, t18Sz);
            }
        }

        bool stableOk = o.stablePower && SUCCEEDED(g.dev->SetStablePowerState(TRUE));

        // ---- Correctness: A vs B across u1, u2, u6 ----
        auto outA = run.runOnce(run.psoA, run.hasA2 ? run.psoA2 : nullptr, 12,
                                o.dAx, o.dAy, o.dAz, o.dA2x, o.dA2y, o.dA2z);
        Runner::Outputs outB;
        if (o.hasB)
            outB = run.runOnce(run.psoB, run.hasB2 ? run.psoB2 : nullptr, 31,
                               o.dBx, o.dBy, o.dBz, o.dB2x, o.dB2y, o.dB2z);

        if (!o.dumpPrefix.empty()) {
            auto dump = [&](const std::string& name, const std::vector<uint8_t>& v) {
                std::ofstream f(o.dumpPrefix + "_" + name, std::ios::binary);
                f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()));
                if (!f) throw std::runtime_error("failed writing dump " + name);
            };
            dump("a_u1.bin", outA.u1); dump("a_u2.bin", outA.u2); dump("a_u6.bin", outA.u6);
            if (o.hasB) { dump("b_u1.bin", outB.u1); dump("b_u2.bin", outB.u2); dump("b_u6.bin", outB.u6); }
        }
        if (!o.dumpU11.empty()) {
            auto rb = g.makeBuf(kU11Size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            g.resetList();
            g.barrier(g.u11.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            g.list->CopyBufferRegion(rb.Get(), 0, g.u11.Get(), 0, kU11Size);
            g.barrier(g.u11.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            g.submit();
            void* p = nullptr;
            D3D12_RANGE r{0, static_cast<SIZE_T>(kU11Size)};
            checkHr(rb->Map(0, &r, &p), "map u11 readback");
            std::ofstream f(o.dumpU11, std::ios::binary);
            f.write(static_cast<const char*>(p), kU11Size);
            if (!f) throw std::runtime_error("failed writing dump-u11");
            D3D12_RANGE z{0, 0};
            rb->Unmap(0, &z);
        }
        uint64_t u1Mism = 0, u2Mism = 0, u6Mism = 0;
        PSNRInfo psnr;
        bool haveCmp = o.hasB;
        if (haveCmp) {
            for (size_t i = 0; i < outA.u1.size(); ++i) if (outA.u1[i] != outB.u1[i]) ++u1Mism;
            for (size_t i = 0; i < outA.u2.size(); ++i) if (outA.u2[i] != outB.u2[i]) ++u2Mism;
            for (size_t i = 0; i < outA.u6.size(); ++i) if (outA.u6[i] != outB.u6[i]) ++u6Mism;
            if (u2Mism) psnr = computeR11G11B10PSNR(outA.u2, outB.u2);
        }

        // ---- Timing ----
        Stats sa, sb;
        std::vector<double> pairA, pairB;
        std::vector<double> allA, allB;
        if (!o.correctnessOnly) {
            for (int i = 0; i < o.warmup; ++i) {
                run.timeLeg(run.psoA, run.hasA2 ? run.psoA2 : nullptr, 12,
                            o.dAx, o.dAy, o.dAz, o.dA2x, o.dA2y, o.dA2z, 1);
                if (o.hasB)
                    run.timeLeg(run.psoB, run.hasB2 ? run.psoB2 : nullptr, 31,
                                o.dBx, o.dBy, o.dBz, o.dB2x, o.dB2y, o.dB2z, 1);
            }
            for (int p = 0; p < o.pairs; ++p) {
                std::vector<double> a, b;
                if ((p & 1) == 0) {
                    a = run.timeLeg(run.psoA, run.hasA2 ? run.psoA2 : nullptr, 12,
                                    o.dAx, o.dAy, o.dAz, o.dA2x, o.dA2y, o.dA2z, o.iters);
                    if (o.hasB)
                        b = run.timeLeg(run.psoB, run.hasB2 ? run.psoB2 : nullptr, 31,
                                        o.dBx, o.dBy, o.dBz, o.dB2x, o.dB2y, o.dB2z, o.iters);
                } else {
                    if (o.hasB)
                        b = run.timeLeg(run.psoB, run.hasB2 ? run.psoB2 : nullptr, 31,
                                        o.dBx, o.dBy, o.dBz, o.dB2x, o.dB2y, o.dB2z, o.iters);
                    a = run.timeLeg(run.psoA, run.hasA2 ? run.psoA2 : nullptr, 12,
                                    o.dAx, o.dAy, o.dAz, o.dA2x, o.dA2y, o.dA2z, o.iters);
                }
                pairA.push_back(quantile(a, 0.5));
                allA.insert(allA.end(), a.begin(), a.end());
                if (o.hasB) {
                    pairB.push_back(quantile(b, 0.5));
                    allB.insert(allB.end(), b.begin(), b.end());
                }
            }
            sa = computeStats(allA);
            if (o.hasB) sb = computeStats(allB);
        }

        double speedupPct = 0.0, pairedT = 0.0;
        if (o.hasB && !o.correctnessOnly && !pairA.empty()) {
            speedupPct = sa.med > 0.0 ? (sa.med - sb.med) / sa.med * 100.0 : 0.0;
            std::vector<double> deltas;
            for (size_t i = 0; i < std::min(pairA.size(), pairB.size()); ++i)
                deltas.push_back(pairB[i] - pairA[i]);
            double mean = std::accumulate(deltas.begin(), deltas.end(), 0.0) / static_cast<double>(deltas.size());
            double sd = 0.0;
            for (double x : deltas) sd += (x - mean) * (x - mean);
            sd = deltas.size() > 1 ? std::sqrt(sd / static_cast<double>(deltas.size() - 1)) : 0.0;
            pairedT = (sd > 0.0 && deltas.size() > 1)
                          ? mean / (sd / std::sqrt(static_cast<double>(deltas.size())))
                          : 0.0;
        }

        std::ostringstream out;
        out << std::setprecision(10)
            << "{\"schema\":\"post_bench_v1\""
            << ",\"adapter\":" << jsonEscape(adapterName)
            << ",\"timestamp_freq_hz\":" << g.freq
            << ",\"stable_power_requested\":" << (o.stablePower ? "true" : "false")
            << ",\"stable_power_enabled\":" << (stableOk ? "true" : "false")
            << ",\"device_removed_reason\":\"0x" << std::hex
            << static_cast<uint32_t>(g.dev->GetDeviceRemovedReason()) << std::dec << "\""
            << ",\"dispatch_a\":[" << o.dAx << "," << o.dAy << "," << o.dAz << "]"
            << ",\"dispatch_b\":[" << o.dBx << "," << o.dBy << "," << o.dBz << "]"
            << ",\"has_a2\":" << (o.hasA2 ? "true" : "false")
            << ",\"has_b2\":" << (o.hasB2 ? "true" : "false")
            << ",\"dispatch_a2\":[" << o.dA2x << "," << o.dA2y << "," << o.dA2z << "]"
            << ",\"dispatch_b2\":[" << o.dB2x << "," << o.dB2y << "," << o.dB2z << "]"
            << ",\"u1_mism\":" << (haveCmp ? u1Mism : 0)
            << ",\"u2_mism\":" << (haveCmp ? u2Mism : 0)
            << ",\"u6_mism\":" << (haveCmp ? u6Mism : 0)
            << ",\"u2_psnr_db\":";
        if (haveCmp && psnr.has_psnr) out << psnr.psnr_db;
        else out << "null";
        out << ",\"u2_max_abs_err\":" << (haveCmp && u2Mism ? psnr.max_abs : 0.0)
            << ",\"u2_mean_abs_err\":" << (haveCmp && u2Mism ? psnr.mean_abs : 0.0)
            << ",\"u2_psnr_peak\":" << (haveCmp && u2Mism ? psnr.peak : 0.0)
            << ",\"u2_nonfinite\":" << (haveCmp && u2Mism ? psnr.nonfinite : 0)
            << ",\"a_u1_fnv1a\":" << jsonEscape(hex64(fnv1a(outA.u1)))
            << ",\"a_u2_fnv1a\":" << jsonEscape(hex64(fnv1a(outA.u2)))
            << ",\"a_u6_fnv1a\":" << jsonEscape(hex64(fnv1a(outA.u6)))
            << ",\"b_u1_fnv1a\":" << jsonEscape(o.hasB ? hex64(fnv1a(outB.u1)) : "")
            << ",\"b_u2_fnv1a\":" << jsonEscape(o.hasB ? hex64(fnv1a(outB.u2)) : "")
            << ",\"b_u6_fnv1a\":" << jsonEscape(o.hasB ? hex64(fnv1a(outB.u6)) : "")
            << ",\"a_us\":" << sa.med
            << ",\"a_p05_us\":" << sa.p05
            << ",\"a_p95_us\":" << sa.p95
            << ",\"a_std_us\":" << sa.sd
            << ",\"b_us\":" << (o.hasB ? sb.med : 0.0)
            << ",\"b_p05_us\":" << (o.hasB ? sb.p05 : 0.0)
            << ",\"b_p95_us\":" << (o.hasB ? sb.p95 : 0.0)
            << ",\"b_std_us\":" << (o.hasB ? sb.sd : 0.0)
            << ",\"speedup_pct\":" << speedupPct
            << ",\"paired_t_stat\":" << pairedT
            << ",\"pair_a_us\":[";
        for (size_t i = 0; i < pairA.size(); ++i) { if (i) out << ','; out << pairA[i]; }
        out << "],\"pair_b_us\":[";
        for (size_t i = 0; i < pairB.size(); ++i) { if (i) out << ','; out << pairB[i]; }
        out << "],\"warmup\":" << o.warmup
            << ",\"iters\":" << o.iters
            << ",\"pairs\":" << o.pairs
            << ",\"correctness_only\":" << (o.correctnessOnly ? "true" : "false")
            << "}";
        std::string result = out.str();
        std::cout << result << "\n";
        if (!o.jsonOut.empty()) {
            std::ofstream f(o.jsonOut, std::ios::binary);
            f << result << "\n";
            if (!f) throw std::runtime_error("failed writing json-out");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "post_bench: " << e.what() << "\n";
        return 2;
    }
}
