// 4.1.1 provider - P4 game-driven frame path (FFX-compatible DLL).
//
// Self-contained (no fixture files): internal history/recurrent/reproj
// textures, ring heaps rebound per dispatch to caller+internal resources,
// CBVs from embedded measured bytes, deterministic internal state cycle
// (UAV at dispatch start, transitions recorded on the caller list).
#include "provider.h"
#include "ae_blob.inc"

#include <d3d12.h>
#include <wrl/client.h>
#include <cstring>

#define FSR411_THROW(err, msg) do { if (err) *err = (msg); return false; } while (0)

namespace fsr411 {
namespace {

using Microsoft::WRL::ComPtr;

void Transition(ID3D12GraphicsCommandList* cl, ID3D12Resource* res,
                D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    if (before == after) return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cl->ResourceBarrier(1, &b);
}

void UAVBarrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cl->ResourceBarrier(1, &b);
}

bool CreateTex(ID3D12Device* device, DXGI_FORMAT fmt, UINT w, UINT h, bool uav,
               D3D12_RESOURCE_STATES initial, ID3D12Resource** out, std::string* err) {
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = fmt; d.SampleDesc.Count = 1;
    if (uav) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    ComPtr<ID3D12Resource> tex;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
        initial, nullptr, IID_PPV_ARGS(&tex))))
        FSR411_THROW(err, "create frame texture");
    *out = tex.Detach();
    return true;
}

bool CreateUpload(ID3D12Device* device, const uint8_t* data, size_t n,
                  ID3D12Resource** out, std::string* err) {
    D3D12_HEAP_PROPERTIES up = {}; up.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = n; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> buf;
    if (FAILED(device->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&buf))))
        FSR411_THROW(err, "create frame CBV upload");
    void* p = nullptr; D3D12_RANGE r{0, 0};
    if (FAILED(buf->Map(0, &r, &p))) FSR411_THROW(err, "map frame CBV");
    memcpy(p, data, n);
    buf->Unmap(0, nullptr);
    *out = buf.Detach();
    return true;
}

void WriteTexSRV(ID3D12Device* device, D3D12_CPU_DESCRIPTOR_HANDLE h,
                 ID3D12Resource* tex, DXGI_FORMAT fmt) {
    D3D12_SHADER_RESOURCE_VIEW_DESC s = {};
    s.Format = fmt; s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    s.Texture2D.MipLevels = 1;
    device->CreateShaderResourceView(tex, &s, h);
}

void WriteTexUAV(ID3D12Device* device, D3D12_CPU_DESCRIPTOR_HANDLE h,
                 ID3D12Resource* tex, DXGI_FORMAT fmt) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = fmt; u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    u.Texture2D.MipSlice = 0;
    device->CreateUnorderedAccessView(tex, nullptr, &u, h);
}

void WriteRawSRV(ID3D12Device* device, D3D12_CPU_DESCRIPTOR_HANDLE h, ID3D12Resource* buf) {
    D3D12_SHADER_RESOURCE_VIEW_DESC s = {};
    s.Format = DXGI_FORMAT_R32_TYPELESS; s.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    s.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    s.Buffer.NumElements = (UINT)(buf->GetDesc().Width / 4);
    device->CreateShaderResourceView(buf, &s, h);
}

void WriteRawUAV(ID3D12Device* device, D3D12_CPU_DESCRIPTOR_HANDLE h, ID3D12Resource* buf) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    u.Buffer.NumElements = (UINT)(buf->GetDesc().Width / 4);
    device->CreateUnorderedAccessView(buf, nullptr, &u, h);
}

}  // namespace

// P4.5: the FFX depth declaration can't be trusted for view creation (live
// depth is R32G8X24_TYPELESS declared as R32_FLOAT; an R32_FLOAT SRV on it is
// an invalid view -> device removal -> game crash, observed 2026-09-06).
bool Provider::DepthSrvViewFormat(DXGI_FORMAT real, DXGI_FORMAT* view) {
    if (!view) return false;
    switch (real) {
        case DXGI_FORMAT_R32_FLOAT:
        case DXGI_FORMAT_R32_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT:
            *view = DXGI_FORMAT_R32_FLOAT; break;
        case DXGI_FORMAT_R32G8X24_TYPELESS:
            *view = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS; break;
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
            *view = DXGI_FORMAT_R24_UNORM_X8_TYPELESS; break;
        case DXGI_FORMAT_R16_TYPELESS:
        case DXGI_FORMAT_R16_FLOAT:
            *view = DXGI_FORMAT_R16_FLOAT; break;
        case DXGI_FORMAT_D16_UNORM:
            *view = DXGI_FORMAT_R16_UNORM; break;
        default:
            return false;
    }
    return true;
}

bool Provider::CreateFrameShells(const uint8_t* preCbv, size_t npre,
                                 const uint8_t* postCbv, size_t npost,
                                 const uint8_t* tensor, size_t ntensor,
                                 const uint8_t* t18, size_t nt18,
                                 std::string* err, uint32_t maxUpW,
                                 uint32_t maxUpH) {
    if (!device_) FSR411_THROW(err, "Init not called");
    if (!preCbv || !postCbv || !tensor || !t18) FSR411_THROW(err, "null embedded CBV bytes");
    if (maxUpW == 0 || maxUpH == 0) FSR411_THROW(err, "max upscale must be non-zero");
    // t18 runtime weights: static per model. The FFX path previously never
    // uploaded them (P3 chain uploaded fixtures per pass), so t18-reading
    // kernels ran on uninitialized memory. Upload once here.
    if (!UploadBuffer(initializer_, t18, nt18, D3D12_RESOURCE_STATE_COMMON,
                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, err))
        FSR411_THROW(err, "upload t18 initializer");
    // Internal persistent textures (contents undefined until ZeroFrameState).
    // P4.8: sized to the create-time max upscale (history/reproj RGBA16F,
    // recurrent RGBA8), not the Quality constants - every preset at the same
    // display shares one allocation; dispatches cover the actual upscale.
    if (!CreateTex(device_, DXGI_FORMAT_R16G16B16A16_FLOAT, maxUpW, maxUpH, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &histTex_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R8G8B8A8_UNORM, maxUpW, maxUpH, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &recTex_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R16G16B16A16_FLOAT, maxUpW, maxUpH, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &reprojTex_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R32_FLOAT, 2, 1, false,
                   D3D12_RESOURCE_STATE_COPY_DEST, &expoOnesTex_, err)) return false;
    // CBVs from embedded measured bytes.
    if (!CreateUpload(device_, preCbv, npre, &preCbv1_, err)) return false;
    if (!CreateUpload(device_, postCbv, npost, &postCbv1_, err)) return false;
    if (!SetTensorCbBytes(tensor, ntensor, err)) return false;
    // Ring heaps (views written per dispatch by BuildFrameHeaps).
    for (int r = 0; r < 3; ++r) {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 31; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&framePreHeap_[r]))))
            FSR411_THROW(err, "create frame pre heap");
        hd.NumDescriptors = 30;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&framePostHeap_[r]))))
            FSR411_THROW(err, "create frame post heap");
    }
    // P4.1 live-constant rings (upload heaps, CPU-visible) seeded from the
    // measured exports; per-frame fields patched by PatchFrameCbvs.
    for (int r = 0; r < 3; ++r) {
        if (!CreateUpload(device_, preCbv, npre, &framePreCbv_[r], err)) return false;
        if (!CreateUpload(device_, postCbv, npost, &framePostCbv_[r], err)) return false;
    }
    // P4.6 AE shells: minimal util root sig (SRV table t0 + UAV table u0 +
    // 2 root constants b0), 2-desc heap, 2x1 R32F exposure target (idle UAV),
    // AE PSO from the embedded approximate kernel.
    {
        D3D12_DESCRIPTOR_RANGE rSrv = {};
        rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rSrv.NumDescriptors = 1;
        rSrv.BaseShaderRegister = 0; rSrv.RegisterSpace = 0;
        rSrv.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_DESCRIPTOR_RANGE rUav = {};
        rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rUav.NumDescriptors = 1;
        rUav.BaseShaderRegister = 0; rUav.RegisterSpace = 0;
        rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER ps[3] = {};
        ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[0].DescriptorTable.NumDescriptorRanges = 1;
        ps[0].DescriptorTable.pDescriptorRanges = &rSrv;
        ps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[1].DescriptorTable.NumDescriptorRanges = 1;
        ps[1].DescriptorTable.pDescriptorRanges = &rUav;
        ps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        ps[2].Constants.Num32BitValues = 2;
        ps[2].Constants.ShaderRegister = 0; ps[2].Constants.RegisterSpace = 0;
        ps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d = {};
        d.NumParameters = 3; d.pParameters = ps; d.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComPtr<ID3DBlob> b, e;
        if (FAILED(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &e)))
            FSR411_THROW(err, "serialize util root (AE)");
        if (FAILED(device_->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(),
                                                IID_PPV_ARGS(&rootUtil_))))
            FSR411_THROW(err, "create util root (AE)");
    }
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 2; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&aeHeap_))))
            FSR411_THROW(err, "create AE heap");
    }
    if (!CreateTex(device_, DXGI_FORMAT_R32_FLOAT, 2, 1, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &aeTex_, err)) return false;
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
        psd.pRootSignature = rootUtil_;
        psd.CS.pShaderBytecode = kAeDxbc;
        psd.CS.BytecodeLength = kAeDxbcSize;
        psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
        if (FAILED(device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(&aePSO_))))
            FSR411_THROW(err, "create AE PSO");
    }
    return true;
}

bool Provider::PatchFrameCbvs(int ring, float jx, float jy, float mvx, float mvy,
                              float mvjcx, float mvjcy, uint32_t reset,
                              float preExp, float prevPreExp, std::string* err,
                              uint32_t rw, uint32_t rh,
                              uint32_t uw, uint32_t uh) {
    if (ring < 0 || ring > 2) FSR411_THROW(err, "ring out of range");
    if (rw == 0 || rh == 0 || uw == 0 || uh == 0) FSR411_THROW(err, "zero render/upscale dims");
    auto patch = [&](ID3D12Resource* cbv, const int* bases, int nb) {
        if (!cbv) return false;
        void* p = nullptr; D3D12_RANGE r{0, 0};
        if (FAILED(cbv->Map(0, &r, &p))) return false;
        uint8_t* b = (uint8_t*)p;
        const float invUw = 1.0f / (float)uw, invUh = 1.0f / (float)uh;
        const float ratioW = (float)uw / (float)rw, ratioH = (float)uh / (float)rh;
        const float rwUw = (float)rw / (float)uw, rhUh = (float)rh / (float)uh;
        const float fuw = (float)uw, fuh = (float)uh, frw = (float)rw, frh = (float)rh;
        for (int k = 0; k < nb; ++k) {
            const int o = bases[k];
            memcpy(b + o + 24, &jx, 4); memcpy(b + o + 28, &jy, 4);
            memcpy(b + o + 32, &mvx, 4); memcpy(b + o + 36, &mvy, 4);
            memcpy(b + o + 56, &mvjcx, 4); memcpy(b + o + 60, &mvjcy, 4);
            memcpy(b + o + 72, &reset, 4);
            memcpy(b + o + 84, &preExp, 4); memcpy(b + o + 88, &prevPreExp, 4);
            if (o == 0) {
                // Full 96 B header (PRE block0, POST block0): resolution
                // fields decoded from the Quality cbv1.bin capture.
                memcpy(b + o + 0, &invUw, 4); memcpy(b + o + 4, &invUh, 4);
                memcpy(b + o + 8, &ratioW, 4); memcpy(b + o + 12, &ratioH, 4);
                memcpy(b + o + 16, &rwUw, 4); memcpy(b + o + 20, &rhUh, 4);
                memcpy(b + o + 40, &fuw, 4); memcpy(b + o + 44, &fuh, 4);
                memcpy(b + o + 48, &frw, 4); memcpy(b + o + 52, &frh, 4);
                memcpy(b + o + 64, &uw, 4); memcpy(b + o + 68, &uh, 4);
                memcpy(b + o + 76, &rw, 4);
                memcpy(b + o + 80, &rh, 4);
            } else {
                // PRE compact second block @+11072 mirrors rows 4-5 ints.
                memcpy(b + o + 0, &uw, 4); memcpy(b + o + 4, &uh, 4);
                memcpy(b + o + 12, &rw, 4);
                memcpy(b + o + 16, &rh, 4);
            }
        }
        cbv->Unmap(0, nullptr);
        return true;
    };
    const int preBases[] = {0, 11072};  // PRE cbv1 carries two header blocks
    if (!patch(framePreCbv_[ring], preBases, 2)) FSR411_THROW(err, "map frame pre CBV");
    const int postBases[] = {0};
    if (!patch(framePostCbv_[ring], postBases, 1)) FSR411_THROW(err, "map frame post CBV");
    return true;
}

bool Provider::RecordStageCopy(ID3D12GraphicsCommandList* cl, int idx, std::string* err) {
    if (idx < 0 || idx > 2) FSR411_THROW(err, "stage idx");
    if (!scratch_) FSR411_THROW(err, "no scratch for stage copy");
    if (!dbgRb_[idx]) {
        D3D12_HEAP_PROPERTIES rp = {}; rp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = 20880256; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> rb;
        if (FAILED(device_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))))
            FSR411_THROW(err, "create stage readback");
        dbgRb_[idx] = rb.Detach();
    }
    Transition(cl, scratch_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    cl->CopyBufferRegion(dbgRb_[idx], 0, scratch_, 0, 20880256);
    Transition(cl, scratch_, D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}

bool Provider::TsEnsure(std::string* err) {
    if (tsHeap_) return true;
    D3D12_QUERY_HEAP_DESC qd = {};
    qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qd.Count = 64;
    if (FAILED(device_->CreateQueryHeap(&qd, IID_PPV_ARGS(&tsHeap_))))
        FSR411_THROW(err, "create ts heap");
    D3D12_HEAP_PROPERTIES rp = {}; rp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = 64 * 8; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb;
    if (FAILED(device_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))))
        FSR411_THROW(err, "create ts resolve");
    tsResolve_ = rb.Detach();
    return true;
}

void Provider::TsMark(ID3D12GraphicsCommandList* cl) {
    if (!dbgStages_ || !tsHeap_ || tsSlot_ >= 64) return;
    cl->EndQuery(tsHeap_, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)tsSlot_++);
}

bool Provider::ResolveTimestamps(ID3D12GraphicsCommandList* cl, std::string* err) {
    if (!dbgStages_ || !tsHeap_) return true;
    cl->ResolveQueryData(tsHeap_, D3D12_QUERY_TYPE_TIMESTAMP, 0, (UINT)tsSlot_, tsResolve_, 0);
    return true;
}

bool Provider::TsRead(uint64_t* out64, std::string* err) {
    if (!tsResolve_ || !out64) FSR411_THROW(err, "ts read precond");
    void* p = nullptr; D3D12_RANGE r{0, 64 * 8};
    if (FAILED(tsResolve_->Map(0, &r, &p))) FSR411_THROW(err, "map ts resolve");
    memcpy(out64, p, 64 * 8);
    D3D12_RANGE w{0, 0}; tsResolve_->Unmap(0, &w);
    return true;
}

bool Provider::ReadbackStage(int idx, std::vector<uint8_t>* out, std::string* err) {
    if (idx < 0 || idx > 2 || !dbgRb_[idx] || !out)
        FSR411_THROW(err, "stage readback precond");
    out->resize(20880256);
    void* p = nullptr;
    D3D12_RANGE r{0, out->size()};
    if (FAILED(dbgRb_[idx]->Map(0, &r, &p)))
        FSR411_THROW(err, "map stage readback");
    memcpy(out->data(), p, out->size());
    D3D12_RANGE w{0, 0};
    dbgRb_[idx]->Unmap(0, &w);
    return true;
}

bool Provider::StageHash(int idx, uint64_t* out, std::string* err) {
    if (idx < 0 || idx > 2 || !dbgRb_[idx] || !out) FSR411_THROW(err, "stage hash precond");
    void* p = nullptr; D3D12_RANGE r{0, (SIZE_T)20880256};
    if (FAILED(dbgRb_[idx]->Map(0, &r, &p))) FSR411_THROW(err, "map stage readback");
    const uint8_t* b = (const uint8_t*)p;
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < 20880256; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    D3D12_RANGE w{0, 0}; dbgRb_[idx]->Unmap(0, &w);
    *out = h;
    return true;
}

bool Provider::ZeroFrameState(std::string* err) {
    // Scratch arena: DEFAULT-heap UAV, contents undefined at create. Any
    // pass reading a plane before this frame writes it sees VRAM garbage
    // (layout-dependent nondeterminism). Single-copy zero here; per-frame
    // planes are fully rewritten by their producer passes thereafter.
    if (scratch_) {
        static std::vector<uint8_t> zeros(20880256, 0);
        if (!UploadBuffer(scratch_, zeros.data(), zeros.size(),
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, err))
            FSR411_THROW(err, "scratch zero upload");
    }
    auto zeroTex = [&](ID3D12Resource* tex, DXGI_FORMAT fmt, UINT w, UINT h) {
        const UINT rowBytes = (fmt == DXGI_FORMAT_R8G8B8A8_UNORM) ? w * 4 : w * 8;
        std::vector<uint8_t> img((size_t)rowBytes * h, 0);
        return UploadTexture2D(tex, fmt, w, h, img.data(), img.size(),
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, err);
    };
    // P4.8: zero the actual allocation (max-upscale sized), not constants.
    auto texWH = [](ID3D12Resource* t, UINT& w, UINT& h) {
        w = (UINT)t->GetDesc().Width; h = (UINT)t->GetDesc().Height;
    };
    { UINT w, h; texWH(histTex_, w, h);
      if (!zeroTex(histTex_, DXGI_FORMAT_R16G16B16A16_FLOAT, w, h)) return false; }
    { UINT w, h; texWH(recTex_, w, h);
      if (!zeroTex(recTex_, DXGI_FORMAT_R8G8B8A8_UNORM, w, h)) return false; }
    { UINT w, h; texWH(reprojTex_, w, h);
      if (!zeroTex(reprojTex_, DXGI_FORMAT_R16G16B16A16_FLOAT, w, h)) return false; }
    // exposure=1.0 fallback (2x1 R32F).
    {
        float ones[2] = {1.0f, 1.0f};
        if (!UploadTexture2D(expoOnesTex_, DXGI_FORMAT_R32_FLOAT, 2, 1,
                             (const uint8_t*)ones, sizeof(ones),
                             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false, err))
            return false;
    }
    // P4.6: AE target idles at exposure 1.0 (also the no-AE-ever value).
    if (aeTex_) {
        float ones[2] = {1.0f, 1.0f};
        if (!UploadTexture2D(aeTex_, DXGI_FORMAT_R32_FLOAT, 2, 1,
                             (const uint8_t*)ones, sizeof(ones),
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, err))
            return false;
    }
    return true;
}

bool Provider::BuildFrameHeaps(const FrameBindings& b, int ring, std::string* err) {
    if (ring < 0 || ring > 2) FSR411_THROW(err, "ring out of range");
    if (!b.histTex || !b.velTex || !b.depthTex || !b.colorTex || !b.recTex || !b.expoTex ||
        !b.reprojTex || !b.outTex)
        FSR411_THROW(err, "null frame binding");
    // ---- pre heap (31): UAV12 + SRV19 ----
    {
        D3D12_CPU_DESCRIPTOR_HANDLE h = framePreHeap_[ring]->GetCPUDescriptorHandleForHeapStart();
        for (int i = 0; i < 12; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
            if (i == 3) WriteTexUAV(device_, hi, b.reprojTex, DXGI_FORMAT_R16G16B16A16_FLOAT);
            else WriteRawUAV(device_, hi, scratch_);
        }
        for (int i = 0; i < 19; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
            switch (i) {
                case 0: WriteTexSRV(device_, hi, b.histTex, DXGI_FORMAT_R16G16B16A16_FLOAT); break;
                case 1: WriteTexSRV(device_, hi, b.velTex, DXGI_FORMAT_R16G16_FLOAT); break;
                case 2: {
                    // P4.5: view must match the REAL depth format (live depth
                    // is R32G8X24, not the declared R32_FLOAT).
                    DXGI_FORMAT vf = DXGI_FORMAT_UNKNOWN;
                    if (!DepthSrvViewFormat(b.depthTex->GetDesc().Format, &vf))
                        FSR411_THROW(err, "unsupported real depth format for SRV view");
                    WriteTexSRV(device_, hi, b.depthTex, vf);
                } break;
                case 3: WriteTexSRV(device_, hi, b.colorTex, DXGI_FORMAT_R11G11B10_FLOAT); break;
                case 4: WriteTexSRV(device_, hi, b.recTex, DXGI_FORMAT_R8G8B8A8_UNORM); break;
                case 17: WriteTexSRV(device_, hi, b.expoTex, DXGI_FORMAT_R32_FLOAT); break;
                default: WriteRawSRV(device_, hi, initializer_); break;
            }
        }
    }
    // ---- post heap (30): UAV12 + SRV18 ----
    {
        D3D12_CPU_DESCRIPTOR_HANDLE h = framePostHeap_[ring]->GetCPUDescriptorHandleForHeapStart();
        for (int i = 0; i < 12; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
            // u1 = history updated in place, u2 = display output, u6 = recurrent.
            if (i == 1) WriteTexUAV(device_, hi, b.histTex, DXGI_FORMAT_R16G16B16A16_FLOAT);
            else if (i == 2) WriteTexUAV(device_, hi, b.outTex, DXGI_FORMAT_R11G11B10_FLOAT);
            else if (i == 6) WriteTexUAV(device_, hi, b.recTex, DXGI_FORMAT_R8G8B8A8_UNORM);
            else WriteRawUAV(device_, hi, scratch_);
        }
        for (int i = 0; i < 18; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
            switch (i) {
                case 3: WriteTexSRV(device_, hi, b.colorTex, DXGI_FORMAT_R11G11B10_FLOAT); break;
                case 9: WriteTexSRV(device_, hi, b.reprojTex, DXGI_FORMAT_R16G16B16A16_FLOAT); break;
                case 17: WriteTexSRV(device_, hi, b.expoTex, DXGI_FORMAT_R32_FLOAT); break;
                default: WriteRawSRV(device_, hi, initializer_); break;
            }
        }
    }
    return true;
}

void Provider::UseFrameHeaps(int ring) {
    if (ring < 0) {
        activePreHeap_ = nullptr; activePostHeap_ = nullptr;
        activePreCbv_ = nullptr; activePostCbv_ = nullptr;
        return;
    }
    activePreHeap_ = framePreHeap_[ring];
    activePostHeap_ = framePostHeap_[ring];
    activePreCbv_ = framePreCbv_[ring];
    activePostCbv_ = framePostCbv_[ring];
}

bool Provider::RecordAutoExposure(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                                  std::string* err) {
    if (!aeHeap_ || !aePSO_ || !aeTex_ || !rootUtil_ || !b.colorTex)
        FSR411_THROW(err, "AE shells missing");
    // Views: color with its REAL format (contract-gated upstream), aeTex R32F.
    D3D12_CPU_DESCRIPTOR_HANDLE h = aeHeap_->GetCPUDescriptorHandleForHeapStart();
    D3D12_CPU_DESCRIPTOR_HANDLE h1 = h; h1.ptr += (SIZE_T)descriptorSize_ * 1;
    WriteTexSRV(device_, h, b.colorTex, b.colorTex->GetDesc().Format);
    WriteTexUAV(device_, h1, aeTex_, DXGI_FORMAT_R32_FLOAT);
    ID3D12DescriptorHeap* heaps[] = {aeHeap_};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE gh = aeHeap_->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE gu = gh; gu.ptr += (SIZE_T)descriptorSize_ * 1;
    cl->SetComputeRootSignature(rootUtil_);
    cl->SetComputeRootDescriptorTable(0, gh);
    cl->SetComputeRootDescriptorTable(1, gu);
    D3D12_RESOURCE_DESC cd = b.colorTex->GetDesc();
    UINT wh[2] = {(UINT)cd.Width, (UINT)cd.Height};
    cl->SetComputeRoot32BitConstants(2, 2, wh, 0);
    cl->SetPipelineState(aePSO_);
    // aeTex idles UAV at dispatch start (restored after POST when AE ran).
    cl->Dispatch(1, 1, 1);
    UAVBarrier(cl, aeTex_);
    Transition(cl, aeTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    return true;
}

bool Provider::RecordFrameDispatch(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                                   int ring, std::vector<PassReport>* reports, std::string* err,
                                   bool autoExposure) {
    if (ring < 0 || ring > 2) FSR411_THROW(err, "ring out of range");
    if (!BuildFrameHeaps(b, ring, err)) return false;
    UseFrameHeaps(ring);
    if (dbgStages_) { if (!TsEnsure(err)) return false; tsSlot_ = 0; }
    // P4.6: AE ingest ahead of PRE (AMD order) when the dispatch asks for it.
    if (autoExposure) {
        if (!RecordAutoExposure(cl, b, err)) return false;
    }
    // Dispatch-start state (creation/zero/prev-POST leaves these UAV):
    // history+recurrent -> SRV for PRE; reproj stays UAV for PRE u3.
    Transition(cl, b.histTex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(cl, b.recTex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    // P4.8: PRE/POST thread-group counts derive from the actual output
    // texture (PIX measured: PRE = ceil(up/16), POST = ceil(up/32)).
    const UINT uw8 = (UINT)b.outTex->GetDesc().Width;
    const UINT uh8 = (UINT)b.outTex->GetDesc().Height;
    if (!RecordPre(cl, (uw8 + 15) / 16, (uh8 + 15) / 16, 1, err)) return false;
    UAVBarrier(cl, scratch_);
    UAVBarrier(cl, b.reprojTex);
    if (dbgStages_ && !RecordStageCopy(cl, 0, err)) return false;
    if (!RecordMiddlePasses(cl, reports, err)) return false;
    if (dbgStages_ && !RecordStageCopy(cl, 1, err)) return false;
    // Handoff to POST: reproj -> SRV (t9); history/recurrent -> UAV (u1/u6).
    // The middle UAV table binds reproj at slot 3: flush its writes before
    // the state change, or POST's t9 reads race stale data (ghosting).
    UAVBarrier(cl, b.reprojTex);
    Transition(cl, b.reprojTex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(cl, b.histTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(cl, b.recTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    UAVBarrier(cl, b.histTex);
    UAVBarrier(cl, b.recTex);
    if (!RecordPost(cl, (uw8 + 31) / 32, (uh8 + 31) / 32, 1, err)) return false;
    if (dbgStages_ && !RecordStageCopy(cl, 2, err)) return false;
    if (dbgStages_ && !ResolveTimestamps(cl, err)) return false;
    // P4.1: restore the dispatch-start invariant - reproj leaves POST as a t9
    // SRV, but the next frame's PRE writes it as u3 UAV. Without this the next
    // PRE's write races a stale SRV state (undefined behavior; dropped writes
    // and device removal seen on some drivers).
    Transition(cl, b.reprojTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    // P4.6: restore the dispatch-start invariant for the AE target (it fed
    // PRE/POST as an SRV this frame); untouched when AE didn't run.
    if (autoExposure)
        Transition(cl, aeTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    UAVBarrier(cl, b.outTex);
    UAVBarrier(cl, b.histTex);
    UAVBarrier(cl, b.recTex);
    UAVBarrier(cl, scratch_);
    return true;
}

}  // namespace fsr411
