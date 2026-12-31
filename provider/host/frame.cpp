// 4.1.1 provider - P4 game-driven frame path (FFX-compatible DLL).
//
// Self-contained (no fixture files): internal history/recurrent/reproj
// textures, ring heaps rebound per dispatch to caller+internal resources,
// CBVs from embedded measured bytes, deterministic internal state cycle
// (UAV at dispatch start, transitions recorded on the caller list).
#include "provider.h"
#include "runtime_config.h"
#include "pass_table.h"
#include "ae_blob.inc"
#include "cas_blob.inc"
#if FSR411_LITE_1080
#include "reuse_blobs.h"
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER
#include "checker_blobs.h"
#endif
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
#include "grid_blobs.h"
#endif

#include <d3d12.h>
#include "com_ptr.h"
#include <cmath>
#include <cstdio>
#include <cstring>

#define FSR411_THROW(err, msg) do { if (err) *err = (msg); return false; } while (0)

namespace fsr411 {
namespace {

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

Provider::~Provider() {
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    ReleaseGridShells();
#endif
    // Extra weight-slot buffers (slot 0 is initializer_, process-lifetime like
    // the other shells).
    for (int s = 1; s < weightSlotCount_; ++s) {
        if (weightSlots_[s]) { weightSlots_[s]->Release(); weightSlots_[s] = nullptr; }
    }
    weightSlotCount_ = 1;
    activeWeightSlot_ = 0;
    for (int i = 0; i < 16; ++i) {
        if (dbgRb_[i]) { dbgRb_[i]->Release(); dbgRb_[i] = nullptr; }
    }
    if (tsHeap_) { tsHeap_->Release(); tsHeap_ = nullptr; }
    if (tsResolve_) { tsResolve_->Release(); tsResolve_ = nullptr; }
}

#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
void Provider::ReleaseGridShells() {
    for (int cs = 0; cs < 4; ++cs) {
        if (preGridPSO_[cs]) { preGridPSO_[cs]->Release(); preGridPSO_[cs] = nullptr; }
    }
    if (postAGridPSO_) { postAGridPSO_->Release(); postAGridPSO_ = nullptr; }
    for (int cs = 0; cs < 4; ++cs) {
        if (postBGridPSO_[cs]) { postBGridPSO_[cs]->Release(); postBGridPSO_[cs] = nullptr; }
        if (postBGridGgPSO_[cs]) { postBGridGgPSO_[cs]->Release(); postBGridGgPSO_[cs] = nullptr; }
        if (postBGridLap5PSO_[cs]) { postBGridLap5PSO_[cs]->Release(); postBGridLap5PSO_[cs] = nullptr; }
        if (postBGridGgLap5PSO_[cs]) { postBGridGgLap5PSO_[cs]->Release(); postBGridGgLap5PSO_[cs] = nullptr; }
    }
    if (steerTex_) { steerTex_->Release(); steerTex_ = nullptr; }
    if (recGridTex_) { recGridTex_->Release(); recGridTex_ = nullptr; }
    if (recGrid2Tex_) { recGrid2Tex_->Release(); recGrid2Tex_ = nullptr; }
    if (gridHistTex_) { gridHistTex_->Release(); gridHistTex_ = nullptr; }
    if (gridHist2Tex_) { gridHist2Tex_->Release(); gridHist2Tex_ = nullptr; }
    gridShellsBuilt_ = false;
    gridActive_ = false;
}

bool Provider::EnsureGridShells(uint32_t maxUpW, uint32_t maxUpH, std::string* err) {
    if (gridShellsBuilt_) return true;
    // Steer grids cover the largest 0.5x grid in the create-time class:
    // steer = 2 * ceil(upscale/4), i.e. 960x540 for a 1920x1080 max upscale.
    const uint32_t steerWMax = 2u * ((maxUpW + 3u) / 4u);
    const uint32_t steerHMax = 2u * ((maxUpH + 3u) / 4u);
    if (steerWMax == 0 || steerHMax == 0)
        FSR411_THROW(err, "neural grid zero steer size");
    if (!CreateTex(device_, DXGI_FORMAT_R8G8B8A8_UNORM, steerWMax, steerHMax, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &steerTex_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R8G8B8A8_UNORM, steerWMax, steerHMax, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &recGridTex_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R8G8B8A8_UNORM, steerWMax, steerHMax, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &recGrid2Tex_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R10G10B10A2_UNORM, maxUpW, maxUpH, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &gridHistTex_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R10G10B10A2_UNORM, maxUpW, maxUpH, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &gridHist2Tex_, err)) return false;
    auto makePso = [&](ID3D12RootSignature* rs, const struct fsr411_grid_blob& bl,
                       ID3D12PipelineState** out, const char* what) -> bool {
        if (!bl.dxbc || bl.size <= 4) {
            FSR411_THROW(err, std::string("empty grid blob: ") + what);
            return false;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
        psd.pRootSignature = rs;
        psd.CS.pShaderBytecode = bl.dxbc;
        psd.CS.BytecodeLength = bl.size;
        psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
        if (FAILED(device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(out))))
            FSR411_THROW(err, std::string("create grid PSO: ") + what);
        return true;
    };
    // Class blob set: 0=C1080, 1=C2160, 2=C4320 (PRE/POST_A carry
    // class-dependent scratch strides; POST_B is resolution-agnostic).
    const int gridCls = (imgClass_ == ImgClass::C4320) ? 2
                      : (imgClass_ == ImgClass::C2160) ? 1 : 0;
    for (int cs = 0; cs < 4; ++cs)
        if (!makePso(rootPre_, fsr411_grid_pre_blobs[gridCls][cs], &preGridPSO_[cs], "pre")) return false;
    if (!makePso(rootPost_, fsr411_grid_posta_blobs[gridCls], &postAGridPSO_, "posta")) return false;
    for (int cs = 0; cs < 4; ++cs) {
        if (!makePso(rootPre_, fsr411_grid_postb_blobs[cs], &postBGridPSO_[cs], "postb")) return false;
        if (!makePso(rootPre_, fsr411_grid_postb_gg_blobs[cs], &postBGridGgPSO_[cs], "postb_gg")) return false;
        if (!makePso(rootPre_, fsr411_grid_postb_lap5_blobs[cs], &postBGridLap5PSO_[cs], "postb_lap5")) return false;
        if (!makePso(rootPre_, fsr411_grid_postb_gg_lap5_blobs[cs], &postBGridGgLap5PSO_[cs], "postb_gg_lap5")) return false;
    }
    gridShellsBuilt_ = true;
    return true;
}
#endif  // FSR411_LITE_1080 && FSR411_NEURAL_GRID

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
                                 const uint8_t* const* t18Slots, int t18SlotCount,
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
    // Multi-slot weight tables (OptiScaler "Weights" dropdown): slot 0 is
    // initializer_; each extra slot gets its own kInitializerSize DEFAULT
    // buffer uploaded once. BuildFrameHeaps binds active_weight_resource()
    // into every t18 SRV slot each frame, so a slot change is instant.
    weightSlotCount_ = 1;
    weightSlots_[0] = initializer_;
    activeWeightSlot_ = 0;
    if (t18Slots && t18SlotCount > 0) {
        if (t18SlotCount > kMaxWeightSlots) FSR411_THROW(err, "too many weight slots");
        for (int s = 1; s < t18SlotCount; ++s) {
            if (!t18Slots[s]) FSR411_THROW(err, "null weight slot");
            D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC rd = {};
            rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            rd.Width = kInitializerSize; rd.Height = 1; rd.DepthOrArraySize = 1;
            rd.MipLevels = 1; rd.SampleDesc.Count = 1;
            rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            rd.Flags = D3D12_RESOURCE_FLAG_NONE;
            ID3D12Resource* res = nullptr;
            HRESULT hr = device_->CreateCommittedResource(
                &hp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                IID_PPV_ARGS(&res));
            if (FAILED(hr)) FSR411_THROW(err, "create weight slot buffer");
            if (!UploadBuffer(res, t18Slots[s], kInitializerSize,
                              D3D12_RESOURCE_STATE_COMMON,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, err)) {
                res->Release();
                FSR411_THROW(err, "upload weight slot initializer");
            }
            weightSlots_[s] = res;
        }
        weightSlotCount_ = t18SlotCount;
    }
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
        hd.NumDescriptors = 31;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&framePostHeap_[r]))))
            FSR411_THROW(err, "create frame post heap");
        hd.NumDescriptors = 31;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&midHeap_[r]))))
            FSR411_THROW(err, "create middle pass heap");
    }
    // P4.1 live-constant rings (upload heaps, CPU-visible) seeded from the
    // measured exports; per-frame fields patched by PatchFrameCbvs.
    for (int r = 0; r < 3; ++r) {
        if (!CreateUpload(device_, preCbv, npre, &framePreCbv_[r], err)) return false;
        if (!CreateUpload(device_, postCbv, npost, &framePostCbv_[r], err)) return false;
    }
    // AE-live shells: the 26063-exact root (UAV table u0-u2 + SRV table t0 +
    // root CBV b0, per the Global-5091 PIX capture; the EPI-shaped UAV-only
    // root rejects this shader at PSO create with E_INVALIDARG), 4-desc heap
    // rewritten per AE dispatch, u0 atomic/u1 tile-means/u2 exposure targets
    // (all idle UAV), 256-B CBV upload staging the 32-B
    // AutoExposureSPDConstants, AE PSO from the proven kernel (ae_ours,
    // stock ebd1c205 + the viewport bounds guard, exact-size-identical).
    {
        D3D12_DESCRIPTOR_RANGE rUav = {};
        rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rUav.NumDescriptors = 3;
        rUav.BaseShaderRegister = 0; rUav.RegisterSpace = 0;
        rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_DESCRIPTOR_RANGE rSrv = {};
        rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rSrv.NumDescriptors = 1;
        rSrv.BaseShaderRegister = 0; rSrv.RegisterSpace = 0;
        rSrv.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER ps[3] = {};
        ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[0].DescriptorTable.NumDescriptorRanges = 1;
        ps[0].DescriptorTable.pDescriptorRanges = &rUav;
        ps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[1].DescriptorTable.NumDescriptorRanges = 1;
        ps[1].DescriptorTable.pDescriptorRanges = &rSrv;
        ps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        ps[2].Descriptor.ShaderRegister = 0; ps[2].Descriptor.RegisterSpace = 0;
        ps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d = {};
        d.NumParameters = 3; d.pParameters = ps; d.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComPtr<ID3DBlob> b, e;
        if (FAILED(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &e)))
            FSR411_THROW(err, "serialize AE root (26063-exact)");
        if (FAILED(device_->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(),
                                                IID_PPV_ARGS(&rootAe_))))
            FSR411_THROW(err, "create AE root (26063-exact)");
    }
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 4; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&aeHeap_))))
            FSR411_THROW(err, "create AE heap");
    }
    if (!CreateTex(device_, DXGI_FORMAT_R32_UINT, 1, 1, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &aeAtomic_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R32_FLOAT, 80, 45, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &aeMip5_, err)) return false;
    if (!CreateTex(device_, DXGI_FORMAT_R32_FLOAT, 2, 1, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &aeTex_, err)) return false;
    {
        // 256-B upload (root-CBV addressability) staging the 32-B constants.
        static const uint8_t kZero256[256] = {};
        if (!CreateUpload(device_, kZero256, sizeof kZero256, &aeCbv_, err))
            FSR411_THROW(err, "create AE CBV");
    }
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
        psd.pRootSignature = rootAe_;
        psd.CS.pShaderBytecode = kAeDxbc;
        psd.CS.BytecodeLength = kAeDxbcSize;
        psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
        if (FAILED(device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(&aePSO_))))
            FSR411_THROW(err, "create AE PSO");
    }
    // P4.9 CAS shells: the shared compute root 26039 (UAV12 + SRV19 + root
    // CBV b0) spans the shader's u11/t6/t18/b0 registers, so no new root
    // signature is created (a minimal table would leave u11/t18 unbound and
    // PSO creation would fail). 31-desc heap rewritten per sharpened
    // dispatch, RGBA16F temp at max upscale (POST u2 redirect target, mirrors
    // stock rw_output_color_for_rcas), 32-B upload CB staged per sharpened
    // dispatch. Idle state: temp UAV.
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 31; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&casHeap_))))
            FSR411_THROW(err, "create CAS heap");
    }
    if (!CreateTex(device_, DXGI_FORMAT_R16G16B16A16_FLOAT, maxUpW, maxUpH, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &casTemp_, err)) return false;
    {
        // 32-B RcasConstants upload (staged per sharpened dispatch).
        static const uint8_t kZero32[32] = {};
        if (!CreateUpload(device_, kZero32, sizeof kZero32, &casCbv_, err))
            FSR411_THROW(err, "create CAS CBV");
    }
    // CAS PSO for the selected colour space / AE axis (see RecreateCasPso).
    if (!RecreateCasPso(err)) return false;
#if FSR411_LITE_1080
    // V4 temporal-reuse shells (FSR411_REUSE_MODE=1 / preset=reuse, opt-in,
    // default off): per-colourspace PSOs on the POST root (rootPost_: UAV12 +
    // SRV19 + root CBV b1), a 31-desc heap, and a second RGBA16F history for
    // the ping-pong. Values come from RuntimeConfig (env > UI > ini > defaults).
    {
        RuntimeConfig& rc = RuntimeConfig::Instance();
        rc.Tick();
        const RuntimeValues cfg = rc.Values();
        reuseMode_ = (cfg.reuseMode == 1);
#if FSR411_CHECKER
        checkerMode_ = (cfg.reuseMode == 3);
        checkerAdapt_ = checkerMode_ && cfg.checkerAdapt;
        checkerAdaptLog_ = checkerAdapt_ && cfg.checkerAdaptLog;
        checkerAdaptThr_ = cfg.checkerAdaptThr;
        checkerFeather_ = cfg.checkerFeather;
#endif
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
        neuralGridMode_ = cfg.neuralGrid;
        ghostGuardMode_ = cfg.ghostGuard;
        histFilterMode_ = cfg.histFilter;
#endif
    }
    if (!CreateTex(device_, DXGI_FORMAT_R16G16B16A16_FLOAT, maxUpW, maxUpH, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &hist2Tex_, err)) return false;
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 31; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&reuseHeap_))))
            FSR411_THROW(err, "create reuse heap");
    }
    for (int cs = 0; cs < 4; ++cs) {
        const struct fsr411_reuse_blob& bl = fsr411_reuse_blobs[cs];
        if (!bl.dxbc || bl.size <= 4) FSR411_THROW(err, "empty reuse blob");
        D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
        psd.pRootSignature = rootPost_;
        psd.CS.pShaderBytecode = bl.dxbc;
        psd.CS.BytecodeLength = bl.size;
        psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
        if (FAILED(device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(&reusePSO_[cs]))))
            FSR411_THROW(err, "create reuse PSO");
    }
#endif  // FSR411_LITE_1080
#if FSR411_LITE_1080 && FSR411_CHECKER
    // V5 checkerboard mode 3 shells are created lazily by EnsureCheckerShells:
    // here when mode 3 is active at create time, or from RecordFrameDispatch
    // when a live UI/hot-reload change requests mode 3 later. The default and
    // mode-1 init stay untouched.
    if (checkerMode_ && !EnsureCheckerShells(maxUpW, maxUpH, err)) return false;
#endif  // FSR411_LITE_1080 && FSR411_CHECKER
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    // Opt-in 0.5x strided neural-grid shells are created lazily when enabled
    // at create time or on a later live UI / fsr4_lite.ini reload.
    if (neuralGridMode_ > 0 && !EnsureGridShells(maxUpW, maxUpH, err)) return false;
#endif  // FSR411_LITE_1080 && FSR411_NEURAL_GRID
    return true;
}

#if FSR411_LITE_1080 && FSR411_CHECKER
bool Provider::EnsureCheckerShells(uint32_t maxUpW, uint32_t maxUpH, std::string* err) {
    if (checkerShellsBuilt_) return true;
    // Recurrent ping-pong spare + tiled-chain / POST_B / warp PSOs (two
    // parities x all four seam variants so live feather changes need no PSO
    // rebuild) + adaptive guard shells (always built so the guard can be
    // toggled live).
    if (!CreateTex(device_, DXGI_FORMAT_R8G8B8A8_UNORM, maxUpW, maxUpH, true,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &rec2Tex_, err)) return false;
    auto makePso = [&](ID3D12RootSignature* rs, const struct fsr411_checker_blob& bl,
                       ID3D12PipelineState** out, const char* what) -> bool {
        if (!bl.dxbc || bl.size <= 4) { FSR411_THROW(err, std::string("empty checker blob: ") + what); return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
        psd.pRootSignature = rs;
        psd.CS.pShaderBytecode = bl.dxbc;
        psd.CS.BytecodeLength = bl.size;
        psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
        if (FAILED(device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(out))))
            FSR411_THROW(err, std::string("create checker PSO: ") + what);
        return true;
    };
#if FSR411_VEGA_FAST
    const struct fsr411_checker_blob* passBlobs[5] = {
        fsr411_checker_pass1, fsr411_checker_pass2, fsr411_checker_pass3a,
        fsr411_checker_pass3b, fsr411_checker_posta,
    };
    ID3D12RootSignature* passRoots[5] = {
        rootNoCbv_, rootCompute_, rootCompute_, rootCompute_, rootPost_,
    };
    const int passCount = 5;
#else
    // generic / fp32-exact: one tile-mapped pass1/pass2/pass3 blob pair each;
    // pass1 needs no CBV, pass2/pass3 read CsTensorSizes (b0), POST uses the
    // single output blob in checkerPostPSO_ below.
    const struct fsr411_checker_blob* passBlobs[3] = {
        fsr411_checker_pass1, fsr411_checker_pass2, fsr411_checker_pass3,
    };
    ID3D12RootSignature* passRoots[3] = {
        rootNoCbv_, rootCompute_, rootCompute_,
    };
    const int passCount = 3;
#endif
    for (int i = 0; i < passCount; ++i)
        for (int p = 0; p < 2; ++p)
            if (!makePso(passRoots[i], passBlobs[i][p], &checkerPSO_[i][p], "pass")) return false;
    for (int cs = 0; cs < 4; ++cs) {
        for (int p = 0; p < 2; ++p) {
#if FSR411_VEGA_FAST
            if (!makePso(rootPost_, fsr411_checker_postb_blobs[cs][p],
                         &checkerPostPSO_[cs][p], "postb")) return false;
#else
            if (!makePso(rootPost_, fsr411_checker_post_blobs[cs][p],
                         &checkerPostPSO_[cs][p], "post")) return false;
#endif
            for (int s = 0; s < 4; ++s) {
                if (!makePso(rootPost_, fsr411_checker_warp_blobs[cs][p][s],
                             &checkerWarpPSO_[cs][p][s], "warp")) return false;
            }
        }
    }
    // V6 P6 adaptive guard shells: the 16-B result buffer (default heap, raw
    // UAV) + its readback mirror, zero-seeded so a Map before the first
    // completed copy never triggers.
    {
        D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC bd = {};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = 64; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
        bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> gout;
        if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&gout))))
            FSR411_THROW(err, "create checker guard result");
        guardOut_ = gout.Detach();
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        bd.Flags = D3D12_RESOURCE_FLAG_NONE;
        ComPtr<ID3D12Resource> grb;
        if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&grb))))
            FSR411_THROW(err, "create checker guard readback");
        guardRb_ = grb.Detach();
        {
            void* p = nullptr; D3D12_RANGE rr{0, 16};
            if (SUCCEEDED(guardRb_->Map(0, &rr, &p))) {
                memset(p, 0, 16);
                D3D12_RANGE wr{0, 16};
                guardRb_->Unmap(0, &wr);
            }
        }
        if (!makePso(rootPost_, fsr411_checker_guard, &guardPSO_, "guard")) return false;
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 31; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&guardHeap_))))
            FSR411_THROW(err, "create checker guard heap");
    }
    checkerShellsBuilt_ = true;
    return true;
}
#endif  // FSR411_LITE_1080 && FSR411_CHECKER

bool Provider::CreateCasPso(const unsigned char* dxbc, uint32_t size, std::string* err) {
    if (!dxbc || size <= 4) FSR411_THROW(err, "empty CAS blob");
    D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rootCompute_;
    psd.CS.pShaderBytecode = dxbc;
    psd.CS.BytecodeLength = size;
    psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    ComPtr<ID3D12PipelineState> pso;
    if (FAILED(device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(&pso))))
        FSR411_THROW(err, "create CAS PSO");
    if (casPSO_) casPSO_->Release();
    casPSO_ = pso.Detach();
    return true;
}

bool Provider::RecreateColorspacePsos(int colorspace, bool autoExposure, std::string* err) {
    const int preIndex = FindPassIndex("FFX_FSR4_PASS_0");
    const int postIndex = FindPassIndex("FFX_FSR4_PASS_26");
    if (preIndex < 0 || postIndex < 0) FSR411_THROW(err, "PRE/POST pass missing");

    ComPtr<ID3D12PipelineState> nextPre;
    ComPtr<ID3D12PipelineState> nextPost;
    ID3D12PipelineState* raw = nullptr;
    if (!BuildPsoForEntry(preIndex, colorspace, &raw, err)) return false;
    nextPre.Attach(raw);
    raw = nullptr;
    if (!BuildPsoForEntry(postIndex, colorspace, &raw, err)) return false;
    nextPost.Attach(raw);

    const struct fsr411_cas_blob* cas =
        colorspace > 0 ? &fsr411_cas_variant_by_cs[colorspace]
                       : &fsr411_cas_variant_by_ae[autoExposure ? 1 : 0];
    const unsigned char* casDxbc = cas->dxbc ? cas->dxbc : kCasDxbc;
    const uint32_t casSize = cas->dxbc ? cas->size : kCasDxbcSize;
    if (!casDxbc || casSize <= 4) FSR411_THROW(err, "empty CAS colorspace blob");
    D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rootCompute_;
    psd.CS.pShaderBytecode = casDxbc;
    psd.CS.BytecodeLength = casSize;
    psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    ComPtr<ID3D12PipelineState> nextCas;
    if (FAILED(device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(&nextCas))))
        FSR411_THROW(err, "create CAS colorspace PSO");

    // Commit only after all three PSOs exist. A failed build leaves the active
    // PRE/POST/RCAS triplet and its colorspace state unchanged.
    if (psos_[preIndex]) psos_[preIndex]->Release();
    if (psos_[postIndex]) psos_[postIndex]->Release();
    if (casPSO_) casPSO_->Release();
    psos_[preIndex] = nextPre.Detach();
    psos_[postIndex] = nextPost.Detach();
    casPSO_ = nextCas.Detach();
    colorspace_ = colorspace;
    autoExposure_ = autoExposure;
    return true;
}

// Recreate the RCAS member of the already-selected PRE/POST/RCAS triplet.
// LINEAR selects by auto-exposure; perceptual colorspaces have one RCAS each.
bool Provider::RecreateCasPso(std::string* err) {
    const struct fsr411_cas_blob* v = CasBlob();
    if (v->dxbc) return CreateCasPso(v->dxbc, v->size, err);
    return CreateCasPso(kCasDxbc, kCasDxbcSize, err);
}

bool Provider::PatchFrameCbvs(int ring, float jx, float jy, float mvx, float mvy,
                              float mvjcx, float mvjcy, uint32_t reset,
                              float preExp, float prevPreExp,
                              uint32_t rcasEnabled, float rcasSharpness, std::string* err,
                              uint32_t rw, uint32_t rh,
                              uint32_t uw, uint32_t uh) {
    if (ring < 0 || ring > 2) FSR411_THROW(err, "ring out of range");
    if (rw == 0 || rh == 0 || uw == 0 || uh == 0) FSR411_THROW(err, "zero render/upscale dims");
#if FSR411_LITE_1080
    lastReset_ = (reset != 0);
#endif
    // preExposure is written through unchanged: it is the app's value, and the
    // containers that consume it are the ones that declare it (see the exposure
    // rule in BuildFrameHeaps). No colours-space special case - that was the
    // partial colour axis.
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
            // `rcas_enabled` @+92 is the colorspace switch the POST reads
            // (post_common.hlsli:280 `shouldConvertColorspace = !rcas_enabled`):
            // stock sets it from desc->enableSharpening (provider :2136) so that
            // with sharpening on the POST leaves the MuLaw-companded value and
            // RCAS performs the single expand. We set it from what this frame
            // actually does (runCas = enableSharpening && sharpness > 0), so the
            // conversion happens exactly once on both paths. `rcas_sharpness`
            // @+96 mirrors stock (`main.rcas_sharpness = desc->sharpness`).
            memcpy(b + o + 92, &rcasEnabled, 4); memcpy(b + o + 96, &rcasSharpness, 4);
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
    if (idx < 0 || idx > 15) FSR411_THROW(err, "stage idx");
    if (!scratch_) FSR411_THROW(err, "no scratch for stage copy");
    if (!dbgRb_[idx]) {
        D3D12_HEAP_PROPERTIES rp = {}; rp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = scratchSize_; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> rb;
        if (FAILED(device_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))))
            FSR411_THROW(err, "create stage readback");
        dbgRb_[idx] = rb.Detach();
    }
    Transition(cl, scratch_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    cl->CopyBufferRegion(dbgRb_[idx], 0, scratch_, 0, scratchSize_);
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
    if (idx < 0 || idx > 15 || !dbgRb_[idx] || !out)
        FSR411_THROW(err, "stage readback precond");
    out->resize((size_t)scratchSize_);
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
    if (idx < 0 || idx > 15 || !dbgRb_[idx] || !out) FSR411_THROW(err, "stage hash precond");
    void* p = nullptr; D3D12_RANGE r{0, (SIZE_T)scratchSize_};
    if (FAILED(dbgRb_[idx]->Map(0, &r, &p))) FSR411_THROW(err, "map stage readback");
    const uint8_t* b = (const uint8_t*)p;
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < scratchSize_; ++i) { h ^= b[i]; h *= 1099511628211ull; }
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
        std::vector<uint8_t> zeros((size_t)scratchSize_, 0);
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
    // AE-live: u0/u1 zeroed (atomic + tile means the kernel rewrites per
    // dispatch); u2 idles at exposure 1.0 (also the no-AE-ever value: when AE
    // never runs, this 1.0 is what the debug export reads).
    if (aeAtomic_) {
        uint32_t zero = 0;
        if (!UploadTexture2D(aeAtomic_, DXGI_FORMAT_R32_UINT, 1, 1,
                             (const uint8_t*)&zero, sizeof(zero),
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, err))
            return false;
    }
    if (aeMip5_) {
        std::vector<uint8_t> zeros(80u * 45u * 4u, 0);
        if (!UploadTexture2D(aeMip5_, DXGI_FORMAT_R32_FLOAT, 80, 45,
                             zeros.data(), zeros.size(),
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, err))
            return false;
    }
    if (aeTex_) {
        float ones[2] = {1.0f, 1.0f};
        if (!UploadTexture2D(aeTex_, DXGI_FORMAT_R32_FLOAT, 2, 1,
                             (const uint8_t*)ones, sizeof(ones),
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, err))
            return false;
    }
    return true;
}

bool Provider::BuildFrameHeaps(const FrameBindings& b, int ring, std::string* err,
                               bool sharpen) {
    if (ring < 0 || ring > 2) FSR411_THROW(err, "ring out of range");
    if (!b.histTex || !b.velTex || !b.depthTex || !b.colorTex || !b.recTex || !b.expoTex ||
        !b.reprojTex || !b.outTex)
        FSR411_THROW(err, "null frame binding");
    // P4.9: sharpened frames redirect POST u2 to the internal CAS temp (the
    // CAS pass writes the caller output). Fail-closed when the shells are
    // absent; otherwise postOut aliases b.outTex exactly as before.
    ID3D12Resource* postOut = b.outTex;
    if (sharpen) {
        if (!casTemp_) FSR411_THROW(err, "CAS temp missing for sharpened frame");
        postOut = casTemp_;
    }
    // ---- pre heap (31): UAV12 + SRV19 ----
    // The exposure goes wherever the active PRE container declares it, and the
    // value bound is the frame's own exposure texture - no host-side second
    // guessing. Which term the container then uses is its own compile-time
    // business: the LINEAR compiles divide by t17/preExposure, the colour
    // compiles hard-code 1.0 (ffx_fsr4_upscale_resources.h:186), so binding
    // anything but the real texture here would corrupt the one arm that reads
    // it. (A previous revision bound a 1x1 ones texture for the perceptual
    // colourspaces; that is exactly the partial colour axis that measured
    // 2.8-3.0x too bright against stock.)
    const uint32_t preExpoSrv = ActiveExposureSrv("FFX_FSR4_PASS_0");
    ID3D12Resource* frameExpoTex = b.expoTex;
    {
        D3D12_CPU_DESCRIPTOR_HANDLE h = framePreHeap_[ring]->GetCPUDescriptorHandleForHeapStart();
        for (int i = 0; i < 12; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
            if (i == 3) WriteTexUAV(device_, hi, b.reprojTex, DXGI_FORMAT_R16G16B16A16_FLOAT);
            else WriteRawUAV(device_, hi, scratch_);
        }
        for (int i = 0; i < 19; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
            if ((uint32_t)i == preExpoSrv) {
                WriteTexSRV(device_, hi, frameExpoTex, frameExpoTex->GetDesc().Format);
                continue;
            }
            switch (i) {
                case 0:
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
                    if (gridActive_ && gridHistTex_)
                        WriteTexSRV(device_, hi, gridHistTex_, DXGI_FORMAT_R10G10B10A2_UNORM);
                    else
#endif
                        WriteTexSRV(device_, hi, b.histTex, DXGI_FORMAT_R16G16B16A16_FLOAT);
                    break;
                case 1: WriteTexSRV(device_, hi, b.velTex, DXGI_FORMAT_R16G16_FLOAT); break;
                case 2: {
                    // P4.5: view must match the REAL depth format (live depth
                    // is R32G8X24, not the declared R32_FLOAT).
                    DXGI_FORMAT vf = DXGI_FORMAT_UNKNOWN;
                    if (!DepthSrvViewFormat(b.depthTex->GetDesc().Format, &vf))
                        FSR411_THROW(err, "unsupported real depth format for SRV view");
                    WriteTexSRV(device_, hi, b.depthTex, vf);
                } break;
                case 3: WriteTexSRV(device_, hi, b.colorTex, b.colorTex->GetDesc().Format); break;
                case 4:
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
                    WriteTexSRV(device_, hi, (gridActive_ && recGridTex_) ? recGridTex_ : b.recTex,
                                DXGI_FORMAT_R8G8B8A8_UNORM);
#else
                    WriteTexSRV(device_, hi, b.recTex, DXGI_FORMAT_R8G8B8A8_UNORM);
#endif
                    break;
                default: WriteRawSRV(device_, hi, active_weight_resource()); break;
            }
        }
    }
    // ---- post heap (30): UAV12 + SRV18 ----
    {
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
        // Opt-in neural grid (noreproj + R11G11B10F history + rec_grid=half):
        // u4/u5 = steer/recGrid2 UAVs, u1 = gridHist2Tex_ (R11G11B10F),
        // t0/t1/t2 = prev gridHistTex_ (R11G11B10F) / vel / depth, t10 = steer SRV.
        const bool bindGridViews = (gridActive_ && steerTex_ && recGridTex_ && gridHistTex_ && gridHist2Tex_);
#endif
        D3D12_CPU_DESCRIPTOR_HANDLE h = framePostHeap_[ring]->GetCPUDescriptorHandleForHeapStart();
        for (int i = 0; i < 12; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
            if (i == 1) {
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
                if (bindGridViews)
                    WriteTexUAV(device_, hi, gridHist2Tex_, DXGI_FORMAT_R10G10B10A2_UNORM);
                else
#endif
                {
#if FSR411_LITE_1080 && FSR411_CHECKER
                    WriteTexUAV(device_, hi, checkerActive_ ? hist2Tex_ : b.histTex,
                                DXGI_FORMAT_R16G16B16A16_FLOAT);
#else
                    WriteTexUAV(device_, hi, b.histTex, DXGI_FORMAT_R16G16B16A16_FLOAT);
#endif
                }
            }
            else if (i == 2) WriteTexUAV(device_, hi, postOut,
                                         postOut == b.outTex ? DXGI_FORMAT_R11G11B10_FLOAT
                                                             : DXGI_FORMAT_R16G16B16A16_FLOAT);
#if FSR411_LITE_1080 && FSR411_CHECKER
            else if (i == 6) WriteTexUAV(device_, hi,
                                         checkerActive_ ? rec2Tex_ : b.recTex,
                                         DXGI_FORMAT_R8G8B8A8_UNORM);
#else
            else if (i == 6) WriteTexUAV(device_, hi, b.recTex,
                                         DXGI_FORMAT_R8G8B8A8_UNORM);
#endif
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
            else if (bindGridViews && i == 4) WriteTexUAV(device_, hi, steerTex_,
                                                          DXGI_FORMAT_R8G8B8A8_UNORM);
            else if (bindGridViews && i == 5) WriteTexUAV(device_, hi, recGrid2Tex_,
                                                          DXGI_FORMAT_R8G8B8A8_UNORM);
#endif
            else WriteRawUAV(device_, hi, scratch_);
        }
        // POST's exposure is read only by the LINEAR variants (the non-linear
        // ones return 1.0 from LoadExposureValue and declare no exposure SRV),
        // so the slot is left as the raw alias exactly when stock declares
        // nothing there.
        const uint32_t postExpoSrv = ActiveExposureSrv("FFX_FSR4_PASS_26");
        for (int i = 0; i < 19; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
            if ((uint32_t)i == postExpoSrv) {
                WriteTexSRV(device_, hi, frameExpoTex, frameExpoTex->GetDesc().Format);
                continue;
            }
            switch (i) {
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
                case 0:
                    if (bindGridViews) WriteTexSRV(device_, hi, gridHistTex_, DXGI_FORMAT_R10G10B10A2_UNORM);
                    else WriteRawSRV(device_, hi, active_weight_resource());
                    break;
                case 1:
                    if (bindGridViews) WriteTexSRV(device_, hi, b.velTex, DXGI_FORMAT_R16G16_FLOAT);
                    else WriteRawSRV(device_, hi, active_weight_resource());
                    break;
                case 2:
                    if (bindGridViews) {
                        DXGI_FORMAT vf = DXGI_FORMAT_UNKNOWN;
                        if (!DepthSrvViewFormat(b.depthTex->GetDesc().Format, &vf))
                            FSR411_THROW(err, "unsupported real depth format for POST SRV view");
                        WriteTexSRV(device_, hi, b.depthTex, vf);
                    } else {
                        WriteRawSRV(device_, hi, active_weight_resource());
                    }
                    break;
#endif
                case 3: WriteTexSRV(device_, hi, b.colorTex, b.colorTex->GetDesc().Format); break;
                case 9: WriteTexSRV(device_, hi, b.reprojTex, DXGI_FORMAT_R16G16B16A16_FLOAT); break;
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
                case 10:
                    if (bindGridViews) WriteTexSRV(device_, hi, steerTex_, DXGI_FORMAT_R8G8B8A8_UNORM);
                    else WriteRawSRV(device_, hi, active_weight_resource());
                    break;
                case 11:
                    if (bindGridViews) WriteTexSRV(device_, hi, recGridTex_, DXGI_FORMAT_R8G8B8A8_UNORM);
                    else WriteRawSRV(device_, hi, active_weight_resource());
                    break;
#endif
                default: WriteRawSRV(device_, hi, active_weight_resource()); break;
            }
        }
    }
    // ---- middle-pass heap (31): raw UAV12 scratch + raw SRV19 weight table ----
    // pass1..8 bind the common raw layout; binding the active weight slot here
    // is what makes the slot switch apply to the neural U-Net passes too.
    {
        D3D12_CPU_DESCRIPTOR_HANDLE h = midHeap_[ring]->GetCPUDescriptorHandleForHeapStart();
        for (int i = 0; i < 12; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
            WriteRawUAV(device_, hi, scratch_);
        }
        for (int i = 0; i < 19; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
            WriteRawSRV(device_, hi, active_weight_resource());
        }
    }
    return true;
}

void Provider::UseFrameHeaps(int ring) {
    if (ring < 0) {
        activePreHeap_ = nullptr; activePostHeap_ = nullptr;
        activePreCbv_ = nullptr; activePostCbv_ = nullptr;
        activeMidHeap_ = nullptr;
        return;
    }
    activePreHeap_ = framePreHeap_[ring];
    activePostHeap_ = framePostHeap_[ring];
    activePreCbv_ = framePreCbv_[ring];
    activePostCbv_ = framePostCbv_[ring];
    activeMidHeap_ = midHeap_[ring];
}

bool Provider::MirrorGameExposure(ID3D12GraphicsCommandList* cl, ID3D12Resource* src,
                                  ID3D12Resource** out, std::string* err) {
    if (!cl || !src || !out) FSR411_THROW(err, "exposure mirror: null input");
    // Mirror in the caller's own format: CopyTextureRegion cannot convert
    // formats, and the SRV is created from the bound texture's format.
    const DXGI_FORMAT fmt = src->GetDesc().Format;
    if (!expoMirror_[0] || expoMirrorFmt_ != fmt) {
        for (int i = 0; i < 2; ++i) {
            if (expoMirror_[i]) { expoMirror_[i]->Release(); expoMirror_[i] = nullptr; }
            if (!CreateTex(device_, fmt, 2, 1, false,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           &expoMirror_[i], err)) return false;
        }
        expoMirrorFmt_ = fmt;
        expoMirrorCur_ = 0;
        expoMirrorValid_ = false;
    }
    ID3D12Resource* dst = expoMirror_[expoMirrorCur_];
    ID3D12Resource* prev = expoMirror_[1 - expoMirrorCur_];
    D3D12_TEXTURE_COPY_LOCATION sl = {};
    sl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    sl.pResource = src;
    D3D12_TEXTURE_COPY_LOCATION dl = {};
    dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dl.pResource = dst;
    Transition(cl, src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(cl, dst, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_COPY_DEST);
    cl->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);  // caller texel -> [0,0] (current)
    if (expoMirrorValid_) {
        D3D12_TEXTURE_COPY_LOCATION pl = sl;
        pl.pResource = prev;
        // prev is 2x1: an explicit 1x1 source box (0,0) is required, otherwise
        // the default whole-subresource box would overflow dst at x=1.
        const D3D12_BOX one = {0, 0, 0, 1, 1, 1};
        Transition(cl, prev, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
        cl->CopyTextureRegion(&dl, 1, 0, 0, &pl, &one);  // last frame's [0,0] -> [1,0] (previous)
        Transition(cl, prev, D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    } else {
        // First frame: the reset frame skips the rescale, and the next frame
        // must see this frame's value as previous.
        cl->CopyTextureRegion(&dl, 1, 0, 0, &sl, nullptr);
        expoMirrorValid_ = true;
    }
    Transition(cl, src, D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(cl, dst, D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    expoMirrorCur_ = 1 - expoMirrorCur_;
    *out = dst;
    return true;
}

bool Provider::RecordAutoExposure(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                                  float preExposure, std::string* err,
                                  uint32_t renderW, uint32_t renderH) {
    if (!aeHeap_ || !aePSO_ || !aeTex_ || !aeAtomic_ || !aeMip5_ || !aeCbv_ ||
        !rootAe_ || !b.colorTex)
        FSR411_THROW(err, "AE shells missing");
    D3D12_RESOURCE_DESC cd = b.colorTex->GetDesc();
    // Viewport contract: the SPD constants and the thread grid derive from the
    // dispatch renderSize (the valid top-left region), never from the possibly
    // larger real texture. Zero render dims = legacy derive-from-texture path.
    const UINT rw = renderW ? (UINT)renderW : (UINT)cd.Width;
    const UINT rh = renderH ? (UINT)renderH : (UINT)cd.Height;
    if (rw == 0 || rh == 0) FSR411_THROW(err, "AE color has zero extent");
    if (rw > (UINT)cd.Width || rh > (UINT)cd.Height)
        FSR411_THROW(err, "AE render exceeds real color texture");
    if (rw > 5120 || rh > 2880) FSR411_THROW(err, "AE render exceeds u1 tile capacity");
    // Stock ffxSpdSetup (rect = render size): tile grid, work-group count,
    // and mip count replicate FidelityFX ffx_spd.h exactly (Quality 1280x720
    // -> 20x12, 240 work groups, mips 10, matching the Global-5091 capture).
    const UINT gx = (rw - 1) / 64 + 1, gy = (rh - 1) / 64 + 1;
    const UINT numWG = gx * gy;
    float lg2 = log2f((float)(rw > rh ? rw : rh));
    UINT mips = (UINT)floorf(lg2);
    if (mips > 12) mips = 12;
    // Views: u0 atomic / u1 tile means / u2 exposure (UAV table), color with
    // its REAL format (contract-gated upstream) as t0 (SRV table).
    D3D12_CPU_DESCRIPTOR_HANDLE h = aeHeap_->GetCPUDescriptorHandleForHeapStart();
    D3D12_CPU_DESCRIPTOR_HANDLE h1 = h; h1.ptr += (SIZE_T)descriptorSize_ * 1;
    D3D12_CPU_DESCRIPTOR_HANDLE h2 = h; h2.ptr += (SIZE_T)descriptorSize_ * 2;
    D3D12_CPU_DESCRIPTOR_HANDLE h3 = h; h3.ptr += (SIZE_T)descriptorSize_ * 3;
    WriteTexUAV(device_, h, aeAtomic_, DXGI_FORMAT_R32_UINT);
    WriteTexUAV(device_, h1, aeMip5_, DXGI_FORMAT_R32_FLOAT);
    WriteTexUAV(device_, h2, aeTex_, DXGI_FORMAT_R32_FLOAT);
    WriteTexSRV(device_, h3, b.colorTex, cd.Format);
    // Stage the 32-B AutoExposureSPDConstants (stock layout: mips, numWG,
    // workGroupOffset, invInputSize, preExposure, padding) plus the viewport
    // extension (valid input rect at +32/+36, staged from the dispatch
    // renderSize; the upload is 256 B, stock bytes untouched).
    {
        void* p = nullptr;
        D3D12_RANGE r{0, 0};
        if (FAILED(aeCbv_->Map(0, &r, &p))) FSR411_THROW(err, "map AE CBV");
        uint32_t* u = (uint32_t*)p;
        float* f = (float*)p;
        u[0] = mips; u[1] = numWG; u[2] = 0; u[3] = 0;
        f[4] = 1.0f / (float)rw; f[5] = 1.0f / (float)rh;
        f[6] = preExposure; f[7] = 0.0f;
        u[8] = rw; u[9] = rh;
        D3D12_RANGE w{0, 0};
        aeCbv_->Unmap(0, &w);
    }
    ID3D12DescriptorHeap* heaps[] = {aeHeap_};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE gh = aeHeap_->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE gs = gh; gs.ptr += (SIZE_T)descriptorSize_ * 3;
    cl->SetComputeRootSignature(rootAe_);
    cl->SetComputeRootDescriptorTable(0, gh);
    cl->SetComputeRootDescriptorTable(1, gs);
    cl->SetComputeRootConstantBufferView(2, aeCbv_->GetGPUVirtualAddress());
    cl->SetPipelineState(aePSO_);
    cl->Dispatch(gx, gy, 1);
    // u0/u1 idle UAV (untouched by the transition below); aeTex_ feeds
    // PRE/POST as an SRV (restored to UAV after POST when AE ran).
    UAVBarrier(cl, aeAtomic_);
    UAVBarrier(cl, aeMip5_);
    UAVBarrier(cl, aeTex_);
    Transition(cl, aeTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    return true;
}

namespace {
// Round-to-nearest-even float -> half bits (for the shader-dead con[1]
// half-pack; con[0] carries the live float). Correct for all classes:
// normals round RNE, overflow -> inf, NaN propagates, subnormals flush
// towards zero with RNE on the mantissa.
uint16_t FloatToHalfRNE(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu)  // inf/nan
        return (uint16_t)(sign | 0x7c00u | (mant ? (mant >> 13) | ((mant & 0x7fffffu) ? 1u : 0u) : 0u));
    const int32_t e = (int32_t)exp - 112;  // -127 bias +15 half bias
    if (e >= 31)
        return (uint16_t)(sign | 0x7bffu);  // overflow -> max half (finite)
    if (e <= 0) {
        // Subnormal-or-zero: shift mantissa (with hidden 1) RNE.
        if (e < -10)
            return (uint16_t)sign;
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        const uint32_t rest = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rest > halfway || (rest == halfway && (h & 1u)))
            ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (mant >> 13);
    const uint32_t rest = mant & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u)))
        ++h;
    return (uint16_t)(sign | h);
}
}  // namespace

void Provider::CasConstants(float sharpness, float preExposure, uint32_t outCon[4],
                            float* outPreExposure) {
    // Stock provider (ffx_provider_fsr4_dx12.cpp:2507) + public FsrRcasCon
    // (ffx_fsr1.h): stops = -2*sharpness + 2, linear = exp2(-stops).
    const float stops = -2.0f * sharpness + 2.0f;
    const float lin = exp2f(-stops);
    uint32_t u;
    memcpy(&u, &lin, sizeof u);
    const uint16_t h = FloatToHalfRNE(lin);
    outCon[0] = u;                                  // live: shader consumes this
    outCon[1] = (uint32_t)h | ((uint32_t)h << 16);  // spec pack, shader-dead
    outCon[2] = 0;
    outCon[3] = 0;
    if (outPreExposure) *outPreExposure = preExposure;
}

bool Provider::BuildCasHeap(const FrameBindings& b, std::string* err) {
    if (!casHeap_ || !casTemp_ || !b.outTex)
        FSR411_THROW(err, "CAS shells/bindings missing");
    // Compute-root layout (UAV12 + SRV19): live views at u11 (output), the
    // exposure at whichever register the selected RCAS container declares, and
    // t18 (CAS temp); every other slot aliases the raw scratch/initializer
    // views (never sampled by this kernel). The register is not a guess: it is
    // carried from the container's own DXIL resource metadata at generation time
    // - t6 for the no-AE sibling (`r_input_exposure`, official 0006), t17 for the
    // AUTOEXPOSURE sibling stock dispatches (FSR4UPSCALER_AutoExposure, official
    // 0002). Binding a slot the container never declares is what this replaced.
    const uint32_t casExpoSrv = CasBlob()->exposure_srv;
    if (casExpoSrv != FSR411_NO_SRV && !b.expoTex)
        FSR411_THROW(err, "CAS variant reads an exposure texture but none is bound");
    D3D12_CPU_DESCRIPTOR_HANDLE h = casHeap_->GetCPUDescriptorHandleForHeapStart();
    for (int i = 0; i < 12; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
        if (i == 11) WriteTexUAV(device_, hi, b.outTex, DXGI_FORMAT_R11G11B10_FLOAT);
        else WriteRawUAV(device_, hi, scratch_);
    }
    for (int i = 0; i < 19; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
        if ((uint32_t)i == casExpoSrv) WriteTexSRV(device_, hi, b.expoTex, b.expoTex->GetDesc().Format);
        else if (i == 18) WriteTexSRV(device_, hi, casTemp_, DXGI_FORMAT_R16G16B16A16_FLOAT);
        else WriteRawSRV(device_, hi, active_weight_resource());
    }
    return true;
}

bool Provider::StageCasCb(float sharpness, float preExposure, std::string* err) {
    if (!casCbv_) FSR411_THROW(err, "CAS CBV missing");
    uint32_t con[4];
    float pe = 1.0f;
    CasConstants(sharpness, preExposure, con, &pe);
    void* p = nullptr;
    D3D12_RANGE r{0, 0};
    if (FAILED(casCbv_->Map(0, &r, &p))) FSR411_THROW(err, "map CAS CBV");
    uint32_t* u = (uint32_t*)p;
    u[0] = con[0]; u[1] = con[1]; u[2] = con[2]; u[3] = con[3];
    float* f = (float*)p;
    f[4] = pe; f[5] = 0.0f; f[6] = 0.0f; f[7] = 0.0f;
    D3D12_RANGE w{0, 0};
    casCbv_->Unmap(0, &w);
    return true;
}

bool Provider::RecordCasSharpen(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                                float sharpness, float preExposure, std::string* err) {
    if (!casHeap_ || !casPSO_ || !rootCompute_ || !casCbv_ || !casTemp_)
        FSR411_THROW(err, "CAS shells missing");
    // Flush POST's temp writes, then read the temp as t18.
    UAVBarrier(cl, casTemp_);
    Transition(cl, casTemp_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (!BuildCasHeap(b, err)) return false;
    if (!StageCasCb(sharpness, preExposure, err)) return false;
    ID3D12DescriptorHeap* heaps[] = {casHeap_};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE hGpu = casHeap_->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE hSrv = hGpu; hSrv.ptr += (SIZE_T)descriptorSize_ * 12;
    cl->SetComputeRootSignature(rootCompute_);
    cl->SetComputeRootDescriptorTable(0, hGpu);
    cl->SetComputeRootDescriptorTable(1, hSrv);
    cl->SetComputeRootConstantBufferView(2, casCbv_->GetGPUVirtualAddress());
    cl->SetPipelineState(casPSO_);
    // Stock RCAS dispatch (provider :2517): 16x16 pixels per 64-thread group.
    const UINT uw = (UINT)b.outTex->GetDesc().Width;
    const UINT uh = (UINT)b.outTex->GetDesc().Height;
    cl->Dispatch((uw + 15) / 16, (uh + 15) / 16, 1);
    UAVBarrier(cl, b.outTex);
    // Restore the dispatch-start invariant: the next frame's POST writes the
    // temp as u2 UAV (mirrors the reproj SRV->UAV restore below).
    Transition(cl, casTemp_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    UAVBarrier(cl, casTemp_);
    return true;
}

#if FSR411_LITE_1080
bool Provider::RecordReuse(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                           int ring, bool toCasTemp, std::string* err) {
    if (!reuseHeap_ || !reusePSO_[0] || !hist2Tex_ || !b.histTex || !b.velTex ||
        !b.depthTex || !b.colorTex || !b.expoTex || !b.outTex)
        FSR411_THROW(err, "reuse shells/bindings missing");
    const int cs = colorspace_ < 0 ? 0 : (colorspace_ > 3 ? 3 : colorspace_);
    ID3D12PipelineState* pso = reusePSO_[cs] ? reusePSO_[cs] : reusePSO_[0];
    ID3D12Resource* outRes = toCasTemp ? casTemp_ : b.outTex;
    const DXGI_FORMAT outFmt = toCasTemp ? DXGI_FORMAT_R16G16B16A16_FLOAT
                                         : DXGI_FORMAT_R11G11B10_FLOAT;
    // Views: u0 = output (or CAS temp), u1 = new history (hist2Tex_), t0 = old
    // history, t1 = velocity, t2 = depth, t3 = colour, t17 = exposure.
    D3D12_CPU_DESCRIPTOR_HANDLE h = reuseHeap_->GetCPUDescriptorHandleForHeapStart();
    for (int i = 0; i < 12; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
        if (i == 0) WriteTexUAV(device_, hi, outRes, outFmt);
        else if (i == 1) WriteTexUAV(device_, hi, hist2Tex_, DXGI_FORMAT_R16G16B16A16_FLOAT);
        else WriteRawUAV(device_, hi, scratch_);
    }
    for (int i = 0; i < 19; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
        switch (i) {
            case 0: WriteTexSRV(device_, hi, b.histTex, DXGI_FORMAT_R16G16B16A16_FLOAT); break;
            case 1: WriteTexSRV(device_, hi, b.velTex, DXGI_FORMAT_R16G16_FLOAT); break;
            case 2: {
                DXGI_FORMAT vf = DXGI_FORMAT_UNKNOWN;
                if (!DepthSrvViewFormat(b.depthTex->GetDesc().Format, &vf))
                    FSR411_THROW(err, "unsupported real depth format for SRV view");
                WriteTexSRV(device_, hi, b.depthTex, vf);
            } break;
            case 3: WriteTexSRV(device_, hi, b.colorTex, b.colorTex->GetDesc().Format); break;
            case 17: WriteTexSRV(device_, hi, b.expoTex, b.expoTex->GetDesc().Format); break;
            default: WriteRawSRV(device_, hi, active_weight_resource()); break;
        }
    }
    // histTex (old history) -> SRV for the read; hist2Tex_ is the spare UAV.
    Transition(cl, b.histTex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12DescriptorHeap* heaps[] = {reuseHeap_};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE hGpu = reuseHeap_->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE hSrv = hGpu; hSrv.ptr += (SIZE_T)descriptorSize_ * 12;
    cl->SetComputeRootSignature(rootPost_);
    cl->SetComputeRootDescriptorTable(0, hGpu);
    cl->SetComputeRootDescriptorTable(1, hSrv);
    ID3D12Resource* cbv = framePostCbv_[ring] ? framePostCbv_[ring] : postCbv1_;
    cl->SetComputeRootConstantBufferView(2, cbv->GetGPUVirtualAddress());
    cl->SetPipelineState(pso);
    const UINT uw = (UINT)outRes->GetDesc().Width;
    const UINT uh = (UINT)outRes->GetDesc().Height;
    TsMark(cl);
    cl->Dispatch((uw + 7) / 8, (uh + 7) / 8, 1);
    TsMark(cl);
    UAVBarrier(cl, outRes);
    UAVBarrier(cl, hist2Tex_);
    Transition(cl, b.histTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    // Ping-pong: the new history becomes the active one for the next frame.
    if (histTex_ == b.histTex) { histTex_ = hist2Tex_; hist2Tex_ = b.histTex; }
    return true;
}
#endif  // FSR411_LITE_1080

#if FSR411_LITE_1080 && FSR411_CHECKER
bool Provider::CheckerTileDispatch(int passNum, uint32_t outW, uint32_t outH,
                                   uint32_t dx[3]) const {
    const uint32_t aw = (outW + 7u) & ~7u, ah = (outH + 7u) & ~7u;
    const uint32_t halfW = aw / 4u, halfH = ah / 4u;
    const uint32_t cols = (halfW + 15u) / 16u, rows = (halfH + 15u) / 16u;
    if (cols == 0u || rows == 0u || (cols & 1u) != 0u) return false;
#if FSR411_VEGA_FAST
    uint32_t gpt = 0;
    switch (passNum) {
        case 2: case 4: case 6: case 7: gpt = 2u; break;
        case 25: case 26: gpt = 4u; break;
        default: return false;
    }
    dx[0] = (cols / 2u) * gpt;
    dx[1] = rows;
    dx[2] = 1u;
    return true;
#else
    // generic / fp32-exact: pass 2 = pass1 (32x32 working-plane tile, 8
    // groups of 4 rows per tile row), pass 4/6 = pass2/pass3 (16x16 cell
    // tile, 4 groups of 4 rows per tile row), pass 26 = POST (16x16 cell
    // group, 2x2 groups per tile).
    switch (passNum) {
        case 2: dx[0] = cols / 2u; dx[1] = rows * 8u; dx[2] = 1u; return true;
        case 4: case 6: dx[0] = cols / 2u; dx[1] = rows * 4u; dx[2] = 1u; return true;
        case 26: dx[0] = (cols / 2u) * 2u; dx[1] = rows * 2u; dx[2] = 1u; return true;
        default: return false;
    }
#endif
}

bool Provider::RecordCheckerWarp(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                                 int ring, bool toCasTemp, std::string* err) {
    if (!reuseHeap_ || !hist2Tex_ || !rec2Tex_ || !b.histTex || !b.velTex ||
        !b.depthTex || !b.colorTex || !b.expoTex || !b.outTex || !b.recTex)
        FSR411_THROW(err, "checker warp shells/bindings missing");
    const int cs = colorspace_ < 0 ? 0 : (colorspace_ > 3 ? 3 : colorspace_);
    const uint32_t seam = checkerFeather_ & 3u;
    ID3D12PipelineState* pso = checkerWarpPSO_[cs][checkerParity_ & 1u][seam]
                                ? checkerWarpPSO_[cs][checkerParity_ & 1u][seam]
                                : checkerWarpPSO_[0][checkerParity_ & 1u][seam];
    if (!pso) FSR411_THROW(err, "checker warp PSO missing");
    ID3D12Resource* outRes = toCasTemp ? casTemp_ : b.outTex;
    const DXGI_FORMAT outFmt = toCasTemp ? DXGI_FORMAT_R16G16B16A16_FLOAT
                                         : DXGI_FORMAT_R11G11B10_FLOAT;
    // Views: u0 = output (or CAS temp), u1 = new history (hist2Tex_),
    // u6 = new recurrent (rec2Tex_), t0 = old history, t1 velocity, t2 depth,
    // t3 colour, t4 = old recurrent, t17 exposure.
    D3D12_CPU_DESCRIPTOR_HANDLE h = reuseHeap_->GetCPUDescriptorHandleForHeapStart();
    for (int i = 0; i < 12; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
        if (i == 0) WriteTexUAV(device_, hi, outRes, outFmt);
        else if (i == 1) WriteTexUAV(device_, hi, hist2Tex_, DXGI_FORMAT_R16G16B16A16_FLOAT);
        else if (i == 6) WriteTexUAV(device_, hi, rec2Tex_, DXGI_FORMAT_R8G8B8A8_UNORM);
        else WriteRawUAV(device_, hi, scratch_);
    }
    for (int i = 0; i < 19; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
        switch (i) {
            case 0: WriteTexSRV(device_, hi, b.histTex, DXGI_FORMAT_R16G16B16A16_FLOAT); break;
            case 1: WriteTexSRV(device_, hi, b.velTex, DXGI_FORMAT_R16G16_FLOAT); break;
            case 2: {
                DXGI_FORMAT vf = DXGI_FORMAT_UNKNOWN;
                if (!DepthSrvViewFormat(b.depthTex->GetDesc().Format, &vf))
                    FSR411_THROW(err, "unsupported real depth format for SRV view");
                WriteTexSRV(device_, hi, b.depthTex, vf);
            } break;
            case 3: WriteTexSRV(device_, hi, b.colorTex, b.colorTex->GetDesc().Format); break;
            case 4: WriteTexSRV(device_, hi, b.recTex, DXGI_FORMAT_R8G8B8A8_UNORM); break;
            case 17: WriteTexSRV(device_, hi, b.expoTex, b.expoTex->GetDesc().Format); break;
            default: WriteRawSRV(device_, hi, active_weight_resource()); break;
        }
    }
    // b.histTex / b.recTex are already SRV (PRE + warp read); the SRV->UAV
    // restore happens after the warp in RecordFrameDispatch.
    ID3D12DescriptorHeap* heaps[] = {reuseHeap_};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE hGpu = reuseHeap_->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE hSrv = hGpu; hSrv.ptr += (SIZE_T)descriptorSize_ * 12;
    cl->SetComputeRootSignature(rootPost_);
    cl->SetComputeRootDescriptorTable(0, hGpu);
    cl->SetComputeRootDescriptorTable(1, hSrv);
    ID3D12Resource* cbv = framePostCbv_[ring] ? framePostCbv_[ring] : postCbv1_;
    cl->SetComputeRootConstantBufferView(2, cbv->GetGPUVirtualAddress());
    cl->SetPipelineState(pso);
    const UINT uw = (UINT)outRes->GetDesc().Width;
    const UINT uh = (UINT)outRes->GetDesc().Height;
    TsMark(cl);
    cl->Dispatch((uw + 7) / 8, (uh + 7) / 8, 1);
    TsMark(cl);
    UAVBarrier(cl, outRes);
    UAVBarrier(cl, hist2Tex_);
    UAVBarrier(cl, rec2Tex_);
    return true;
}

bool Provider::RecordCheckerGuard(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                                  int ring, std::string* err) {
    if (!guardPSO_ || !guardOut_ || !guardRb_ || !b.velTex || !guardHeap_)
        FSR411_THROW(err, "checker guard shells missing");
    // Views: u0 = 16-B guard result (raw UAV), t1 = caller velocity.
    D3D12_CPU_DESCRIPTOR_HANDLE h = guardHeap_->GetCPUDescriptorHandleForHeapStart();
    for (int i = 0; i < 12; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
        if (i == 0) WriteRawUAV(device_, hi, guardOut_);
        else WriteRawUAV(device_, hi, scratch_);
    }
    for (int i = 0; i < 19; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
        if (i == 1) WriteTexSRV(device_, hi, b.velTex, DXGI_FORMAT_R16G16_FLOAT);
        else WriteRawSRV(device_, hi, active_weight_resource());
    }
    ID3D12DescriptorHeap* heaps[] = {guardHeap_};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE hGpu = guardHeap_->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE hSrv = hGpu; hSrv.ptr += (SIZE_T)descriptorSize_ * 12;
    cl->SetComputeRootSignature(rootPost_);
    cl->SetComputeRootDescriptorTable(0, hGpu);
    cl->SetComputeRootDescriptorTable(1, hSrv);
    ID3D12Resource* cbv = framePostCbv_[ring] ? framePostCbv_[ring] : postCbv1_;
    cl->SetComputeRootConstantBufferView(2, cbv->GetGPUVirtualAddress());
    cl->SetPipelineState(guardPSO_);
    TsMark(cl);
    cl->Dispatch(1, 1, 1);
    TsMark(cl);
    UAVBarrier(cl, guardOut_);
    Transition(cl, guardOut_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    cl->CopyBufferRegion(guardRb_, 0, guardOut_, 0, 16);
    Transition(cl, guardOut_, D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}
#endif  // FSR411_LITE_1080 && FSR411_CHECKER

bool Provider::RecordFrameDispatch(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                                   int ring, std::vector<PassReport>* reports, std::string* err,
                                   bool autoExposure,
                                   bool sharpen, float sharpness,
                                   float sharpenPreExposure,
                                   float aePreExposure,
                                   uint32_t renderW, uint32_t renderH) {
    if (ring < 0 || ring > 2) FSR411_THROW(err, "ring out of range");
    // Hot-reload hook: once per frame, poll the fsr4_lite.ini sidecar mtime
    // (every 60 frames) and resolve env > UI > ini > defaults.
    RuntimeConfig& runtimeCfg = RuntimeConfig::Instance();
    runtimeCfg.Tick();
    const RuntimeValues cfg = runtimeCfg.Values();
#if FSR411_LITE_1080
    reuseMode_ = (cfg.reuseMode == 1);
    // Embedded weight-table slot (OptiScaler "Weights" dropdown): out-of-range
    // or single-slot contexts fall back to slot 0. BuildFrameHeaps binds
    // active_weight_resource() into the t18 SRV slots for this frame.
    {
        int wslot = cfg.weights;
        if (wslot < 0 || wslot >= weightSlotCount_) wslot = 0;
        activeWeightSlot_ = wslot;
    }
#if FSR411_CHECKER
    checkerMode_ = (cfg.reuseMode == 3);
    checkerAdapt_ = checkerMode_ && cfg.checkerAdapt;
    checkerAdaptLog_ = checkerAdapt_ && cfg.checkerAdaptLog;
    checkerAdaptThr_ = cfg.checkerAdaptThr;
    checkerFeather_ = cfg.checkerFeather;
    if (checkerMode_ && !checkerShellsBuilt_) {
        if (!EnsureCheckerShells(cfg_.maxUpscaleW, cfg_.maxUpscaleH, err)) return false;
    }
#endif
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    neuralGridMode_ = cfg.neuralGrid;
    ghostGuardMode_ = cfg.ghostGuard;
    histFilterMode_ = cfg.histFilter;
    gridActive_ = false;
    if (neuralGridMode_ > 0 && !gridShellsBuilt_) {
        if (!EnsureGridShells(cfg_.maxUpscaleW, cfg_.maxUpscaleH, err)) return false;
    }
#endif
#endif
    // V3 experiment (temporal frame skip, cf. zgauthier lossy / HelixSR
    // DeepReuse): frame_skip=N (env FSR411_FRAME_SKIP or fsr4_lite.ini) skips
    // the whole frame on every (N+1)-th dispatch, leaving the caller's output
    // texture holding the previous frame's result (the oracle reuses one
    // output texture).
    {
        const int skipN = cfg.frameSkip;
        if (skipN > 0) {
            const bool skip = (skipCount_ % (uint32_t)(skipN + 1)) != 0;
            ++skipCount_;
            if (skip) {
                if (reports) reports->clear();
                return true;
            }
        } else {
            ++skipCount_;
        }
    }
#if FSR411_LITE_1080
    // V4 temporal reuse (reuse_mode=1 / FSR411_REUSE_MODE=1, opt-in): odd frames (never the
    // reset frame) replace the whole chain with the single reuse pass; a
    // sharpened frame routes the result through the CAS temp like POST does.
    if (reuseMode_ && !lastReset_ && (reuseCount_ & 1u)) {
        if (dbgStages_) { if (!TsEnsure(err)) return false; tsSlot_ = 0; }
        const bool runCasR = sharpen && (sharpness > 0.0f);
        if (!RecordReuse(cl, b, ring, runCasR, err)) return false;
        if (runCasR) {
            if (!RecordCasSharpen(cl, b, sharpness, sharpenPreExposure, err)) return false;
        }
        UAVBarrier(cl, b.outTex);
        UAVBarrier(cl, b.histTex);
        if (dbgStages_ && !ResolveTimestamps(cl, err)) return false;
        ++reuseCount_;
        if (reports) reports->clear();
        return true;
    }
    ++reuseCount_;
#endif  // FSR411_LITE_1080
#if FSR411_LITE_1080 && FSR411_CHECKER
    // V5 checkerboard mode 3 (reuse_mode=3 / FSR411_REUSE_MODE=3, opt-in): active 50%
    // 16x16-cell (half-res) tiles per frame; reset frames and non-standard
    // tables / odd tile-column widths run the untouched full chain.
    checkerActive_ = false;
    if (checkerMode_ && !lastReset_ && imgClass_ == ImgClass::C1080 &&
        !isDrs_ && !isUltraPerformance_ && checkerPSO_[0][0] && rec2Tex_) {
        uint32_t cdx[3] = {0, 0, 0};
        const UINT cw = (UINT)b.outTex->GetDesc().Width;
        const UINT ch = (UINT)b.outTex->GetDesc().Height;
        if (CheckerTileDispatch(2, cw, ch, cdx)) {
            checkerActive_ = true;
            checkerParity_ = checkerFrame_ & 1u;
        }
    }
    // V6 P6 adaptive guard: non-blocking Map of the previous frame's 16-B MV
    // reduce. Rapid pan / cut (mean |vel|_uv > thr or > 25% of samples above
    // 1.67% of screen) forces the untouched full chain for this frame.
    bool guardFull = false;
    if (checkerAdapt_ && guardHave_ && guardRb_ && !lastReset_) {
        void* p = nullptr;
        D3D12_RANGE rr{0, 16};
        if (SUCCEEDED(guardRb_->Map(0, &rr, &p))) {
            float v[4];
            memcpy(v, p, sizeof v);
            D3D12_RANGE wr{0, 0};
            guardRb_->Unmap(0, &wr);
            const bool bad = !(v[0] == v[0]);
            guardFull = bad || v[0] > checkerAdaptThr_ || v[1] > 0.25f;
            if (checkerAdaptLog_)
                fprintf(stderr, "[checker-guard] f=%u mean=%.5f frac=%.4f max=%.4f full=%d\n",
                        checkerFrame_, v[0], v[1], v[2], guardFull ? 1 : 0);
        }
    }
    if (guardFull) checkerActive_ = false;
    if (checkerMode_) {
        ++checkerFrames_;
        if (guardFull) ++checkerFullCount_;
    }
    ++checkerFrame_;
#endif  // FSR411_LITE_1080 && FSR411_CHECKER
    if (isDrs_) {
        // DRS dispatch guard (selection-only tables): every UNVALIDATED entry
        // refuses except auto-exposure, which is never table-dispatched (the
        // frame path serves AE through its own kernel, same as Quality; the
        // AE table row is the homegrown EXACT_411 twin either way). DRS-1080 therefore
        // dispatches its 28 proven legs; DRS-2160 dispatches the proven
        // common 2160 payloads with per-output grids (neurals and epilogues
        // computed via Drs2160Dispatch); DRS-4320 (all UNVALIDATED, no
        // capture above 3840x2160) refuses.
        // Refuse loudly here rather than silently treating explicit API DRS
        // as Quality. The older DRS artefact was not causally isolated, and
        // the later Cyberpunk stock capture actually used Quality tables+t18;
        // this gate protects the generic API contract, not a disproven claim
        // that Quality weights themselves caused the artefact.
        for (int i = 0; i < activeCount_; ++i) {
            if (activeTable_[i].classification == FSR411_CLASS_UNVALIDATED &&
                strcmp(activeTable_[i].pix_pass, "FFX_FSR4_SPD_AUTOEXPOSURE_PASS") != 0) {
                std::string why = std::string("DRS frame blocked at ") + activeTable_[i].pix_pass +
                    " (UNVALIDATED placeholder: no capture above 3840x2160; fail-closed)";
                FSR411_THROW(err, why);
            }
        }
    }
    // P4.9: the CAS gate lives HERE and only here: enableSharpening (latched
    // by the caller into `sharpen`) AND sharpness > 0. Anything else takes
    // the bit-identical no-CAS path (NaN/negative/zero sharpness all skip).
    const bool runCas = sharpen && (sharpness > 0.0f);
    const UINT uw8 = (UINT)b.outTex->GetDesc().Width;
    const UINT uh8 = (UINT)b.outTex->GetDesc().Height;
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    // Opt-in 0.5x strided neural grid (noreproj / FSR411_NEURAL_GRID=1):
    // latch before BuildFrameHeaps so POST binds hist2Tex_ u1 + prev hist/vel/depth SRVs.
    {
        bool checkerNow = false;
#if FSR411_CHECKER
        checkerNow = checkerActive_;
#endif
        if (neuralGridMode_ > 0 &&
            !isDrs_ && !isUltraPerformance_ && !checkerNow && !reuseMode_ &&
            uw8 >= 64u && uh8 >= 64u) {
            if (!gridShellsBuilt_ && !EnsureGridShells(cfg_.maxUpscaleW, cfg_.maxUpscaleH, err))
                return false;
            gridW_ = (uw8 + 3u) / 4u;
            gridH_ = (uh8 + 3u) / 4u;
            steerW_ = gridW_ * 2u;
            steerH_ = gridH_ * 2u;
            const uint32_t gw[4] = {gridW_, gridH_, steerW_, steerH_};
            auto patchGrid = [&](ID3D12Resource* cbv) -> bool {
                if (!cbv) return false;
                void* p = nullptr; D3D12_RANGE r{0, 0};
                if (FAILED(cbv->Map(0, &r, &p))) return false;
                memcpy((uint8_t*)p + 100, gw, sizeof gw);
                cbv->Unmap(0, nullptr);
                return true;
            };
            if (!patchGrid(framePreCbv_[ring]) || !patchGrid(framePostCbv_[ring]))
                FSR411_THROW(err, "map frame grid CBV");
            gridActive_ = true;
        }
    }
#endif  // FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (!BuildFrameHeaps(b, ring, err, runCas)) return false;
    UseFrameHeaps(ring);
    if (dbgStages_) { if (!TsEnsure(err)) return false; tsSlot_ = 0; }
    // AE-live: AE ingest ahead of PRE (AMD order) when the dispatch asks for
    // it. Skipped entirely otherwise: the no-AE recording is byte-identical
    // to the pre-AE build (same heaps, barriers, dispatches).
    if (autoExposure) {
        if (!RecordAutoExposure(cl, b, aePreExposure, err, renderW, renderH)) return false;
    }
    // Dispatch-start state (creation/zero/prev-POST leaves these UAV):
    // history+recurrent -> SRV for PRE; reproj stays UAV for PRE u3.
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (gridActive_) {
        // 0.5x noreproj + R11G11B10F hist + rec_grid=half PRE.
        Transition(cl, gridHistTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        Transition(cl, recGridTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (!RecordPre(cl, (steerW_ + 15) / 16, (steerH_ + 15) / 16, 1, err)) return false;
        UAVBarrier(cl, scratch_);
    } else
#endif
    {
        Transition(cl, b.histTex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        Transition(cl, b.recTex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (!RecordPre(cl, (uw8 + 15) / 16, (uh8 + 15) / 16, 1, err)) return false;
        UAVBarrier(cl, scratch_);
        UAVBarrier(cl, b.reprojTex);
    }
    if (dbgStageCopy_ && !RecordStageCopy(cl, 0, err)) return false;
    // DRS-2160 re-latches the dispatch geometry from the actual output
    // texture every frame (uw8/uh8 above), so persistent alternating 1440p/4K
    // outputs need no caller action; other paths ignore the latch.
    if (isDrs_ && imgClass_ == ImgClass::C2160) {
        if (!SetDrsOutputSize(uw8, uh8, err)) return false;
    }
#if FSR411_LITE_1080
#if FSR411_NEURAL_GRID
    // Grid mode runs the middle passes at the 0.5x neural scale (nw = steerW,
    // nh = steerH); ResolveDispatch then derives workW=align4(gridW) and
    // halfW=align4(gridW)/2 and PatchLiteTensorCb stages tensorSizes[0]/[4].
    if (gridActive_) {
        if (!SetLiteOutputSize(steerW_, steerH_, err)) return false;
    } else
#endif
    if (!SetLiteOutputSize(uw8, uh8, err)) return false;
#endif
    if (!RecordMiddlePasses(cl, reports, err)) return false;
    if (dbgStageCopy_ && !RecordStageCopy(cl, 1, err)) return false;
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (gridActive_) {
        // Noreproj + R11G11B10F hist + rec_grid=half + 16x16 (1px/thread) POST_B.
        if (!RecordPost(cl, (uw8 + 15) / 16, (uh8 + 15) / 16, 1, err)) return false;
        if (dbgStageCopy_ && !RecordStageCopy(cl, 10, err)) return false;
        UAVBarrier(cl, gridHist2Tex_);
        UAVBarrier(cl, recGrid2Tex_);
        Transition(cl, gridHistTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cl, recGridTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        std::swap(gridHistTex_, gridHist2Tex_);
        std::swap(recGridTex_, recGrid2Tex_);
        UAVBarrier(cl, gridHistTex_);
        UAVBarrier(cl, recGridTex_);
    } else
#endif
    {
        // Handoff to POST: reproj -> SRV (t9); history/recurrent -> UAV (u1/u6).
        // The middle UAV table binds reproj at slot 3: flush its writes before
        // the state change, or POST's t9 reads race stale data (ghosting).
        UAVBarrier(cl, b.reprojTex);
        Transition(cl, b.reprojTex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
#if FSR411_LITE_1080 && FSR411_CHECKER
        if (checkerActive_) {
            // Mode 3: POST (POST_B on vega_fast) wrote the active tiles to
            // hist2Tex_/rec2Tex_/out;
            // b.histTex / b.recTex stay SRV for the warp's reads.
            if (!RecordPost(cl, (uw8 + 31) / 32, (uh8 + 31) / 32, 1, err)) return false;
            if (dbgStageCopy_ && !RecordStageCopy(cl, 10, err)) return false;
            UAVBarrier(cl, hist2Tex_);
            UAVBarrier(cl, rec2Tex_);
            UAVBarrier(cl, b.outTex);
            if (!RecordCheckerWarp(cl, b, ring, runCas, err)) return false;
            Transition(cl, b.histTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            Transition(cl, b.recTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            // Ping-pong: new history/recurrent become the active ones.
            if (histTex_ == b.histTex) { histTex_ = hist2Tex_; hist2Tex_ = b.histTex; }
            if (recTex_ == b.recTex) { recTex_ = rec2Tex_; rec2Tex_ = b.recTex; }
            UAVBarrier(cl, histTex_);
            UAVBarrier(cl, recTex_);
        } else
#endif  // FSR411_LITE_1080 && FSR411_CHECKER
        {
            Transition(cl, b.histTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            Transition(cl, b.recTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            UAVBarrier(cl, b.histTex);
            UAVBarrier(cl, b.recTex);
            if (!RecordPost(cl, (uw8 + 31) / 32, (uh8 + 31) / 32, 1, err)) return false;
            if (dbgStageCopy_ && !RecordStageCopy(cl, 10, err)) return false;
        }
    }
    // P4.9: stock-order RCAS after POST (provider :2502-2517). POST wrote the
    // internal temp (u2 redirect); CAS sharpens temp -> caller output. The
    // AE-target restore below still runs after CAS, so an AE-fed exposure
    // texture is SRV-readable here. Skipped entirely unless runCas.
    if (runCas) {
        if (!RecordCasSharpen(cl, b, sharpness, sharpenPreExposure, err)) return false;
    }
#if FSR411_LITE_1080 && FSR411_CHECKER
    // V6 P6 adaptive guard: tiny MV reduce at the end of the frame (reads the
    // caller velocity SRV only; result read back next frame).
    if (checkerAdapt_ && guardPSO_ && guardOut_) {
        if (!RecordCheckerGuard(cl, b, ring, err)) return false;
        guardHave_ = true;
    }
#endif  // FSR411_LITE_1080 && FSR411_CHECKER
    if (dbgStages_ && !ResolveTimestamps(cl, err)) return false;
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (!gridActive_)
#endif
    {
        // P4.1: restore the dispatch-start invariant - reproj leaves POST as a t9
        // SRV, but the next frame's PRE writes it as u3 UAV. Without this the next
        // PRE's write races a stale SRV state (undefined behavior; dropped writes
        // and device removal seen on some drivers).
        Transition(cl, b.reprojTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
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
