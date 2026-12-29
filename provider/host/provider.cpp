// 4.1.1 FFX-compatible provider skeleton - P2 implementation.
//
// Root signatures, resources and bindings are ported from the fsr4bench m411
// mode (bench/src/benchmark.cpp), which was itself validated against the PIX
// capture contracts (PIX obj ids in comments). See provider.h and
// analysis/PROVIDER_411_INTEGRATION.md.
#include "provider.h"
#include "pass_table.h"
#if FSR411_WITH_COLOR_VARIANTS
#include "prepost_colorspace_blobs.h"
#endif

#include <d3d12.h>
#include <dxgi.h>
#ifdef _MSC_VER
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#endif

#include "com_ptr.h"
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <sstream>

#define FSR411_THROW(err, msg) do { if (err) *err = (msg); return false; } while (0)

namespace fsr411 {
namespace {

using ComBlob = ComPtr<ID3DBlob>;

void UAVBarrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cl->ResourceBarrier(1, &b);
}

}  // namespace

bool Provider::Init(ID3D12Device* device, const Config& cfg, std::string* err) {
    device_ = device;
    cfg_ = cfg;
    if (!device_) FSR411_THROW(err, "null device");
    // Create-time class boundary (mirrors AMD ffx_provider_fsr4_dx12.cpp:1424).
    // Above 4320 -> REFUSE at creation (stock AMD behavior, fail-closed).
    if (cfg_.maxUpscaleW == 0 || cfg_.maxUpscaleH == 0)
        FSR411_THROW(err, "max upscale must be non-zero");
    // Preset latches are pinned for the context lifetime. DRS overrides the
    // ordinary ratio ladder in stock; callers must never request both.
    isDrs_ = cfg_.isDrs;
    isUltraPerformance_ = cfg_.isUltraPerformance;
    if (isDrs_ && isUltraPerformance_)
        FSR411_THROW(err, "DRS and Ultra Performance selects are mutually exclusive");
    // Universal-res UP (user directive 2026-09-09): geometry derives per
    // output from the proven laws (UpDerivedDispatch), so the gate is payload
    // availability per class, not a measured-geometry allowlist. The 1080,
    // 2160, and 4320 classes all have proven UP payload sets now (4320:
    // bench/results/ultraperformance_4320_build.json, 9/9 kernels 0-mismatch
    // proven + 8K live-clean); above 7680x4320 stays fail-closed (generic
    // class refusal below also covers it).
    const bool upBeyond4320 =
        cfg_.maxUpscaleW > kMaxUpscale4320W || cfg_.maxUpscaleH > kMaxUpscale4320H;
    if (isUltraPerformance_ && upBeyond4320)
        FSR411_THROW(err, "Ultra Performance above 7680x4320 refused (no payload set; fail-closed)");
    if (isUltraPerformance_) {
        upOutW_ = cfg_.maxUpscaleW;
        upOutH_ = cfg_.maxUpscaleH;
    }
    // Default DRS output geometry: the create-time max upscale. The common
    // case is an exactly-measured output (2560x1440 or 3840x2160), so the
    // epilogue tiers resolve without further action; the frame path
    // re-latches per dispatch from the actual output texture.
    drsOutW_ = cfg_.maxUpscaleW;
    drsOutH_ = cfg_.maxUpscaleH;
    liteOutW_ = cfg_.maxUpscaleW;
    liteOutH_ = cfg_.maxUpscaleH;
    liteTensorW_ = 0;
    liteTensorH_ = 0;
#if FSR411_LITE_1080
    if (cfg_.maxUpscaleW <= kMaxUpscale1080W && cfg_.maxUpscaleH <= kMaxUpscale1080H) {
        imgClass_ = ImgClass::C1080;
        scratchSize_ = kScratchSize;
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs
                     : isUltraPerformance_ ? ::fsr411_pass_table_up
                                           : ::fsr411_pass_table;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs
                     : isUltraPerformance_ ? ::fsr411_pass_count_up
                                           : ::fsr411_pass_count;
    } else if (cfg_.maxUpscaleW <= kMaxUpscale2160W && cfg_.maxUpscaleH <= kMaxUpscale2160H) {
        imgClass_ = ImgClass::C2160;
        scratchSize_ = kScratchSize2160;
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs_2160
                     : isUltraPerformance_ ? ::fsr411_pass_table_up_2160
                                           : ::fsr411_pass_table_2160;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs_2160
                     : isUltraPerformance_ ? ::fsr411_pass_count_up_2160
                                           : ::fsr411_pass_count_2160;
    } else if (cfg_.maxUpscaleW <= kMaxUpscale4320W && cfg_.maxUpscaleH <= kMaxUpscale4320H) {
        imgClass_ = ImgClass::C4320;
        scratchSize_ = kScratchSize4320;
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs_4320
                     : isUltraPerformance_ ? ::fsr411_pass_table_up_4320
                                           : ::fsr411_pass_table_4320;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs_4320
                     : isUltraPerformance_ ? ::fsr411_pass_count_up_4320
                                           : ::fsr411_pass_count_4320;
    }
#else
    if (cfg_.maxUpscaleW <= kMaxUpscale1080W && cfg_.maxUpscaleH <= kMaxUpscale1080H) {
        imgClass_ = ImgClass::C1080;
        scratchSize_ = kScratchSize;
#if FSR411_WITH_DRS || FSR411_WITH_UP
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
        activeTable_ = ::fsr411_pass_table;
        activeCount_ = ::fsr411_pass_count;
#endif
    } else if (cfg_.maxUpscaleW <= kMaxUpscale2160W && cfg_.maxUpscaleH <= kMaxUpscale2160H) {
        imgClass_ = ImgClass::C2160;
        scratchSize_ = kScratchSize2160;
#if FSR411_WITH_DRS || FSR411_WITH_UP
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
        activeTable_ = ::fsr411_pass_table_2160;
        activeCount_ = ::fsr411_pass_count_2160;
#endif
    } else if (cfg_.maxUpscaleW <= kMaxUpscale4320W && cfg_.maxUpscaleH <= kMaxUpscale4320H) {
        imgClass_ = ImgClass::C4320;
        scratchSize_ = kScratchSize4320;
#if FSR411_WITH_DRS || FSR411_WITH_UP
        activeTable_ = isDrs_ ? ::fsr411_pass_table_drs_4320
                     : isUltraPerformance_ ? ::fsr411_pass_table_up_4320
                                           : ::fsr411_pass_table_4320;
        activeCount_ = isDrs_ ? ::fsr411_pass_count_drs_4320
                     : isUltraPerformance_ ? ::fsr411_pass_count_up_4320
                                           : ::fsr411_pass_count_4320;
#else
        activeTable_ = ::fsr411_pass_table_4320;
        activeCount_ = ::fsr411_pass_count_4320;
#endif
    } else {
        std::ostringstream oss;
        oss << "upscale class " << cfg_.maxUpscaleW << "x" << cfg_.maxUpscaleH
            << " refused (fail-closed)";
        FSR411_THROW(err, oss.str());
    }
#endif
#if !FSR411_WITH_DRS
    if (isDrs_) FSR411_THROW(err, "DRS not available in this build (DRS payloads not staged; fail-closed)");
#endif
#if !FSR411_WITH_UP
    if (isUltraPerformance_) FSR411_THROW(err, "Ultra Performance not available in this build (UP payloads not staged; fail-closed)");
#endif
    if (!CreateRootSignatures(err)) return false;
    if (!CreateCommonResources(err)) return false;
    if (!CreateCommonViews(err)) return false;
    return true;
}

bool Provider::CreateRootSignatures(std::string* err) {
    // ---- 26033 (epi): UAV12 + root CBV b0 ----
    {
        D3D12_DESCRIPTOR_RANGE rUav = {};
        rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rUav.NumDescriptors = 12;
        rUav.BaseShaderRegister = 0; rUav.RegisterSpace = 0;
        rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER ps[2] = {};
        ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[0].DescriptorTable.NumDescriptorRanges = 1;
        ps[0].DescriptorTable.pDescriptorRanges = &rUav;
        ps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        ps[1].Descriptor.ShaderRegister = 0; ps[1].Descriptor.RegisterSpace = 0;
        ps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d = {};
        d.NumParameters = 2; d.pParameters = ps; d.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComBlob b, e;
        if (FAILED(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &e)))
            FSR411_THROW(err, "serialize epi root 26033");
        if (FAILED(device_->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rootEpi_))))
            FSR411_THROW(err, "create epi root 26033");
    }
    // ---- 26039 (compute): UAV12 + SRV19 + root CBV b0 ----
    {
        D3D12_DESCRIPTOR_RANGE rUav = {}; rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rUav.NumDescriptors = 12;
        rUav.BaseShaderRegister = 0; rUav.RegisterSpace = 0; rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_DESCRIPTOR_RANGE rSrv = {}; rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rSrv.NumDescriptors = 19;
        rSrv.BaseShaderRegister = 0; rSrv.RegisterSpace = 0; rSrv.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER ps[3] = {};
        ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[0].DescriptorTable.NumDescriptorRanges = 1; ps[0].DescriptorTable.pDescriptorRanges = &rUav;
        ps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[1].DescriptorTable.NumDescriptorRanges = 1; ps[1].DescriptorTable.pDescriptorRanges = &rSrv;
        ps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        ps[2].Descriptor.ShaderRegister = 0; ps[2].Descriptor.RegisterSpace = 0;
        ps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d = {};
        d.NumParameters = 3; d.pParameters = ps; d.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComBlob b, e;
        if (FAILED(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &e)))
            FSR411_THROW(err, "serialize compute root 26039");
        if (FAILED(device_->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rootCompute_))))
            FSR411_THROW(err, "create compute root 26039");
    }
    // ---- 26044 (nocbv): UAV12 + SRV19, no CBV param ----
    {
        D3D12_DESCRIPTOR_RANGE rUav = {}; rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rUav.NumDescriptors = 12;
        rUav.BaseShaderRegister = 0; rUav.RegisterSpace = 0; rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_DESCRIPTOR_RANGE rSrv = {}; rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rSrv.NumDescriptors = 19;
        rSrv.BaseShaderRegister = 0; rSrv.RegisterSpace = 0; rSrv.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER ps[2] = {};
        ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[0].DescriptorTable.NumDescriptorRanges = 1; ps[0].DescriptorTable.pDescriptorRanges = &rUav;
        ps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[1].DescriptorTable.NumDescriptorRanges = 1; ps[1].DescriptorTable.pDescriptorRanges = &rSrv;
        ps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d = {};
        d.NumParameters = 2; d.pParameters = ps; d.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComBlob b, e;
        if (FAILED(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &e)))
            FSR411_THROW(err, "serialize nocbv root 26044");
        if (FAILED(device_->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rootNoCbv_))))
            FSR411_THROW(err, "create nocbv root 26044");
    }
    // ---- 26065 (post): UAV12 + SRV19 + root CBV b1 ----
    // (19 SRVs spans t0..t18 so Lite postpass can read weights dynamically from t18;
    //  4.1.1 postpass only uses t3/t9/t17 and is unaffected.)
    {
        D3D12_DESCRIPTOR_RANGE rUav = {}; rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rUav.NumDescriptors = 12;
        rUav.BaseShaderRegister = 0; rUav.RegisterSpace = 0; rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_DESCRIPTOR_RANGE rSrv = {}; rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rSrv.NumDescriptors = 19;
        rSrv.BaseShaderRegister = 0; rSrv.RegisterSpace = 0; rSrv.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER ps[3] = {};
        ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[0].DescriptorTable.NumDescriptorRanges = 1; ps[0].DescriptorTable.pDescriptorRanges = &rUav;
        ps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps[1].DescriptorTable.NumDescriptorRanges = 1; ps[1].DescriptorTable.pDescriptorRanges = &rSrv;
        ps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        ps[2].Descriptor.ShaderRegister = 1; ps[2].Descriptor.RegisterSpace = 0;
        ps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d = {};
        d.NumParameters = 3; d.pParameters = ps; d.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComBlob b, e;
        if (FAILED(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &e)))
            FSR411_THROW(err, "serialize post root 26065");
        if (FAILED(device_->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rootPost_))))
            FSR411_THROW(err, "create post root 26065");
    }
    // ---- 26176 (pre): UAV12 + SRV19 + root CBV b1 + static sampler ----
    // Verbatim port of M411BuildPreRoot: only 3 root params. Shader b0 is
    // UNBOUND (reads zero) in the 0-mismatch replay - binding the tensor CBV
    // as a 4th param diverges by ~97K bytes in u11.
    {
        D3D12_STATIC_SAMPLER_DESC samp = {};  // exact captured spec (g_history_sampler.txt, PIX obj#26037)
        samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samp.AddressU = samp.AddressV = samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.MipLODBias = 0.0f; samp.MaxAnisotropy = 16;
        samp.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        samp.BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
        samp.MinLOD = 0.0f; samp.MaxLOD = D3D12_FLOAT32_MAX; samp.ShaderRegister = 0; samp.RegisterSpace = 0;
        samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_DESCRIPTOR_RANGE1 rUav1 = {}; rUav1.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rUav1.NumDescriptors = 12;
        rUav1.BaseShaderRegister = 0; rUav1.RegisterSpace = 0; rUav1.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_DESCRIPTOR_RANGE1 rSrv1 = {}; rSrv1.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rSrv1.NumDescriptors = 19;
        rSrv1.BaseShaderRegister = 0; rSrv1.RegisterSpace = 0; rSrv1.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER1 ps1[3] = {};
        ps1[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps1[0].DescriptorTable.NumDescriptorRanges = 1; ps1[0].DescriptorTable.pDescriptorRanges = &rUav1;
        ps1[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps1[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        ps1[1].DescriptorTable.NumDescriptorRanges = 1; ps1[1].DescriptorTable.pDescriptorRanges = &rSrv1;
        ps1[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        ps1[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        ps1[2].Descriptor.ShaderRegister = 1; ps1[2].Descriptor.RegisterSpace = 0;
        ps1[2].Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC;
        ps1[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC1 d1 = {};
        d1.NumParameters = 3; d1.pParameters = ps1; d1.NumStaticSamplers = 1; d1.pStaticSamplers = &samp;
        d1.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC vd = {};
        vd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1; vd.Desc_1_1 = d1;
        ComBlob b, e;
        if (FAILED(D3D12SerializeVersionedRootSignature(&vd, &b, &e)))
            FSR411_THROW(err, "serialize pre root 26176");
        if (FAILED(device_->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rootPre_))))
            FSR411_THROW(err, "create pre root 26176");
    }
    return true;
}

bool Provider::CreateCommonResources(std::string* err) {
    // Scratch arena: DEFAULT heap UAV. 1080 planes at 0 / 8,342,464 stride
    // 15,392; 2160 planes at 0 / 33,273,664 with doubled working strides.
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = scratchSize_; rd.Height = 1; rd.DepthOrArraySize = 1;
    rd.MipLevels = 1; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    HRESULT hr = device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&scratch_));
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "create scratch arena " << scratchSize_;
        FSR411_THROW(err, oss.str());
    }
    // t18 initializer buffer (SRV-raw; content copied from upload at frame setup).
    rd.Width = kInitializerSize; rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    hr = device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&initializer_));
    if (FAILED(hr)) FSR411_THROW(err, "create t18 initializer");
    // CsTensorSizes CBV: 512 B upload heap, 272 B live (17 x uint4).
    D3D12_HEAP_PROPERTIES up = {}; up.Type = D3D12_HEAP_TYPE_UPLOAD;
    rd.Width = kTensorCbSize; rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    hr = device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&tensorCb_));
    if (FAILED(hr)) FSR411_THROW(err, "create tensor CBV 512");
    {
        // Default uniform working-res fill; the chain/frame paths overwrite
        // with the measured per-class pyramid slice before middle passes.
        const uint32_t uw = (imgClass_ == ImgClass::C4320) ? 3840 : (imgClass_ == ImgClass::C2160) ? 1920 : 960;
        const uint32_t uh = (imgClass_ == ImgClass::C4320) ? 2160 : (imgClass_ == ImgClass::C2160) ? 1080 : 540;
        void* p = nullptr; D3D12_RANGE r{0, 0};
        if (FAILED(tensorCb_->Map(0, &r, &p))) FSR411_THROW(err, "map tensor CBV");
        memset(p, 0, (size_t)kTensorCbSize);
        uint32_t* u = (uint32_t*)p;
        for (int sslot = 0; sslot < 17; ++sslot) {
            u[sslot * 4 + 0] = uw; u[sslot * 4 + 1] = uh; u[sslot * 4 + 2] = 16; u[sslot * 4 + 3] = 1;
        }
        tensorCb_->Unmap(0, nullptr);
    }
    // Descriptor heap: 12 UAV + 19 SRV (m411 heap 31).
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.NumDescriptors = kHeapDescriptors;
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_))))
        FSR411_THROW(err, "create descriptor heap 31");
    descriptorSize_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return true;
}

bool Provider::CreateCommonViews(std::string* err) {
    D3D12_CPU_DESCRIPTOR_HANDLE h = heap_->GetCPUDescriptorHandleForHeapStart();
    // u0..u11: raw UAV views of the scratch arena (R32_TYPELESS raw buffers).
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {};
    uav.Format = DXGI_FORMAT_R32_TYPELESS;
    uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav.Buffer.FirstElement = 0;
    uav.Buffer.NumElements = (UINT)(scratchSize_ / 4);
    uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    for (int i = 0; i < 12; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hh = h; hh.ptr += (SIZE_T)descriptorSize_ * i;
        device_->CreateUnorderedAccessView(scratch_, nullptr, &uav, hh);
    }
    // t0..t18: raw SRV views of the t18 initializer buffer.
    D3D12_SHADER_RESOURCE_VIEW_DESC srv = {};
    srv.Format = DXGI_FORMAT_R32_TYPELESS;
    srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Buffer.FirstElement = 0;
    srv.Buffer.NumElements = (UINT)(kInitializerSize / 4);
    srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    for (int i = 0; i < 19; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hh = h; hh.ptr += (SIZE_T)descriptorSize_ * (12 + i);
        device_->CreateShaderResourceView(initializer_, &srv, hh);
    }
    // P3 TODO: PRE/POST typed views (t3 R11G11B10F 1280x720, t9 RGBA16F
    // 1920x1080, t17 R32F, u1/u2/u6 UAVs) - the heap slots currently alias the
    // scratch/t18 raw views so PSO validation works until the typed-texture
    // resources are ported.
    return true;
}

bool Provider::BuildPsoForEntry(int i, int colorspace, ID3D12PipelineState** out,
                                std::string* err) const {
    if (!out || i < 0 || i >= activeCount_) FSR411_THROW(err, "invalid PSO entry");
    *out = nullptr;
    const struct fsr411_pass_entry& e = activeTable_[i];
    ID3D12RootSignature* rs = nullptr;
    switch (e.root) {
        case FSR411_ROOT_PRE: rs = rootPre_; break;
        case FSR411_ROOT_EPI: rs = rootEpi_; break;
        case FSR411_ROOT_COMPUTE: rs = rootCompute_; break;
        case FSR411_ROOT_NOCBV: rs = rootNoCbv_; break;
        case FSR411_ROOT_POST: rs = rootPost_; break;
    }
    const unsigned char* dxbc = e.dxbc;
    uint32_t size = e.dxbc_size;
#if FSR411_WITH_COLOR_VARIANTS
    if (colorspace > 0 &&
        (strcmp(e.pix_pass, "FFX_FSR4_PASS_0") == 0 ||
         strcmp(e.pix_pass, "FFX_FSR4_PASS_26") == 0)) {
        const struct fsr411_prepost_blob* variant =
            fsr411_prepost_variant(e.dxbc, (unsigned int)colorspace);
        if (!variant || !variant->dxbc) {
            FSR411_THROW(err, std::string("no colorspace variant for ") + e.pix_pass);
        }
        dxbc = variant->dxbc;
        size = variant->size;
    }
#else
    if (colorspace > 0)
        FSR411_THROW(err, "colorspace variants not available in this build (PRE/POST colour payloads not staged; fail-closed)");
#endif
    const bool isDxbc = size > 4 && dxbc[0] == 'D' && dxbc[1] == 'X' &&
                        dxbc[2] == 'B' && dxbc[3] == 'C';
    if (!isDxbc) {
        FSR411_THROW(err, std::string("no blob for ") + e.pix_pass + " (placeholder)");
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs;
    psd.CS.pShaderBytecode = dxbc;
    psd.CS.BytecodeLength = size;
    psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    HRESULT hr = device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(out));
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "PSO create failed HR=0x" << std::hex << (unsigned)hr
            << " for " << e.pix_pass << " colorspace " << std::dec << colorspace;
        FSR411_THROW(err, oss.str());
    }
    return true;
}

bool Provider::CreatePsoForEntry(int i, std::string* err) {
    ID3D12PipelineState* pso = nullptr;
    if (!BuildPsoForEntry(i, colorspace_, &pso, err)) return false;
    if (psos_[i]) psos_[i]->Release();
    psos_[i] = pso;
    return true;
}

bool Provider::CreatePassPSOs(std::string* err, std::vector<PassReport>* reports) {
    if (!activeTable_ || activeCount_ <= 0)
        FSR411_THROW(err, "Init not called (no active pass table)");
    psoTotal_ = (uint32_t)activeCount_;
    psos_.assign(psoTotal_, nullptr);
    classes_.assign(psoTotal_, PassClass::Unvalidated);
    for (int i = 0; i < activeCount_; ++i) {
        const struct fsr411_pass_entry& e = activeTable_[i];
        PassReport rep;
        rep.pix_pass = e.pix_pass;
        rep.role = e.role;
        rep.classification = (PassClass)e.classification;
        classes_[i] = rep.classification;
        // Placeholder blobs (no container captured) are not valid DXBC; report
        // and continue - the fail-closed dispatch gate blocks them regardless.
        const bool isDxbc = e.dxbc_size > 4 && e.dxbc[0] == 'D' && e.dxbc[1] == 'X' &&
                            e.dxbc[2] == 'B' && e.dxbc[3] == 'C';
        if (!isDxbc) {
            rep.note = "no blob (placeholder) - blocked by fail-closed gate";
            if (reports) reports->push_back(rep);
            continue;
        }
        if (!CreatePsoForEntry(i, err)) return false;
        rep.pso_created = true;
        rep.dispatched = false;
        ++psoCreated_;
        if (reports) reports->push_back(rep);
    }
    return true;
}

const struct fsr411_cas_blob* Provider::CasBlob() const {
    if (colorspace_ > 0 && colorspace_ < 4) return &fsr411_cas_variant_by_cs[colorspace_];
    return &fsr411_cas_variant_by_ae[autoExposure_ ? 1 : 0];
}

bool Provider::SetColorspace(int colorspace, bool autoExposure, std::string* err) {
    if (colorspace < 0 || colorspace > 3) {
        FSR411_THROW(err, "colorspace out of range");
    }
    if (colorspace == colorspace_ && autoExposure == autoExposure_) return true;
    if (psos_.empty()) {
        colorspace_ = colorspace;
        autoExposure_ = autoExposure;
        return true;
    }
    return RecreateColorspacePsos(colorspace, autoExposure, err);
}

bool Provider::SetAutoExposure(bool autoExposure, std::string* err) {
    if (autoExposure == autoExposure_) return true;
    if (psos_.empty() || colorspace_ != 0) {
        autoExposure_ = autoExposure;
        return true;
    }
    return RecreateColorspacePsos(colorspace_, autoExposure, err);
}

uint32_t Provider::ActiveExposureSrv(const char* pix_pass) const {
    if (strcmp(pix_pass, "FFX_FSR4_PASS_0") != 0 &&
        strcmp(pix_pass, "FFX_FSR4_PASS_26") != 0) {
        return FSR411_NO_SRV;
    }
    const int index = FindPassIndex(pix_pass);
    if (index < 0) return FSR411_NO_SRV;
    if (colorspace_ == 0) return FSR411_EXPOSURE_SRV;
#if FSR411_WITH_COLOR_VARIANTS
    const struct fsr411_prepost_blob* variant =
        fsr411_prepost_variant(activeTable_[index].dxbc, (unsigned int)colorspace_);
    return variant ? variant->exposure_srv : FSR411_NO_SRV;
#else
    return FSR411_NO_SRV;
#endif
}

int Provider::FindPassIndex(const char* pix_pass) const {
    for (int i = 0; i < activeCount_; ++i)
        if (strcmp(activeTable_[i].pix_pass, pix_pass) == 0) return i;
    return -1;
}

// Class completeness gates: 2160/4320 dispatch only with the full proven set
// (PRE + 12 neurals + 13 epis + POST). Anything less refuses (fail-closed).
bool Provider::CheckClassComplete(std::string* err) const {
#if FSR411_LITE_1080
    if (activeCount_ != kPassCountLite) {
        std::ostringstream oss;
        oss << "fail-closed: Lite class incomplete (" << activeCount_
            << "/" << kPassCountLite << ") - refusing dispatch";
        FSR411_THROW(err, oss.str());
    }
#else
    if (imgClass_ == ImgClass::C2160 && activeCount_ != kPassCount2160Full) {
        std::ostringstream oss;
        oss << "fail-closed: 2160 class incomplete (" << activeCount_ << "/"
            << kPassCount2160Full << " proven) - refusing dispatch";
        FSR411_THROW(err, oss.str());
    }
    if (imgClass_ == ImgClass::C4320 && activeCount_ != kPassCount4320Full) {
        std::ostringstream oss;
        oss << "fail-closed: 4320 class incomplete (" << activeCount_ << "/"
            << kPassCount4320Full << " proven) - refusing dispatch";
        FSR411_THROW(err, oss.str());
    }
#endif
    return true;
}

// DRS per-output dispatch geometry: the one shared implementation (see
// provider.h for the measured contract). Neural grids scale with the output
// dimensions via ceil-div; epilogues use the source-grounded tier formula
// (k from the active tensor tier and class maxima, groups = ceil(k/32)).
// Extended to the 4320 class (7680x4320): same neural laws on raw dims (the
// odd-height/division fail-closed behavior is kept); tier maxima become
// per-class (2160: 1920x1080 / 960x540 / 480x270; 4320: 3840x2160 /
// 1920x1080 / 960x540, matching the quality-4320 table tiers 376/188/94).
bool Provider::Drs2160Dispatch(uint32_t pass, uint32_t outW, uint32_t outH,
                               uint32_t* x, uint32_t* y, uint32_t* z) {
    if (!x || !y || !z) return false;
    if (outW == 0 || outH == 0) return false;
    // Above 7680x4320: no class served (fail-closed, mirrors stock AMD).
    if (outW > kMaxUpscale4320W || outH > kMaxUpscale4320H) return false;
    if (pass < 1 || pass > 25) return false;
    // The tensor graph operates on 8-aligned extents even when the output
    // surface is odd-sized (the native sample is 1924x1055 -> 1928x1056).
    const uint32_t aw = (outW + 7u) & ~7u;
    const uint32_t ah = (outH + 7u) & ~7u;
    switch (pass) {
        // Neural group A: 2560x1440 -> 20x720, 3840x2160 -> 30x1080.
        case 2: case 4: case 24:
            *x = (aw + 127u) / 128u; *y = ah / 2u; *z = 1u;
            return true;
        // Neural group B: 10x360 / 15x540.
        case 6: case 8: case 10: case 20: case 22:
            *x = (aw + 255u) / 256u; *y = ah / 4u; *z = 1u;
            return true;
        // Neural group C: 5x180 / 8x270. The fixed-table 16x540 values for
        // P14/P16 are Quality-2160 reference only and are never produced here.
        case 12: case 14: case 16: case 18:
            *x = (aw + 511u) / 512u; *y = ah / 8u; *z = 1u;
            return true;
        default:
            break;
    }
    // Epilogue tiers, source-grounded in the 2160-class epilogue kernel
    // (bench/shaders/candidates/epi411/pass0_post_2160.hlsl: a = maxX+1-x,
    // b = maxY+1-y, c = min(a,5), d = min(b,1), e = x+1, f = e+c, g = y*c,
    // h = f*d, i = f+y, j = i+g, k = j+h, numthreads(32,1,1)): groups =
    // ceil(k/32) with the active tensor tier (x, y) = aligned upscale/(2, 4,
    // 8) and class maxima 1920x1080 / 960x540 / 480x270 for the full / half /
    // quarter tiers. This yields exactly the measured 216/108/55 at
    // 2560x1440 and 188/94/47 at 3840x2160, and generalizes within class
    // (the output-inverse tiers are explained, not extrapolated). A tier
    // that does not divide the output evenly has no proven tensor values
    // (fail-closed).
    // Per-class tier maxima: 2160 class (at or below 3840x2160) uses the
    // measured 1920x1080 / 960x540 / 480x270; the 4320 class doubles each
    // (3840x2160 / 1920x1080 / 960x540), reproducing the quality-4320 table
    // tiers 376/188/94 exactly at 7680x4320.
    const bool is4320 = outW > kMaxUpscale2160W || outH > kMaxUpscale2160H;
    uint32_t mx = 0, my = 0, div = 0;
    switch (pass) {
        case 1: case 3: case 5: case 23: case 25:
            mx = is4320 ? 3840u : 1920u; my = is4320 ? 2160u : 1080u; div = 2u; break;
        case 7: case 9: case 11: case 19: case 21:
            mx = is4320 ? 1920u : 960u; my = is4320 ? 1080u : 540u; div = 4u; break;
        case 13: case 15: case 17:
            mx = is4320 ? 960u : 480u; my = is4320 ? 540u : 270u; div = 8u; break;
        default: return false;
    }
    const uint32_t tx = aw / div, ty = ah / div;
    // In-class outputs keep tx <= mx and ty <= my (bounds checked above), so
    // the maxX+1-tx / maxY+1-ty differences cannot underflow.
    const uint32_t a = mx + 1u - tx;
    const uint32_t b = my + 1u - ty;
    const uint32_t c = a < 5u ? a : 5u;
    const uint32_t d = b < 1u ? b : 1u;
    const uint32_t e = tx + 1u;
    const uint32_t f = e + c;
    const uint32_t g = ty * c;
    const uint32_t h = f * d;
    const uint32_t i = f + ty;
    const uint32_t j = i + g;
    const uint32_t k = j + h;
    *x = (k + 31u) / 32u; *y = 1u; *z = 1u;
    return true;
}

bool Provider::UpDerivedDispatch(uint32_t pass, uint32_t outW, uint32_t outH,
                                 ImgClass cls, uint32_t* x, uint32_t* y, uint32_t* z) {
    if (!x || !y || !z) return false;
    if (outW == 0 || outH == 0) return false;
    if (pass < 1 || pass > 25) return false;
    // 8-aligned working dims (tensor law; the UP-1055 capture proves groups
    // derive from the ALIGNED height: 1055 -> 1056/2=528, /4=264, /8=132).
    const uint32_t aw = (outW + 7u) & ~7u;
    const uint32_t ah = (outH + 7u) & ~7u;
    switch (pass) {
        case 2: case 4: case 24:
            *x = (aw + 127u) / 128u; *y = ah / 2u; *z = 1u;
            return true;
        case 6: case 8: case 10: case 20: case 22:
            *x = (aw + 255u) / 256u; *y = ah / 4u; *z = 1u;
            return true;
        case 12: case 14: case 16: case 18:
            *x = (aw + 511u) / 512u; *y = ah / 8u; *z = 1u;
            return true;
        default: break;
    }
    // Epilogue tier formula (source-grounded kernel constants: a=maxX+1-x,
    // b=maxY+1-y, c=min(a,5), d=min(b,1), e=x+1, f=e+c, g=y*c, h=f*d,
    // i=f+y, j=i+g, k=j+h; groups = ceil(k/32)) with per-class tier maxima.
    // Verified against every measured UP point: 94/47/24 @1920x1055 and
    // 1920x1080, 216/108/55 @2560x1440, 188/94/47 @3840x2160.
    uint32_t mx = 0, my = 0, div = 0;
    switch (cls) {
        case ImgClass::C1080:
            mx = 960u;  my = 540u;  div = 2u; break;
        case ImgClass::C2160:
            mx = 1920u; my = 1080u; div = 2u; break;
        case ImgClass::C4320:
            mx = 3840u; my = 2160u; div = 2u; break;
        default: return false;
    }
    switch (pass) {
        case 7: case 9: case 11: case 19: case 21:
            mx /= 2u; my /= 2u; div = 4u; break;
        case 13: case 15: case 17:
            mx /= 4u; my /= 4u; div = 8u; break;
        default: break;
    }
    if ((aw % div) != 0u || (ah % div) != 0u) return false;
    const uint32_t tx = aw / div, ty = ah / div;
    if (tx > mx || ty > my) return false;
    const uint32_t a = mx + 1u - tx;
    const uint32_t b = my + 1u - ty;
    const uint32_t c = a < 5u ? a : 5u;
    const uint32_t d = b < 1u ? b : 1u;
    const uint32_t e = tx + 1u;
    const uint32_t f = e + c;
    const uint32_t g = ty * c;
    const uint32_t h = f * d;
    const uint32_t i = f + ty;
    const uint32_t j = i + g;
    const uint32_t k = j + h;
    *x = (k + 31u) / 32u; *y = 1u; *z = 1u;
    return true;
}

bool Provider::SetDrsOutputSize(uint32_t w, uint32_t h, std::string* err) {
    if (w == 0 || h == 0) FSR411_THROW(err, "DRS output size must be non-zero");
    if (w > kMaxUpscale4320W || h > kMaxUpscale4320H) {
        std::ostringstream oss;
        oss << "DRS output " << w << "x" << h
            << " above 7680x4320 refused (fail-closed, mirrors stock AMD)";
        FSR411_THROW(err, oss.str());
    }
    drsOutW_ = w; drsOutH_ = h;
    return true;
}

bool Provider::SetLiteOutputSize(uint32_t w, uint32_t h, std::string* err) {
    if (w == 0 || h == 0) FSR411_THROW(err, "Lite output size must be non-zero");
    if (w > kMaxUpscale4320W || h > kMaxUpscale4320H)
        FSR411_THROW(err, "Lite output above 7680x4320 refused");
    liteOutW_ = w; liteOutH_ = h;
    return true;
}

bool Provider::PatchLiteTensorCb(std::string* err) {
#if FSR411_LITE_1080
    if (liteOutW_ == 0 || liteOutH_ == 0) return true;
    const uint32_t aw = (liteOutW_ + 7u) & ~7u;
    const uint32_t ah = (liteOutH_ + 7u) & ~7u;
    if (aw == liteTensorW_ && ah == liteTensorH_) return true;
    static const uint32_t kTierDiv[17] = {2,1,2,2,4,4,4,8,8,8,4,4,2,2,1,1,1};
    void* p = nullptr; D3D12_RANGE r{0, 0};
    if (FAILED(tensorCb_->Map(0, &r, &p))) FSR411_THROW(err, "map Lite tensor CBV");
    uint32_t* u = (uint32_t*)p;
    for (int s = 0; s < 128; ++s) u[s] = 0;
    for (int s = 0; s < 17; ++s) {
        u[s * 4 + 0] = aw / kTierDiv[s];
        u[s * 4 + 1] = ah / kTierDiv[s];
        u[s * 4 + 2] = 0; u[s * 4 + 3] = 0;
    }
    tensorCb_->Unmap(0, nullptr);
    liteTensorW_ = aw;
    liteTensorH_ = ah;
#else
    (void)err;
#endif
    return true;
}

bool Provider::ResolveDispatch(int passNum, const struct fsr411_pass_entry& e,
                               uint32_t dx[3], std::string* err) {
#if FSR411_LITE_1080
    // Lite dynamic sub-class dispatch: scales PRE, pass1..3, epilogues, and
    // POST directly to the active output size (e.g. 720p runs 44% of 1080p
    // workgroups, 1055p skips idle bottom rows, 1440p runs 44% of 4K).
    // At full class dimensions (1920x1080 / 3840x2160 / 7680x4320) every pass
    // reproduces the manifest grid identically.
    const uint32_t outW = liteOutW_ ? liteOutW_ : (isUltraPerformance_ ? upOutW_ : (isDrs_ ? drsOutW_ : 0u));
    const uint32_t outH = liteOutH_ ? liteOutH_ : (isUltraPerformance_ ? upOutH_ : (isDrs_ ? drsOutH_ : 0u));
    if (outW > 0u && outH > 0u) {
        const uint32_t scale = (imgClass_ == ImgClass::C4320) ? 4u : (imgClass_ == ImgClass::C2160) ? 2u : 1u;
        const uint32_t aw = (outW + 7u) & ~7u;
        const uint32_t ah = (outH + 7u) & ~7u;
        const uint32_t workW = aw / 2u;
        const uint32_t workH = ah / 2u;
        const uint32_t halfW = aw / 4u;
        const uint32_t halfH = ah / 4u;
        auto epiGroups = [](uint32_t mx, uint32_t my, uint32_t tx, uint32_t ty, uint32_t extra) -> uint32_t {
            const uint32_t a = mx + 1u - tx;
            const uint32_t b = my + 1u - ty;
            const uint32_t c = a < 5u ? a : 5u;
            const uint32_t d = b < 1u ? b : 1u;
            const uint32_t f = (tx + 1u) + c;
            const uint32_t k = f + ty + ty * c + f * d + extra;
            return (k + 31u) / 32u;
        };
#if FSR411_VEGA_FAST
        switch (passNum) {
            case 0:
                dx[0] = (outW + 15u) / 16u; dx[1] = (outH + 15u) / 16u; dx[2] = 1u;
                return true;
            case 1:
                dx[0] = epiGroups(960u * scale, 540u * scale, workW, workH, 1u); dx[1] = 1u; dx[2] = 1u;
                return true;
            case 2:
                dx[0] = (workW + 63u) / 64u; dx[1] = (workH + 7u) / 8u; dx[2] = 1u;
                return true;
            case 3:
            case 5:
                dx[0] = epiGroups(480u * scale, 270u * scale, halfW, halfH, 0u); dx[1] = 1u; dx[2] = 1u;
                return true;
            case 4:
            case 6:
                dx[0] = (halfW + 15u) / 16u; dx[1] = (halfH + 7u) / 8u; dx[2] = 1u;
                return true;
            case 7:
                dx[0] = (halfW + 31u) / 32u; dx[1] = (halfH + 3u) / 4u; dx[2] = 1u;
                return true;
            case 8:
                dx[0] = epiGroups(960u * scale, 540u * scale, workW, workH, 0u); dx[1] = 1u; dx[2] = 1u;
                return true;
            case 25:
                dx[0] = ((outW / 2u) + 31u) / 32u; dx[1] = ((outH / 2u) + 7u) / 8u; dx[2] = 1u;
                return true;
            case 26:
                dx[0] = (outW + 31u) / 32u; dx[1] = (outH + 31u) / 32u; dx[2] = 1u;
                return true;
            default:
                break;
        }
#else
        switch (passNum) {
            case 0:
                dx[0] = (outW + 15u) / 16u; dx[1] = (outH + 15u) / 16u; dx[2] = 1u;
                return true;
            case 1:
                dx[0] = epiGroups(960u * scale, 540u * scale, workW, workH, 1u); dx[1] = 1u; dx[2] = 1u;
                return true;
            case 2:
                dx[0] = (workW + 31u) / 32u; dx[1] = (workH + 3u) / 4u; dx[2] = 1u;
                return true;
            case 3:
            case 5:
                dx[0] = epiGroups(480u * scale, 270u * scale, halfW, halfH, 0u); dx[1] = 1u; dx[2] = 1u;
                return true;
            case 4:
            case 6:
                dx[0] = (halfW + 31u) / 32u; dx[1] = (halfH + 1u) / 2u; dx[2] = 1u;
                return true;
            case 7:
                dx[0] = epiGroups(960u * scale, 540u * scale, workW, workH, 0u); dx[1] = 1u; dx[2] = 1u;
                return true;
            case 26:
                dx[0] = (outW + 31u) / 32u; dx[1] = (outH + 31u) / 32u; dx[2] = 1u;
                return true;
            default:
                break;
        }
#endif
    }
    dx[0] = e.dispatch[0]; dx[1] = e.dispatch[1]; dx[2] = e.dispatch[2];
    return true;
#endif
    // Universal-res UP derives grids from the latched output (proven laws;
    // PRE = ceil(out/16), POST = ceil(out/32) match the frame path's own
    // texture-derived values). The per-class payload tables keep their pinned
    // dims as reference, but every numbered pass dispatches derived values.
    if (isUltraPerformance_) {
        if (upOutW_ == 0 || upOutH_ == 0)
            FSR411_THROW(err, "UP dispatch without an output size (Init default lost; fail-closed)");
        if (passNum == 0) {
            dx[0] = (upOutW_ + 15u) / 16u; dx[1] = (upOutH_ + 15u) / 16u; dx[2] = 1u;
            return true;
        }
        if (passNum == 26) {
            dx[0] = (upOutW_ + 31u) / 32u; dx[1] = (upOutH_ + 31u) / 32u; dx[2] = 1u;
            return true;
        }
        uint32_t x = 0, y = 0, z = 0;
        if (!UpDerivedDispatch((uint32_t)passNum, upOutW_, upOutH_, imgClass_, &x, &y, &z)) {
            std::ostringstream oss;
            oss << "UP frame blocked at " << e.pix_pass << " for output "
                << upOutW_ << "x" << upOutH_
                << " (no proven per-output dispatch rule; fail-closed)";
            FSR411_THROW(err, oss.str());
        }
        dx[0] = x; dx[1] = y; dx[2] = z;
        return true;
    }
    // Only the 2160-class DRS path derives grids; every other combination
    // dispatches verbatim table values (existing behavior, bit-identical).
    if (!(isDrs_ && imgClass_ == ImgClass::C2160)) {
        dx[0] = e.dispatch[0]; dx[1] = e.dispatch[1]; dx[2] = e.dispatch[2];
        return true;
    }
    if (drsOutW_ == 0 || drsOutH_ == 0)
        FSR411_THROW(err, "DRS-2160 dispatch without an output size (Init default lost; fail-closed)");
    // PRE/POST follow the proven output rule (PIX measured: PRE = ceil(up/16),
    // POST = ceil(up/32)); the frame path records the same values directly.
    if (passNum == 0) {
        dx[0] = (drsOutW_ + 15u) / 16u; dx[1] = (drsOutH_ + 15u) / 16u; dx[2] = 1u;
        return true;
    }
    if (passNum == 26) {
        dx[0] = (drsOutW_ + 31u) / 32u; dx[1] = (drsOutH_ + 31u) / 32u; dx[2] = 1u;
        return true;
    }
    uint32_t x = 0, y = 0, z = 0;
    if (!Drs2160Dispatch((uint32_t)passNum, drsOutW_, drsOutH_, &x, &y, &z)) {
        std::ostringstream oss;
        oss << "DRS-2160 frame blocked at " << e.pix_pass << " for output "
            << drsOutW_ << "x" << drsOutH_
            << " (no proven per-output dispatch rule; fail-closed)";
        FSR411_THROW(err, oss.str());
    }
    dx[0] = x; dx[1] = y; dx[2] = z;
    return true;
}

// DRS-2160 tensor-CBV staging: rewrites the 17 live uint4s from the latched
// output size. Slot map decoded from the DynamicRingBuffer tensor bytes
// (full {1,14,15,16} = upscale; half {0,2,3,12,13} = upscale/2; quarter
// {4,5,6,10,11} = upscale/4; eighth {7,8,9} = upscale/8); z/w are 0 in
// every captured slice (identical across the class embeddings), so slots are
// written whole from the graph's 8-aligned output extent.
bool Provider::PatchDrsTensorCb(std::string* err) {
    // Only the 2160/4320-class DRS paths re-derive the tensor CB (same
    // 17-slot divisor map at both classes); every other path keeps its
    // staged bytes (existing behavior, bit-identical).
    if (!(isDrs_ && (imgClass_ == ImgClass::C2160 || imgClass_ == ImgClass::C4320))) return true;
    if (drsOutW_ == 0 || drsOutH_ == 0)
        FSR411_THROW(err, "DRS tensor stage without an output size (Init default lost; fail-closed)");
    const uint32_t aw = (drsOutW_ + 7u) & ~7u;
    const uint32_t ah = (drsOutH_ + 7u) & ~7u;
    static const uint32_t kTierDiv[17] = {2,1,2,2,4,4,4,8,8,8,4,4,2,2,1,1,1};
    void* p = nullptr; D3D12_RANGE r{0, 0};
    if (FAILED(tensorCb_->Map(0, &r, &p))) FSR411_THROW(err, "map tensor CBV");
    uint32_t* u = (uint32_t*)p;
    for (int s = 0; s < 128; ++s) u[s] = 0;  // whole 512 B, like SetTensorCbBytes
    for (int s = 0; s < 17; ++s) {
        u[s * 4 + 0] = aw / kTierDiv[s];
        u[s * 4 + 1] = ah / kTierDiv[s];
        u[s * 4 + 2] = 0; u[s * 4 + 3] = 0;
    }
    tensorCb_->Unmap(0, nullptr);
    return true;
}

void Provider::BindRoot(ID3D12GraphicsCommandList* cl, RootSig root) {
    // Frame path: the ring's middle-pass heap carries the active weight-table
    // slot (12 raw UAV scratch + 19 raw SRV weight table); fixture path (P3
    // selftest) keeps the static common heap_ bound to slot 0.
    ID3D12DescriptorHeap* heap = activeMidHeap_ ? activeMidHeap_ : heap_;
    ID3D12DescriptorHeap* heaps[] = {heap};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE hGpu = heap->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE hSrv = hGpu; hSrv.ptr += (SIZE_T)descriptorSize_ * 12;
    D3D12_GPU_VIRTUAL_ADDRESS cbv = tensorCb_->GetGPUVirtualAddress();
    switch (root) {
        // NOTE: the P2 RecordFrame loop is record-only (selftest); real frames
        // use RecordPre/RecordPost/RecordFrameDispatch (correct CBVs + order).
        case RootSig::Pre:  // 26176: UAV(0) + SRV(1) + root CBV b1(2, live ring or preCbv1_)
            cl->SetComputeRootSignature(rootPre_);
            cl->SetComputeRootDescriptorTable(0, hGpu);
            cl->SetComputeRootDescriptorTable(1, hSrv);
            if (activePreCbv_) cl->SetComputeRootConstantBufferView(2, activePreCbv_->GetGPUVirtualAddress());
            else if (preCbv1_) cl->SetComputeRootConstantBufferView(2, preCbv1_->GetGPUVirtualAddress());
            break;
        case RootSig::Post:  // 26065: UAV(0) + SRV(1) + root CBV b1(2, live ring or postCbv1_)
            cl->SetComputeRootSignature(rootPost_);
            cl->SetComputeRootDescriptorTable(0, hGpu);
            cl->SetComputeRootDescriptorTable(1, hSrv);
            if (activePostCbv_) cl->SetComputeRootConstantBufferView(2, activePostCbv_->GetGPUVirtualAddress());
            else if (postCbv1_) cl->SetComputeRootConstantBufferView(2, postCbv1_->GetGPUVirtualAddress());
            break;
        case RootSig::Epi:   // 26033: UAV table(0) + root CBV b0(1)
            cl->SetComputeRootSignature(rootEpi_);
            cl->SetComputeRootDescriptorTable(0, hGpu);
            cl->SetComputeRootConstantBufferView(1, cbv);
            break;
        case RootSig::NoCbv: // 26044: UAV table(0) + SRV table(1)
            cl->SetComputeRootSignature(rootNoCbv_);
            cl->SetComputeRootDescriptorTable(0, hGpu);
            cl->SetComputeRootDescriptorTable(1, hSrv);
            break;
        case RootSig::Compute:  // 26039: UAV table(0) + SRV table(1) + root CBV b0(2)
            cl->SetComputeRootSignature(rootCompute_);
            cl->SetComputeRootDescriptorTable(0, hGpu);
            cl->SetComputeRootDescriptorTable(1, hSrv);
            cl->SetComputeRootConstantBufferView(2, cbv);
            break;
    }
}

bool Provider::RecordOneMiddlePass(ID3D12GraphicsCommandList* cl, int passNum,
                                   std::vector<PassReport>* reports, std::string* err) {
    for (int i = 0; i < activeCount_; ++i) {
        const struct fsr411_pass_entry& e = activeTable_[i];
        int num = 0;
        if (sscanf(e.pix_pass, "FFX_FSR4_PASS_%d", &num) != 1) continue;
        if (num != passNum) continue;
        PassReport rep;
        rep.pix_pass = e.pix_pass;
        rep.role = e.role;
        rep.classification = (PassClass)e.classification;
        rep.pso_created = psos_[i] != nullptr;
        rep.dispatched = false;
        if (rep.classification == PassClass::Unvalidated && !cfg_.allow_unvalidated) {
            rep.note = "BLOCKED (UNVALIDATED_411, fail-closed)";
            if (reports) reports->push_back(rep);
            FSR411_THROW(err, "fail-closed: " + rep.pix_pass + " is UNVALIDATED_411");
        }
        if (!psos_[i]) {
            if (reports) reports->push_back(rep);
            FSR411_THROW(err, "no PSO for " + rep.pix_pass);
        }
        BindRoot(cl, (RootSig)e.root);
#if FSR411_LITE_1080 && FSR411_CHECKER
        // V5 checkerboard mode 3: tiled passes run on the active 50% tiles
        // only. vega_fast: 2/4/6/7 = pass1/pass2/pass3a/pass3b; generic /
        // fp32-exact: 2/4/6 = pass1/pass2/pass3 (pass 7 is the full-screen
        // pass3_post epilogue).
        int checkerIdx = -1;
        if (checkerActive_) {
            if (passNum == 2) checkerIdx = 0;
            else if (passNum == 4) checkerIdx = 1;
            else if (passNum == 6) checkerIdx = 2;
#if FSR411_VEGA_FAST
            else if (passNum == 7) checkerIdx = 3;
#endif
        }
        cl->SetPipelineState(checkerIdx >= 0 ? checkerPSO_[checkerIdx][checkerParity_ & 1u]
                                             : psos_[i]);
        TsMark(cl);
        {
            uint32_t dx[3] = {0, 0, 0};
            if (checkerIdx >= 0) {
                if (!CheckerTileDispatch(passNum, liteOutW_, liteOutH_, dx) ||
                    !dx[0])
                    FSR411_THROW(err, "checker middle dispatch unresolved");
            } else if (!ResolveDispatch(passNum, e, dx, err)) return false;
            cl->Dispatch(dx[0], dx[1], dx[2]);
        }
#else
        cl->SetPipelineState(psos_[i]);
        TsMark(cl);
        {
            uint32_t dx[3] = {0, 0, 0};
            if (!ResolveDispatch(passNum, e, dx, err)) return false;
            cl->Dispatch(dx[0], dx[1], dx[2]);
        }
#endif
        TsMark(cl);
        rep.dispatched = true;
        if (reports) reports->push_back(rep);
        UAVBarrier(cl, scratch_);
        if (dbgStageCopy_ && passNum >= 1 && passNum <= 8) {
            if (!RecordStageCopy(cl, passNum, err)) return false;
        }
        return true;
    }
    FSR411_THROW(err, "pass not in table");
}

bool Provider::RecordMiddlePasses(ID3D12GraphicsCommandList* cl, std::vector<PassReport>* reports, std::string* err) {
    if (!CheckClassComplete(err)) return false;
    // DRS-2160 stages the per-output tensor CB before the middles bind it
    // (no-op on every other path).
    if (!PatchDrsTensorCb(err)) return false;
#if FSR411_LITE_1080
    if (!PatchLiteTensorCb(err)) return false;
#endif
    // Numeric middle passes in dispatch order (common raw heap).
#if FSR411_LITE_1080
#if FSR411_VEGA_FAST
    for (int num = 1; num <= 8; ++num) {
#else
    for (int num = 1; num <= 7; ++num) {
#endif
        if (!RecordOneMiddlePass(cl, num, reports, err)) return false;
    }
#else
    for (int num = 1; num <= 25; ++num) {
        if (!RecordOneMiddlePass(cl, num, reports, err)) return false;
    }
#endif
    return true;
}

bool Provider::RecordFrame(ID3D12GraphicsCommandList* cl, bool skip_unvalidated,
                           std::vector<PassReport>* reports, std::string* err) {
    if (!CheckClassComplete(err)) return false;
    // DRS-2160 stages the per-output tensor CB before the middles bind it
    // (no-op on every other path).
    if (!PatchDrsTensorCb(err)) return false;
#if FSR411_LITE_1080
    if (!PatchLiteTensorCb(err)) return false;
#endif
    for (int i = 0; i < activeCount_; ++i) {
        const struct fsr411_pass_entry& e = activeTable_[i];
        PassReport rep;
        rep.pix_pass = e.pix_pass;
        rep.role = e.role;
        rep.classification = (PassClass)e.classification;
        rep.pso_created = psos_[i] != nullptr;
        rep.dispatched = false;
        if (rep.classification == PassClass::Unvalidated && !cfg_.allow_unvalidated) {
            rep.note = skip_unvalidated ? "skipped (UNVALIDATED_411, fail-closed)"
                                        : "BLOCKED (UNVALIDATED_411, fail-closed)";
            if (reports) reports->push_back(rep);
            if (!skip_unvalidated) FSR411_THROW(err, "fail-closed: " + rep.pix_pass + " is UNVALIDATED_411");
            continue;
        }
        if (!psos_[i]) {
            if (reports) reports->push_back(rep);
            FSR411_THROW(err, "no PSO for " + rep.pix_pass);
        }
        BindRoot(cl, (RootSig)e.root);
        {
            // DRS-2160 derives every numbered pass from the latched output
            // size; unnumbered rows (AE) keep verbatim table values.
            int num = -1;
            uint32_t dx[3] = {e.dispatch[0], e.dispatch[1], e.dispatch[2]};
            if (sscanf(e.pix_pass, "FFX_FSR4_PASS_%d", &num) == 1) {
                if (!ResolveDispatch(num, e, dx, err)) return false;
            }
            cl->Dispatch(dx[0], dx[1], dx[2]);
        }
        rep.dispatched = true;
        if (reports) reports->push_back(rep);
        // P3 NOTE: barrier placement refinement - measured PIX CL26019 shows a
        // UAV barrier after PRE and between dependent passes; the POST chain has
        // zero internal barriers. A conservative per-pass UAV barrier on the
        // scratch arena is correctness-first for the skeleton.
        UAVBarrier(cl, scratch_);
    }
    return true;
}

}  // namespace fsr411
