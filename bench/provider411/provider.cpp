// 4.1.1 FFX-compatible provider implementation.
//
// Root signatures, resources and bindings are ported from the replay
// harness's m411 mode, itself validated against capture contracts (object
// ids in comments). See provider.h and docs/PROVIDER_411_INTEGRATION.md.
#include "provider.h"
#include "pass_table.h"

#include <d3d12.h>
#include <dxgi.h>
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

#include <wrl/client.h>
#include <cstring>
#include <cstdio>
#include <sstream>

#define FSR411_THROW(err, msg) do { if (err) *err = (msg); return false; } while (0)

namespace fsr411 {
namespace {

using ComBlob = Microsoft::WRL::ComPtr<ID3DBlob>;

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
    // ---- 26065 (post): UAV12 + SRV18 + root CBV b1 ----
    {
        D3D12_DESCRIPTOR_RANGE rUav = {}; rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rUav.NumDescriptors = 12;
        rUav.BaseShaderRegister = 0; rUav.RegisterSpace = 0; rUav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_DESCRIPTOR_RANGE rSrv = {}; rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rSrv.NumDescriptors = 18;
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
    // Scratch arena: DEFAULT heap UAV (planes at 0 / 8,342,464, stride 15,392).
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = kScratchSize; rd.Height = 1; rd.DepthOrArraySize = 1;
    rd.MipLevels = 1; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    HRESULT hr = device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&scratch_));
    if (FAILED(hr)) FSR411_THROW(err, "create scratch arena 20880256");
    // t18 initializer buffer (SRV-raw; content copied from upload at frame setup).
    rd.Width = kInitializerSize; rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    hr = device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&initializer_));
    if (FAILED(hr)) FSR411_THROW(err, "create t18 initializer 131072");
    // CsTensorSizes CBV: 512 B upload heap, 272 B live (17 x uint4).
    D3D12_HEAP_PROPERTIES up = {}; up.Type = D3D12_HEAP_TYPE_UPLOAD;
    rd.Width = kTensorCbSize; rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    hr = device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&tensorCb_));
    if (FAILED(hr)) FSR411_THROW(err, "create tensor CBV 512");
    {
        void* p = nullptr; D3D12_RANGE r{0, 0};
        if (FAILED(tensorCb_->Map(0, &r, &p))) FSR411_THROW(err, "map tensor CBV");
        memset(p, 0, (size_t)kTensorCbSize);
        uint32_t* u = (uint32_t*)p;
        for (int sslot = 0; sslot < 17; ++sslot) {
            u[sslot * 4 + 0] = 960; u[sslot * 4 + 1] = 540; u[sslot * 4 + 2] = 16; u[sslot * 4 + 3] = 1;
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
    uav.Buffer.NumElements = (UINT)(kScratchSize / 4);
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

bool Provider::CreatePassPSOs(std::string* err, std::vector<PassReport>* reports) {
    psoTotal_ = (uint32_t)fsr411_pass_count;
    psos_.assign(psoTotal_, nullptr);
    classes_.assign(psoTotal_, PassClass::Unvalidated);
    for (int i = 0; i < fsr411_pass_count; ++i) {
        const fsr411_pass_entry& e = fsr411_pass_table[i];
        PassReport rep;
        rep.pix_pass = e.pix_pass;
        rep.role = e.role;
        rep.classification = (PassClass)e.classification;
        classes_[i] = rep.classification;
        ID3D12RootSignature* rs = nullptr;
        switch (e.root) {
            case FSR411_ROOT_PRE: rs = rootPre_; break;
            case FSR411_ROOT_EPI: rs = rootEpi_; break;
            case FSR411_ROOT_COMPUTE: rs = rootCompute_; break;
            case FSR411_ROOT_NOCBV: rs = rootNoCbv_; break;
            case FSR411_ROOT_POST: rs = rootPost_; break;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
        psd.pRootSignature = rs;
        psd.CS.pShaderBytecode = e.dxbc;
        psd.CS.BytecodeLength = e.dxbc_size;
        psd.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
        // Placeholder blobs (no container captured) are not valid DXBC; report
        // and continue - the fail-closed dispatch gate blocks them regardless.
        const bool isDxbc = e.dxbc_size > 4 && e.dxbc[0] == 'D' && e.dxbc[1] == 'X' &&
                            e.dxbc[2] == 'B' && e.dxbc[3] == 'C';
        if (!isDxbc) {
            rep.note = "no blob (placeholder) - blocked by fail-closed gate";
            if (reports) reports->push_back(rep);
            continue;
        }
        HRESULT hr = device_->CreateComputePipelineState(&psd, IID_PPV_ARGS(&psos_[i]));
        rep.pso_created = SUCCEEDED(hr);
        rep.dispatched = false;
        if (FAILED(hr)) {
            std::ostringstream oss;
            oss << "PSO create failed HR=0x" << std::hex << (unsigned)hr << " for " << e.pix_pass;
            rep.note = oss.str();
            if (reports) reports->push_back(rep);
            FSR411_THROW(err, rep.note);
        }
        ++psoCreated_;
        if (reports) reports->push_back(rep);
    }
    return true;
}

int Provider::FindPassIndex(const char* pix_pass) const {
    for (int i = 0; i < fsr411_pass_count; ++i)
        if (strcmp(fsr411_pass_table[i].pix_pass, pix_pass) == 0) return i;
    return -1;
}

void Provider::BindRoot(ID3D12GraphicsCommandList* cl, RootSig root) {
    ID3D12DescriptorHeap* heaps[] = {heap_};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE hGpu = heap_->GetGPUDescriptorHandleForHeapStart();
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
    for (int i = 0; i < fsr411_pass_count; ++i) {
        const fsr411_pass_entry& e = fsr411_pass_table[i];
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
        cl->SetPipelineState(psos_[i]);
        TsMark(cl);
        cl->Dispatch(e.dispatch[0], e.dispatch[1], e.dispatch[2]);
        TsMark(cl);
        rep.dispatched = true;
        if (reports) reports->push_back(rep);
        UAVBarrier(cl, scratch_);
        return true;
    }
    FSR411_THROW(err, "pass not in table");
}

bool Provider::RecordMiddlePasses(ID3D12GraphicsCommandList* cl, std::vector<PassReport>* reports, std::string* err) {
    // Numeric middle passes PASS_1..PASS_25 in dispatch order (common raw heap).
    for (int num = 1; num <= 25; ++num) {
        if (!RecordOneMiddlePass(cl, num, reports, err)) return false;
    }
    return true;
}

bool Provider::RecordFrame(ID3D12GraphicsCommandList* cl, bool skip_unvalidated,
                           std::vector<PassReport>* reports, std::string* err) {
    for (int i = 0; i < fsr411_pass_count; ++i) {
        const fsr411_pass_entry& e = fsr411_pass_table[i];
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
        cl->Dispatch(e.dispatch[0], e.dispatch[1], e.dispatch[2]);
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
