// 4.1.1 provider skeleton - P3: typed PRE/POST resources + readbacks.
//
// Faithful port of the proven fsr4bench m411 PRE/POST resource recipes
// (bench/src/benchmark.cpp CreateM411PreResources/CreateM411PostResources),
// which produced the EXACT_411_REPLAY verdicts on the captured fixtures.
#include "provider.h"

#include <d3d12.h>
#include <dxgi.h>
#include <cstring>
#include "com_ptr.h"
#include <fstream>
#include <sstream>
#include <iostream>

#define FSR411_THROW(err, msg) do { if (err) *err = (msg); return false; } while (0)

namespace fsr411 {
namespace {

std::vector<uint8_t> LoadFileBytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void Transition(ID3D12GraphicsCommandList* cl, ID3D12Resource* res,
                D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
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

}  // namespace

bool Provider::SetQueue(ID3D12CommandQueue* queue, std::string* err) {
    queue_ = queue;
    if (!queue_) FSR411_THROW(err, "null queue");
    if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_))))
        FSR411_THROW(err, "create chain allocator");
    if (FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_, nullptr, IID_PPV_ARGS(&immList_))))
        FSR411_THROW(err, "create chain command list");
    immList_->Close();
    immOpen_ = false;
    if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_))))
        FSR411_THROW(err, "create chain fence");
    fenceEvent_ = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent_) FSR411_THROW(err, "create fence event");
    return true;
}

bool Provider::ExecuteAndWait(std::string* err) {
    if (!queue_ || !immList_ || !alloc_ || !fence_) FSR411_THROW(err, "SetQueue not called");
    if (!immOpen_) FSR411_THROW(err, "ExecuteAndWait with no open list");
    HRESULT hc = immList_->Close();
    if (FAILED(hc)) FSR411_THROW(err, "imm Close failed");
    immOpen_ = false;
    ID3D12CommandList* lists[] = {immList_};
    queue_->ExecuteCommandLists(1, lists);
    const uint64_t v = ++fenceValue_;
    queue_->Signal(fence_, v);
    if (fence_->GetCompletedValue() < v) {
        fence_->SetEventOnCompletion(v, fenceEvent_);
        WaitForSingleObject(fenceEvent_, 60000);
    }
    // List stays closed; the next imm_begin owns allocator + list reset.
    return true;
}

bool Provider::UploadBuffer(ID3D12Resource* dst, const uint8_t* data, size_t n,
                            D3D12_RESOURCE_STATES beforeState, D3D12_RESOURCE_STATES afterState,
                            std::string* err) {
    D3D12_RESOURCE_DESC d = dst->GetDesc();
    const uint64_t size = d.Width;
    if (n != size) FSR411_THROW(err, "upload size mismatch");
    D3D12_HEAP_PROPERTIES up = {}; up.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC rd = d;
    rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    ComPtr<ID3D12Resource> upload;
    if (FAILED(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload))))
        FSR411_THROW(err, "create upload buffer");
    void* p = nullptr; D3D12_RANGE r{0, 0};
    if (FAILED(upload->Map(0, &r, &p))) FSR411_THROW(err, "map upload buffer");
    memcpy(p, data, n);
    upload->Unmap(0, nullptr);
    // Buffers are really created COMMON; track the true before-state.
    D3D12_RESOURCE_STATES realBefore = beforeState;
    D3D12_RESOURCE_STATES* tracked = nullptr;
    if (dst == scratch_) { realBefore = scratchState_; tracked = &scratchState_; }
    if (dst == initializer_) { realBefore = initializerState_; tracked = &initializerState_; }
    if (!imm_begin(err)) return false;
    if (realBefore != D3D12_RESOURCE_STATE_COPY_DEST)
        Transition(immList_, dst, realBefore, D3D12_RESOURCE_STATE_COPY_DEST);
    immList_->CopyBufferRegion(dst, 0, upload.Get(), 0, n);
    if (afterState != D3D12_RESOURCE_STATE_COPY_DEST)
        Transition(immList_, dst, D3D12_RESOURCE_STATE_COPY_DEST, afterState);
    if (tracked) *tracked = afterState;
    return ExecuteAndWait(err);
}

bool Provider::UploadTexture2D(ID3D12Resource* tex, DXGI_FORMAT fmt, uint32_t w, uint32_t h,
                               const uint8_t* data, size_t n, D3D12_RESOURCE_STATES finalState,
                               bool isUav, std::string* err) {
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = fmt; d.SampleDesc.Count = 1;
    if (isUav) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {};
    UINT64 total = 0; UINT nrow = 0;
    device_->GetCopyableFootprints(&d, 0, 1, 0, &fp, &nrow, nullptr, &total);
    const UINT bpp = (UINT)(n / ((size_t)w * h));
    D3D12_HEAP_PROPERTIES up = {}; up.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = total;
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> upload;
    if (FAILED(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload))))
        FSR411_THROW(err, "create tex upload");
    void* p = nullptr; D3D12_RANGE r{0, 0};
    if (FAILED(upload->Map(0, &r, &p))) FSR411_THROW(err, "map tex upload");
    for (UINT row = 0; row < h; ++row)
        memcpy((uint8_t*)p + fp.Footprint.RowPitch * (size_t)row,
               data + (size_t)row * w * bpp, (size_t)w * bpp);
    upload->Unmap(0, nullptr);
    if (!imm_begin(err)) return false;
    if (isUav)
        Transition(immList_, tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION src;
    src.pResource = upload.Get(); src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; src.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION dst;
    dst.pResource = tex; dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dst.SubresourceIndex = 0;
    immList_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Transition(immList_, tex, D3D12_RESOURCE_STATE_COPY_DEST, finalState);
    return ExecuteAndWait(err);
}

bool Provider::CreatePreResources(const std::string& inputsDir, std::string* err) {
    // PRE 4.1.1 typed ABI (capture metadata + PRE DXIL reflection):
    //   t0 History 1920x1080 RGBA16F, t1 velocity 1280x720 RG16F,
    //   t2 depth 1280x720 R32F, t3 input 1280x720 R11G11B10F,
    //   t4 Recurrent 1920x1080 RGBA8_UNORM, t17 autoexposure 2x1 R32F,
    //   u3 HistoryReprojected 1920x1080 RGBA16F typed UAV,
    //   cbv1 = whole 35584 B export (DXIL reads regs 0-5 only).
    auto load = [&](const char* name) { return LoadFileBytes(inputsDir + "/" + name); };
    struct TexSpec { DXGI_FORMAT fmt; UINT w, h; const char* file; };
    // 2160 class geometry is exactly 2x per axis (render 2560x1440, output
    // 3840x2160), 4320 is 4x (render 5120x2880, output 7680x4320);
    // exposure stays 2x1.
    const UINT k2 = (imgClass_ == ImgClass::C4320) ? 4 : (imgClass_ == ImgClass::C2160) ? 2 : 1;
    auto spec = [k2](int slot) -> TexSpec {
        switch (slot) {
            case 0:  return { DXGI_FORMAT_R16G16B16A16_FLOAT, 1920 * k2, 1080 * k2, "t0.bin" };
            case 1:  return { DXGI_FORMAT_R16G16_FLOAT,       1280 * k2,  720 * k2, "t1.bin" };
            case 2:  return { DXGI_FORMAT_R32_FLOAT,          1280 * k2,  720 * k2, "t2.bin" };
            case 3:  return { DXGI_FORMAT_R11G11B10_FLOAT,    1280 * k2,  720 * k2, "t3.bin" };
            case 4:  return { DXGI_FORMAT_R8G8B8A8_UNORM,     1920 * k2, 1080 * k2, "t4.bin" };
            case 17: return { DXGI_FORMAT_R32_FLOAT,             2,    1, "t17.bin" };
            default: return { DXGI_FORMAT_UNKNOWN,               0,    0, nullptr };
        }
    };
    for (int i = 0; i < 19; ++i) {
        TexSpec ts = spec(i);
        if (ts.file) {
            auto bytes = load(ts.file);
            if (bytes.empty()) FSR411_THROW(err, std::string("missing PRE fixture ") + ts.file);
            D3D12_RESOURCE_DESC d = {};
            d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            d.Width = ts.w; d.Height = ts.h; d.DepthOrArraySize = 1; d.MipLevels = 1;
            d.Format = ts.fmt; d.SampleDesc.Count = 1;
            D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            ComPtr<ID3D12Resource> tex;
            if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tex))))
                FSR411_THROW(err, std::string("create PRE tex ") + ts.file);
            preSrv_[i] = tex.Detach();
        } else {
            preSrv_[i] = initializer_;  // t18 raw BAB alias
        }
    }
    // u3 typed UAV (preloaded with u3_before by the chain runner)
    {
        D3D12_RESOURCE_DESC d = {};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = 1920 * k2; d.Height = 1080 * k2; d.DepthOrArraySize = 1; d.MipLevels = 1;
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; d.SampleDesc.Count = 1;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        ComPtr<ID3D12Resource> tex;
        if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&tex))))
            FSR411_THROW(err, "create PRE u3 UAV");
        preUav_[3] = tex.Detach();
    }
    for (int i = 0; i < 12; ++i) if (i != 3) preUav_[i] = scratch_;
    {
        auto bytes = load("cbv1.bin");
        if (bytes.size() != 35584) FSR411_THROW(err, "PRE cbv1.bin must be 35584 B");
        D3D12_HEAP_PROPERTIES up = {}; up.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes.size(); rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> cbv;
        if (FAILED(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cbv))))
            FSR411_THROW(err, "create PRE cbv1");
        void* p = nullptr; D3D12_RANGE r{0, 0};
        cbv->Map(0, &r, &p); memcpy(p, bytes.data(), bytes.size()); cbv->Unmap(0, nullptr);
        preCbv1_ = cbv.Detach();
    }
    // Heap 31 with real typed bindings
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.NumDescriptors = 31; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&preHeap_))))
        FSR411_THROW(err, "create PRE heap 31");
    D3D12_CPU_DESCRIPTOR_HANDLE h = preHeap_->GetCPUDescriptorHandleForHeapStart();
    for (int i = 0; i < 12; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc = {};
        if (i == 3) {
            uavDesc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            uavDesc.Texture2D.MipSlice = 0;
            device_->CreateUnorderedAccessView(preUav_[3], nullptr, &uavDesc, hi);
        } else {
            uavDesc.Format = DXGI_FORMAT_R32_TYPELESS; uavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            uavDesc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            uavDesc.Buffer.NumElements = (UINT)(preUav_[i]->GetDesc().Width / 4);
            device_->CreateUnorderedAccessView(preUav_[i], nullptr, &uavDesc, hi);
        }
    }
    for (int i = 0; i < 19; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
        TexSpec ts = spec(i);
        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        if (ts.file) {
            srvDesc.Format = ts.fmt; srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srvDesc.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(preSrv_[i], &srvDesc, hi);
        } else {
            srvDesc.Format = DXGI_FORMAT_R32_TYPELESS; srvDesc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srvDesc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            srvDesc.Buffer.NumElements = (UINT)(preSrv_[i]->GetDesc().Width / 4);
            device_->CreateShaderResourceView(preSrv_[i], &srvDesc, hi);
        }
    }
    // Upload the typed texture payloads (immediate; COPY_DEST -> SRV state).
    for (int i = 0; i < 19; ++i) {
        TexSpec ts = spec(i);
        if (!ts.file) continue;
        auto bytes = load(ts.file);
        if (!UploadTexture2D(preSrv_[i], ts.fmt, ts.w, ts.h, bytes.data(), bytes.size(),
                             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false, err))
            return false;
    }
    return true;
}

bool Provider::CreatePostResources(const std::string& inputsDir, std::string* err) {
    // POST 26065 typed set (raw fixture payloads, DDS header-stripped):
    //   t3.bin input 1280x720 R11G11B10F, t9.bin HistoryReprojected 1920x1080
    //   RGBA16F, t17.bin AutoExposure 2x1 R32F, u1/u2/u6 _before typed UAV
    //   pre-states, cbv1.bin (24576 B export, bound whole).
    auto load = [&](const char* name) { return LoadFileBytes(inputsDir + "/" + name); };
    struct TexSpec { DXGI_FORMAT fmt; UINT w, h; const char* file; };
    const UINT k2 = (imgClass_ == ImgClass::C4320) ? 4 : (imgClass_ == ImgClass::C2160) ? 2 : 1;
    auto srvSpec = [k2](int slot) -> TexSpec {
        switch (slot) {
            case 3:  return { DXGI_FORMAT_R11G11B10_FLOAT,    1280 * k2,  720 * k2, "t3.bin" };
            case 9:  return { DXGI_FORMAT_R16G16B16A16_FLOAT, 1920 * k2, 1080 * k2, "t9.bin" };
            case 17: return { DXGI_FORMAT_R32_FLOAT,             2,    1, "t17.bin" };
            default: return { DXGI_FORMAT_UNKNOWN,               0,    0, nullptr };
        }
    };
    auto uavSpec = [k2](int slot) -> TexSpec {
        switch (slot) {
            case 1: return { DXGI_FORMAT_R16G16B16A16_FLOAT, 1920 * k2, 1080 * k2, "u1_before.bin" };
            case 2: return { DXGI_FORMAT_R11G11B10_FLOAT,    1920 * k2, 1080 * k2, "u2_before.bin" };
            case 6: return { DXGI_FORMAT_R8G8B8A8_UNORM,     1920 * k2, 1080 * k2, "u6_before.bin" };
            default: return { DXGI_FORMAT_UNKNOWN,             0,    0, nullptr };
        }
    };
    for (int i = 0; i < 18; ++i) {
        TexSpec ts = srvSpec(i);
        if (ts.file) {
            auto bytes = load(ts.file);
            if (bytes.empty()) FSR411_THROW(err, std::string("missing POST fixture ") + ts.file);
            D3D12_RESOURCE_DESC d = {};
            d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            d.Width = ts.w; d.Height = ts.h; d.DepthOrArraySize = 1; d.MipLevels = 1;
            d.Format = ts.fmt; d.SampleDesc.Count = 1;
            D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            ComPtr<ID3D12Resource> tex;
            if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tex))))
                FSR411_THROW(err, std::string("create POST tex ") + ts.file);
            postSrv_[i] = tex.Detach();
        } else {
            postSrv_[i] = initializer_;
        }
    }
    for (int i = 0; i < 12; ++i) {
        TexSpec us = uavSpec(i);
        if (us.file) {
            auto bytes = load(us.file);
            if (bytes.empty()) FSR411_THROW(err, std::string("missing POST fixture ") + us.file);
            D3D12_RESOURCE_DESC d = {};
            d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            d.Width = us.w; d.Height = us.h; d.DepthOrArraySize = 1; d.MipLevels = 1;
            d.Format = us.fmt; d.SampleDesc.Count = 1;
            d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            ComPtr<ID3D12Resource> tex;
            if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&tex))))
                FSR411_THROW(err, std::string("create POST UAV ") + us.file);
            postUav_[i] = tex.Detach();
        } else {
            postUav_[i] = scratch_;
        }
    }
    {
        auto bytes = load("cbv1.bin");
        if (bytes.size() != 24576) FSR411_THROW(err, "POST cbv1.bin must be 24576 B");
        D3D12_HEAP_PROPERTIES up = {}; up.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes.size(); rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> cbv;
        if (FAILED(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cbv))))
            FSR411_THROW(err, "create POST cbv1");
        void* p = nullptr; D3D12_RANGE r{0, 0};
        cbv->Map(0, &r, &p); memcpy(p, bytes.data(), bytes.size()); cbv->Unmap(0, nullptr);
        postCbv1_ = cbv.Detach();
    }
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.NumDescriptors = 30; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&postHeap_))))
        FSR411_THROW(err, "create POST heap 30");
    D3D12_CPU_DESCRIPTOR_HANDLE h = postHeap_->GetCPUDescriptorHandleForHeapStart();
    for (int i = 0; i < 12; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * i;
        TexSpec us = uavSpec(i);
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc = {};
        if (us.file) {
            uavDesc.Format = us.fmt;
            uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            uavDesc.Texture2D.MipSlice = 0;
            device_->CreateUnorderedAccessView(postUav_[i], nullptr, &uavDesc, hi);
        } else {
            uavDesc.Format = DXGI_FORMAT_R32_TYPELESS; uavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            uavDesc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            uavDesc.Buffer.NumElements = (UINT)(postUav_[i]->GetDesc().Width / 4);
            device_->CreateUnorderedAccessView(postUav_[i], nullptr, &uavDesc, hi);
        }
    }
    for (int i = 0; i < 18; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE hi = h; hi.ptr += (SIZE_T)descriptorSize_ * (12 + i);
        TexSpec ts = srvSpec(i);
        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        if (ts.file) {
            srvDesc.Format = ts.fmt; srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srvDesc.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(postSrv_[i], &srvDesc, hi);
        } else {
            srvDesc.Format = DXGI_FORMAT_R32_TYPELESS; srvDesc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srvDesc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            srvDesc.Buffer.NumElements = (UINT)(postSrv_[i]->GetDesc().Width / 4);
            device_->CreateShaderResourceView(postSrv_[i], &srvDesc, hi);
        }
    }
    for (int i = 0; i < 18; ++i) {
        TexSpec ts = srvSpec(i);
        if (!ts.file) continue;
        auto bytes = load(ts.file);
        if (!UploadTexture2D(postSrv_[i], ts.fmt, ts.w, ts.h, bytes.data(), bytes.size(),
                             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false, err))
            return false;
    }
    for (int i = 0; i < 12; ++i) {
        TexSpec us = uavSpec(i);
        if (!us.file) continue;
        auto bytes = load(us.file);
        if (!UploadTexture2D(postUav_[i], us.fmt, us.w, us.h, bytes.data(), bytes.size(),
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, err))
            return false;
    }
    return true;
}

bool Provider::SetTensorCbBytes(const uint8_t* data, size_t n, std::string* err) {
    if (n > kTensorCbSize) FSR411_THROW(err, "tensor cb payload too large");
    void* p = nullptr; D3D12_RANGE r{0, 0};
    if (FAILED(tensorCb_->Map(0, &r, &p))) FSR411_THROW(err, "map tensor CBV");
    memset(p, 0, (size_t)kTensorCbSize);
    memcpy(p, data, n);
    tensorCb_->Unmap(0, nullptr);
    return true;
}

bool Provider::SetTensorCbUniform(uint32_t x, uint32_t y, uint32_t z, uint32_t w, std::string* err) {
    void* p = nullptr; D3D12_RANGE r{0, 0};
    if (FAILED(tensorCb_->Map(0, &r, &p))) FSR411_THROW(err, "map tensor CBV");
    uint32_t* u = (uint32_t*)p;
    for (int sslot = 0; sslot < 17; ++sslot) {
        u[sslot * 4 + 0] = x; u[sslot * 4 + 1] = y; u[sslot * 4 + 2] = z; u[sslot * 4 + 3] = w;
    }
    tensorCb_->Unmap(0, nullptr);
    return true;
}

std::vector<uint8_t> Provider::pre_cbv_bytes(std::string* err) {
    std::vector<uint8_t> out;
    if (!preCbv1_) { if (err) *err = "no preCbv1"; return out; }
    const size_t n = (size_t)preCbv1_->GetDesc().Width;
    void* p = nullptr; D3D12_RANGE r{0, (SIZE_T)n};
    if (FAILED(preCbv1_->Map(0, &r, &p))) { if (err) *err = "map preCbv1"; return out; }
    out.assign((uint8_t*)p, (uint8_t*)p + n);
    D3D12_RANGE w{0, 0}; preCbv1_->Unmap(0, &w);
    return out;
}

bool Provider::RecordPre(ID3D12GraphicsCommandList* cl, uint32_t dx, uint32_t dy, uint32_t dz, std::string* err) {
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (gridActive_) {
        // Opt-in 0.5x strided neural-grid PRE: full-res reprojTex + reduced stem.
        const int cs = colorspace_ < 0 ? 0 : (colorspace_ > 3 ? 3 : colorspace_);
        ID3D12PipelineState* gps = preGridPSO_[cs] ? preGridPSO_[cs] : preGridPSO_[0];
        if (!gps) FSR411_THROW(err, "no grid PRE PSO");
        ID3D12DescriptorHeap* heap = activePreHeap_ ? activePreHeap_ : preHeap_;
        ID3D12DescriptorHeap* heaps[] = {heap};
        cl->SetDescriptorHeaps(1, heaps);
        D3D12_GPU_DESCRIPTOR_HANDLE hGpu = heap->GetGPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE hSrv = hGpu; hSrv.ptr += (SIZE_T)descriptorSize_ * 12;
        cl->SetComputeRootSignature(rootPre_);
        cl->SetComputeRootDescriptorTable(0, hGpu);
        cl->SetComputeRootDescriptorTable(1, hSrv);
        cl->SetComputeRootConstantBufferView(2, (activePreCbv_ ? activePreCbv_ : preCbv1_)->GetGPUVirtualAddress());
        cl->SetPipelineState(gps);
        TsMark(cl);
        cl->Dispatch(dx, dy, dz);
        TsMark(cl);
        return true;
    }
#endif
    const int psoIdx = FindPassIndex("FFX_FSR4_PASS_0");
    if (psoIdx < 0 || !psos_[psoIdx]) FSR411_THROW(err, "no PSO for FFX_FSR4_PASS_0");
    ID3D12DescriptorHeap* heap = activePreHeap_ ? activePreHeap_ : preHeap_;
    ID3D12DescriptorHeap* heaps[] = {heap};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE hGpu = heap->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE hSrv = hGpu; hSrv.ptr += (SIZE_T)descriptorSize_ * 12;
    cl->SetComputeRootSignature(rootPre_);
    cl->SetComputeRootDescriptorTable(0, hGpu);
    cl->SetComputeRootDescriptorTable(1, hSrv);
    // P4.1: frame path uses the ring's live-patched CBV; fixture path keeps
    // the measured export (P3 0-mismatch behavior unchanged).
    cl->SetComputeRootConstantBufferView(2, (activePreCbv_ ? activePreCbv_ : preCbv1_)->GetGPUVirtualAddress());
    // No root 3: the 3-param 26176 root leaves shader b0 unbound (= zero),
    // exactly as in the harness 0-mismatch replay.
    cl->SetPipelineState(psos_[psoIdx]);
    TsMark(cl);
    cl->Dispatch(dx, dy, dz);
    TsMark(cl);
    return true;
}

bool Provider::RecordPost(ID3D12GraphicsCommandList* cl, uint32_t dx, uint32_t dy, uint32_t dz, std::string* err) {
    const int psoIdx = FindPassIndex("FFX_FSR4_PASS_26");
    if (psoIdx < 0 || !psos_[psoIdx]) FSR411_THROW(err, "no PSO for FFX_FSR4_PASS_26");
    ID3D12DescriptorHeap* heap = activePostHeap_ ? activePostHeap_ : postHeap_;
    ID3D12DescriptorHeap* heaps[] = {heap};
    cl->SetDescriptorHeaps(1, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE hGpu = heap->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE hSrv = hGpu; hSrv.ptr += (SIZE_T)descriptorSize_ * 12;
    cl->SetComputeRootSignature(rootPost_);
    cl->SetComputeRootDescriptorTable(0, hGpu);
    cl->SetComputeRootDescriptorTable(1, hSrv);
    cl->SetComputeRootConstantBufferView(2, (activePostCbv_ ? activePostCbv_ : postCbv1_)->GetGPUVirtualAddress());
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (gridActive_) {
        // Opt-in 0.5x neural-grid POST: POST_A_GRID at workW x workH cells
        // (DW+PW1+PW2+residual+CT2D -> u4 steer / u5 rec grid), then
        // POST_B_GRID at full output res (bilinear steer/rec + 9-tap Gaussian
        // + reprojTex blend -> u1/u2/u6).
        const int cs = colorspace_ < 0 ? 0 : (colorspace_ > 3 ? 3 : colorspace_);
        ID3D12PipelineState* psoA = postAGridPSO_;
        ID3D12PipelineState* const* postBArr =
            (histFilterMode_ > 0)
                ? ((ghostGuardMode_ > 0) ? postBGridGgLap5PSO_ : postBGridLap5PSO_)
                : ((ghostGuardMode_ > 0) ? postBGridGgPSO_ : postBGridPSO_);
        ID3D12PipelineState* psoB = postBArr[cs] ? postBArr[cs] : postBArr[0];
        if (!psoA || !psoB || !steerTex_ || !recGridTex_)
            FSR411_THROW(err, "neural grid shells missing");
        const uint32_t dxA = (gridW_ + 31u) / 32u;
        const uint32_t dyA = (gridH_ + 7u) / 8u;
        cl->SetPipelineState(psoA);
        TsMark(cl);
        cl->Dispatch(dxA, dyA, dz);
        TsMark(cl);
        UAVBarrier(cl, steerTex_);
        Transition(cl, steerTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (dbgStageCopy_ && !RecordStageCopy(cl, 9, err)) return false;
        cl->SetComputeRootSignature(rootPre_);
        cl->SetComputeRootDescriptorTable(0, hGpu);
        cl->SetComputeRootDescriptorTable(1, hSrv);
        cl->SetComputeRootConstantBufferView(2, (activePostCbv_ ? activePostCbv_ : postCbv1_)->GetGPUVirtualAddress());
        cl->SetPipelineState(psoB);
        TsMark(cl);
        cl->Dispatch(dx, dy, dz);
        TsMark(cl);
        // Restore dispatch-start invariant: steerTex_ idle as UAV.
        Transition(cl, steerTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        UAVBarrier(cl, steerTex_);
        return true;
    }
#endif  // FSR411_LITE_1080 && FSR411_NEURAL_GRID
#if FSR411_LITE_1080 && FSR411_CHECKER && FSR411_VEGA_FAST
    const int psoA = FindPassIndex("FFX_FSR4_PASS_25");
    if (psoA < 0 || !psos_[psoA]) FSR411_THROW(err, "no PSO for FFX_FSR4_PASS_25");
    uint32_t dxA = liteOutW_ ? (((liteOutW_ / 2u) + 31u) / 32u) : ((dx + 1u) / 2u);
    uint32_t dyA = liteOutH_ ? (((liteOutH_ / 2u) + 7u) / 8u) : (dy * 2u);
    // V5 checkerboard mode 3: active-tile dispatch + tiled POST_A PSO.
    uint32_t dxP[3] = {dx, dy, dz};
    if (checkerActive_) {
        if (!CheckerTileDispatch(25, liteOutW_, liteOutH_, dxP))
            FSR411_THROW(err, "checker POST_A dispatch unresolved");
        dxA = dxP[0]; dyA = dxP[1];
    }
    cl->SetPipelineState(checkerActive_ ? checkerPSO_[4][checkerParity_ & 1u] : psos_[psoA]);
    TsMark(cl);
    cl->Dispatch(dxA, dyA, dz);
    TsMark(cl);
    {
        D3D12_RESOURCE_BARRIER ub = {};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        ub.UAV.pResource = scratch_;
        cl->ResourceBarrier(1, &ub);
    }
    if (dbgStageCopy_ && !RecordStageCopy(cl, 9, err)) return false;
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER && FSR411_VEGA_FAST
    if (checkerActive_) {
        if (!CheckerTileDispatch(26, liteOutW_, liteOutH_, dxP))
            FSR411_THROW(err, "checker POST_B dispatch unresolved");
        const int cs = colorspace_ < 0 ? 0 : (colorspace_ > 3 ? 3 : colorspace_);
        cl->SetPipelineState(checkerPostPSO_[cs][checkerParity_ & 1u]);
        TsMark(cl);
        cl->Dispatch(dxP[0], dxP[1], dxP[2]);
        TsMark(cl);
        return true;
    }
#endif  // FSR411_LITE_1080 && FSR411_CHECKER && FSR411_VEGA_FAST
#if FSR411_LITE_1080 && FSR411_CHECKER && !FSR411_VEGA_FAST
    if (checkerActive_) {
        // generic / fp32-exact: single tiled POST blob for the active tiles.
        uint32_t dxP[3] = {dx, dy, dz};
        if (!CheckerTileDispatch(26, liteOutW_, liteOutH_, dxP))
            FSR411_THROW(err, "checker POST dispatch unresolved");
        const int cs = colorspace_ < 0 ? 0 : (colorspace_ > 3 ? 3 : colorspace_);
        cl->SetPipelineState(checkerPostPSO_[cs][checkerParity_ & 1u]);
        TsMark(cl);
        cl->Dispatch(dxP[0], dxP[1], dxP[2]);
        TsMark(cl);
        return true;
    }
#endif  // FSR411_LITE_1080 && FSR411_CHECKER && !FSR411_VEGA_FAST
    cl->SetPipelineState(psos_[psoIdx]);
    TsMark(cl);
    cl->Dispatch(dx, dy, dz);
    TsMark(cl);
    return true;
}

bool Provider::ReadbackBuffer(ID3D12Resource* res, uint64_t size, std::vector<uint8_t>* out, std::string* err,
                              D3D12_RESOURCE_STATES idleState) {
    D3D12_HEAP_PROPERTIES rp = {}; rp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb;
    if (FAILED(device_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))))
        FSR411_THROW(err, "create readback buffer");
    if (!imm_begin(err)) return false;
    if (idleState != D3D12_RESOURCE_STATE_COPY_SOURCE)
        Transition(immList_, res, idleState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    immList_->CopyBufferRegion(rb.Get(), 0, res, 0, size);
    if (idleState != D3D12_RESOURCE_STATE_COPY_SOURCE)
        Transition(immList_, res, D3D12_RESOURCE_STATE_COPY_SOURCE, idleState);
    if (!ExecuteAndWait(err)) return false;
    void* p = nullptr; D3D12_RANGE r{0, (SIZE_T)size};
    if (FAILED(rb->Map(0, &r, &p))) FSR411_THROW(err, "map readback");
    out->assign((uint8_t*)p, (uint8_t*)p + size);
    D3D12_RANGE w{0, 0}; rb->Unmap(0, &w);
    return true;
}

bool Provider::ReadbackTexture2D(ID3D12Resource* tex, uint32_t w, uint32_t h, uint32_t bpp,
                                 std::vector<uint8_t>* out, std::string* err,
                                 D3D12_RESOURCE_STATES idleState) {
    D3D12_RESOURCE_DESC td = tex->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {};
    UINT64 total = 0; UINT nrow = 0;
    device_->GetCopyableFootprints(&td, 0, 1, 0, &fp, &nrow, nullptr, &total);
    const UINT rowPitch = ((w * bpp + 255) / 256) * 256;
    const UINT64 rbSize = (UINT64)rowPitch * h;
    D3D12_HEAP_PROPERTIES rp = {}; rp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = rbSize; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb;
    if (FAILED(device_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &rd,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))))
        FSR411_THROW(err, "create tex readback");
    if (!imm_begin(err)) return false;
    if (idleState != D3D12_RESOURCE_STATE_COPY_SOURCE)
        Transition(immList_, tex, idleState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION src;
    src.pResource = tex; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION dst;
    dst.pResource = rb.Get(); dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Offset = 0;
    dst.PlacedFootprint.Footprint.Format = td.Format;
    dst.PlacedFootprint.Footprint.Width = w;
    dst.PlacedFootprint.Footprint.Height = h;
    dst.PlacedFootprint.Footprint.Depth = 1;
    dst.PlacedFootprint.Footprint.RowPitch = rowPitch;
    immList_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    if (idleState != D3D12_RESOURCE_STATE_COPY_SOURCE)
        Transition(immList_, tex, D3D12_RESOURCE_STATE_COPY_SOURCE, idleState);
    if (!ExecuteAndWait(err)) return false;
    void* p = nullptr; D3D12_RANGE r{0, (SIZE_T)rbSize};
    if (FAILED(rb->Map(0, &r, &p))) FSR411_THROW(err, "map tex readback");
    out->resize((size_t)w * h * bpp);
    for (UINT row = 0; row < h; ++row)
        memcpy(out->data() + (size_t)row * w * bpp,
               (uint8_t*)p + (SIZE_T)rowPitch * (size_t)row, (size_t)w * bpp);
    D3D12_RANGE wr{0, 0}; rb->Unmap(0, &wr);
    return true;
}

bool Provider::imm_begin(std::string* err) {
    if (immOpen_) FSR411_THROW(err, "imm_begin on open list (missing submit)");
    // GPU is idle (every submit fence-waits), so the allocator is reusable.
    HRESULT ha = alloc_->Reset();
    if (FAILED(ha)) FSR411_THROW(err, "imm allocator Reset failed");
    HRESULT hl = immList_->Reset(alloc_, nullptr);
    if (FAILED(hl)) FSR411_THROW(err, "imm list Reset failed");
    immOpen_ = true;
    return true;
}

ID3D12GraphicsCommandList* Provider::imm_list() { return immList_; }

void Provider::imm_uav_barrier(ID3D12Resource* res) { UAVBarrier(immList_, res); }

bool Provider::imm_submit(std::string* err) { return ExecuteAndWait(err); }

}  // namespace fsr411
