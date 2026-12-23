#pragma once
#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <string>
#include <vector>
#include <stdexcept>

using Microsoft::WRL::ComPtr;

inline void ThrowIfFailed(HRESULT hr, const char* msg = nullptr) {
    if (FAILED(hr)) {
        std::string em = msg ? std::string(msg) + " " : "";
        char buf[256];
        snprintf(buf, sizeof(buf), "HRESULT 0x%08lX", (unsigned long)hr);
        throw std::runtime_error(em + buf);
    }
}

struct AdapterInfo {
    std::wstring name;
    UINT vendorId = 0;
    UINT deviceId = 0;
    SIZE_T dedicatedVideoMemory = 0;
    bool isWARP = false;
};

class D3D12Context {
public:
    ComPtr<IDXGIFactory6> factory;
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = nullptr;
    UINT64 fenceValue = 0;
    ComPtr<ID3D12DescriptorHeap> cbvSrvUavHeap;
    ComPtr<ID3D12DescriptorHeap> cbvSrvUavHeapUavOnly; // dedicated UAV-only heap for TU117 driver workaround (UAV at offset 0)
    ComPtr<ID3D12DescriptorHeap> cbvSrvUavHeapSrvAlias; // for pass6 SRV alias (SRV t1,t2 + UAV u1, 3 descriptors, additive)
    UINT descriptorSize = 0;
    UINT64 timestampFrequency = 0;

    AdapterInfo adapterInfo;

    D3D12Context();
    ~D3D12Context();

    void Initialize(bool useWarpIfNoHardware = false, bool preferGTX1650 = true);
    void ResetCommandList();
    void ExecuteAndWait();
    void WaitForGpu();
    void CloseExecuteAndWait();
    AdapterInfo PickAdapter(bool preferGTX1650);
};

// Helpers
ComPtr<ID3D12Resource> CreateBuffer(D3D12Context& ctx, uint64_t size, D3D12_HEAP_TYPE heapType, D3D12_RESOURCE_STATES initialState, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE);
void TransitionResource(ID3D12GraphicsCommandList* list, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after);
void CopyBufferRegion(ID3D12GraphicsCommandList* list, ID3D12Resource* dst, uint64_t dstOffset, ID3D12Resource* src, uint64_t srcOffset, uint64_t numBytes);
void UAVBarrier(ID3D12GraphicsCommandList* list, ID3D12Resource* res = nullptr);
