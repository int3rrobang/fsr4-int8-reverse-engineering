#include "d3d12_context.h"
#include <iostream>
#include <vector>

namespace {
bool DebugLayerRequested() {
    char value[2]{};
    return GetEnvironmentVariableA("FSR4BENCH_D3D12_DEBUG", value, _countof(value)) == 1 && value[0] == '1';
}

void DumpInfoQueue(ID3D12Device* device) {
    ComPtr<ID3D12InfoQueue> queue;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&queue)))) return;
    const UINT64 count = queue->GetNumStoredMessagesAllowedByRetrievalFilter();
    const UINT64 begin = count > 16 ? count - 16 : 0;
    for (UINT64 index = begin; index < count; ++index) {
        SIZE_T size = 0;
        if (FAILED(queue->GetMessage(index, nullptr, &size)) || size == 0) continue;
        std::vector<uint8_t> storage(size);
        auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
        if (SUCCEEDED(queue->GetMessage(index, message, &size)) && message->pDescription)
            std::cerr << "[D3D12][InfoQueue] " << message->pDescription << std::endl;
    }
    queue->ClearStoredMessages();
}
}

D3D12Context::D3D12Context() {}
D3D12Context::~D3D12Context() {
    if (fenceEvent) CloseHandle(fenceEvent);
}

void D3D12Context::Initialize(bool useWarpIfNoHardware, bool preferGTX1650) {
    const bool enableDebugLayer =
#ifdef _DEBUG
        true;
#else
        DebugLayerRequested();
#endif
    if (enableDebugLayer) {
        ComPtr<ID3D12Debug> debugController;
        ThrowIfFailed(D3D12GetDebugInterface(IID_PPV_ARGS(&debugController)),
                      "D3D12GetDebugInterface (FSR4BENCH_D3D12_DEBUG=1)");
        debugController->EnableDebugLayer();
        std::cout << "[D3D12] debug layer enabled" << std::endl;
    }
    ThrowIfFailed(CreateDXGIFactory2(enableDebugLayer ? DXGI_CREATE_FACTORY_DEBUG : 0,
                                     IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");

    adapterInfo = {};
    // Enumerate adapters
    ComPtr<IDXGIAdapter1> chosen;
    std::vector<ComPtr<IDXGIAdapter1>> adapters;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        adapters.push_back(a);
    }

    if (preferGTX1650) {
        for (auto &a : adapters) {
            DXGI_ADAPTER_DESC1 desc;
            a->GetDesc1(&desc);
            std::wstring name(desc.Description);
            // Look for GTX 1650
            if (name.find(L"1650") != std::wstring::npos) {
                chosen = a;
                adapterInfo.name = name;
                adapterInfo.vendorId = desc.VendorId;
                adapterInfo.deviceId = desc.DeviceId;
                adapterInfo.dedicatedVideoMemory = desc.DedicatedVideoMemory;
                adapterInfo.isWARP = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                break;
            }
        }
    }
    if (!chosen) {
        // Pick first hardware adapter that supports D3D12
        for (auto &a : adapters) {
            DXGI_ADAPTER_DESC1 desc;
            a->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            // Try create device
            if (SUCCEEDED(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), nullptr))) {
                chosen = a;
                adapterInfo.name = desc.Description;
                adapterInfo.vendorId = desc.VendorId;
                adapterInfo.deviceId = desc.DeviceId;
                adapterInfo.dedicatedVideoMemory = desc.DedicatedVideoMemory;
                adapterInfo.isWARP = false;
                break;
            }
        }
    }
    if (!chosen && useWarpIfNoHardware) {
        ThrowIfFailed(factory->EnumWarpAdapter(IID_PPV_ARGS(&chosen)), "EnumWarpAdapter");
        DXGI_ADAPTER_DESC1 desc;
        chosen->GetDesc1(&desc);
        adapterInfo.name = desc.Description;
        adapterInfo.vendorId = desc.VendorId;
        adapterInfo.deviceId = desc.DeviceId;
        adapterInfo.dedicatedVideoMemory = desc.DedicatedVideoMemory;
        adapterInfo.isWARP = true;
    }
    if (!chosen) {
        throw std::runtime_error("No suitable adapter found");
    }
    adapter = chosen;

    // DRED: must be configured BEFORE device creation for this device to be diagnosed
    {
        ComPtr<ID3D12DeviceRemovedExtendedDataSettings1> dred1;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dred1)))) {
            dred1->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred1->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred1->SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            std::cout << "[D3D12] DRED Settings1 enabled BEFORE CreateDevice (auto-breadcrumbs + page fault + context)" << std::endl;
        } else {
            ComPtr<ID3D12DeviceRemovedExtendedDataSettings> dred;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dred)))) {
                dred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                std::cout << "[D3D12] DRED enabled BEFORE CreateDevice (auto-breadcrumbs + page fault)" << std::endl;
            } else {
                std::cout << "[D3D12] DRED not available BEFORE CreateDevice on this runtime/SDK" << std::endl;
            }
        }
    }

    ThrowIfFailed(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
    std::wcout << L"[D3D12] Adapter: " << adapterInfo.name << L" vendor " << std::hex << adapterInfo.vendorId << L" device " << adapterInfo.deviceId << std::dec << L" mem " << (adapterInfo.dedicatedVideoMemory>>20) << L" MiB" << (adapterInfo.isWARP?L" WARP":L"") << std::endl;

    // Check feature support
    D3D12_FEATURE_DATA_D3D12_OPTIONS opts = {};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts)))) {
        // ok
    }
    D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_6 };
    HRESULT hrSM = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
    if (FAILED(hrSM) || sm.HighestShaderModel < D3D_SHADER_MODEL_6_6) {
        std::cerr << "[D3D12] warning: SM 6.6 not supported, HR=" << std::hex << hrSM << std::dec << std::endl;
    } else {
        std::cout << "[D3D12] HighestShaderModel >= 6.6 OK" << std::endl;
    }

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    ThrowIfFailed(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    ThrowIfFailed(queue->GetTimestampFrequency(&timestampFrequency), "GetTimestampFrequency");
    // Try to stabilize GPU clocks for deterministic timing (ignore failure if not in developer mode)
    // Disabled for TU117 debugging: SetStablePowerState may cause DXGI_ERROR_DEVICE_REMOVED on this SKU/driver 610.62
    // {
    //     ComPtr<ID3D12Device1> dev1;
    //     if (SUCCEEDED(device.As(&dev1))) {
    //         // SetStablePowerState requires developer mode; ignore HR
    //         // HRESULT hrStable = dev1->SetStablePowerState(TRUE);
    //         // if(FAILED(hrStable)) std::cout << "[D3D12] SetStablePowerState failed HR=0x" << std::hex << hrStable << std::dec << " ignored" << std::endl;
    //     }
    // }
    std::cout << "[D3D12] timestamp frequency " << timestampFrequency << " Hz (" << (timestampFrequency/1e6) << " MHz)" << std::endl;

    ThrowIfFailed(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "CreateCommandAllocator");
    ThrowIfFailed(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
    // Close initially
    ThrowIfFailed(list->Close(), "Close initial list");

    ThrowIfFailed(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    fenceValue = 1;
    fenceEvent = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent) ThrowIfFailed(HRESULT_FROM_WIN32(GetLastError()), "CreateEvent");

    // Descriptor heap for SRV/UAV (2 descriptors)
    D3D12_DESCRIPTOR_HEAP_DESC heapDesc = {};
    heapDesc.NumDescriptors = 4;
    heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ThrowIfFailed(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&cbvSrvUavHeap)), "CreateDescriptorHeap CBV_SRV_UAV");
    descriptorSize = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    // Dedicated UAV-only heap (1 descriptor) for TU117 workaround: UAV at offset 0
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd2 = {};
        hd2.NumDescriptors = 1;
        hd2.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd2.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        ThrowIfFailed(device->CreateDescriptorHeap(&hd2, IID_PPV_ARGS(&cbvSrvUavHeapUavOnly)), "CreateDescriptorHeap UAVonly");
    }
    // SRV alias heap (3 descriptors: t1,t2,u1) for pass6 RO-cache experiment (additive, preserves original)
    {
        D3D12_DESCRIPTOR_HEAP_DESC hdAlias = {};
        hdAlias.NumDescriptors = 3;
        hdAlias.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hdAlias.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        ThrowIfFailed(device->CreateDescriptorHeap(&hdAlias, IID_PPV_ARGS(&cbvSrvUavHeapSrvAlias)), "CreateDescriptorHeap SrvAlias");
    }
}

void D3D12Context::ResetCommandList() {
    ThrowIfFailed(allocator->Reset(), "Allocator Reset");
    ThrowIfFailed(list->Reset(allocator.Get(), nullptr), "List Reset");
}

void D3D12Context::ExecuteAndWait() {
    HRESULT close = list->Close();
    if (FAILED(close)) {
        DumpInfoQueue(device.Get());
        ThrowIfFailed(close, "List Close Execute");
    }
    ID3D12CommandList* lists[] = { list.Get() };
    queue->ExecuteCommandLists(1, lists);
    WaitForGpu();
}

void D3D12Context::WaitForGpu() {
    const UINT64 fv = fenceValue;
    HRESULT hrSig = queue->Signal(fence.Get(), fv);
    if (FAILED(hrSig)) {
        HRESULT removed = device->GetDeviceRemovedReason();
        char buf[512];
        snprintf(buf, sizeof(buf), "queue->Signal failed HR 0x%08lX removed 0x%08lX", (unsigned long)hrSig, (unsigned long)removed);
        // Best-effort DRED dump
        ComPtr<ID3D12DeviceRemovedExtendedData> dredData;
        if (SUCCEEDED(device.As(&dredData))) {
            D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT crumbs = {};
            D3D12_DRED_PAGE_FAULT_OUTPUT pf = {};
            if (SUCCEEDED(dredData->GetAutoBreadcrumbsOutput(&crumbs))) {
                std::cerr << "[DRED] AutoBreadcrumbsOutput available" << std::endl;
            }
            if (SUCCEEDED(dredData->GetPageFaultAllocationOutput(&pf))) {
                std::cerr << "[DRED] PageFault VA 0x" << std::hex << pf.PageFaultVA << std::dec << std::endl;
            }
        }
        throw std::runtime_error(buf);
    }
    fenceValue++;
    if (fence->GetCompletedValue() < fv) {
        HRESULT hrEvt = fence->SetEventOnCompletion(fv, fenceEvent);
        if (FAILED(hrEvt)) {
            HRESULT removed = device->GetDeviceRemovedReason();
            char buf[512];
            snprintf(buf, sizeof(buf), "SetEventOnCompletion failed HR 0x%08lX removed 0x%08lX", (unsigned long)hrEvt, (unsigned long)removed);
            throw std::runtime_error(buf);
        }
        DWORD wait = WaitForSingleObject(fenceEvent, 5000);
        if (wait != WAIT_OBJECT_0) {
            HRESULT removed = device->GetDeviceRemovedReason();
            char buf[512];
            if (wait == WAIT_TIMEOUT) {
                if (FAILED(removed)) {
                    snprintf(buf, sizeof(buf), "WaitForGpu timeout 5000ms fence %llu DEVICE_REMOVED 0x%08lX", (unsigned long long)fv, (unsigned long)removed);
                } else {
                    snprintf(buf, sizeof(buf), "WaitForGpu timeout 5000ms fence %llu GPU_FENCE_TIMEOUT removed S_OK (device not yet removed, TDR pending)", (unsigned long long)fv);
                }
            } else {
                snprintf(buf, sizeof(buf), "WaitForSingleObject failed %lu removed 0x%08lX", (unsigned long)wait, (unsigned long)removed);
            }
            // Best-effort DRED in either case
            ComPtr<ID3D12DeviceRemovedExtendedData> dredData;
            if (SUCCEEDED(device.As(&dredData))) {
                D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT crumbs = {};
                if (SUCCEEDED(dredData->GetAutoBreadcrumbsOutput(&crumbs))) {
                    std::cerr << "[DRED] AutoBreadcrumbsOutput available, last breadcrumb contexts:" << std::endl;
                    auto* node = crumbs.pHeadAutoBreadcrumbNode;
                    int n=0;
                    while (node && n<8) {
                        std::cerr << "  node " << n << " " << (node->pCommandHistory ? "has history" : "no history") << std::endl;
                        node = node->pNext;
                        ++n;
                    }
                }
                D3D12_DRED_PAGE_FAULT_OUTPUT pf = {};
                if (SUCCEEDED(dredData->GetPageFaultAllocationOutput(&pf))) {
                    std::cerr << "[DRED] PageFault VA 0x" << std::hex << pf.PageFaultVA << std::dec << std::endl;
                }
            }
            throw std::runtime_error(buf);
        }
    }
    HRESULT removedAfter = device->GetDeviceRemovedReason();
    if (FAILED(removedAfter)) {
        char buf[256];
        snprintf(buf, sizeof(buf), "GetDeviceRemovedReason after wait HR 0x%08lX", (unsigned long)removedAfter);
        throw std::runtime_error(buf);
    }
}

void D3D12Context::CloseExecuteAndWait() {
    ExecuteAndWait();
    // prepare for next use: reset
}

ComPtr<ID3D12Resource> CreateBuffer(D3D12Context& ctx, uint64_t size, D3D12_HEAP_TYPE heapType, D3D12_RESOURCE_STATES initialState, D3D12_RESOURCE_FLAGS flags) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heapType;
    hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    hp.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    hp.CreationNodeMask = 1;
    hp.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Alignment = 0;
    rd.Width = size;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.SampleDesc.Quality = 0;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;

    ComPtr<ID3D12Resource> res;
    ThrowIfFailed(ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initialState, nullptr, IID_PPV_ARGS(&res)), "CreateCommittedResource buffer");
    return res;
}

void TransitionResource(ID3D12GraphicsCommandList* list, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    if (before == after) return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    list->ResourceBarrier(1, &b);
}

void UAVBarrier(ID3D12GraphicsCommandList* list, ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    b.UAV.pResource = res;
    list->ResourceBarrier(1, &b);
}

void CopyBufferRegion(ID3D12GraphicsCommandList* list, ID3D12Resource* dst, uint64_t dstOffset, ID3D12Resource* src, uint64_t srcOffset, uint64_t numBytes) {
    list->CopyBufferRegion(dst, dstOffset, src, srcOffset, numBytes);
}
