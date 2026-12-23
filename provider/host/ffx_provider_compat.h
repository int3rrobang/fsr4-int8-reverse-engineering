// SPDX-License-Identifier: MIT
// Stable FFX provider interface used by the provider DLL.
//
// Derived from AMD's MIT-licensed FidelityFX-SDK (v2.0.0
// internal/ffx_provider.h). Public SDK releases from v2.1 onward replaced
// that internal header with a C++20 variant that needs backend-specific types
// (ffxProviderExternal) and a different ffxProvider constructor, so the host
// pins the small stable subset it actually implements and uses.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <utility>

#include "ffx_api.h"
#include "ffx_api_types.h"

struct Allocator
{
    const ffxAllocationCallbacks* cb;

    void* alloc(size_t sz)
    {
        if (cb)
            return cb->alloc(cb->pUserData, static_cast<uint64_t>(sz));
        return std::malloc(sz);
    }

    void dealloc(void* ptr)
    {
        if (cb)
            cb->dealloc(cb->pUserData, ptr);
        else
            std::free(ptr);
    }

    template<typename T, typename... Args>
    T* construct(Args&&... args)
    {
        void* addr = alloc(sizeof(T));
        return ::new (addr) T(std::forward<Args>(args)...);
    }
};

class ffxProvider
{
public:
    virtual ~ffxProvider() = default;

    virtual bool CanProvide(uint64_t) const
    {
        return false;
    }

    virtual bool IsSupported(void* device) const
    {
        (void)device;
        return true;
    }

    virtual uint64_t GetId() const = 0;

    virtual const char* GetVersionName() const = 0;

    virtual ffxReturnCode_t CreateContext(ffxContext* context, ffxCreateContextDescHeader* desc, Allocator& alloc) const = 0;

    virtual ffxReturnCode_t DestroyContext(ffxContext* context, Allocator& alloc) const = 0;

    virtual ffxReturnCode_t Configure(ffxContext* context, const ffxConfigureDescHeader* desc) const = 0;

    virtual ffxReturnCode_t Query(ffxContext* context, ffxQueryDescHeader* desc) const = 0;

    virtual ffxReturnCode_t Dispatch(ffxContext* context, const ffxDispatchDescHeader* desc) const = 0;
};

struct InternalContextHeader
{
    const ffxProvider* provider;
};
