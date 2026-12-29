// SPDX-License-Identifier: MIT
// FFX provider interface matching FidelityFX SDK 2.4 (ffx_provider.h).
//
// SDK 2.4 changed the provider vtable relative to SDK 2.0:
//   - SDK 2.0: GetId() and GetVersionName() were pure virtual (and
//     CreateContext()/DestroyContext() were const).
//   - SDK 2.4: GetId()/GetVersionName() are non-virtual inline accessors backed
//     by constructor-initialized Id/VersionName fields, the constructor takes
//     (id, effect_id, version_name), and CreateContext()/DestroyContext() are
//     non-const.
// The vtable order below is verbatim SDK 2.4:
//   [0] ~ffxProvider
//   [1] CanProvide
//   [2] IsSupported
//   [3] CreateContext
//   [4] DestroyContext
//   [5] Configure
//   [6] Query
//   [7] Dispatch
//
// This header defines the global Allocator/ffxProvider/InternalContextHeader
// names just like SDK 2.4's ffx_provider.h. It is only for the Vulkan backend:
// never include it in the same translation unit as
// provider/host/ffx_provider_compat.h (which pins the SDK 2.0 vtable).
#ifndef FSR411_FFX_PROVIDER_VK_COMPAT_H
#define FSR411_FFX_PROVIDER_VK_COMPAT_H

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
    ffxProvider(uint64_t i_id, uint64_t i_effect_id, const char* i_version_name)
        : RefCount(1), Id(i_id), EffectId(i_effect_id), VersionName(i_version_name)
    {
    }

    virtual ~ffxProvider() = default;

    size_t GetRefCount() const
    {
        return RefCount;
    }

    uint64_t GetId() const
    {
        return Id;
    }

    const char* GetVersionName() const
    {
        return VersionName;
    }

    virtual bool CanProvide(uint64_t descType) const
    {
        return (descType & FFX_API_EFFECT_MASK) == EffectId;
    }

    virtual bool IsSupported(void* device) const
    {
        (void)device;
        // most providers have no special device requirements
        return true;
    }

    virtual ffxReturnCode_t CreateContext(ffxContext* context, ffxCreateContextDescHeader* desc, Allocator& alloc) = 0;

    virtual ffxReturnCode_t DestroyContext(ffxContext* context, Allocator& alloc) = 0;

    virtual ffxReturnCode_t Configure(ffxContext* context, const ffxConfigureDescHeader* desc) const = 0;

    virtual ffxReturnCode_t Query(ffxContext* context, ffxQueryDescHeader* desc) const = 0;

    virtual ffxReturnCode_t Dispatch(ffxContext* context, const ffxDispatchDescHeader* desc) const = 0;

protected:
    size_t RefCount = 0;
    uint64_t Id;
    uint64_t EffectId;
    const char* VersionName;
};

struct InternalContextHeader
{
    ffxProvider* provider;
};

#endif  // FSR411_FFX_PROVIDER_VK_COMPAT_H
