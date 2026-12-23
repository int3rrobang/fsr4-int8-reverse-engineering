// SPDX-License-Identifier: MIT
// Minimal, dependency-free COM smart pointer (ComPtr<T>) for MSVC and
// MinGW-w64. MinGW-w64 on Linux often ships no <wrl/client.h> (or only an
// incomplete one), so the host and benchmark tools use this header instead.
//
// Semantics match Microsoft::WRL::ComPtr for the surface this project uses:
//   * copy/raw construction calls AddRef; destruction/Reset calls Release
//   * Attach() takes ownership without AddRef; Detach() releases ownership
//   * operator& == ReleaseAndGetAddressOf(), so IID_PPV_ARGS(&p) behaves
//     identically on MSVC and MinGW-w64.
#pragma once

#ifndef _WIN32
#error "com_ptr.h targets Windows / Windows cross-compilation (MinGW-w64)"
#endif

#include <cstddef>
#include <memory>

#include <objbase.h>  // IID_PPV_ARGS, __uuidof (MSVC + MinGW-w64)

namespace fsr4 {

template <typename T>
class ComPtr {
public:
    using Interface = T;

    ComPtr() noexcept : ptr_(nullptr) {}
    ComPtr(std::nullptr_t) noexcept : ptr_(nullptr) {}
    ComPtr(T* other) noexcept : ptr_(other) { InternalAddRef(); }
    ComPtr(const ComPtr& other) noexcept : ptr_(other.ptr_) { InternalAddRef(); }
    ComPtr(ComPtr&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }

    ~ComPtr() noexcept { InternalRelease(); }

    ComPtr& operator=(const ComPtr& other) noexcept {
        if (this != std::addressof(other)) {
            ComPtr tmp(other);
            Swap(tmp);
        }
        return *this;
    }

    ComPtr& operator=(ComPtr&& other) noexcept {
        if (this != std::addressof(other)) {
            InternalRelease();
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    ComPtr& operator=(std::nullptr_t) noexcept {
        Reset();
        return *this;
    }

    ComPtr& operator=(T* other) noexcept {
        if (ptr_ != other) {
            ComPtr tmp(other);  // AddRef, matching WRL::ComPtr
            Swap(tmp);
        }
        return *this;
    }

    void Swap(ComPtr& other) noexcept {
        T* tmp = ptr_;
        ptr_ = other.ptr_;
        other.ptr_ = tmp;
    }

    T* Get() const noexcept { return ptr_; }
    T** GetAddressOf() noexcept { return &ptr_; }
    T** ReleaseAndGetAddressOf() noexcept {
        InternalRelease();
        return &ptr_;
    }

    // Same semantics as Microsoft::WRL::ComPtr::operator&.
    T** operator&() noexcept { return ReleaseAndGetAddressOf(); }

    T* operator->() const noexcept { return ptr_; }
    T& operator*() const noexcept { return *ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    void Reset() noexcept { InternalRelease(); }

    void Attach(T* other) noexcept {
        InternalRelease();
        ptr_ = other;
    }

    T* Detach() noexcept {
        T* tmp = ptr_;
        ptr_ = nullptr;
        return tmp;
    }

    template <typename U>
    HRESULT As(ComPtr<U>* out) const noexcept {
        if (!out) return E_POINTER;
        out->Reset();
        if (!ptr_) return E_NOINTERFACE;
        return ptr_->QueryInterface(__uuidof(U),
                                    reinterpret_cast<void**>(out->GetAddressOf()));
    }

private:
    void InternalAddRef() const noexcept {
        if (ptr_) ptr_->AddRef();
    }

    void InternalRelease() noexcept {
        T* tmp = ptr_;
        if (tmp) {
            ptr_ = nullptr;
            tmp->Release();
        }
    }

    T* ptr_;
};

}  // namespace fsr4

using fsr4::ComPtr;
