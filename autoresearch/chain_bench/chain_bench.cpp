// SPDX-License-Identifier: MIT
// Hot-reload D3D12 pass-graph benchmark & verifier for FSR 4 autoresearch.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include "../../provider/host/com_ptr.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct JsonVal {
    enum class Kind { Null, Bool, Num, Str, Arr, Obj } kind = Kind::Null;
    std::string s;
    bool b = false;
    std::vector<JsonVal> a;
    std::map<std::string, JsonVal> o;
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : x_(src) {}
    JsonVal parse() {
        JsonVal v = val();
        ws();
        if (p_ != x_.size()) fail("trailing bytes");
        return v;
    }

private:
    const std::string& x_;
    size_t p_ = 0;

    [[noreturn]] void fail(const char* m) const {
        throw std::runtime_error("JSON byte " + std::to_string(p_) + ": " + m);
    }
    void ws() {
        while (p_ < x_.size() && (x_[p_] == ' ' || x_[p_] == '\t' || x_[p_] == '\r' || x_[p_] == '\n'))
            ++p_;
    }
    bool eat(char c) {
        ws();
        if (p_ < x_.size() && x_[p_] == c) { ++p_; return true; }
        return false;
    }
    std::string str() {
        if (!eat('"')) fail("expected string");
        std::string out;
        while (p_ < x_.size()) {
            unsigned char c = static_cast<unsigned char>(x_[p_++]);
            if (c == '"') return out;
            if (c < 32) fail("control char");
            if (c != '\\') { out += static_cast<char>(c); continue; }
            if (p_ == x_.size()) fail("escape EOF");
            char e = x_[p_++];
            switch (e) {
                case '"': case '\\': case '/': out += e; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                default: fail("unsupported escape");
            }
        }
        fail("unterminated string");
    }
    JsonVal val() {
        ws();
        if (p_ == x_.size()) fail("unexpected EOF");
        JsonVal v;
        char c = x_[p_];
        if (c == '{') {
            v.kind = JsonVal::Kind::Obj;
            ++p_;
            ws();
            if (eat('}')) return v;
            do {
                ws();
                std::string key = str();
                if (!eat(':')) fail("expected colon");
                if (v.o.count(key)) fail("duplicate key");
                v.o.emplace(std::move(key), val());
            } while (eat(','));
            if (!eat('}')) fail("expected '}'");
            return v;
        }
        if (c == '[') {
            v.kind = JsonVal::Kind::Arr;
            ++p_;
            ws();
            if (eat(']')) return v;
            do { v.a.push_back(val()); } while (eat(','));
            if (!eat(']')) fail("expected ']'");
            return v;
        }
        if (c == '"') { v.kind = JsonVal::Kind::Str; v.s = str(); return v; }
        if (x_.compare(p_, 4, "true") == 0) { p_ += 4; v.kind = JsonVal::Kind::Bool; v.b = true; return v; }
        if (x_.compare(p_, 5, "false") == 0) { p_ += 5; v.kind = JsonVal::Kind::Bool; v.b = false; return v; }
        if (x_.compare(p_, 4, "null") == 0) { p_ += 4; return v; }
        size_t q = p_;
        if (c == '-') ++p_;
        while (p_ < x_.size() && std::isdigit(static_cast<unsigned char>(x_[p_]))) ++p_;
        if (p_ == q || (p_ == q + 1 && c == '-')) fail("expected value");
        if (p_ < x_.size() && x_[p_] == '.') {
            ++p_;
            while (p_ < x_.size() && std::isdigit(static_cast<unsigned char>(x_[p_]))) ++p_;
        }
        if (p_ < x_.size() && (x_[p_] == 'e' || x_[p_] == 'E')) {
            ++p_;
            if (p_ < x_.size() && (x_[p_] == '+' || x_[p_] == '-')) ++p_;
            while (p_ < x_.size() && std::isdigit(static_cast<unsigned char>(x_[p_]))) ++p_;
        }
        v.kind = JsonVal::Kind::Num;
        v.s = x_.substr(q, p_ - q);
        return v;
    }
};

const JsonVal& reqField(const JsonVal& j, const char* key, JsonVal::Kind k) {
    auto it = j.o.find(key);
    if (j.kind != JsonVal::Kind::Obj || it == j.o.end() || it->second.kind != k)
        throw std::runtime_error(std::string("missing/invalid field: ") + key);
    return it->second;
}

uint64_t reqU64(const JsonVal& j, const char* key) {
    const auto& v = reqField(j, key, JsonVal::Kind::Num);
    size_t n = 0;
    uint64_t q = std::stoull(v.s, &n);
    if (n != v.s.size()) throw std::runtime_error(std::string("invalid integer: ") + key);
    return q;
}

std::string reqStr(const JsonVal& j, const char* key) {
    return reqField(j, key, JsonVal::Kind::Str).s;
}

std::string readText(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open: " + p);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

std::vector<uint8_t> readBytes(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open binary: " + p);
    return {std::istreambuf_iterator<char>(f), {}};
}

std::string jsonEscape(const std::string& s) {
    std::ostringstream o;
    o << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') o << '\\' << static_cast<char>(c);
        else if (c < 32) o << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c);
        else o << static_cast<char>(c);
    }
    o << '"';
    return o.str();
}

std::string hex64(uint64_t x) {
    std::ostringstream o;
    o << std::hex << std::setw(16) << std::setfill('0') << x;
    return o.str();
}

std::string wideToUtf8(const wchar_t* s) {
    char b[512];
    int n = WideCharToMultiByte(CP_UTF8, 0, s, -1, b, sizeof(b), nullptr, nullptr);
    return n > 0 ? std::string(b) : "(unnamed)";
}

std::string toLower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string getEnvStr(const char* name) {
#ifdef _MSC_VER
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
    std::string out(buf);
    free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

bool selectAdapter(IDXGIFactory4* f, ComPtr<IDXGIAdapter1>& out, std::string& name,
                   const std::string& explicitNeedle = std::string()) {
    std::string needle = toLower(explicitNeedle.empty() ? getEnvStr("FSR411_ADAPTER") : explicitNeedle);
    ComPtr<IDXGIAdapter1> tu, match, first;
    std::string nt, nm, nf;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (f->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        if (FAILED(a->GetDesc1(&d)) || (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
        std::string s = wideToUtf8(d.Description);
        if (!first) { first = a; nf = s; }
        if (!tu && wcsstr(d.Description, L"1650")) { tu = a; nt = s; }
        if (!match && !needle.empty() && toLower(s).find(needle) != std::string::npos) { match = a; nm = s; }
    }
    if (!needle.empty() && match) { out = match; name = nm; }
    else if (tu) { out = tu; name = nt; }
    else if (first) { out = first; name = nf; }
    return static_cast<bool>(out);
}

void checkHr(HRESULT h, const char* what) {
    if (FAILED(h)) {
        std::ostringstream s;
        s << what << " failed (0x" << std::hex << static_cast<uint32_t>(h) << ")";
        throw std::runtime_error(s.str());
    }
}

ComPtr<ID3D12Resource> makeBuffer(ID3D12Device* dev, uint64_t n, D3D12_HEAP_TYPE ht,
                                  D3D12_RESOURCE_STATES st,
                                  D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = ht;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = n;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    checkHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&res)),
            "CreateCommittedResource");
    return res;
}

struct Pass {
    std::string name;
    ComPtr<ID3D12PipelineState> pso;
    std::string root;
    UINT x = 1, y = 1, z = 1;
    bool barrier = true;
};

struct Chain {
    std::string name;
    uint64_t scratch = 0, offset = 0, size = 0;
    std::vector<uint8_t> init, t18, cbv;
    std::vector<Pass> passes;
};

Chain loadChain(const std::string& path, ID3D12Device* dev,
                ID3D12RootSignature* epi, ID3D12RootSignature* comp, ID3D12RootSignature* nocbv) {
    JsonVal j = JsonParser(readText(path)).parse();
    Chain c;
    c.name = reqStr(j, "name");
    c.scratch = reqU64(j, "scratch_size");
    c.offset = reqU64(j, "compare_offset");
    c.size = reqU64(j, "compare_size");
    c.t18 = readBytes(reqStr(j, "t18_bin"));
    c.cbv = readBytes(reqStr(j, "cbv0_bin"));
    c.init = readBytes(reqStr(j, "u11_init_bin"));
    if (!c.scratch || (c.scratch % 4) || c.t18.empty() || c.cbv.size() > 512 ||
        c.init.size() > c.scratch || c.offset > c.scratch || c.size > c.scratch - c.offset || c.size == 0) {
        throw std::runtime_error("invalid chain buffer sizes");
    }
    if (c.init.size() < c.scratch) c.init.resize(static_cast<size_t>(c.scratch), 0);
    if (c.t18.size() % 4) c.t18.resize((c.t18.size() + 3) & ~size_t(3), 0);
    c.cbv.resize(512, 0);

    const auto& ps = reqField(j, "passes", JsonVal::Kind::Arr);
    if (ps.a.empty()) throw std::runtime_error("chain must contain passes");
    for (const auto& q : ps.a) {
        Pass p;
        p.name = reqStr(q, "name");
        p.root = reqStr(q, "root");
        if (p.root != "epi" && p.root != "compute" && p.root != "nocbv")
            throw std::runtime_error("unknown root: " + p.root);
        const auto& dis = reqField(q, "dispatch", JsonVal::Kind::Arr);
        if (dis.a.size() != 3) throw std::runtime_error("dispatch must have 3 integers");
        p.x = static_cast<UINT>(std::stoul(dis.a[0].s));
        p.y = static_cast<UINT>(std::stoul(dis.a[1].s));
        p.z = static_cast<UINT>(std::stoul(dis.a[2].s));
        if (!p.x || !p.y || !p.z) throw std::runtime_error("dispatch dimensions must be nonzero");
        auto bi = q.o.find("barrier_after");
        p.barrier = (bi == q.o.end()) ? true : (bi->second.kind == JsonVal::Kind::Bool ? bi->second.b : true);
        auto dx = readBytes(reqStr(q, "dxbc"));
        if (dx.empty()) throw std::runtime_error("empty DXBC");
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = (p.root == "epi") ? epi : (p.root == "compute" ? comp : nocbv);
        pd.CS = {dx.data(), dx.size()};
        checkHr(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p.pso)), "CreateComputePipelineState");
        c.passes.push_back(std::move(p));
    }
    return c;
}

struct Gpu {
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    uint64_t serial = 0, freq = 0;

    ComPtr<ID3D12RootSignature> epi, compute, nocbv;
    ComPtr<ID3D12DescriptorHeap> desc;
    ComPtr<ID3D12DescriptorHeap> clearCpuHeap;
    UINT inc = 0;
    ComPtr<ID3D12Resource> scratch, initSrc, t18A, t18B, cbv, readback, flush;
    uint64_t scratchSize = 0, flushSize = 0;

    ~Gpu() { if (event) CloseHandle(event); }

    void wait() {
        checkHr(queue->Signal(fence.Get(), ++serial), "queue signal");
        if (fence->GetCompletedValue() < serial) {
            checkHr(fence->SetEventOnCompletion(serial, event), "fence event");
            WaitForSingleObject(event, INFINITE);
        }
    }
    void resetList() {
        checkHr(alloc->Reset(), "allocator reset");
        checkHr(list->Reset(alloc.Get(), nullptr), "list reset");
    }
    void submit() {
        checkHr(list->Close(), "list close");
        ID3D12CommandList* ls[] = {list.Get()};
        queue->ExecuteCommandLists(1, ls);
        wait();
    }
    void rootInit() {
        auto makeRoot = [&](bool hasSrv, bool hasRootCbv) {
            D3D12_DESCRIPTOR_RANGE r[2]{};
            r[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
            r[0].NumDescriptors = 12;
            r[0].BaseShaderRegister = 0;
            r[0].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

            D3D12_ROOT_PARAMETER p[3]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            p[0].DescriptorTable = {1, &r[0]};
            p[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            UINT n = 1;

            if (hasSrv) {
                r[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                r[1].NumDescriptors = 19;
                r[1].BaseShaderRegister = 0;
                r[1].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
                p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                p[1].DescriptorTable = {1, &r[1]};
                p[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                n = 2;
            }
            if (hasRootCbv) {
                p[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
                p[n].Descriptor.ShaderRegister = 0;
                p[n].Descriptor.RegisterSpace = 0;
                p[n].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++n;
            }
            D3D12_ROOT_SIGNATURE_DESC d{};
            d.NumParameters = n;
            d.pParameters = p;
            ComPtr<ID3DBlob> blob, err;
            checkHr(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err),
                    "SerializeRootSignature");
            ComPtr<ID3D12RootSignature> rs;
            checkHr(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs)),
                    "CreateRootSignature");
            return rs;
        };
        epi = makeRoot(false, true);
        compute = makeRoot(true, true);
        nocbv = makeRoot(true, false);
    }

    void setup(const Chain& ca, const Chain* cb, uint64_t requestedFlush) {
        scratchSize = ca.scratch;
        scratch = makeBuffer(dev.Get(), scratchSize, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        initSrc = makeBuffer(dev.Get(), scratchSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        const size_t t18ASz = std::max<size_t>(4, ca.t18.size());
        t18A = makeBuffer(dev.Get(), t18ASz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        const size_t t18BSz = cb ? std::max<size_t>(4, cb->t18.size()) : t18ASz;
        if (cb) {
            t18B = makeBuffer(dev.Get(), t18BSz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        cbv = makeBuffer(dev.Get(), 512, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        readback = makeBuffer(dev.Get(), scratchSize, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        {
            void* p = nullptr;
            D3D12_RANGE z{0, 0};
            checkHr(cbv->Map(0, &z, &p), "map cbv");
            memcpy(p, ca.cbv.data(), 512);
            cbv->Unmap(0, nullptr);
        }

        auto upInit = makeBuffer(dev.Get(), scratchSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto upT18A = makeBuffer(dev.Get(), t18ASz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        ComPtr<ID3D12Resource> upT18B;
        if (cb) upT18B = makeBuffer(dev.Get(), t18BSz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto fillUpload = [](ID3D12Resource* r, const std::vector<uint8_t>& v, size_t n) {
            void* p = nullptr;
            D3D12_RANGE z{0, 0};
            checkHr(r->Map(0, &z, &p), "map upload");
            memset(p, 0, n);
            memcpy(p, v.data(), v.size());
            r->Unmap(0, nullptr);
        };
        fillUpload(upInit.Get(), ca.init, static_cast<size_t>(scratchSize));
        fillUpload(upT18A.Get(), ca.t18, t18ASz);
        if (cb) fillUpload(upT18B.Get(), cb->t18, t18BSz);

        // Descriptor heap:
        //   slots  0..11 = UAVs (u0..u11)
        //   slots 12..30 = SRVs for Chain A (t0..t18 -> t18A)
        //   slot  31     = flush UAV
        //   slots 32..50 = SRVs for Chain B (t0..t18 -> t18B, or t18A if single)
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 52;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        checkHr(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&desc)), "CreateDescriptorHeap");
        inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        D3D12_CPU_DESCRIPTOR_HANDLE base = desc->GetCPUDescriptorHandleForHeapStart();
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
        u.Format = DXGI_FORMAT_R32_TYPELESS;
        u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        u.Buffer.NumElements = static_cast<UINT>(scratchSize / 4);
        u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        for (UINT i = 0; i < 12; ++i) {
            auto h = base;
            h.ptr += static_cast<SIZE_T>(i) * inc;
            dev->CreateUnorderedAccessView(scratch.Get(), nullptr, &u, h);
        }

        auto fillSrvs = [&](UINT startSlot, ID3D12Resource* res, size_t sz) {
            D3D12_SHADER_RESOURCE_VIEW_DESC s{};
            s.Format = DXGI_FORMAT_R32_TYPELESS;
            s.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            s.Buffer.NumElements = static_cast<UINT>(sz / 4);
            s.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            for (UINT i = 0; i < 19; ++i) {
                auto h = base;
                h.ptr += static_cast<SIZE_T>(startSlot + i) * inc;
                dev->CreateShaderResourceView(res, &s, h);
            }
        };
        fillSrvs(12, t18A.Get(), t18ASz);
        fillSrvs(32, cb ? t18B.Get() : t18A.Get(), cb ? t18BSz : t18ASz);

        if (requestedFlush) {
            flushSize = std::max<uint64_t>(4096, requestedFlush);
            if (flushSize / 4 > UINT_MAX) throw std::runtime_error("flush buffer exceeds raw UAV limit");
            flush = makeBuffer(dev.Get(), flushSize, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            D3D12_DESCRIPTOR_HEAP_DESC chd{};
            chd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            chd.NumDescriptors = 1;
            chd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
            checkHr(dev->CreateDescriptorHeap(&chd, IID_PPV_ARGS(&clearCpuHeap)), "CreateCpuClearHeap");
            D3D12_UNORDERED_ACCESS_VIEW_DESC fu{};
            fu.Format = DXGI_FORMAT_R32_TYPELESS;
            fu.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            fu.Buffer.NumElements = static_cast<UINT>(flushSize / 4);
            fu.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            auto gpuSlot = base;
            gpuSlot.ptr += static_cast<SIZE_T>(31) * inc;
            dev->CreateUnorderedAccessView(flush.Get(), nullptr, &fu, gpuSlot);
            dev->CreateUnorderedAccessView(flush.Get(), nullptr, &fu,
                                           clearCpuHeap->GetCPUDescriptorHandleForHeapStart());
        }

        resetList();
        list->CopyResource(initSrc.Get(), upInit.Get());
        D3D12_RESOURCE_BARRIER ib{};
        ib.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ib.Transition.pResource = initSrc.Get();
        ib.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        ib.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        ib.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list->ResourceBarrier(1, &ib);

        list->CopyResource(t18A.Get(), upT18A.Get());
        D3D12_RESOURCE_BARRIER tb{};
        tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tb.Transition.pResource = t18A.Get();
        tb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        tb.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        list->ResourceBarrier(1, &tb);

        if (cb) {
            list->CopyResource(t18B.Get(), upT18B.Get());
            tb.Transition.pResource = t18B.Get();
            list->ResourceBarrier(1, &tb);
        }
        submit();
    }
};

void recordPassChain(Gpu& g, const Chain& c, UINT srvStartSlot, bool withTimestamps, ID3D12QueryHeap* q,
                     UINT qbase, uint64_t flushBytes, bool copyReadback) {
    g.resetList();
    g.list->SetDescriptorHeaps(1, g.desc.GetAddressOf());

    if (flushBytes && g.flush) {
        D3D12_CPU_DESCRIPTOR_HANDLE cpuH = g.clearCpuHeap->GetCPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE gpuH = g.desc->GetGPUDescriptorHandleForHeapStart();
        gpuH.ptr += static_cast<UINT64>(31) * g.inc;
        UINT zeros[4] = {0, 0, 0, 0};
        g.list->ClearUnorderedAccessViewUint(gpuH, cpuH, g.flush.Get(), zeros, 0, nullptr);
        D3D12_RESOURCE_BARRIER fb{};
        fb.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        fb.UAV.pResource = g.flush.Get();
        g.list->ResourceBarrier(1, &fb);
    }

    // Reset scratch_ from immutable initSrc_ BEFORE timed window starts.
    D3D12_RESOURCE_BARRIER sb{};
    sb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    sb.Transition.pResource = g.scratch.Get();
    sb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    sb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    sb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    g.list->ResourceBarrier(1, &sb);
    g.list->CopyResource(g.scratch.Get(), g.initSrc.Get());
    sb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    sb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    g.list->ResourceBarrier(1, &sb);

    D3D12_GPU_DESCRIPTOR_HANDLE gpuBase = g.desc->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE srvBase = gpuBase;
    srvBase.ptr += static_cast<UINT64>(srvStartSlot) * g.inc;

    for (size_t i = 0; i < c.passes.size(); ++i) {
        const auto& p = c.passes[i];
        if (withTimestamps)
            g.list->EndQuery(q, D3D12_QUERY_TYPE_TIMESTAMP, qbase + static_cast<UINT>(i));
        g.list->SetPipelineState(p.pso.Get());
        if (p.root == "epi") {
            g.list->SetComputeRootSignature(g.epi.Get());
            g.list->SetComputeRootDescriptorTable(0, gpuBase);
            g.list->SetComputeRootConstantBufferView(1, g.cbv->GetGPUVirtualAddress());
        } else if (p.root == "compute") {
            g.list->SetComputeRootSignature(g.compute.Get());
            g.list->SetComputeRootDescriptorTable(0, gpuBase);
            g.list->SetComputeRootDescriptorTable(1, srvBase);
            g.list->SetComputeRootConstantBufferView(2, g.cbv->GetGPUVirtualAddress());
        } else {
            g.list->SetComputeRootSignature(g.nocbv.Get());
            g.list->SetComputeRootDescriptorTable(0, gpuBase);
            g.list->SetComputeRootDescriptorTable(1, srvBase);
        }
        g.list->Dispatch(p.x, p.y, p.z);
        if (p.barrier) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            b.UAV.pResource = g.scratch.Get();
            g.list->ResourceBarrier(1, &b);
        }
    }
    if (withTimestamps)
        g.list->EndQuery(q, D3D12_QUERY_TYPE_TIMESTAMP, qbase + static_cast<UINT>(c.passes.size()));

    if (copyReadback) {
        sb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        sb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        g.list->ResourceBarrier(1, &sb);
        g.list->CopyBufferRegion(g.readback.Get(), 0, g.scratch.Get(), 0, g.scratchSize);
        sb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        sb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        g.list->ResourceBarrier(1, &sb);
    }
}

struct Metrics {
    uint64_t mismatch = 0;
    uint64_t total_bytes = 0;
    int maxabs = 0;
    double mae = 0.0;
    double psnr = 999.0;
    double mismatch_pct = 0.0;
    double signed_bias = 0.0;
    uint64_t hist_d1 = 0;
    uint64_t hist_d2 = 0;
    uint64_t hist_d3_4 = 0;
    uint64_t hist_gt4 = 0;
};

Metrics compareSlices(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) throw std::runtime_error("reference size differs from compare_size");
    Metrics m;
    m.total_bytes = static_cast<uint64_t>(a.size());
    double sum = 0.0, sq = 0.0, signed_sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++m.mismatch;
        int av = static_cast<int>(static_cast<int8_t>(a[i]));
        int bv = static_cast<int>(static_cast<int8_t>(b[i]));
        int diff = av - bv;
        signed_sum += static_cast<double>(diff);
        int d = std::abs(diff);
        m.maxabs = std::max(m.maxabs, d);
        sum += d;
        sq += static_cast<double>(d) * d;
        if (d == 1) ++m.hist_d1;
        else if (d == 2) ++m.hist_d2;
        else if (d >= 3 && d <= 4) ++m.hist_d3_4;
        else if (d > 4) ++m.hist_gt4;
    }
    if (!a.empty()) {
        const double n = static_cast<double>(a.size());
        m.mae = sum / n;
        m.signed_bias = signed_sum / n;
        m.mismatch_pct = 100.0 * static_cast<double>(m.mismatch) / n;
        double rmse = std::sqrt(sq / n);
        m.psnr = rmse > 0.0 ? 20.0 * std::log10(255.0 / rmse) : 999.0;
    }
    return m;
}

uint64_t fnv1a(const std::vector<uint8_t>& v) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t c : v) { h ^= c; h *= 1099511628211ull; }
    return h;
}

std::vector<uint8_t> runCorrectness(Gpu& g, const Chain& c, UINT srvStartSlot) {
    recordPassChain(g, c, srvStartSlot, false, nullptr, 0, 0, true);
    g.submit();
    void* p = nullptr;
    D3D12_RANGE r{static_cast<SIZE_T>(c.offset), static_cast<SIZE_T>(c.offset + c.size)};
    checkHr(g.readback->Map(0, &r, &p), "map readback");
    const auto* bp = static_cast<const uint8_t*>(p);
    std::vector<uint8_t> out(bp + c.offset, bp + c.offset + c.size);
    D3D12_RANGE z{0, 0};
    g.readback->Unmap(0, &z);
    return out;
}

struct Stats {
    double med = 0, p05 = 0, p95 = 0, mean = 0, sd = 0;
    std::vector<double> pair;
};

double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t i = static_cast<size_t>(std::floor(q * static_cast<double>(v.size() - 1)));
    return v[i];
}

Stats computeStats(const std::vector<double>& v) {
    Stats s;
    if (v.empty()) return s;
    s.med = quantile(v, 0.50);
    s.p05 = quantile(v, 0.05);
    s.p95 = quantile(v, 0.95);
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double acc = 0.0;
    for (double x : v) acc += (x - s.mean) * (x - s.mean);
    s.sd = std::sqrt(acc / static_cast<double>(v.size()));
    return s;
}

std::vector<double> timeLeg(Gpu& g, const Chain& c, UINT srvStartSlot, int iters, uint64_t flushBytes,
                            std::vector<std::vector<double>>& passSamples) {
    const UINT qPerIter = static_cast<UINT>(c.passes.size() + 1);
    D3D12_QUERY_HEAP_DESC qd{};
    qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qd.Count = static_cast<UINT>(iters) * qPerIter;
    ComPtr<ID3D12QueryHeap> qh;
    checkHr(g.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)), "CreateQueryHeap");
    auto rb = makeBuffer(g.dev.Get(), static_cast<uint64_t>(qd.Count) * sizeof(uint64_t),
                         D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    for (int i = 0; i < iters; ++i) {
        const UINT qbase = static_cast<UINT>(i) * qPerIter;
        recordPassChain(g, c, srvStartSlot, true, qh.Get(), qbase, flushBytes, false);
        g.list->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qbase, qPerIter,
                                 rb.Get(), static_cast<uint64_t>(qbase) * sizeof(uint64_t));
        g.submit();
    }

    void* p = nullptr;
    D3D12_RANGE r{0, static_cast<SIZE_T>(qd.Count) * sizeof(uint64_t)};
    checkHr(rb->Map(0, &r, &p), "map timestamp readback");
    const auto* t = static_cast<const uint64_t*>(p);

    std::vector<double> totals;
    totals.reserve(static_cast<size_t>(iters));
    passSamples.assign(c.passes.size(), {});
    for (int i = 0; i < iters; ++i) {
        size_t b = static_cast<size_t>(i) * qPerIter;
        totals.push_back(static_cast<double>(t[b + c.passes.size()] - t[b]) * 1e6 / static_cast<double>(g.freq));
        for (size_t j = 0; j < c.passes.size(); ++j) {
            passSamples[j].push_back(static_cast<double>(t[b + j + 1] - t[b + j]) * 1e6 / static_cast<double>(g.freq));
        }
    }
    D3D12_RANGE z{0, 0};
    rb->Unmap(0, &z);
    return totals;
}

std::string statsJson(const std::string& name, size_t n, const Stats& s,
                      const std::vector<std::vector<double>>& passes, const Chain& c) {
    std::ostringstream o;
    o << std::setprecision(10)
      << "{\"name\":" << jsonEscape(name)
      << ",\"num_passes\":" << n
      << ",\"median_us\":" << s.med
      << ",\"p05_us\":" << s.p05
      << ",\"p95_us\":" << s.p95
      << ",\"mean_us\":" << s.mean
      << ",\"std_us\":" << s.sd
      << ",\"pair_medians_us\":[";
    for (size_t i = 0; i < s.pair.size(); ++i) {
        if (i) o << ',';
        o << s.pair[i];
    }
    o << "],\"per_pass\":[";
    for (size_t i = 0; i < passes.size(); ++i) {
        if (i) o << ',';
        auto ps = computeStats(passes[i]);
        o << "{\"name\":" << jsonEscape(c.passes[i].name)
          << ",\"median_us\":" << ps.med
          << ",\"p05_us\":" << ps.p05
          << ",\"p95_us\":" << ps.p95
          << ",\"share_pct\":" << (s.med > 0.0 ? 100.0 * ps.med / s.med : 0.0) << "}";
    }
    o << "]}";
    return o.str();
}

struct Options {
    std::string a, b, ref, dump, jsonOut, adapter;
    int warmup = 20, iters = 50, pairs = 5, flushMb = 0;
    bool stablePower = false, correctnessOnly = false;
};

Options parseArgs(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nextVal = [&]() {
            if (++i >= argc) throw std::runtime_error("missing value for " + k);
            return std::string(argv[i]);
        };
        if (k == "--chain") o.a = nextVal();
        else if (k == "--chain-b") o.b = nextVal();
        else if (k == "--ref-out") o.ref = nextVal();
        else if (k == "--dump-out") o.dump = nextVal();
        else if (k == "--json-out") o.jsonOut = nextVal();
        else if (k == "--adapter") o.adapter = nextVal();
        else if (k == "--warmup") o.warmup = std::stoi(nextVal());
        else if (k == "--iters") o.iters = std::stoi(nextVal());
        else if (k == "--pairs") o.pairs = std::stoi(nextVal());
        else if (k == "--flush-mb") o.flushMb = std::stoi(nextVal());
        else if (k == "--stable-power") o.stablePower = true;
        else if (k == "--correctness-only") o.correctnessOnly = true;
        else throw std::runtime_error("unknown option: " + k);
    }
    if (o.a.empty() || o.warmup < 0 || o.iters < 1 || o.pairs < 1 || o.flushMb < 0)
        throw std::runtime_error("invalid CLI: --chain required, iters/pairs >= 1");
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options o = parseArgs(argc, argv);

        ComPtr<IDXGIFactory4> factory;
        checkHr(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> adapter;
        std::string adapterName;
        if (!selectAdapter(factory.Get(), adapter, adapterName, o.adapter))
            throw std::runtime_error("no hardware adapter found");

        Gpu g;
        checkHr(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&g.dev)), "D3D12CreateDevice");

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        checkHr(g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue)), "CreateCommandQueue");
        checkHr(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.alloc)),
                "CreateCommandAllocator");
        checkHr(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.alloc.Get(), nullptr,
                                         IID_PPV_ARGS(&g.list)), "CreateCommandList");
        checkHr(g.list->Close(), "close initial list");
        checkHr(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence)), "CreateFence");
        g.event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
        if (!g.event) throw std::runtime_error("CreateEvent failed");
        checkHr(g.queue->GetTimestampFrequency(&g.freq), "GetTimestampFrequency");
        g.rootInit();

        Chain ca = loadChain(o.a, g.dev.Get(), g.epi.Get(), g.compute.Get(), g.nocbv.Get());
        Chain cb;
        const bool hasB = !o.b.empty();
        if (hasB) {
            cb = loadChain(o.b, g.dev.Get(), g.epi.Get(), g.compute.Get(), g.nocbv.Get());
            if (cb.scratch != ca.scratch || cb.offset != ca.offset || cb.size != ca.size ||
                cb.init != ca.init || cb.cbv != ca.cbv) {
                throw std::runtime_error("A/B chains must share identical scratch/init/cbv inputs");
            }
        }
        const uint64_t flushBytes = static_cast<uint64_t>(o.flushMb) * 1024ull * 1024ull;
        g.setup(ca, hasB ? &cb : nullptr, flushBytes);

        bool stableOk = o.stablePower && SUCCEEDED(g.dev->SetStablePowerState(TRUE));

        auto va = runCorrectness(g, ca, 12);
        std::vector<uint8_t> vb;
        if (hasB) vb = runCorrectness(g, cb, 32);

        std::vector<uint8_t> ref;
        if (!o.ref.empty()) {
            ref = readBytes(o.ref);
            if (ref.size() != ca.size) throw std::runtime_error("ref-out size != compare_size");
        }

        Metrics m;
        bool haveCmp = !ref.empty() || !vb.empty();
        if (haveCmp) {
            const auto& lhs = !ref.empty() ? (vb.empty() ? va : vb) : vb;
            const auto& rhs = !ref.empty() ? ref : va;
            m = compareSlices(lhs, rhs);
        }

        if (!o.dump.empty()) {
            std::ofstream d(o.dump, std::ios::binary);
            d.write(reinterpret_cast<const char*>(va.data()), static_cast<std::streamsize>(va.size()));
            if (!d) throw std::runtime_error("failed writing dump-out");
        }

        Stats sa, sb;
        std::vector<std::vector<double>> spa, spb;
        if (!o.correctnessOnly) {
            for (int i = 0; i < o.warmup; ++i) {
                recordPassChain(g, ca, 12, false, nullptr, 0, flushBytes, false);
                g.submit();
                if (hasB) {
                    recordPassChain(g, cb, 32, false, nullptr, 0, flushBytes, false);
                    g.submit();
                }
            }
            if (!hasB) {
                auto v = timeLeg(g, ca, 12, o.iters, flushBytes, spa);
                sa = computeStats(v);
            } else {
                std::vector<double> av, bv;
                std::vector<std::vector<double>> pairA, pairB;
                for (int p = 0; p < o.pairs; ++p) {
                    std::vector<double> x, y;
                    std::vector<std::vector<double>> px, py;
                    if ((p & 1) == 0) {
                        x = timeLeg(g, ca, 12, o.iters, flushBytes, px);
                        y = timeLeg(g, cb, 32, o.iters, flushBytes, py);
                    } else {
                        y = timeLeg(g, cb, 32, o.iters, flushBytes, py);
                        x = timeLeg(g, ca, 12, o.iters, flushBytes, px);
                    }
                    av.insert(av.end(), x.begin(), x.end());
                    bv.insert(bv.end(), y.begin(), y.end());
                    if (spa.empty()) { spa.resize(px.size()); spb.resize(py.size()); }
                    for (size_t pi = 0; pi < px.size(); ++pi) spa[pi].insert(spa[pi].end(), px[pi].begin(), px[pi].end());
                    for (size_t pi = 0; pi < py.size(); ++pi) spb[pi].insert(spb[pi].end(), py[pi].begin(), py[pi].end());
                    pairA.push_back(std::move(x));
                    pairB.push_back(std::move(y));
                }
                sa = computeStats(av);
                sb = computeStats(bv);
                for (auto& v : pairA) sa.pair.push_back(quantile(v, 0.5));
                for (auto& v : pairB) sb.pair.push_back(quantile(v, 0.5));
            }
        }

        std::ostringstream out;
        out << std::setprecision(10)
            << "{\"schema\":\"chain_bench_v1\""
            << ",\"adapter\":" << jsonEscape(adapterName)
            << ",\"timestamp_freq_hz\":" << g.freq
            << ",\"stable_power_requested\":" << (o.stablePower ? "true" : "false")
            << ",\"stable_power_enabled\":" << (stableOk ? "true" : "false")
            << ",\"device_removed_reason\":\"0x" << std::hex << static_cast<uint32_t>(g.dev->GetDeviceRemovedReason()) << std::dec << "\""
            << ",\"mode\":" << jsonEscape(o.b.empty() ? "single" : "ab")
            << ",\"correctness\":{\"a_fnv1a\":" << jsonEscape(hex64(fnv1a(va)))
            << ",\"b_fnv1a\":" << jsonEscape(vb.empty() ? "" : hex64(fnv1a(vb)))
            << ",\"compare_offset\":" << ca.offset
            << ",\"compare_size\":" << ca.size
            << ",\"exact\":" << (!haveCmp || m.mismatch == 0 ? "true" : "false")
            << ",\"mismatch_bytes\":" << (haveCmp ? m.mismatch : 0)
            << ",\"mismatch_pct\":" << (haveCmp ? m.mismatch_pct : 0.0)
            << ",\"max_abs_i8\":" << (haveCmp ? m.maxabs : 0)
            << ",\"mae_i8\":" << (haveCmp ? m.mae : 0.0)
            << ",\"signed_bias\":" << (haveCmp ? m.signed_bias : 0.0)
            << ",\"psnr_db\":" << (haveCmp ? (m.psnr >= 999.0 ? "null" : std::to_string(m.psnr)) : "null")
            << ",\"hist_d1\":" << (haveCmp ? m.hist_d1 : 0)
            << ",\"hist_d2\":" << (haveCmp ? m.hist_d2 : 0)
            << ",\"hist_d3_4\":" << (haveCmp ? m.hist_d3_4 : 0)
            << ",\"hist_gt4\":" << (haveCmp ? m.hist_gt4 : 0)
            << ",\"total_bytes\":" << (haveCmp ? m.total_bytes : 0) << "}"
            << ",\"chain_a\":" << statsJson(ca.name, ca.passes.size(), sa, spa, ca);
        if (!o.b.empty()) {
            out << ",\"chain_b\":" << statsJson(cb.name, cb.passes.size(), sb, spb, cb)
                << ",\"ab_summary\":{\"delta_us\":" << (sb.med - sa.med)
                << ",\"speedup_pct\":" << (sa.med > 0.0 ? (sa.med - sb.med) / sa.med * 100.0 : 0.0)
                << ",\"pair_deltas_us\":[";
            std::vector<double> deltas;
            for (size_t i = 0; i < std::min(sa.pair.size(), sb.pair.size()); ++i) {
                deltas.push_back(sb.pair[i] - sa.pair[i]);
                if (i) out << ',';
                out << deltas.back();
            }
            double mean = deltas.empty() ? 0.0 : std::accumulate(deltas.begin(), deltas.end(), 0.0) / static_cast<double>(deltas.size());
            double sd = 0.0;
            for (double x : deltas) sd += (x - mean) * (x - mean);
            sd = deltas.size() > 1 ? std::sqrt(sd / static_cast<double>(deltas.size() - 1)) : 0.0;
            double tStat = (sd > 0.0 && deltas.size() > 1) ? (mean / (sd / std::sqrt(static_cast<double>(deltas.size())))) : 0.0;
            out << "],\"paired_t_stat\":" << tStat << "}";
        }
        out << "}";
        std::string result = out.str();
        std::cout << result << "\n";
        if (!o.jsonOut.empty()) {
            std::ofstream fOut(o.jsonOut, std::ios::binary);
            fOut << result << "\n";
            if (!fOut) throw std::runtime_error("failed writing json-out");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "chain_bench: " << e.what() << "\n";
        return 2;
    }
}
