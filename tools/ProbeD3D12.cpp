// Standalone D3D12 capability probe for the FSR4 INT8 investigation toolkit.
// This probe reports hardware capabilities only; it does not imply FSR4 support
// on any particular vendor or adapter.

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

namespace
{

class ComObject
{
public:
    ComObject() = default;
    ComObject(const ComObject&) = delete;
    ComObject& operator=(const ComObject&) = delete;

    ComObject(ComObject&& other) noexcept
        : m_ptr(other.m_ptr)
    {
        other.m_ptr = nullptr;
    }

    ComObject& operator=(ComObject&& other) noexcept
    {
        if (this != &other)
        {
            Reset();
            m_ptr = other.m_ptr;
            other.m_ptr = nullptr;
        }
        return *this;
    }

    ~ComObject()
    {
        Reset();
    }

    IUnknown* Get() const noexcept
    {
        return m_ptr;
    }

    template <typename T>
    T* As() const noexcept
    {
        return static_cast<T*>(m_ptr);
    }

    template <typename T>
    T** Put() noexcept
    {
        Reset();
        return reinterpret_cast<T**>(&m_ptr);
    }

    void Reset() noexcept
    {
        if (m_ptr != nullptr)
        {
            m_ptr->Release();
            m_ptr = nullptr;
        }
    }

private:
    IUnknown* m_ptr = nullptr;
};

struct OptionalString
{
    bool known = false;
    std::wstring value;
};

struct OptionalNumber
{
    bool known = false;
    std::uint64_t value = 0;
};

struct OptionalBoolean
{
    bool known = false;
    bool value = false;
};

struct AdapterReport
{
    UINT index = 0;
    OptionalString description;
    OptionalNumber vendorId;
    OptionalNumber deviceId;
    OptionalNumber dedicatedVideoMemoryMiB;
    OptionalString featureLevel;
    OptionalString highestShaderModel;
    OptionalBoolean waveOps;
    OptionalNumber minWaveLaneCount;
    OptionalNumber maxWaveLaneCount;
    OptionalNumber totalLaneCount;
    OptionalBoolean native16BitShaderOps;
};

void Diagnostic(const char* message, HRESULT result)
{
    std::fprintf(stderr, "ProbeD3D12: %s (HRESULT 0x%08lX)\n", message, static_cast<unsigned long>(result));
}

void AssignAscii(std::wstring& output, const char* value)
{
    output.clear();
    if (value != nullptr)
    {
        while (*value != '\0')
        {
            output.push_back(static_cast<wchar_t>(*value));
            ++value;
        }
    }
}

void AppendHexEscape(std::string& output, std::uint32_t value)
{
    static const char digits[] = "0123456789abcdef";
    output += "\\u";
    for (int shift = 12; shift >= 0; shift -= 4)
    {
        output.push_back(digits[(value >> shift) & 0x0Fu]);
    }
}

void AppendUtf8(std::string& output, std::uint32_t codePoint)
{
    if (codePoint <= 0x7Fu)
    {
        output.push_back(static_cast<char>(codePoint));
    }
    else if (codePoint <= 0x7FFu)
    {
        output.push_back(static_cast<char>(0xC0u | (codePoint >> 6)));
        output.push_back(static_cast<char>(0x80u | (codePoint & 0x3Fu)));
    }
    else if (codePoint <= 0xFFFFu)
    {
        output.push_back(static_cast<char>(0xE0u | (codePoint >> 12)));
        output.push_back(static_cast<char>(0x80u | ((codePoint >> 6) & 0x3Fu)));
        output.push_back(static_cast<char>(0x80u | (codePoint & 0x3Fu)));
    }
    else
    {
        output.push_back(static_cast<char>(0xF0u | (codePoint >> 18)));
        output.push_back(static_cast<char>(0x80u | ((codePoint >> 12) & 0x3Fu)));
        output.push_back(static_cast<char>(0x80u | ((codePoint >> 6) & 0x3Fu)));
        output.push_back(static_cast<char>(0x80u | (codePoint & 0x3Fu)));
    }
}

void AppendJsonString(std::string& output, const std::wstring& value)
{
    output.push_back('"');
    for (std::size_t index = 0; index < value.size(); ++index)
    {
        std::uint32_t codePoint = static_cast<std::uint32_t>(value[index]);
        if (codePoint >= 0xD800u && codePoint <= 0xDBFFu)
        {
            if (index + 1u < value.size())
            {
                const std::uint32_t low = static_cast<std::uint32_t>(value[index + 1u]);
                if (low >= 0xDC00u && low <= 0xDFFFu)
                {
                    codePoint = 0x10000u + ((codePoint - 0xD800u) << 10) + (low - 0xDC00u);
                    ++index;
                }
                else
                {
                    codePoint = 0xFFFDu;
                }
            }
            else
            {
                codePoint = 0xFFFDu;
            }
        }
        else if (codePoint >= 0xDC00u && codePoint <= 0xDFFFu)
        {
            codePoint = 0xFFFDu;
        }

        switch (codePoint)
        {
        case '"':
            output += "\\\"";
            break;
        case '\\':
            output += "\\\\";
            break;
        case '\b':
            output += "\\b";
            break;
        case '\f':
            output += "\\f";
            break;
        case '\n':
            output += "\\n";
            break;
        case '\r':
            output += "\\r";
            break;
        case '\t':
            output += "\\t";
            break;
        default:
            if (codePoint < 0x20u)
            {
                AppendHexEscape(output, codePoint);
            }
            else
            {
                AppendUtf8(output, codePoint);
            }
            break;
        }
    }
    output.push_back('"');
}

void AppendJsonKey(std::string& output, const char* key)
{
    output.push_back('"');
    output += key;
    output += "\":";
}

void AppendOptionalString(std::string& output, const OptionalString& value)
{
    if (value.known)
    {
        AppendJsonString(output, value.value);
    }
    else
    {
        output += "null";
    }
}

void AppendOptionalNumber(std::string& output, const OptionalNumber& value)
{
    if (value.known)
    {
        output += std::to_string(value.value);
    }
    else
    {
        output += "null";
    }
}

void AppendOptionalBoolean(std::string& output, const OptionalBoolean& value)
{
    if (!value.known)
    {
        output += "null";
    }
    else
    {
        output += value.value ? "true" : "false";
    }
}

const char* FeatureLevelName(D3D_FEATURE_LEVEL level)
{
    switch (level)
    {
#if defined(D3D12_SDK_VERSION) && (D3D12_SDK_VERSION >= 3)
    case D3D_FEATURE_LEVEL_12_2:
        return "12_2";
#endif
    case D3D_FEATURE_LEVEL_12_1:
        return "12_1";
    case D3D_FEATURE_LEVEL_12_0:
        return "12_0";
    case D3D_FEATURE_LEVEL_11_1:
        return "11_1";
    case D3D_FEATURE_LEVEL_11_0:
        return "11_0";
    case D3D_FEATURE_LEVEL_10_1:
        return "10_1";
    case D3D_FEATURE_LEVEL_10_0:
        return "10_0";
    case D3D_FEATURE_LEVEL_9_3:
        return "9_3";
    case D3D_FEATURE_LEVEL_9_2:
        return "9_2";
    case D3D_FEATURE_LEVEL_9_1:
        return "9_1";
    default:
        return nullptr;
    }
}

const char* ShaderModelName(D3D_SHADER_MODEL model)
{
    switch (model)
    {
#if defined(D3D12_SDK_VERSION) && (D3D12_SDK_VERSION >= 612)
    case D3D_SHADER_MODEL_6_9:
        return "6_9";
#endif
#if defined(D3D12_SDK_VERSION) && (D3D12_SDK_VERSION >= 606)
    case D3D_SHADER_MODEL_6_8:
        return "6_8";
#endif
#if defined(D3D12_SDK_VERSION) && (D3D12_SDK_VERSION >= 3)
    case D3D_SHADER_MODEL_6_7:
        return "6_7";
#endif
    case D3D_SHADER_MODEL_6_6:
        return "6_6";
    case D3D_SHADER_MODEL_6_5:
        return "6_5";
    case D3D_SHADER_MODEL_6_4:
        return "6_4";
    case D3D_SHADER_MODEL_6_3:
        return "6_3";
    case D3D_SHADER_MODEL_6_2:
        return "6_2";
    case D3D_SHADER_MODEL_6_1:
        return "6_1";
    case D3D_SHADER_MODEL_6_0:
        return "6_0";
    case D3D_SHADER_MODEL_5_1:
        return "5_1";
    default:
        return nullptr;
    }
}

std::vector<D3D_FEATURE_LEVEL> FeatureLevelsDescending()
{
    std::vector<D3D_FEATURE_LEVEL> levels;
#if defined(D3D12_SDK_VERSION) && (D3D12_SDK_VERSION >= 3)
    levels.push_back(D3D_FEATURE_LEVEL_12_2);
#endif
    levels.push_back(D3D_FEATURE_LEVEL_12_1);
    levels.push_back(D3D_FEATURE_LEVEL_12_0);
    levels.push_back(D3D_FEATURE_LEVEL_11_1);
    levels.push_back(D3D_FEATURE_LEVEL_11_0);
    return levels;
}

std::vector<D3D_SHADER_MODEL> ShaderModelsDescending()
{
    std::vector<D3D_SHADER_MODEL> models;
#if defined(D3D12_SDK_VERSION) && (D3D12_SDK_VERSION >= 612)
    models.push_back(D3D_SHADER_MODEL_6_9);
#endif
#if defined(D3D12_SDK_VERSION) && (D3D12_SDK_VERSION >= 606)
    models.push_back(D3D_SHADER_MODEL_6_8);
#endif
#if defined(D3D12_SDK_VERSION) && (D3D12_SDK_VERSION >= 3)
    models.push_back(D3D_SHADER_MODEL_6_7);
#endif
    models.push_back(D3D_SHADER_MODEL_6_6);
    models.push_back(D3D_SHADER_MODEL_6_5);
    models.push_back(D3D_SHADER_MODEL_6_4);
    models.push_back(D3D_SHADER_MODEL_6_3);
    models.push_back(D3D_SHADER_MODEL_6_2);
    models.push_back(D3D_SHADER_MODEL_6_1);
    models.push_back(D3D_SHADER_MODEL_6_0);
    models.push_back(D3D_SHADER_MODEL_5_1);
    return models;
}

void QueryFeatureLevel(ID3D12Device* device, AdapterReport& report)
{
    const std::vector<D3D_FEATURE_LEVEL> levels = FeatureLevelsDescending();
    D3D12_FEATURE_DATA_FEATURE_LEVELS data = {};
    data.NumFeatureLevels = static_cast<UINT>(levels.size());
    data.pFeatureLevelsRequested = levels.data();
    const HRESULT result = device->CheckFeatureSupport(
        D3D12_FEATURE_FEATURE_LEVELS, &data, sizeof(data));
    if (SUCCEEDED(result))
    {
        const char* name = FeatureLevelName(data.MaxSupportedFeatureLevel);
        if (name != nullptr)
        {
            report.featureLevel.known = true;
            AssignAscii(report.featureLevel.value, name);
        }
    }
    else
    {
        Diagnostic("feature-level query failed", result);
    }
}

void QueryShaderModel(ID3D12Device* device, AdapterReport& report)
{
    const std::vector<D3D_SHADER_MODEL> models = ShaderModelsDescending();
    for (const D3D_SHADER_MODEL model : models)
    {
        D3D12_FEATURE_DATA_SHADER_MODEL data = {};
        data.HighestShaderModel = model;
        const HRESULT result = device->CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL, &data, sizeof(data));
        if (SUCCEEDED(result))
        {
            const char* name = ShaderModelName(data.HighestShaderModel);
            if (name != nullptr)
            {
                report.highestShaderModel.known = true;
                AssignAscii(report.highestShaderModel.value, name);
            }
            return;
        }
        if (result != E_INVALIDARG && result != DXGI_ERROR_UNSUPPORTED)
        {
            Diagnostic("shader-model query failed", result);
            return;
        }
    }
}

void QueryOptions(ID3D12Device* device, AdapterReport& report)
{
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1 = {};
    const HRESULT options1Result = device->CheckFeatureSupport(
        D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1));
    if (SUCCEEDED(options1Result))
    {
        report.waveOps.known = true;
        report.waveOps.value = options1.WaveOps != FALSE;
        report.minWaveLaneCount.known = true;
        report.minWaveLaneCount.value = options1.WaveLaneCountMin;
        report.maxWaveLaneCount.known = true;
        report.maxWaveLaneCount.value = options1.WaveLaneCountMax;
        report.totalLaneCount.known = true;
        report.totalLaneCount.value = options1.TotalLaneCount;
    }
    else
    {
        Diagnostic("D3D12_OPTIONS1 query failed", options1Result);
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS4 options4 = {};
    const HRESULT options4Result = device->CheckFeatureSupport(
        D3D12_FEATURE_D3D12_OPTIONS4, &options4, sizeof(options4));
    if (SUCCEEDED(options4Result))
    {
        report.native16BitShaderOps.known = true;
        report.native16BitShaderOps.value = options4.Native16BitShaderOpsSupported != FALSE;
    }
    else
    {
        Diagnostic("D3D12_OPTIONS4 query failed", options4Result);
    }
}

void AppendAdapter(std::string& output, const AdapterReport& report)
{
    output.push_back('{');
    AppendJsonKey(output, "index");
    output += std::to_string(report.index);
    output.push_back(',');
    AppendJsonKey(output, "description");
    AppendOptionalString(output, report.description);
    output.push_back(',');
    AppendJsonKey(output, "vendorId");
    AppendOptionalNumber(output, report.vendorId);
    output.push_back(',');
    AppendJsonKey(output, "deviceId");
    AppendOptionalNumber(output, report.deviceId);
    output.push_back(',');
    AppendJsonKey(output, "dedicatedVideoMemoryMiB");
    AppendOptionalNumber(output, report.dedicatedVideoMemoryMiB);
    output.push_back(',');
    AppendJsonKey(output, "featureLevel");
    AppendOptionalString(output, report.featureLevel);
    output.push_back(',');
    AppendJsonKey(output, "highestShaderModel");
    AppendOptionalString(output, report.highestShaderModel);
    output.push_back(',');
    AppendJsonKey(output, "waveOps");
    AppendOptionalBoolean(output, report.waveOps);
    output.push_back(',');
    AppendJsonKey(output, "minWaveLaneCount");
    AppendOptionalNumber(output, report.minWaveLaneCount);
    output.push_back(',');
    AppendJsonKey(output, "maxWaveLaneCount");
    AppendOptionalNumber(output, report.maxWaveLaneCount);
    output.push_back(',');
    AppendJsonKey(output, "totalLaneCount");
    AppendOptionalNumber(output, report.totalLaneCount);
    output.push_back(',');
    AppendJsonKey(output, "native16BitShaderOps");
    AppendOptionalBoolean(output, report.native16BitShaderOps);
    output.push_back('}');
}

std::string BuildJson(const std::vector<AdapterReport>& adapters, const char* status, const char* error)
{
    std::string output;
    output.reserve(256u + adapters.size() * 256u);
    output += "{\"schemaVersion\":1,\"adapters\":[";
    for (std::size_t index = 0; index < adapters.size(); ++index)
    {
        if (index != 0u)
        {
            output.push_back(',');
        }
        AppendAdapter(output, adapters[index]);
    }
    output += "],\"status\":";
    std::wstring statusText;
    AssignAscii(statusText, status);
    AppendJsonString(output, statusText);
    output += ",\"error\":";
    if (error == nullptr)
    {
        output += "null";
    }
    else
    {
        std::wstring errorText;
        AssignAscii(errorText, error);
        AppendJsonString(output, errorText);
    }
    output += "}\n";
    return output;
}

bool PopulateAdapter(IDXGIAdapter1* adapter, UINT index, AdapterReport& report)
{
    DXGI_ADAPTER_DESC1 description = {};
    const HRESULT descriptionResult = adapter->GetDesc1(&description);
    if (FAILED(descriptionResult))
    {
        Diagnostic("adapter description query failed", descriptionResult);
        return false;
    }
    if ((description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u)
    {
        return false;
    }

    report.index = index;
    report.description.known = true;
    report.description.value.assign(description.Description);
    report.vendorId.known = true;
    report.vendorId.value = description.VendorId;
    report.deviceId.known = true;
    report.deviceId.value = description.DeviceId;
    report.dedicatedVideoMemoryMiB.known = true;
    report.dedicatedVideoMemoryMiB.value = static_cast<std::uint64_t>(description.DedicatedVideoMemory) / (1024u * 1024u);

    ComObject device;
    const std::vector<D3D_FEATURE_LEVEL> levels = FeatureLevelsDescending();
    HRESULT createResult = E_FAIL;
    for (const D3D_FEATURE_LEVEL level : levels)
    {
        createResult = D3D12CreateDevice(
            adapter, level, __uuidof(ID3D12Device), reinterpret_cast<void**>(device.Put<ID3D12Device>()));
        if (SUCCEEDED(createResult))
        {
            break;
        }
    }

    if (device.Get() == nullptr)
    {
        Diagnostic("D3D12 device creation failed for hardware adapter", createResult);
        return true;
    }

    QueryFeatureLevel(device.As<ID3D12Device>(), report);
    QueryShaderModel(device.As<ID3D12Device>(), report);
    QueryOptions(device.As<ID3D12Device>(), report);
    return true;
}

} // namespace

int main()
{
    std::vector<AdapterReport> adapters;
    const char* status = "ok";
    const char* error = nullptr;

    ComObject factory;
    HRESULT result = CreateDXGIFactory1(
        __uuidof(IDXGIFactory1), reinterpret_cast<void**>(factory.Put<IDXGIFactory1>()));
    if (FAILED(result))
    {
        Diagnostic("DXGI factory creation failed", result);
        status = "error";
        error = "CreateDXGIFactory1 failed";
    }
    else
    {
        IDXGIFactory1* factoryObject = factory.As<IDXGIFactory1>();
        for (UINT index = 0u;; ++index)
        {
            ComObject adapter;
            result = factoryObject->EnumAdapters1(index, adapter.Put<IDXGIAdapter1>());
            if (result == DXGI_ERROR_NOT_FOUND)
            {
                break;
            }
            if (FAILED(result))
            {
                Diagnostic("adapter enumeration failed", result);
                status = "error";
                error = "EnumAdapters1 failed";
                break;
            }

            AdapterReport report;
            if (PopulateAdapter(adapter.As<IDXGIAdapter1>(), index, report))
            {
                adapters.push_back(report);
            }
        }
        if (adapters.empty() && status[0] == 'o')
        {
            status = "no_adapters";
        }
    }

    const std::string json = BuildJson(adapters, status, error);
    std::fputs(json.c_str(), stdout);
    return 0;
}
