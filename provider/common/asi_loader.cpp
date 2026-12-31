// SPDX-License-Identifier: MIT
// OptiScaler ASI loader: fsr4_reimpl.asi
//
// Loads the FSR 4.1.2 Lite provider DLL next to the .asi (or in
// <asi_dir>\fsr4_reimpl\), registers it as an OptiScaler FFX provider
// (OptiProvider_Ffx) and forwards OptiPluginInit so the provider DLL's own
// "FSR4 Reimpl" tab/settings code is used without duplication.
//
// The OptiScaler sample exports only OptiPluginInit (no InitializeASI is
// required); this loader does the same.
#include "third_party/optiscaler_plugin.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <wchar.h>
#include <string.h>

namespace {

const wchar_t kProviderDll[] = L"amd_fidelityfx_upscaler_dx12.dll";
const wchar_t kProviderSubdir[] = L"fsr4_reimpl";

struct FfxExport {
    const char* name;
    WORD ordinal;
};

const FfxExport kFfxExports[] = {
    {"ffxConfigure", 1},
    {"ffxCreateContext", 2},
    {"ffxDestroyContext", 3},
    {"ffxDispatch", 4},
    {"ffxQuery", 5},
};
const int kFfxExportCount = static_cast<int>(sizeof(kFfxExports) / sizeof(kFfxExports[0]));

// Kept alive for the process lifetime: OptiScaler stores getProc and calls it
// long after init, so the provider module must never be unloaded.
HMODULE g_provider = nullptr;

void LogMsg(const OptiPluginApi* api, OptiPlugin* plugin, OptiLogLevel level, const char* msg) {
    if (api && plugin && OPTI_API_HAS(api, Log)) {
        api->Log(plugin, level, msg);
    }
}

void Append(wchar_t* dst, size_t cap, const wchar_t* src) {
    const size_t len = wcslen(dst);
    if (len >= cap) return;
    size_t n = wcslen(src);
    if (n > cap - len - 1) n = cap - len - 1;
    wmemcpy(dst + len, src, n);
    dst[len + n] = L'\0';
}

// Directory containing this .asi module (via GetModuleHandleExW FROM_ADDRESS,
// no DllMain state needed).
bool ModuleDir(wchar_t* dir, size_t cap) {
    static const char kAnchor = 0;
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&kAnchor), &self) ||
        !self) {
        return false;
    }
    wchar_t path[32768];
    const DWORD n = GetModuleFileNameW(self, path, static_cast<DWORD>(sizeof(path) / sizeof(path[0])));
    if (n == 0 || n >= sizeof(path) / sizeof(path[0])) return false;
    DWORD slash = n;
    while (slash > 0 && path[slash - 1] != L'\\' && path[slash - 1] != L'/') --slash;
    if (slash == 0) return false;
    // Strip the trailing separator so callers can always append "\component".
    while (slash > 0 && (path[slash - 1] == L'\\' || path[slash - 1] == L'/')) --slash;
    if (slash == 0 || slash >= cap) return false;
    wmemcpy(dir, path, slash);
    dir[slash] = L'\0';
    return true;
}

HMODULE TryLoad(const wchar_t* dir, bool subdir) {
    wchar_t path[32768];
    path[0] = L'\0';
    const size_t cap = sizeof(path) / sizeof(path[0]);
    Append(path, cap, dir);
    if (subdir) {
        Append(path, cap, L"\\");
        Append(path, cap, kProviderSubdir);
    }
    Append(path, cap, L"\\");
    Append(path, cap, kProviderDll);
    return LoadLibraryW(path);
}

FARPROC ResolveExport(HMODULE mod, const FfxExport& e) {
    FARPROC p = GetProcAddress(mod, e.name);
    if (!p) p = GetProcAddress(mod, MAKEINTRESOURCEA(e.ordinal));
    return p;
}

bool HasFfxExports(HMODULE mod) {
    for (int i = 0; i < kFfxExportCount; ++i) {
        if (!ResolveExport(mod, kFfxExports[i])) return false;
    }
    return true;
}

// OptiScaler asks for the provider's FFX exports by name; fall back to the
// historical ordinals 1..5 if a provider only exports them by ordinal.
void* GetProc(void* /*userData*/, const char* exportName) {
    if (!g_provider || !exportName) return nullptr;
    FARPROC p = GetProcAddress(g_provider, exportName);
    if (p) return reinterpret_cast<void*>(p);
    for (int i = 0; i < kFfxExportCount; ++i) {
        if (strcmp(exportName, kFfxExports[i].name) == 0) {
            p = GetProcAddress(g_provider, MAKEINTRESOURCEA(kFfxExports[i].ordinal));
            if (p) return reinterpret_cast<void*>(p);
        }
    }
    return nullptr;
}

}  // namespace

extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* api, OptiPlugin* plugin) {
    if (!api || !plugin) return false;
    if (!OPTI_API_HAS(api, RegisterProvider)) {
        LogMsg(api, plugin, OptiLog_Error,
               "FSR4 Reimpl ASI: OptiScaler API has no RegisterProvider (need API v3)");
        return false;
    }

    if (!g_provider) {
        wchar_t dir[32768];
        if (!ModuleDir(dir, sizeof(dir) / sizeof(dir[0]))) {
            LogMsg(api, plugin, OptiLog_Error, "FSR4 Reimpl ASI: could not resolve module directory");
            return false;
        }
        HMODULE mod = TryLoad(dir, true);
        if (!mod) mod = TryLoad(dir, false);
        if (!mod) {
            LogMsg(api, plugin, OptiLog_Error,
                   "FSR4 Reimpl ASI: amd_fidelityfx_upscaler_dx12.dll not found next to the .asi "
                   "or in fsr4_reimpl\\");
            return false;
        }
        if (!HasFfxExports(mod)) {
            FreeLibrary(mod);
            LogMsg(api, plugin, OptiLog_Error,
                   "FSR4 Reimpl ASI: provider DLL is missing one or more FFX exports");
            return false;
        }
        g_provider = mod;
    }

    if (!api->RegisterProvider(plugin, "FSR4 Reimpl", OptiProvider_Ffx, GetProc, nullptr)) {
        LogMsg(api, plugin, OptiLog_Warn,
               "FSR4 Reimpl ASI: RegisterProvider returned false (name already registered?)");
        return false;
    }

    // Forward the plugin tab/settings UI to the provider DLL when it exports
    // OptiPluginInit (Lite builds do; Full 4.1.1 DLLs may not).
    FARPROC proc = GetProcAddress(g_provider, OPTI_PLUGIN_INIT_NAME);
    if (proc) {
        const PFN_OptiPluginInit pfn = reinterpret_cast<PFN_OptiPluginInit>(proc);
        if (!pfn(api, plugin)) {
            LogMsg(api, plugin, OptiLog_Warn,
                   "FSR4 Reimpl ASI: provider OptiPluginInit returned false (tab not registered)");
        }
    }
    LogMsg(api, plugin, OptiLog_Info, "FSR4 Reimpl ASI: provider registered");
    return true;
}
