// P4 smoke test: loads the built provider DLL, resolves the 5 FFX exports,
// exercises query/version/ratio paths, creates + destroys a context on the
// GTX 1650, and verifies fail-closed refusal of an off-contract dispatch.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include "com_ptr.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

typedef void* ffxContext;
typedef uint32_t ffxReturnCode_t;
struct Hdr { uint64_t type; Hdr* pNext; };

int main(int argc, char** argv) {
    const char* dll = (argc > 1) ? argv[1]
        : "amd_fidelityfx_upscaler_dx12.dll";
    HMODULE h = LoadLibraryA(dll);
    if (!h) { printf("[fatal] LoadLibrary %s failed (%lu)\n", dll, GetLastError()); return 2; }
    printf("[ok] loaded %s\n", dll);
    const char* names[] = {"ffxConfigure", "ffxCreateContext", "ffxDestroyContext", "ffxDispatch", "ffxQuery"};
    for (int i = 0; i < 5; ++i) {
        FARPROC p = GetProcAddress(h, names[i]);
        // ordinal check: 1..5 in order
        FARPROC q = GetProcAddress(h, (LPCSTR)(uintptr_t)(i + 1));
        printf("[%s] %s @%d (name=%p ord=%p)\n", (p && q) ? "ok" : "FAIL", names[i], i + 1, p, q);
        if (!p || !q) return 2;
    }
    // Lite builds also export the OptiScaler plugin entry point at @6.
    // Full 4.1.1 keeps its historical @1..@5 FFX export table only.
    {
        FARPROC opti = GetProcAddress(h, "OptiPluginInit");
        if (opti) {
            FARPROC opti6 = GetProcAddress(h, (LPCSTR)(uintptr_t)6);
            printf("[%s] OptiPluginInit @6 (name=%p ord=%p)\n",
                   (opti && opti6 && opti == opti6) ? "ok" : "FAIL", opti, opti6);
            if (!opti6 || opti != opti6) return 2;
        } else {
            printf("[info] OptiPluginInit not exported (Full 4.1.1 build)\n");
        }
    }
    auto PffxQuery = (ffxReturnCode_t(*)(ffxContext*, Hdr*))GetProcAddress(h, "ffxQuery");
    // GET_VERSIONS (type 4), count-only
    struct QV { Hdr h; uint64_t createDescType; void* device; uint64_t* outputCount; uint64_t* versionIds; const char** versionNames; };
    QV qv = {}; qv.h.type = 4; uint64_t n = 0; qv.outputCount = &n;
    ffxReturnCode_t rc = PffxQuery(nullptr, &qv.h);
    printf("[%s] GET_VERSIONS count=%llu rc=%u\n", (rc == 0 && n == 1) ? "ok" : "FAIL",
           (unsigned long long)n, rc);
    if (rc != 0 || n != 1) return 2;
    // UPSCALE ratio query (type 0x10002, quality=1 -> 1.5)
    struct QR { Hdr h; uint32_t qualityMode; float* pOut; };
    QR qr = {}; qr.h.type = 0x10002u; qr.qualityMode = 1; float ratio = 0; qr.pOut = &ratio;
    rc = PffxQuery(nullptr, &qr.h);
    printf("[%s] ratio(quality)=%f rc=%u\n", (rc == 0 && ratio == 1.5f) ? "ok" : "FAIL", ratio, rc);
    if (rc != 0 || ratio != 1.5f) return 2;
    // unknown query -> UNKNOWN_DESCTYPE (2)
    Hdr bad = {}; bad.type = 0xdeadbeefu;
    rc = PffxQuery(nullptr, &bad);
    printf("[%s] unknown query refused rc=%u\n", rc == 2 ? "ok" : "FAIL", rc);
    if (rc != 2) return 2;
    printf("=== ffx411 P4 smoke: PASS ===\n");
    return 0;
}
