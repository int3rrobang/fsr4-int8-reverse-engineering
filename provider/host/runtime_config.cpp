// SPDX-License-Identifier: MIT
// Centralized runtime configuration implementation (see runtime_config.h).
#include "runtime_config.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fsr411 {
namespace {

// Lightweight lock-free spinlock: avoids pulling in libwinpthread on MinGW
// and works identically for the Linux unit-test harness.
class SpinLock {
public:
    void lock() {
        while (flag_.test_and_set(std::memory_order_acquire)) {
        }
    }
    void unlock() { flag_.clear(std::memory_order_release); }

private:
    std::atomic_flag flag_ = ATOMIC_FLAG_INIT;
};

class LockGuard {
public:
    explicit LockGuard(SpinLock& lock) : lock_(lock) { lock_.lock(); }
    ~LockGuard() { lock_.unlock(); }
    LockGuard(const LockGuard&) = delete;
    LockGuard& operator=(const LockGuard&) = delete;

private:
    SpinLock& lock_;
};

std::string Trim(const std::string& s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::string Lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool ParseBool(const std::string& raw, bool* out) {
    const std::string v = Lower(raw);
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        *out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        *out = false;
        return true;
    }
    return false;
}

bool ParseInt(const std::string& raw, int* out) {
    if (raw.empty()) return false;
    char* end = nullptr;
    const long n = std::strtol(raw.c_str(), &end, 0);
    if (end == raw.c_str() || *end != '\0') return false;
    *out = static_cast<int>(n);
    return true;
}

bool ParseUInt(const std::string& raw, uint32_t* out) {
    if (raw.empty() || raw[0] == '-') return false;
    char* end = nullptr;
    const unsigned long n = std::strtoul(raw.c_str(), &end, 0);
    if (end == raw.c_str() || *end != '\0') return false;
    *out = static_cast<uint32_t>(n);
    return true;
}

bool ParseFloat(const std::string& raw, float* out) {
    if (raw.empty()) return false;
    char* end = nullptr;
    const double d = std::strtod(raw.c_str(), &end);
    if (end == raw.c_str() || *end != '\0' || !std::isfinite(d)) return false;
    *out = static_cast<float>(d);
    return true;
}

int NormalizeMode(int mode) {
    return mode == 1 ? 1 : (mode == 3 ? 3 : 0);
}

int NormalizePreset(int preset) {
    if (preset < kPresetDefault || preset > kPresetFastGrid) return kPresetDefault;
    return preset;
}

int NormalizeNeuralGrid(int grid) {
    return grid > 0 ? 1 : 0;
}

int NormalizeGhostGuard(int mode) {
    return mode > 0 ? 1 : 0;
}

int NormalizeHistFilter(int mode) {
    return mode > 0 ? 1 : 0;
}

int NormalizeWeights(int slot) {
    if (slot < 0) return 0;
    return slot > 63 ? 63 : slot;  // upper clamp at the host use site (slot count)
}

uint32_t ClampFeather(uint32_t feather) {
    return feather > 4u ? 4u : feather;
}

int NormalizeFrameSkip(int skip) {
    return skip > 0 ? skip : 0;
}

float NormalizeThr(float thr) {
    if (!(thr > 0.0f) || !std::isfinite(thr)) return kDefaultCheckerAdaptThr;
    if (thr > 1.0f) return 1.0f;
    return thr;
}

void ApplyPreset(RuntimeValues* v, int preset) {
    switch (NormalizePreset(preset)) {
        case kPresetReuse:
            v->reuseMode = 1;
            v->checkerAdapt = false;
            v->checkerFeather = 0;
            v->neuralGrid = 0;
            break;
        case kPresetCheckerboard:
            v->reuseMode = 3;
            v->checkerAdapt = false;
            v->checkerFeather = 0;
            v->neuralGrid = 0;
            break;
        case kPresetAdaptiveCheckerboard:
            v->reuseMode = 3;
            v->checkerAdapt = true;
            v->checkerFeather = 2;
            v->neuralGrid = 0;
            break;
        case kPresetFastGrid:
            v->reuseMode = 0;
            v->checkerAdapt = false;
            v->checkerFeather = 0;
            v->neuralGrid = 1;
            break;
        default:
            v->reuseMode = 0;
            v->checkerAdapt = false;
            v->checkerFeather = 0;
            v->neuralGrid = 0;
            break;
    }
}

bool ParsePresetName(const std::string& raw, int* out) {
    const std::string v = Lower(raw);
    if (v == "default" || v == "off" || v == "none") {
        *out = kPresetDefault;
        return true;
    }
    if (v == "reuse" || v == "mv_reuse") {
        *out = kPresetReuse;
        return true;
    }
    if (v == "checkerboard") {
        *out = kPresetCheckerboard;
        return true;
    }
    if (v == "adaptive_checkerboard" || v == "adaptive") {
        *out = kPresetAdaptiveCheckerboard;
        return true;
    }
    if (v == "fast_grid" || v == "perf_grid" || v == "grid") {
        *out = kPresetFastGrid;
        return true;
    }
    return false;
}

#ifdef _WIN32
struct SidecarStat {
    bool exists = false;
    uint64_t mtime = 0;
    uint64_t size = 0;
};

SidecarStat StatSidecar(const std::wstring& path) {
    SidecarStat st;
    if (path.empty()) return st;
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fad)) return st;
    if (fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return st;
    st.exists = true;
    st.mtime = (static_cast<uint64_t>(fad.ftLastWriteTime.dwHighDateTime) << 32) |
               static_cast<uint64_t>(fad.ftLastWriteTime.dwLowDateTime);
    st.size = (static_cast<uint64_t>(fad.nFileSizeHigh) << 32) |
              static_cast<uint64_t>(fad.nFileSizeLow);
    return st;
}

bool ReadSidecarText(const std::wstring& path, std::string* out) {
    if (path.empty()) return false;
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0 || sz.QuadPart > (16ll * 1024 * 1024)) {
        CloseHandle(h);
        return false;
    }
    out->assign(static_cast<size_t>(sz.QuadPart), '\0');
    if (sz.QuadPart > 0) {
        DWORD got = 0;
        if (!ReadFile(h, &(*out)[0], static_cast<DWORD>(sz.QuadPart), &got, nullptr)) {
            CloseHandle(h);
            return false;
        }
        out->resize(got);
    }
    CloseHandle(h);
    return true;
}

// Resolve fsr4_lite.ini next to the module that owns this code (the provider
// DLL), without DllMain. GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT avoids
// any module-reference bookkeeping.
std::wstring ResolveSidecarPath() {
    static const char kModuleAnchor = 0;
    HMODULE hmod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&kModuleAnchor), &hmod) ||
        !hmod) {
        return std::wstring();
    }
    wchar_t buf[32768];
    const DWORD n = GetModuleFileNameW(hmod, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0])) return std::wstring();
    std::wstring p(buf, n);
    const size_t slash = p.find_last_of(L"\\/");
    if (slash == std::wstring::npos) return std::wstring();
    p.resize(slash + 1);
    p += L"fsr4_lite.ini";
    return p;
}
#endif  // _WIN32

}  // namespace

RuntimeValues DefaultRuntimeValues() { return RuntimeValues{}; }

RuntimeValues ParseIniText(const std::string& text) {
    RuntimeValues v = DefaultRuntimeValues();

    size_t start = 0;
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        start = 3;
    }

    std::string presetStr, reuseStr, adaptStr, adaptLogStr, featherStr, thrStr, skipStr, gridStr, ggStr, histStr, wStr;
    bool hasPreset = false, hasReuse = false, hasAdapt = false, hasAdaptLog = false;
    bool hasFeather = false, hasThr = false, hasSkip = false, hasGrid = false, hasGg = false;
    bool hasHist = false;
    bool hasW = false;

    size_t pos = start;
    while (pos <= text.size()) {
        size_t nl = text.find('\n', pos);
        const size_t end = (nl == std::string::npos) ? text.size() : nl;
        std::string line = Trim(text.substr(pos, end - pos));
        pos = (nl == std::string::npos) ? text.size() + 1 : nl + 1;
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = Lower(Trim(line.substr(0, eq)));
        std::string val = Trim(line.substr(eq + 1));
        const size_t comment = val.find_first_of("#;");
        if (comment != std::string::npos) val = Trim(val.substr(0, comment));
        if (key.empty() || val.empty()) continue;

        if (key == "preset") {
            presetStr = val;
            hasPreset = true;
        } else if (key == "reuse_mode") {
            reuseStr = val;
            hasReuse = true;
        } else if (key == "checker_adapt") {
            adaptStr = val;
            hasAdapt = true;
        } else if (key == "checker_adapt_log") {
            adaptLogStr = val;
            hasAdaptLog = true;
        } else if (key == "checker_feather") {
            featherStr = val;
            hasFeather = true;
        } else if (key == "checker_adapt_thr") {
            thrStr = val;
            hasThr = true;
        } else if (key == "frame_skip") {
            skipStr = val;
            hasSkip = true;
        } else if (key == "neural_grid") {
            gridStr = val;
            hasGrid = true;
        } else if (key == "ghost_guard") {
            ggStr = val;
            hasGg = true;
        } else if (key == "hist_filter") {
            histStr = val;
            hasHist = true;
        } else if (key == "weights") {
            wStr = val;
            hasW = true;
        }
        // Unknown keys are ignored (forward compatible).
    }

    int preset = kPresetDefault;
    if (hasPreset && ParsePresetName(presetStr, &preset)) ApplyPreset(&v, preset);

    // Per-knob overrides win over the preset regardless of file order.
    int n = 0;
    if (hasReuse && ParseInt(reuseStr, &n)) {
        v.reuseMode = NormalizeMode(n);
        if (v.reuseMode != 0 && !hasGrid) v.neuralGrid = 0;
    }
    bool b = false;
    if (hasAdapt && ParseBool(adaptStr, &b)) v.checkerAdapt = b;
    if (hasAdaptLog && ParseBool(adaptLogStr, &b)) v.checkerAdaptLog = b;
    uint32_t u = 0;
    if (hasFeather && ParseUInt(featherStr, &u)) v.checkerFeather = ClampFeather(u);
    float f = 0.0f;
    if (hasThr && ParseFloat(thrStr, &f)) v.checkerAdaptThr = NormalizeThr(f);
    if (hasSkip && ParseInt(skipStr, &n)) v.frameSkip = NormalizeFrameSkip(n);
    if (hasGrid && ParseInt(gridStr, &n)) {
        v.neuralGrid = NormalizeNeuralGrid(n);
    } else if (hasGrid && ParseBool(gridStr, &b)) {
        v.neuralGrid = b ? 1 : 0;
    }
    if (hasGg && ParseInt(ggStr, &n)) {
        v.ghostGuard = NormalizeGhostGuard(n);
    } else if (hasGg && ParseBool(ggStr, &b)) {
        v.ghostGuard = b ? 1 : 0;
    }
    if (hasHist && ParseInt(histStr, &n)) {
        v.histFilter = NormalizeHistFilter(n);
    } else if (hasHist && ParseBool(histStr, &b)) {
        v.histFilter = b ? 1 : 0;
    }
    if (hasW && ParseInt(wStr, &n)) v.weights = NormalizeWeights(n);
    return v;
}

EnvOverrides ReadEnvOverrides() {
    EnvOverrides e;
    const char* s = nullptr;

    if ((s = std::getenv("FSR411_REUSE_MODE")) != nullptr) {
        e.hasReuseMode = true;
        e.reuseMode = NormalizeMode(std::atoi(s));
    }
    if ((s = std::getenv("FSR411_CHECKER_ADAPT")) != nullptr) {
        e.hasCheckerAdapt = true;
        e.checkerAdapt = std::atoi(s) != 0;
    }
    if ((s = std::getenv("FSR411_CHECKER_ADAPT_LOG")) != nullptr) {
        e.hasCheckerAdaptLog = true;
        e.checkerAdaptLog = std::atoi(s) != 0;
    }
    if ((s = std::getenv("FSR411_CHECKER_ADAPT_THR")) != nullptr) {
        e.hasCheckerAdaptThr = true;
        const double d = std::atof(s);
        // Match the historical env behavior: non-positive/invalid keeps the
        // default threshold (and still wins over the ini layer).
        e.checkerAdaptThr = (d > 0.0 && std::isfinite(d)) ? static_cast<float>(d)
                                                          : kDefaultCheckerAdaptThr;
    }
    if ((s = std::getenv("FSR411_CHECKER_FEATHER")) != nullptr) {
        e.hasCheckerFeather = true;
        e.checkerFeather = static_cast<uint32_t>(std::strtoul(s, nullptr, 0));
    }
    if ((s = std::getenv("FSR411_FRAME_SKIP")) != nullptr) {
        e.hasFrameSkip = true;
        e.frameSkip = NormalizeFrameSkip(std::atoi(s));
    }
    if ((s = std::getenv("FSR411_NEURAL_GRID")) != nullptr) {
        e.hasNeuralGrid = true;
        e.neuralGrid = NormalizeNeuralGrid(std::atoi(s));
    }
    if ((s = std::getenv("FSR411_GHOST_GUARD")) != nullptr) {
        e.hasGhostGuard = true;
        e.ghostGuard = NormalizeGhostGuard(std::atoi(s));
    }
    if ((s = std::getenv("FSR411_HIST_FILTER")) != nullptr) {
        e.hasHistFilter = true;
        e.histFilter = NormalizeHistFilter(std::atoi(s));
    }
    if ((s = std::getenv("FSR411_WEIGHTS")) != nullptr) {
        e.hasWeights = true;
        e.weights = NormalizeWeights(std::atoi(s));
    }
    return e;
}

RuntimeValues ResolveRuntimeValues(const RuntimeValues& ini, const UiOverrides& ui,
                                   const EnvOverrides& env, bool liteCompiled,
                                   bool checkerCompiled,
                                   bool neuralGridCompiled) {
    RuntimeValues v = ini;

    if (ui.hasPreset) ApplyPreset(&v, ui.preset);
    if (ui.hasReuseMode) {
        v.reuseMode = NormalizeMode(ui.reuseMode);
        if (v.reuseMode != 0 && !ui.hasNeuralGrid) v.neuralGrid = 0;
    }
    if (ui.hasCheckerAdapt) v.checkerAdapt = ui.checkerAdapt;
    if (ui.hasCheckerAdaptLog) v.checkerAdaptLog = ui.checkerAdaptLog;
    if (ui.hasCheckerFeather) v.checkerFeather = ClampFeather(ui.checkerFeather);
    if (ui.hasCheckerAdaptThr) v.checkerAdaptThr = NormalizeThr(ui.checkerAdaptThr);
    if (ui.hasFrameSkip) v.frameSkip = NormalizeFrameSkip(ui.frameSkip);
    if (ui.hasNeuralGrid) v.neuralGrid = NormalizeNeuralGrid(ui.neuralGrid);
    if (ui.hasGhostGuard) v.ghostGuard = NormalizeGhostGuard(ui.ghostGuard);
    if (ui.hasHistFilter) v.histFilter = NormalizeHistFilter(ui.histFilter);
    if (ui.hasWeights) v.weights = NormalizeWeights(ui.weights);

    if (env.hasReuseMode) {
        v.reuseMode = NormalizeMode(env.reuseMode);
        if (v.reuseMode != 0 && !env.hasNeuralGrid) v.neuralGrid = 0;
    }
    if (env.hasCheckerAdapt) v.checkerAdapt = env.checkerAdapt;
    if (env.hasCheckerAdaptLog) v.checkerAdaptLog = env.checkerAdaptLog;
    if (env.hasCheckerFeather) v.checkerFeather = env.checkerFeather;
    if (env.hasCheckerAdaptThr) v.checkerAdaptThr = env.checkerAdaptThr;
    if (env.hasFrameSkip) v.frameSkip = NormalizeFrameSkip(env.frameSkip);
    if (env.hasNeuralGrid) v.neuralGrid = NormalizeNeuralGrid(env.neuralGrid);
    if (env.hasGhostGuard) v.ghostGuard = NormalizeGhostGuard(env.ghostGuard);
    if (env.hasHistFilter) v.histFilter = NormalizeHistFilter(env.histFilter);
    if (env.hasWeights) v.weights = NormalizeWeights(env.weights);

    v.frameSkip = NormalizeFrameSkip(v.frameSkip);
    v.neuralGrid = NormalizeNeuralGrid(v.neuralGrid);
    v.ghostGuard = NormalizeGhostGuard(v.ghostGuard);
    v.histFilter = NormalizeHistFilter(v.histFilter);
    v.weights = NormalizeWeights(v.weights);

    if (!liteCompiled || !neuralGridCompiled) {
        v.neuralGrid = 0;
        v.ghostGuard = 0;
        v.histFilter = 0;
    }
    if (v.neuralGrid > 0) {
        // 0.5x neural grid replaces reuse/checkerboard cleanly when active.
        v.reuseMode = 0;
        v.checkerAdapt = false;
        v.checkerAdaptLog = false;
    }

    // Adaptive guard only makes sense on top of checkerboard mode.
    if (v.reuseMode != 3) v.checkerAdapt = false;
    v.checkerAdaptLog = v.checkerAdapt && v.checkerAdaptLog;

    if (!liteCompiled) {
        v.reuseMode = 0;
        v.checkerAdapt = false;
        v.checkerAdaptLog = false;
    } else if (v.reuseMode == 3 && !checkerCompiled) {
        // Only targets built with checker blobs (generic, fp32-exact,
        // vega-fast; FSR411_LITE_1080 && FSR411_CHECKER) can dispatch mode 3.
        // Requesting mode 3/adaptive on any other target must not dispatch
        // missing blobs: fall back to the untouched full chain.
        v.reuseMode = 0;
        v.checkerAdapt = false;
        v.checkerAdaptLog = false;
    }
    return v;
}

bool LiteCompiled() { return FSR411_LITE_1080 != 0; }
bool CheckerCompiled() { return FSR411_LITE_1080 != 0 && FSR411_CHECKER != 0; }
bool NeuralGridCompiled() { return FSR411_LITE_1080 != 0 && FSR411_VEGA_FAST != 0; }

struct RuntimeConfig::Impl {
    mutable SpinLock lock;
    UiOverrides ui;
    RuntimeValues ini = DefaultRuntimeValues();
    bool initialized = false;
    uint32_t framesSinceCheck = 0;
#ifdef _WIN32
    std::wstring sidecarPath;
    bool sidecarExists = false;
    uint64_t sidecarMtime = 0;
    uint64_t sidecarSize = 0;
#endif
};

RuntimeConfig::RuntimeConfig() : impl_(new Impl()) {}

RuntimeConfig::~RuntimeConfig() = default;

RuntimeConfig& RuntimeConfig::Instance() {
    static RuntimeConfig instance;
    return instance;
}

void RuntimeConfig::Tick() {
    LockGuard lock(impl_->lock);
#ifdef _WIN32
    if (!impl_->initialized) {
        impl_->initialized = true;
        impl_->sidecarPath = ResolveSidecarPath();
        const SidecarStat st = StatSidecar(impl_->sidecarPath);
        if (st.exists) {
            std::string text;
            if (ReadSidecarText(impl_->sidecarPath, &text)) {
                impl_->ini = ParseIniText(text);
                impl_->sidecarExists = true;
                impl_->sidecarMtime = st.mtime;
                impl_->sidecarSize = st.size;
            }
        }
    }
    ++impl_->framesSinceCheck;
    if (impl_->framesSinceCheck < 60) return;
    impl_->framesSinceCheck = 0;
    const SidecarStat st = StatSidecar(impl_->sidecarPath);
    if (!st.exists) {
        if (impl_->sidecarExists) {
            impl_->sidecarExists = false;
            impl_->sidecarMtime = 0;
            impl_->sidecarSize = 0;
            impl_->ini = DefaultRuntimeValues();
        }
        return;
    }
    if (!impl_->sidecarExists || st.mtime != impl_->sidecarMtime || st.size != impl_->sidecarSize) {
        std::string text;
        if (ReadSidecarText(impl_->sidecarPath, &text)) {
            // Reloading only refreshes the ini layer; env and active UI
            // overrides still win in Values(), so nothing is clobbered.
            impl_->ini = ParseIniText(text);
            impl_->sidecarExists = true;
            impl_->sidecarMtime = st.mtime;
            impl_->sidecarSize = st.size;
        }
    }
#else
    // Non-Windows builds have no sidecar next to a DLL; Values() still honors
    // env and UI overrides (used by the unit-test harness).
    impl_->initialized = true;
#endif
}

RuntimeValues RuntimeConfig::Values() const {
    UiOverrides ui;
    RuntimeValues ini;
    {
        LockGuard lock(impl_->lock);
        ui = impl_->ui;
        ini = impl_->ini;
    }
    const EnvOverrides env = ReadEnvOverrides();
    return ResolveRuntimeValues(ini, ui, env, LiteCompiled(), CheckerCompiled(),
                                NeuralGridCompiled());
}

void RuntimeConfig::SetUiPreset(int preset) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasPreset = true;
    impl_->ui.preset = NormalizePreset(preset);
    // A preset owns the mode/adapt/feather/neural_grid quad; threshold and
    // frame skip are independent knobs and keep their own overrides.
    impl_->ui.hasReuseMode = false;
    impl_->ui.hasCheckerAdapt = false;
    impl_->ui.hasCheckerFeather = false;
    impl_->ui.hasNeuralGrid = false;
}

void RuntimeConfig::SetUiReuseMode(int mode) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasReuseMode = true;
    impl_->ui.reuseMode = NormalizeMode(mode);
}

void RuntimeConfig::SetUiCheckerAdapt(bool on) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasCheckerAdapt = true;
    impl_->ui.checkerAdapt = on;
}

void RuntimeConfig::SetUiCheckerAdaptLog(bool on) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasCheckerAdaptLog = true;
    impl_->ui.checkerAdaptLog = on;
}

void RuntimeConfig::SetUiCheckerFeather(uint32_t feather) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasCheckerFeather = true;
    impl_->ui.checkerFeather = ClampFeather(feather);
}

void RuntimeConfig::SetUiCheckerAdaptThr(float thr) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasCheckerAdaptThr = true;
    impl_->ui.checkerAdaptThr = NormalizeThr(thr);
}

void RuntimeConfig::SetUiFrameSkip(int skip) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasFrameSkip = true;
    impl_->ui.frameSkip = NormalizeFrameSkip(skip);
}

void RuntimeConfig::SetUiNeuralGrid(int grid) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasNeuralGrid = true;
    impl_->ui.neuralGrid = NormalizeNeuralGrid(grid);
}

void RuntimeConfig::SetUiGhostGuard(int mode) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasGhostGuard = true;
    impl_->ui.ghostGuard = NormalizeGhostGuard(mode);
}

void RuntimeConfig::SetUiHistFilter(int mode) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasHistFilter = true;
    impl_->ui.histFilter = NormalizeHistFilter(mode);
}

void RuntimeConfig::SetUiWeights(int weights) {
    LockGuard lock(impl_->lock);
    impl_->ui.hasWeights = true;
    impl_->ui.weights = NormalizeWeights(weights);
}

void RuntimeConfig::ClearUiOverrides() {
    LockGuard lock(impl_->lock);
    impl_->ui = UiOverrides{};
}

bool RuntimeConfig::UiOverridesActive() const {
    LockGuard lock(impl_->lock);
    const UiOverrides& u = impl_->ui;
    return u.hasPreset || u.hasReuseMode || u.hasCheckerAdapt || u.hasCheckerAdaptLog ||
           u.hasCheckerFeather || u.hasCheckerAdaptThr || u.hasFrameSkip || u.hasNeuralGrid ||
           u.hasGhostGuard || u.hasHistFilter || u.hasWeights;
}

bool RuntimeConfig::HasSidecar() const {
    LockGuard lock(impl_->lock);
#ifdef _WIN32
    return impl_->sidecarExists;
#else
    return false;
#endif
}

bool RuntimeConfig::EnvLocksReuseMode() const { return ReadEnvOverrides().hasReuseMode; }
bool RuntimeConfig::EnvLocksCheckerAdapt() const { return ReadEnvOverrides().hasCheckerAdapt; }
bool RuntimeConfig::EnvLocksCheckerAdaptLog() const { return ReadEnvOverrides().hasCheckerAdaptLog; }
bool RuntimeConfig::EnvLocksCheckerFeather() const { return ReadEnvOverrides().hasCheckerFeather; }
bool RuntimeConfig::EnvLocksCheckerAdaptThr() const { return ReadEnvOverrides().hasCheckerAdaptThr; }
bool RuntimeConfig::EnvLocksFrameSkip() const { return ReadEnvOverrides().hasFrameSkip; }
bool RuntimeConfig::EnvLocksNeuralGrid() const { return ReadEnvOverrides().hasNeuralGrid; }
bool RuntimeConfig::EnvLocksGhostGuard() const { return ReadEnvOverrides().hasGhostGuard; }
bool RuntimeConfig::EnvLocksHistFilter() const { return ReadEnvOverrides().hasHistFilter; }
bool RuntimeConfig::EnvLocksWeights() const { return ReadEnvOverrides().hasWeights; }

void RuntimeConfig::SetIniTextForTesting(const std::string& text) {
    LockGuard lock(impl_->lock);
    impl_->initialized = true;
    impl_->ini = ParseIniText(text);
}

void RuntimeConfig::ResetForTesting() {
    LockGuard lock(impl_->lock);
    impl_->ui = UiOverrides{};
    impl_->ini = DefaultRuntimeValues();
    impl_->initialized = false;
    impl_->framesSinceCheck = 0;
#ifdef _WIN32
    impl_->sidecarPath.clear();
    impl_->sidecarExists = false;
    impl_->sidecarMtime = 0;
    impl_->sidecarSize = 0;
#endif
}

}  // namespace fsr411
