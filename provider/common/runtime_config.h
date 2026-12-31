// SPDX-License-Identifier: MIT
// Centralized runtime configuration for the FSR 4.1.1 / 4.1.2 provider.
//
// Precedence (highest wins):
//   1. FSR411_* environment variables (always win, deterministic)
//   2. Live in-memory UI overrides (OptiScaler plugin tab)
//   3. Sidecar fsr4_lite.ini next to the provider DLL
//   4. Defaults (quality/default; all lossy modes off)
//
// The sidecar is never created automatically. Its last-write time is polled
// once every 60 frames (Tick) and reloaded between frames; env/UI precedence
// is applied on every Values() call so a reload never clobbers active
// overrides. Full 4.1.1 builds compile this unit too: reuse/checkerboard are
// disabled there, while frame_skip remains available.
#pragma once

#include <stdint.h>
#include <memory>
#include <string>

#ifndef FSR411_LITE_1080
#define FSR411_LITE_1080 0
#endif
#ifndef FSR411_VEGA_FAST
#define FSR411_VEGA_FAST 0
#endif
#ifndef FSR411_NEURAL_GRID
#define FSR411_NEURAL_GRID 0
#endif
#ifndef FSR411_CHECKER
#define FSR411_CHECKER 0
#endif

namespace fsr411 {

constexpr float kDefaultCheckerAdaptThr = 0.0125f;

enum RuntimePreset : int {
    kPresetDefault = 0,
    kPresetReuse = 1,
    kPresetCheckerboard = 2,
    kPresetAdaptiveCheckerboard = 3,
    kPresetFastGrid = 4,
};

// Effective values after precedence + clamping + target capability fallback.
struct RuntimeValues {
    int reuseMode = 0;             // 0 = off, 1 = MV reuse, 3 = checkerboard
    bool checkerAdapt = false;     // only meaningful when reuseMode == 3
    bool checkerAdaptLog = false;  // only meaningful when checkerAdapt == true
    float checkerAdaptThr = kDefaultCheckerAdaptThr;
    uint32_t checkerFeather = 0;   // 0..4; warp blob selector uses low 2 bits
    int frameSkip = 0;             // skip every (frameSkip+1)-th frame; 0 = off
    int neuralGrid = 0;            // 0 = off, 1 = 0.5x strided neural grid (generic + vega-fast)
    int ghostGuard = 0;            // 0 = off (default; untouched POST_B), 1 = 9-tap 3x3 ghost-guard PSO (fast_grid)
    int histFilter = 1;            // 0 = bilinear history resample, 1 = lap5 5-tap unsharp (default on with neural_grid)
    int weights = 0;               // embedded weight-table slot (0 = default/stock; multi-slot test builds)
    bool weightsExplicit = false;  // set when a layer explicitly supplied a weight slot
                                   // (ini key / UI selection / env); controls whether
                                   // the grid-following default applies
};

// Live UI override layer (OptiScaler plugin tab). Each flag marks an explicit
// override; absent knobs fall through to the ini/env layer.
struct UiOverrides {
    bool hasPreset = false;
    int preset = kPresetDefault;
    bool hasReuseMode = false;
    int reuseMode = 0;
    bool hasCheckerAdapt = false;
    bool checkerAdapt = false;
    bool hasCheckerAdaptLog = false;
    bool checkerAdaptLog = false;
    bool hasCheckerFeather = false;
    uint32_t checkerFeather = 0;
    bool hasCheckerAdaptThr = false;
    float checkerAdaptThr = kDefaultCheckerAdaptThr;
    bool hasFrameSkip = false;
    int frameSkip = 0;
    bool hasNeuralGrid = false;
    int neuralGrid = 0;
    bool hasGhostGuard = false;
    int ghostGuard = 0;
    bool hasHistFilter = false;
    int histFilter = 1;
    bool hasWeights = false;
    int weights = 0;
};

// Environment override layer (FSR411_* variables).
struct EnvOverrides {
    bool hasReuseMode = false;
    int reuseMode = 0;
    bool hasCheckerAdapt = false;
    bool checkerAdapt = false;
    bool hasCheckerAdaptLog = false;
    bool checkerAdaptLog = false;
    bool hasCheckerFeather = false;
    uint32_t checkerFeather = 0;
    bool hasCheckerAdaptThr = false;
    float checkerAdaptThr = kDefaultCheckerAdaptThr;
    bool hasFrameSkip = false;
    int frameSkip = 0;
    bool hasNeuralGrid = false;
    int neuralGrid = 0;
    bool hasGhostGuard = false;
    int ghostGuard = 0;
    bool hasHistFilter = false;
    int histFilter = 1;
    bool hasWeights = false;
    int weights = 0;
};

RuntimeValues DefaultRuntimeValues();

// Pure parser for the sidecar text format (comments '#', ';', blank lines,
// key=value, preset + per-knob overrides). Per-knob keys win over the preset.
RuntimeValues ParseIniText(const std::string& text);

// Reads the FSR411_* environment variables. Unset variables leave has*=false.
EnvOverrides ReadEnvOverrides();

// Pure precedence resolver: env > UI > ini > defaults, then semantic
// normalization and target capability fallback. Exposed so tests can exercise
// the exact precedence without touching the filesystem.
RuntimeValues ResolveRuntimeValues(const RuntimeValues& ini, const UiOverrides& ui,
                                   const EnvOverrides& env, bool liteCompiled,
                                   bool checkerCompiled,
                                   bool neuralGridCompiled = false,
                                   int gridDefaultWeightSlot = 0);

bool LiteCompiled();
bool CheckerCompiled();
bool NeuralGridCompiled();

class RuntimeConfig {
public:
    static RuntimeConfig& Instance();
    ~RuntimeConfig();
    RuntimeConfig(const RuntimeConfig&) = delete;
    RuntimeConfig& operator=(const RuntimeConfig&) = delete;

    // Call once per frame from the dispatch path (and once at create time).
    // Lazily resolves the sidecar path next to the provider DLL and polls the
    // sidecar last-write time every 60 frames.
    void Tick();

    // Effective configuration: env > UI > ini > defaults + fallback.
    RuntimeValues Values() const;

    // Live UI overrides. They take effect immediately and survive ini reloads
    // until cleared.
    void SetUiPreset(int preset);
    void SetUiReuseMode(int mode);
    void SetUiCheckerAdapt(bool on);
    void SetUiCheckerAdaptLog(bool on);
    void SetUiCheckerFeather(uint32_t feather);
    void SetUiCheckerAdaptThr(float thr);
    void SetUiFrameSkip(int skip);
    void SetUiNeuralGrid(int grid);
    void SetUiGhostGuard(int mode);
    void SetUiHistFilter(int mode);
    void SetUiWeights(int weights);
    void ClearUiOverrides();
    bool UiOverridesActive() const;

    // Introspection for the plugin UI.
    bool HasSidecar() const;
    bool EnvLocksReuseMode() const;
    bool EnvLocksCheckerAdapt() const;
    bool EnvLocksCheckerAdaptLog() const;
    bool EnvLocksCheckerFeather() const;
    bool EnvLocksCheckerAdaptThr() const;
    bool EnvLocksFrameSkip() const;
    bool EnvLocksNeuralGrid() const;
    bool EnvLocksGhostGuard() const;
    bool EnvLocksHistFilter() const;
    bool EnvLocksWeights() const;

    // Test hooks: inject an ini document without touching the filesystem and
    // reset all state (including UI overrides).
    void SetIniTextForTesting(const std::string& text);
    void ResetForTesting();

private:
    RuntimeConfig();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fsr411
