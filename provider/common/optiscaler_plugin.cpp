// SPDX-License-Identifier: MIT
// OptiScaler plugin tab for the FSR 4.1.2 Lite provider DLL.
//
// Compiled only for Lite builds (FSR411_LITE_1080); Full 4.1.1 keeps its
// historical FFX-only export table and does not compile this unit. The tab
// edits the live in-memory UI override layer of RuntimeConfig and persists
// its settings in OptiScaler.ini under [Plugin.<name>].
#include "runtime_config.h"

#if FSR411_LITE_1080

#include "third_party/optiscaler_plugin.h"
#include "weight_slots.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef FSR411_VEGA_OPT
#define FSR411_VEGA_OPT 0
#endif

namespace {

struct PluginState {
    const OptiPluginApi* api = nullptr;
    OptiPlugin* plugin = nullptr;
};

PluginState g_state;

bool CoreApiOk(const OptiPluginApi* api) {
    return OPTI_API_HAS(api, RegisterTab) && OPTI_API_HAS(api, Section) &&
           OPTI_API_HAS(api, Text) && OPTI_API_HAS(api, TextDisabled) &&
           OPTI_API_HAS(api, Combo) && OPTI_API_HAS(api, Checkbox) &&
           OPTI_API_HAS(api, SliderInt) && OPTI_API_HAS(api, SliderFloat) &&
           OPTI_API_HAS(api, Button) && OPTI_API_HAS(api, Disabled) &&
           OPTI_API_HAS(api, ItemTooltip) && OPTI_API_HAS(api, GetInt) &&
           OPTI_API_HAS(api, SetInt) && OPTI_API_HAS(api, GetFloat) &&
           OPTI_API_HAS(api, SetFloat) && OPTI_API_HAS(api, ResetValue) &&
           OPTI_API_HAS(api, SaveSettings);
}

const char* TargetName() {
#if FSR411_VEGA_FAST
    return "vega-fast";
#elif FSR411_VEGA_OPT
    return "fp32-exact";
#else
    return "generic";
#endif
}

int EffectivePreset(const fsr411::RuntimeValues& v) {
    if (v.neuralGrid > 0) return fsr411::kPresetFastGrid;
    if (v.reuseMode == 1) return fsr411::kPresetReuse;
    if (v.reuseMode == 3) {
        return v.checkerAdapt ? fsr411::kPresetAdaptiveCheckerboard
                              : fsr411::kPresetCheckerboard;
    }
    return fsr411::kPresetDefault;
}

void ResetKnobKeys(const OptiPluginApi* api, OptiPlugin* plugin) {
    api->ResetValue(plugin, "reuse_mode");
    api->ResetValue(plugin, "checker_adapt");
    api->ResetValue(plugin, "checker_feather");
    api->ResetValue(plugin, "neural_grid");
}

void DrawTab(void* /*userData*/) {
    const OptiPluginApi* api = g_state.api;
    OptiPlugin* plugin = g_state.plugin;
    if (!api || !plugin || !CoreApiOk(api)) return;

    fsr411::RuntimeConfig& rc = fsr411::RuntimeConfig::Instance();
    const fsr411::RuntimeValues cur = rc.Values();
    const bool checkerCompiled = fsr411::CheckerCompiled();
    const bool gridCompiled = fsr411::NeuralGridCompiled();
    char line[256];

    api->Section("FSR4 Reimpl");
    api->Text("Provider: FSR 4.1.2 Lite (FSR4 Reimpl)");
    std::snprintf(line, sizeof line, "Target: %s (%s%s)", TargetName(),
                  checkerCompiled ? "checkerboard" : "no checkerboard",
                  gridCompiled ? ", fast grid 0.5x" : "");
    api->Text(line);

    const bool envReuse = rc.EnvLocksReuseMode();
    const bool envAdapt = rc.EnvLocksCheckerAdapt();
    const bool envFeather = rc.EnvLocksCheckerFeather();
    const bool envThr = rc.EnvLocksCheckerAdaptThr();
    const bool envSkip = rc.EnvLocksFrameSkip();
    const bool envGrid = rc.EnvLocksNeuralGrid();
    const bool envGg = rc.EnvLocksGhostGuard();
    const bool envHist = rc.EnvLocksHistFilter();
    const bool envWeights = rc.EnvLocksWeights();
    if (envReuse || envAdapt || envFeather || envThr || envSkip || envGrid || envGg || envHist || envWeights) {
        char locked[192] = "";
        auto append = [&](const char* name) {
            if (std::strlen(locked) + std::strlen(name) + 2 >= sizeof locked) return;
            if (locked[0] != '\0') std::strcat(locked, ", ");
            std::strcat(locked, name);
        };
        if (envReuse) append("FSR411_REUSE_MODE");
        if (envAdapt) append("FSR411_CHECKER_ADAPT");
        if (envFeather) append("FSR411_CHECKER_FEATHER");
        if (envThr) append("FSR411_CHECKER_ADAPT_THR");
        if (envSkip) append("FSR411_FRAME_SKIP");
        if (envGrid) append("FSR411_NEURAL_GRID");
        if (envGg) append("FSR411_GHOST_GUARD");
        if (envHist) append("FSR411_HIST_FILTER");
        if (envWeights) append("FSR411_WEIGHTS");
        std::snprintf(line, sizeof line, "Environment overrides active (win over UI/ini): %s", locked);
        api->TextDisabled(line);
    } else {
        api->TextDisabled("No FSR411_* environment overrides active");
    }
    api->TextDisabled(rc.HasSidecar() ? "Sidecar: fsr4_lite.ini (hot reload on)"
                                      : "Sidecar: fsr4_lite.ini (not found; defaults in use)");

    // Preset combo, ordered with the two recommended paths first. The combo
    // index is a display slot; kPresetOrder maps it back to the persisted
    // preset id (the ids and the ini values are unchanged). Entries are greyed
    // out on targets that do not compile those blobs.
    static const char* const kPresetNames[5] = {
        "Default (1.0x, recommended)",
        "Fast Grid (0.5x, recommended)",
        "MV Reuse (1.0x, experimental, not recommended)",
        "Checkerboard (1.0x, expert, not recommended)",
        "Adaptive Checkerboard (1.0x, expert, not recommended)",
    };
    static const int32_t kPresetOrder[5] = {
        fsr411::kPresetDefault, fsr411::kPresetFastGrid, fsr411::kPresetReuse,
        fsr411::kPresetCheckerboard, fsr411::kPresetAdaptiveCheckerboard,
    };
    const bool presetDisabled = envReuse || envAdapt || envFeather || envGrid;
    bool disabledItems[5] = {false, !gridCompiled, false, !checkerCompiled, !checkerCompiled};
    const int32_t presetId = EffectivePreset(cur);
    int32_t presetIdx = 0;
    for (int32_t i = 0; i < 5; ++i) {
        if (kPresetOrder[i] == presetId) {
            presetIdx = i;
            break;
        }
    }
    if (presetDisabled) api->Disabled(true);
    if (api->Combo("Preset", &presetIdx, kPresetNames, 5, disabledItems)) {
        if (presetIdx < 0 || presetIdx > 4) presetIdx = 0;
        const int32_t preset = kPresetOrder[presetIdx];
        rc.SetUiPreset(preset);
        api->SetInt(plugin, "preset", preset);
        ResetKnobKeys(api, plugin);
        api->SaveSettings(plugin);
    }
    if (presetDisabled) api->Disabled(false);
    api->ItemTooltip(
        "Default (1.0x) - best image quality, full resolution.\n"
        "  Use this unless you need more FPS.\n"
        "Fast Grid (0.5x) - more FPS, slightly softer image; half-resolution\n"
        "  neural grid with sharp history. Recommended on slower GPUs.\n"
        "MV Reuse (1.0x) - experimental, lossy: alternate frames skip the\n"
        "  neural chain and reuse motion-warped history. Don't touch unless\n"
        "  you know what you're doing.\n"
        "Checkerboard (1.0x) - expert only, lossy: neural chain runs on half\n"
        "  the frame in 16x16 tiles; warped history fills the rest.\n"
        "Adaptive Checkerboard (1.0x) - expert only, lossy: checkerboard plus\n"
        "  automatic full-chain fallback on fast motion and a 1px seam feather.");

    // Neural grid resolution: 1.0x (full-resolution U-Net, no half res) vs 0.5x
    // (the quarter-area strided fast grid). Per-knob override, wins over the
    // preset; the grid is only honoured on the Default preset (reuse/checkerboard
    // disable it) and only on the 1080 class.
    {
        static const char* const kGridNames[2] = { "1.0x - full resolution", "0.5x - fast grid (half resolution)" };
        int32_t grid = cur.neuralGrid > 0 ? 1 : 0;
        const bool gridDisabled = !gridCompiled || envGrid;
        if (gridDisabled) api->Disabled(true);
        if (api->Combo("Neural grid", &grid, kGridNames, 2, nullptr)) {
            if (grid < 0 || grid > 1) grid = 0;
            rc.SetUiNeuralGrid(grid);
            api->SetInt(plugin, "neural_grid", grid);
            api->SaveSettings(plugin);
        }
        if (gridDisabled) api->Disabled(false);
        api->ItemTooltip("1.0x = full-resolution neural network (Default). 0.5x = half-resolution fast grid used by Fast Grid (generic and vega-fast; approximate B-tier; ignored by MV Reuse / Checkerboard).");
    }

    // Embedded weight-table slot combo (multi-slot test builds bake several
    // expanded t18 tables; switching swaps the bound t18 SRV on the next frame,
    // so A/B toggling needs no restart and no re-upload).
    const int wcount = fsr411_weight_slot_count();
    if (wcount > 1) {
        const char* wnames[16] = {};
        const int wn = wcount > 16 ? 16 : wcount;
        for (int i = 0; i < wn; ++i) wnames[i] = fsr411_weight_slot_name(i);
        int32_t wslot = cur.weights;
        if (wslot < 0 || wslot >= wn) wslot = 0;
        if (envWeights) api->Disabled(true);
        if (api->Combo("Weights", &wslot, wnames, wn, nullptr)) {
            if (wslot < 0 || wslot >= wn) wslot = 0;
            rc.SetUiWeights(wslot);
            api->SetInt(plugin, "weights", wslot);
            api->SaveSettings(plugin);
        }
        if (envWeights) api->Disabled(false);
        api->ItemTooltip("Embedded weight table (multi-slot builds). Applies on the next frame - instant A/B on the same scene; UP/DRS use their own table.");
    } else {
        api->TextDisabled("Weights: single table embedded in this build");
    }

    // fast_grid POST_B ghost-guard toggle (9-tap 3x3 temporal neighborhood clamp).
    bool gg = cur.ghostGuard != 0;
    const bool ggDisabled = !gridCompiled || envGg;
    if (ggDisabled) api->Disabled(true);
    if (api->Checkbox("Ghost guard", &gg)) {
        rc.SetUiGhostGuard(gg ? 1 : 0);
        api->SetInt(plugin, "ghost_guard", gg ? 1 : 0);
        api->SaveSettings(plugin);
    }
    if (ggDisabled) api->Disabled(false);
    api->ItemTooltip("3x3 temporal neighborhood clamp on the fast_grid history sample (generic, fp32-exact and vega-fast). Default OFF (0): opt-in only, not recommended unless you know what you're doing (mainly useful when running stock weights at low resolution).");

    // fast_grid POST_B history filter toggle (lap5 phase-weighted 5-tap unsharp).
    bool hist = cur.histFilter != 0;
    const bool histDisabled = !gridCompiled || envHist;
    if (histDisabled) api->Disabled(true);
    if (api->Checkbox("Sharp history (lap5)", &hist)) {
        rc.SetUiHistFilter(hist ? 1 : 0);
        api->SetInt(plugin, "hist_filter", hist ? 1 : 0);
        api->SaveSettings(plugin);
    }
    if (histDisabled) api->Disabled(false);
    api->ItemTooltip("fast_grid: phase-weighted 5-tap unsharp on the temporal history (default ON with neural_grid=1) - sharper history detail for about +2.4% frame time. No effect at 3x UP.");

    // Adaptive guard toggle (only meaningful with checkerboard mode).
    bool adapt = cur.checkerAdapt;
    const bool adaptDisabled = !checkerCompiled || envAdapt;
    if (adaptDisabled) api->Disabled(true);
    if (api->Checkbox("Adaptive guard", &adapt)) {
        rc.SetUiCheckerAdapt(adapt);
        api->SetInt(plugin, "checker_adapt", adapt ? 1 : 0);
        api->SaveSettings(plugin);
    }
    if (adaptDisabled) api->Disabled(false);
    api->ItemTooltip("Checkerboard modes: automatically falls back to the full chain when the previous frame moved a lot (fast pans, cuts).");

    // Feather seam experiment slider 0..4 (blob selector uses low 2 bits).
    int32_t feather = static_cast<int32_t>(cur.checkerFeather);
    const bool featherDisabled = !checkerCompiled || envFeather;
    if (featherDisabled) api->Disabled(true);
    if (api->SliderInt("Seam feather", &feather, 0, 4, "%d")) {
        if (feather < 0) feather = 0;
        rc.SetUiCheckerFeather(static_cast<uint32_t>(feather));
        api->SetInt(plugin, "checker_feather", feather);
        api->SaveSettings(plugin);
    }
    if (featherDisabled) api->Disabled(false);
    api->ItemTooltip("Checkerboard seam blending: 0 = off, 1 = 1-px boundary feather, 2 = motion/depth disocclusion confidence, 3 = both.");

    // Adaptive guard motion threshold.
    float thr = cur.checkerAdaptThr;
    const bool thrDisabled = !checkerCompiled || envThr;
    if (thrDisabled) api->Disabled(true);
    if (api->SliderFloat("Adapt threshold", &thr, 0.001f, 0.1f, "%.4f")) {
        rc.SetUiCheckerAdaptThr(thr);
        api->SetFloat(plugin, "checker_adapt_thr", thr);
        api->SaveSettings(plugin);
    }
    if (thrDisabled) api->Disabled(false);
    api->ItemTooltip("Average on-screen motion (UV per frame) above which the adaptive guard falls back to the full chain. Default 0.0125.");

    // Frame skip (experimental, lossy).
    int32_t skip = cur.frameSkip;
    const bool skipDisabled = envSkip;
    if (skipDisabled) api->Disabled(true);
    if (api->SliderInt("Frame skip", &skip, 0, 16, "%d")) {
        if (skip < 0) skip = 0;
        rc.SetUiFrameSkip(skip);
        api->SetInt(plugin, "frame_skip", skip);
        api->SaveSettings(plugin);
    }
    if (skipDisabled) api->Disabled(false);
    api->ItemTooltip("0 = off; N skips rendering every (N+1)-th frame and keeps the previous output. Experimental, lossy.");

    if (api->Button("Reset to fsr4_lite.ini / environment")) {
        rc.ClearUiOverrides();
        api->ResetValue(plugin, "preset");
        ResetKnobKeys(api, plugin);
        api->ResetValue(plugin, "checker_adapt_thr");
        api->ResetValue(plugin, "frame_skip");
        api->ResetValue(plugin, "ghost_guard");
        api->ResetValue(plugin, "hist_filter");
        api->ResetValue(plugin, "weights");
        api->SaveSettings(plugin);
    }
    api->ItemTooltip("Clears live UI overrides and saved plugin settings; values fall back to fsr4_lite.ini, then FSR411_* environment variables, then built-in defaults.");

    std::snprintf(line, sizeof line,
                  "Effective: mode=%d grid=%d gg=%d hist=%d weights=%d adapt=%d feather=%u thr=%.4f skip=%d%s",
                  cur.reuseMode, cur.neuralGrid, cur.ghostGuard, cur.histFilter, cur.weights,
                  cur.checkerAdapt ? 1 : 0,
                  cur.checkerFeather, cur.checkerAdaptThr, cur.frameSkip,
                  rc.UiOverridesActive() ? " (UI override)" : "");
    api->TextDisabled(line);
}

}  // namespace

extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* api, OptiPlugin* plugin) {
    if (!api || !plugin) return false;
    if (!CoreApiOk(api)) return false;

    g_state.api = api;
    g_state.plugin = plugin;

    // Restore persisted UI overrides. Missing/auto keys return the -1
    // sentinel, which means "not overridden: follow fsr4_lite.ini/env".
    fsr411::RuntimeConfig& rc = fsr411::RuntimeConfig::Instance();
    const int32_t preset = api->GetInt(plugin, "preset", -1);
    if (preset >= 0 && preset <= 4) rc.SetUiPreset(preset);
    const int32_t reuse = api->GetInt(plugin, "reuse_mode", -1);
    if (reuse >= 0) rc.SetUiReuseMode(reuse);
    const int32_t adapt = api->GetInt(plugin, "checker_adapt", -1);
    if (adapt >= 0) rc.SetUiCheckerAdapt(adapt != 0);
    const int32_t feather = api->GetInt(plugin, "checker_feather", -1);
    if (feather >= 0) rc.SetUiCheckerFeather(static_cast<uint32_t>(feather));
    const float thr = api->GetFloat(plugin, "checker_adapt_thr", -1.0f);
    if (thr > 0.0f) rc.SetUiCheckerAdaptThr(thr);
    const int32_t skip = api->GetInt(plugin, "frame_skip", -1);
    if (skip >= 0) rc.SetUiFrameSkip(skip);
    const int32_t grid = api->GetInt(plugin, "neural_grid", -1);
    if (grid >= 0) rc.SetUiNeuralGrid(grid);
    const int32_t gg = api->GetInt(plugin, "ghost_guard", -1);
    if (gg >= 0) rc.SetUiGhostGuard(gg);
    const int32_t hist = api->GetInt(plugin, "hist_filter", -1);
    if (hist >= 0) rc.SetUiHistFilter(hist);
    const int32_t weights = api->GetInt(plugin, "weights", -1);
    if (weights >= 0) rc.SetUiWeights(weights);

    if (!api->RegisterTab(plugin, "FSR4 Reimpl",
                          "FSR 4.1.2 Lite runtime settings (preset, checkerboard, frame skip)",
                          DrawTab, nullptr)) {
        return false;
    }
    if (OPTI_API_HAS(api, Log)) {
        api->Log(plugin, OptiLog_Info, "FSR4 Reimpl plugin tab initialized");
    }
    return true;
}

#endif  // FSR411_LITE_1080
