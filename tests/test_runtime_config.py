#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tests for provider/common/runtime_config.{h,cpp}.

Compiles the real runtime_config.cpp with a tiny C++ harness (g++/clang++/cl)
and verifies precedence (env > UI > ini > defaults), preset mapping, ini
comments/clamping, and unsupported-mode fallback. No GPU is required; the
tests skip cleanly when no C++ compiler is available.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = REPO_ROOT / "provider" / "common"
RUNTIME_CPP = COMMON_DIR / "runtime_config.cpp"

NOGRID_HARNESS = r'''
#include "runtime_config.h"

#include <cstdio>
#include <cstring>

using namespace fsr411;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    // Compiled without FSR411_NEURAL_GRID: the capability gate stays off even
    // when env/ini request fast_grid; ghost_guard/hist_filter clamp to 0.
    CHECK(!NeuralGridCompiled());
    RuntimeConfig& rc = RuntimeConfig::Instance();
    rc.ResetForTesting();
    rc.SetIniTextForTesting("preset=fast_grid\nghost_guard=1\nhist_filter=1\n");
    RuntimeValues v = rc.Values();
    CHECK(v.neuralGrid == 0);
    CHECK(v.ghostGuard == 0);
    CHECK(v.histFilter == 0);
    RuntimeValues rv = ResolveRuntimeValues(
        ParseIniText("preset=fast_grid\n"), UiOverrides{}, EnvOverrides{},
        LiteCompiled(), CheckerCompiled(), NeuralGridCompiled());
    CHECK(rv.neuralGrid == 0);
    CHECK(rv.ghostGuard == 0);
    CHECK(rv.histFilter == 0);
    if (g_fail) return 1;
    std::printf("OK\n");
    return 0;
}
'''

HARNESS = r'''
#include "runtime_config.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace fsr411;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)
static bool near(float a, float b) { return std::fabs(a - b) < 1e-6f; }

static int EnvCase() {
    RuntimeConfig& rc = RuntimeConfig::Instance();
    rc.ResetForTesting();
    rc.SetIniTextForTesting("preset=adaptive_checkerboard\nframe_skip=2\nchecker_adapt_thr=0.02\n");
    rc.SetUiReuseMode(3);
    rc.SetUiCheckerAdapt(true);
    rc.SetUiCheckerFeather(1);
    rc.SetUiCheckerAdaptThr(0.04f);
    rc.SetUiFrameSkip(2);
    const RuntimeValues v = rc.Values();
    CHECK(v.reuseMode == 1);
    CHECK(!v.checkerAdapt);
    CHECK(v.checkerFeather == 2);
    CHECK(near(v.checkerAdaptThr, 0.06f));
    CHECK(v.frameSkip == 4);
    CHECK(rc.EnvLocksReuseMode());
    CHECK(rc.EnvLocksFrameSkip());
    CHECK(rc.EnvLocksCheckerAdaptThr());
    CHECK(rc.EnvLocksCheckerFeather());
    CHECK(!rc.EnvLocksCheckerAdapt());
    if (g_fail) return 1;
    std::printf("OK\n");
    return 0;
}

static int WeightEnvCase() {
    RuntimeConfig& rc = RuntimeConfig::Instance();
    rc.ResetForTesting();
    rc.SetIniTextForTesting("weights=3\n");
    CHECK(rc.Values().weights == 4);
    CHECK(rc.EnvLocksWeights());
    rc.SetUiWeights(1);
    CHECK(rc.Values().weights == 4);
    rc.ResetForTesting();
    if (g_fail) return 1;
    std::printf("OK\n");
    return 0;
}

static int GridDefaultCase() {
    RuntimeConfig& rc = RuntimeConfig::Instance();
    rc.ResetForTesting();
    rc.SetIniTextForTesting("preset=fast_grid\n");
    CHECK(rc.Values().weights == 5);
    rc.ResetForTesting();
    rc.SetIniTextForTesting("preset=fast_grid\nweights=0\n");
    CHECK(rc.Values().weights == 0);
    rc.ResetForTesting();
    rc.SetIniTextForTesting("preset=default\n");
    CHECK(rc.Values().weights == 0);
    rc.ResetForTesting();
    if (g_fail) return 1;
    std::printf("OK\n");
    return 0;
}

static int EnvCase2() {
    RuntimeConfig& rc = RuntimeConfig::Instance();
    rc.ResetForTesting();
    rc.SetIniTextForTesting("checker_adapt_thr=0.03\n");
    rc.SetUiCheckerAdaptThr(0.04f);
    const RuntimeValues v = rc.Values();
    CHECK(v.reuseMode == 3);
    CHECK(v.checkerAdapt);
    CHECK(near(v.checkerAdaptThr, kDefaultCheckerAdaptThr));
    if (g_fail) return 1;
    std::printf("OK\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "envcase") == 0) return EnvCase();
    if (argc > 1 && std::strcmp(argv[1], "envcase2") == 0) return EnvCase2();
    if (argc > 1 && std::strcmp(argv[1], "weightenv") == 0) return WeightEnvCase();
    if (argc > 1 && std::strcmp(argv[1], "griddefault") == 0) return GridDefaultCase();

    CHECK(NeuralGridCompiled());
    // Defaults: quality/default, all lossy modes off.
    RuntimeValues d = DefaultRuntimeValues();
    CHECK(d.reuseMode == 0);
    CHECK(!d.checkerAdapt);
    CHECK(!d.checkerAdaptLog);
    CHECK(near(d.checkerAdaptThr, 0.0125f));
    CHECK(d.checkerFeather == 0);
    CHECK(d.frameSkip == 0);
    CHECK(!d.weightsExplicit);

    // Preset mapping.
    RuntimeValues p = ParseIniText("preset = adaptive_checkerboard\n");
    CHECK(p.reuseMode == 3);
    CHECK(p.checkerAdapt);
    CHECK(p.checkerFeather == 2);
    CHECK(near(p.checkerAdaptThr, 0.0125f));
    p = ParseIniText("preset=reuse\n");
    CHECK(p.reuseMode == 1);
    CHECK(!p.checkerAdapt);
    p = ParseIniText("preset=checkerboard\n");
    CHECK(p.reuseMode == 3);
    CHECK(!p.checkerAdapt);
    p = ParseIniText("preset=fast_grid\n");
    CHECK(p.reuseMode == 0);
    CHECK(p.neuralGrid == 1);
    CHECK(!p.checkerAdapt);
    // fast_grid must never turn on ghost_guard (default off / opt-in only);
    // hist_filter stays default ON (lap5).
    CHECK(p.ghostGuard == 0);
    CHECK(p.histFilter == 1);
    p = ParseIniText("preset=default\n");
    CHECK(p.reuseMode == 0);
    CHECK(p.neuralGrid == 0);

    // fast_grid precedence, mutual exclusion with reuse_mode, and target fallback.
    {
        const RuntimeValues fgIni = ParseIniText("preset=fast_grid\n");
        RuntimeValues fg = ResolveRuntimeValues(fgIni, UiOverrides{}, EnvOverrides{}, true, true, true);
        CHECK(fg.neuralGrid == 1);
        CHECK(fg.reuseMode == 0);
        CHECK(fg.ghostGuard == 0);
        CHECK(fg.histFilter == 1);
        // Targets without neural-grid blobs fall back cleanly to default.
        fg = ResolveRuntimeValues(fgIni, UiOverrides{}, EnvOverrides{}, true, true, false);
        CHECK(fg.neuralGrid == 0);
        CHECK(fg.reuseMode == 0);
        // Full 4.1.1 never enables neural_grid.
        fg = ResolveRuntimeValues(fgIni, UiOverrides{}, EnvOverrides{}, false, false, true);
        CHECK(fg.neuralGrid == 0);
        // Env FSR411_REUSE_MODE=3 overrides ini preset=fast_grid cleanly.
        EnvOverrides envM3;
        envM3.hasReuseMode = true;
        envM3.reuseMode = 3;
        fg = ResolveRuntimeValues(fgIni, UiOverrides{}, envM3, true, true, true);
        CHECK(fg.neuralGrid == 0);
        CHECK(fg.reuseMode == 3);
        // Env FSR411_NEURAL_GRID=1 overrides ini preset=adaptive_checkerboard cleanly.
        EnvOverrides envFg;
        envFg.hasNeuralGrid = true;
        envFg.neuralGrid = 1;
        fg = ResolveRuntimeValues(ParseIniText("preset=adaptive_checkerboard\n"),
                                  UiOverrides{}, envFg, true, true, true);
        CHECK(fg.neuralGrid == 1);
        CHECK(fg.reuseMode == 0);
        CHECK(!fg.checkerAdapt);
        // Per-knob reuse_mode in ini overrides preset=fast_grid.
        const RuntimeValues iniOverride = ParseIniText("preset=fast_grid\nreuse_mode=3\n");
        fg = ResolveRuntimeValues(iniOverride, UiOverrides{}, EnvOverrides{}, true, true, true);
        CHECK(fg.neuralGrid == 0);
        CHECK(fg.reuseMode == 3);
        // ghost_guard: default 0, parses 0/1/bool, clamps >1 -> 1, zeroes without neuralGridCompiled.
        CHECK(DefaultRuntimeValues().ghostGuard == 0);
        CHECK(ParseIniText("ghost_guard=1\n").ghostGuard == 1);
        CHECK(ParseIniText("ghost_guard=9\n").ghostGuard == 1);
        CHECK(ParseIniText("ghost_guard=on\n").ghostGuard == 1);
        CHECK(ParseIniText("ghost_guard=off\n").ghostGuard == 0);
        fg = ResolveRuntimeValues(ParseIniText("preset=fast_grid\nghost_guard=1\n"),
                                  UiOverrides{}, EnvOverrides{}, true, true, true);
        CHECK(fg.ghostGuard == 1);
        fg = ResolveRuntimeValues(ParseIniText("preset=fast_grid\nghost_guard=1\n"),
                                  UiOverrides{}, EnvOverrides{}, true, true, false);
        CHECK(fg.ghostGuard == 0);
        EnvOverrides envGg;
        envGg.hasGhostGuard = true;
        envGg.ghostGuard = 0;
        fg = ResolveRuntimeValues(ParseIniText("preset=fast_grid\nghost_guard=1\n"),
                                  UiOverrides{}, envGg, true, true, true);
        CHECK(fg.ghostGuard == 0);
        // hist_filter: default 1 (lap5), parses 0/1/bool, clamps >1 -> 1,
        // zeroes without neuralGridCompiled, env > UI > ini.
        CHECK(DefaultRuntimeValues().histFilter == 1);
        CHECK(ParseIniText("").histFilter == 1);
        CHECK(ParseIniText("hist_filter=0\n").histFilter == 0);
        CHECK(ParseIniText("hist_filter=9\n").histFilter == 1);
        CHECK(ParseIniText("hist_filter=on\n").histFilter == 1);
        CHECK(ParseIniText("hist_filter=off\n").histFilter == 0);
        fg = ResolveRuntimeValues(ParseIniText("preset=fast_grid\nhist_filter=0\n"),
                                  UiOverrides{}, EnvOverrides{}, true, true, true);
        CHECK(fg.histFilter == 0);
        fg = ResolveRuntimeValues(ParseIniText("preset=fast_grid\nhist_filter=1\n"),
                                  UiOverrides{}, EnvOverrides{}, true, true, false);
        CHECK(fg.histFilter == 0);
        {
            UiOverrides uiHist;
            uiHist.hasHistFilter = true;
            uiHist.histFilter = 0;
            fg = ResolveRuntimeValues(ParseIniText("hist_filter=1\n"),
                                      uiHist, EnvOverrides{}, true, true, true);
            CHECK(fg.histFilter == 0);
            EnvOverrides envHist;
            envHist.hasHistFilter = true;
            envHist.histFilter = 1;
            fg = ResolveRuntimeValues(ParseIniText("hist_filter=0\n"),
                                      uiHist, envHist, true, true, true);
            CHECK(fg.histFilter == 1);
        }
        // weights: default 0, int parse, clamps, ini < UI < env precedence.
        CHECK(DefaultRuntimeValues().weights == 0);
        CHECK(ParseIniText("weights=2\n").weights == 2);
        CHECK(ParseIniText("weights=-3\n").weights == 0);
        CHECK(ParseIniText("weights=999\n").weights == 63);
        CHECK(ParseIniText("weights=2\n").weightsExplicit);
        CHECK(!ParseIniText("preset=fast_grid\n").weightsExplicit);
        {
            // Grid-following default weight slot: applies only when neural_grid
            // is active and no layer explicitly supplied a weight slot.
            RuntimeValues gv = ResolveRuntimeValues(ParseIniText("preset=fast_grid\n"),
                                                    UiOverrides{}, EnvOverrides{},
                                                    true, true, true, 5);
            CHECK(gv.neuralGrid == 1);
            CHECK(gv.weights == 5);
            CHECK(!gv.weightsExplicit);
            gv = ResolveRuntimeValues(ParseIniText("preset=default\n"),
                                      UiOverrides{}, EnvOverrides{}, true, true, true, 5);
            CHECK(gv.neuralGrid == 0);
            CHECK(gv.weights == 0);
            gv = ResolveRuntimeValues(ParseIniText("preset=fast_grid\nweights=2\n"),
                                      UiOverrides{}, EnvOverrides{}, true, true, true, 5);
            CHECK(gv.weights == 2);
            CHECK(gv.weightsExplicit);
            UiOverrides gui;
            gui.hasWeights = true;
            gui.weights = 1;
            gv = ResolveRuntimeValues(ParseIniText("preset=fast_grid\n"), gui, EnvOverrides{},
                                      true, true, true, 5);
            CHECK(gv.weights == 1);
            CHECK(gv.weightsExplicit);
            EnvOverrides genv;
            genv.hasWeights = true;
            genv.weights = 4;
            gv = ResolveRuntimeValues(ParseIniText("preset=fast_grid\n"), UiOverrides{}, genv,
                                      true, true, true, 5);
            CHECK(gv.weights == 4);
            CHECK(gv.weightsExplicit);
            gv = ResolveRuntimeValues(ParseIniText("preset=fast_grid\n"), UiOverrides{},
                                      EnvOverrides{}, true, true, false, 5);
            CHECK(gv.neuralGrid == 0);
            CHECK(gv.weights == 0);
        }
        {
            UiOverrides wui;
            wui.hasWeights = true;
            wui.weights = 3;
            EnvOverrides wenv;
            wenv.hasWeights = true;
            wenv.weights = 1;
            RuntimeValues wv = ResolveRuntimeValues(ParseIniText("weights=2\n"), wui,
                                                    EnvOverrides{}, true, true, true);
            CHECK(wv.weights == 3);
            wv = ResolveRuntimeValues(ParseIniText("weights=2\n"), wui, wenv, true, true, true);
            CHECK(wv.weights == 1);
        }
    }

    // Comments, blank lines, whitespace, BOM, inline comments, clamping.
    const std::string ini =
        "\xEF\xBB\xBF# comment line\n"
        "; another comment\n"
        "\n"
        "  preset = adaptive_checkerboard  # inline comment\n"
        "  reuse_mode = 3 ; trailing\n"
        "checker_feather = 99\n"
        "checker_adapt_thr = 0.02\n"
        "frame_skip = -5\n"
        "checker_adapt_log = on\n"
        "unknown_key = whatever\n";
    p = ParseIniText(ini);
    CHECK(p.reuseMode == 3);
    CHECK(p.checkerAdapt);
    CHECK(p.checkerFeather == 4);
    CHECK(near(p.checkerAdaptThr, 0.02f));
    CHECK(p.frameSkip == 0);
    CHECK(p.checkerAdaptLog);

    // Bool spellings, invalid values, mode/thr clamps.
    p = ParseIniText("checker_adapt = false\nchecker_adapt_log = yes\n"
                     "reuse_mode = 2\nchecker_feather = -1\n"
                     "checker_adapt_thr = -0.5\nframe_skip = abc\n");
    CHECK(!p.checkerAdapt);
    CHECK(p.checkerAdaptLog);
    CHECK(p.reuseMode == 0);
    CHECK(p.checkerFeather == 0);
    CHECK(near(p.checkerAdaptThr, kDefaultCheckerAdaptThr));
    CHECK(p.frameSkip == 0);

    // Per-knob override wins over preset regardless of file order.
    p = ResolveRuntimeValues(ParseIniText("reuse_mode=1\npreset=adaptive_checkerboard\n"),
                             UiOverrides{}, EnvOverrides{}, true, true);
    CHECK(p.reuseMode == 1);
    CHECK(!p.checkerAdapt);
    CHECK(!p.checkerAdaptLog);

    // Precedence: ini < UI < env.
    const RuntimeValues iniV = ParseIniText(
        "preset=adaptive_checkerboard\nchecker_adapt_thr=0.03\nframe_skip=2\nchecker_adapt_log=1\n");
    UiOverrides ui;
    ui.hasPreset = true;
    ui.preset = kPresetCheckerboard;
    ui.hasCheckerAdaptThr = true;
    ui.checkerAdaptThr = 0.04f;
    ui.hasCheckerFeather = true;
    ui.checkerFeather = 1;
    ui.hasFrameSkip = true;
    ui.frameSkip = 5;
    RuntimeValues v = ResolveRuntimeValues(iniV, ui, EnvOverrides{}, true, true);
    CHECK(v.reuseMode == 3);
    CHECK(!v.checkerAdapt);
    CHECK(v.checkerFeather == 1);
    CHECK(near(v.checkerAdaptThr, 0.04f));
    CHECK(v.frameSkip == 5);
    CHECK(!v.checkerAdaptLog);

    EnvOverrides env;
    env.hasReuseMode = true;
    env.reuseMode = 3;
    env.hasCheckerAdapt = true;
    env.checkerAdapt = true;
    env.hasCheckerFeather = true;
    env.checkerFeather = 2;
    env.hasCheckerAdaptThr = true;
    env.checkerAdaptThr = 0.05f;
    env.hasFrameSkip = true;
    env.frameSkip = 1;
    v = ResolveRuntimeValues(iniV, ui, env, true, true);
    CHECK(v.reuseMode == 3);
    CHECK(v.checkerAdapt);
    CHECK(v.checkerFeather == 2);
    CHECK(near(v.checkerAdaptThr, 0.05f));
    CHECK(v.frameSkip == 1);

    // Env mode 0 wins over UI/ini and disables adaptive guard.
    EnvOverrides envOff;
    envOff.hasReuseMode = true;
    envOff.reuseMode = 0;
    envOff.hasCheckerAdapt = true;
    envOff.checkerAdapt = true;
    v = ResolveRuntimeValues(iniV, ui, envOff, true, true);
    CHECK(v.reuseMode == 0);
    CHECK(!v.checkerAdapt);

    // Unsupported-mode fallback: no checker blobs (Lite target without checker
    // support, e.g. vega-fix/vega-fp16) or Full 4.1.1.
    const RuntimeValues adaptIni = ParseIniText("preset=adaptive_checkerboard\n");
    v = ResolveRuntimeValues(adaptIni, UiOverrides{}, EnvOverrides{}, true, false);
    CHECK(v.reuseMode == 0);
    CHECK(!v.checkerAdapt);
    CHECK(!v.checkerAdaptLog);
    v = ResolveRuntimeValues(adaptIni, UiOverrides{}, EnvOverrides{}, false, true);
    CHECK(v.reuseMode == 0);
    CHECK(!v.checkerAdapt);
    v = ResolveRuntimeValues(adaptIni, UiOverrides{}, EnvOverrides{}, true, true);
    CHECK(v.reuseMode == 3);
    CHECK(v.checkerAdapt);
    CHECK(v.checkerFeather == 2);

    // Full 4.1.1 keeps frame_skip while reuse/checkerboard stay off.
    EnvOverrides skipEnv;
    skipEnv.hasFrameSkip = true;
    skipEnv.frameSkip = 3;
    v = ResolveRuntimeValues(adaptIni, UiOverrides{}, skipEnv, false, false);
    CHECK(v.reuseMode == 0);
    CHECK(!v.checkerAdapt);
    CHECK(v.frameSkip == 3);

    // Singleton: defaults -> ini -> UI overrides; ini reload never clobbers UI.
    RuntimeConfig& rc = RuntimeConfig::Instance();
    rc.ResetForTesting();
    v = rc.Values();
    CHECK(v.reuseMode == 0);
    CHECK(v.frameSkip == 0);
    CHECK(!rc.UiOverridesActive());
    rc.SetIniTextForTesting("preset=reuse\nchecker_adapt_thr=0.02\nframe_skip=1\n");
    v = rc.Values();
    CHECK(v.reuseMode == 1);
    CHECK(near(v.checkerAdaptThr, 0.02f));
    CHECK(v.frameSkip == 1);
    rc.SetUiPreset(kPresetAdaptiveCheckerboard);
    rc.SetUiCheckerAdaptThr(0.04f);
    rc.SetUiFrameSkip(3);
    v = rc.Values();
    CHECK(v.reuseMode == 3);
    CHECK(v.checkerAdapt);
    CHECK(v.checkerFeather == 2);
    CHECK(near(v.checkerAdaptThr, 0.04f));
    CHECK(v.frameSkip == 3);
    CHECK(rc.UiOverridesActive());
    rc.SetIniTextForTesting("preset=default\nchecker_adapt_thr=0.03\nframe_skip=0\n");
    v = rc.Values();
    CHECK(v.reuseMode == 3);
    CHECK(v.checkerAdapt);
    CHECK(near(v.checkerAdaptThr, 0.04f));
    CHECK(v.frameSkip == 3);
    rc.ClearUiOverrides();
    v = rc.Values();
    CHECK(v.reuseMode == 0);
    CHECK(near(v.checkerAdaptThr, 0.03f));
    CHECK(v.frameSkip == 0);
    CHECK(!rc.UiOverridesActive());

    // UI preset owns mode/adapt/feather; per-knob UI overrides layer on top.
    rc.ResetForTesting();
    rc.SetUiPreset(kPresetReuse);
    rc.SetUiReuseMode(3);
    rc.SetUiCheckerAdapt(true);
    v = rc.Values();
    CHECK(v.reuseMode == 3);
    CHECK(v.checkerAdapt);
    rc.SetUiPreset(kPresetFastGrid);
    v = rc.Values();
    CHECK(v.neuralGrid == 1);
    CHECK(v.reuseMode == 0);
    rc.SetUiPreset(kPresetReuse);
    v = rc.Values();
    CHECK(v.reuseMode == 1);
    CHECK(v.neuralGrid == 0);
    CHECK(!v.checkerAdapt);
    rc.SetUiWeights(2);
    v = rc.Values();
    CHECK(v.weights == 2);
    CHECK(rc.UiOverridesActive());
    rc.ClearUiOverrides();
    CHECK(rc.Values().weights == 0);
    rc.ResetForTesting();

    if (g_fail) return 1;
    std::printf("OK\n");
    return 0;
}
'''


def _find_compiler() -> tuple[str, str] | None:
    for name in ("g++", "clang++", "c++"):
        path = shutil.which(name)
        if path:
            return ("gxx", path)
    cl = shutil.which("cl")
    if cl and os.environ.get("INCLUDE"):
        return ("cl", cl)
    return None


class TestRuntimeConfig(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory | None = None
    _exe: Path | None = None
    _exe_griddefault: Path | None = None
    _exe_nogrid: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        comp = _find_compiler()
        if comp is None or not RUNTIME_CPP.is_file():
            raise unittest.SkipTest("no C++ compiler available (g++/clang++/cl)")
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        harness = tmp / "runtime_config_harness.cpp"
        harness.write_text(HARNESS, encoding="utf8")
        exe = tmp / ("runtime_config_harness.exe" if os.name == "nt" else "runtime_config_harness")
        kind, cc = comp
        if kind == "gxx":
            cmd = [
                cc, "-std=c++17", "-O0",
                "-DFSR411_LITE_1080=1", "-DFSR411_VEGA_FAST=1",
                "-DFSR411_NEURAL_GRID=1",
                "-DFSR411_CHECKER=1",
                f"-I{COMMON_DIR}", str(harness), str(RUNTIME_CPP), "-o", str(exe),
            ]
            cwd = None
        else:
            cmd = [
                cc, "/nologo", "/std:c++17", "/EHsc",
                "/DFSR411_LITE_1080=1", "/DFSR411_VEGA_FAST=1",
                "/DFSR411_NEURAL_GRID=1",
                "/DFSR411_CHECKER=1",
                "/I", str(COMMON_DIR), str(harness), str(RUNTIME_CPP),
                f"/Fe:{exe.name}",
            ]
            cwd = str(tmp)
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
        if proc.returncode != 0:
            cls._tmp.cleanup()
            cls._tmp = None
            raise AssertionError(
                f"runtime_config harness compile failed:\n{proc.stdout}\n{proc.stderr}"
            )
        cls._exe = exe

        grid_exe = tmp / (
            "runtime_config_harness_griddefault.exe"
            if os.name == "nt"
            else "runtime_config_harness_griddefault"
        )
        if kind == "gxx":
            grid_cmd = [
                cc, "-std=c++17", "-O0",
                "-DFSR411_LITE_1080=1", "-DFSR411_VEGA_FAST=1",
                "-DFSR411_NEURAL_GRID=1",
                "-DFSR411_CHECKER=1",
                "-DFSR411_T18_GRID_DEFAULT_SLOT=5",
                f"-I{COMMON_DIR}", str(harness), str(RUNTIME_CPP), "-o", str(grid_exe),
            ]
            grid_cwd = None
        else:
            grid_cmd = [
                cc, "/nologo", "/std:c++17", "/EHsc",
                "/DFSR411_LITE_1080=1", "/DFSR411_VEGA_FAST=1",
                "/DFSR411_NEURAL_GRID=1",
                "/DFSR411_CHECKER=1",
                "/DFSR411_T18_GRID_DEFAULT_SLOT=5",
                "/I", str(COMMON_DIR), str(harness), str(RUNTIME_CPP),
                f"/Fe:{grid_exe.name}",
            ]
            grid_cwd = str(tmp)
        grid_proc = subprocess.run(grid_cmd, capture_output=True, text=True, cwd=grid_cwd)
        if grid_proc.returncode != 0:
            cls._tmp.cleanup()
            cls._tmp = None
            cls._exe = None
            raise AssertionError(
                "runtime_config griddefault harness compile failed:\n"
                f"{grid_proc.stdout}\n{grid_proc.stderr}"
            )
        cls._exe_griddefault = grid_exe

        nogrid_harness = tmp / "runtime_config_harness_nogrid.cpp"
        nogrid_harness.write_text(NOGRID_HARNESS, encoding="utf8")
        nogrid_exe = tmp / (
            "runtime_config_harness_nogrid.exe"
            if os.name == "nt"
            else "runtime_config_harness_nogrid"
        )
        if kind == "gxx":
            nogrid_cmd = [
                cc, "-std=c++17", "-O0",
                "-DFSR411_LITE_1080=1", "-DFSR411_NEURAL_GRID=0",
                "-DFSR411_CHECKER=1",
                f"-I{COMMON_DIR}", str(nogrid_harness), str(RUNTIME_CPP),
                "-o", str(nogrid_exe),
            ]
            nogrid_cwd = None
        else:
            nogrid_cmd = [
                cc, "/nologo", "/std:c++17", "/EHsc",
                "/DFSR411_LITE_1080=1", "/DFSR411_NEURAL_GRID=0",
                "/DFSR411_CHECKER=1",
                "/I", str(COMMON_DIR), str(nogrid_harness), str(RUNTIME_CPP),
                f"/Fe:{nogrid_exe.name}",
            ]
            nogrid_cwd = str(tmp)
        nogrid_proc = subprocess.run(nogrid_cmd, capture_output=True, text=True, cwd=nogrid_cwd)
        if nogrid_proc.returncode != 0:
            cls._tmp.cleanup()
            cls._tmp = None
            cls._exe = None
            cls._exe_griddefault = None
            raise AssertionError(
                "runtime_config nogrid harness compile failed:\n"
                f"{nogrid_proc.stdout}\n{nogrid_proc.stderr}"
            )
        cls._exe_nogrid = nogrid_exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def _run(self, *args: str, extra_env: dict[str, str] | None = None) -> None:
        assert self._exe is not None
        env = {k: v for k, v in os.environ.items() if not k.startswith("FSR411_")}
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run([str(self._exe), *args], capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0, f"harness failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("OK", proc.stdout)

    def test_defaults_presets_clamping_and_fallback(self) -> None:
        self._run()

    def test_env_overrides_ui_and_ini(self) -> None:
        self._run(
            "envcase",
            extra_env={
                "FSR411_REUSE_MODE": "1",
                "FSR411_FRAME_SKIP": "4",
                "FSR411_CHECKER_ADAPT_THR": "0.06",
                "FSR411_CHECKER_FEATHER": "2",
            },
        )

    def test_env_weights_overrides_ui_and_ini(self) -> None:
        self._run("weightenv", extra_env={"FSR411_WEIGHTS": "4"})

    def test_env_invalid_threshold_keeps_default(self) -> None:
        self._run(
            "envcase2",
            extra_env={
                "FSR411_REUSE_MODE": "3",
                "FSR411_CHECKER_ADAPT": "1",
                "FSR411_CHECKER_ADAPT_THR": "0",
            },
        )

    def test_neural_grid_macro_gates_capability(self) -> None:
        assert self._exe_nogrid is not None
        env = {k: v for k, v in os.environ.items() if not k.startswith("FSR411_")}
        env.update({
            "FSR411_NEURAL_GRID": "1",
            "FSR411_GHOST_GUARD": "1",
            "FSR411_HIST_FILTER": "1",
        })
        proc = subprocess.run(
            [str(self._exe_nogrid)], capture_output=True, text=True, env=env,
        )
        self.assertEqual(proc.returncode, 0, f"harness failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("OK", proc.stdout)

    def test_grid_default_slot_macro(self) -> None:
        assert self._exe_griddefault is not None
        env = {k: v for k, v in os.environ.items() if not k.startswith("FSR411_")}
        proc = subprocess.run(
            [str(self._exe_griddefault), "griddefault"],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(proc.returncode, 0, f"harness failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
