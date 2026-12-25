# Linux & Steam Deck (MinGW-w64 cross-build + Proton / vkd3d-proton)

You can build the Windows x64 provider DLL and tools entirely on Linux with
`mingw-w64`, and run/verify them on Linux through Wine or Proton +
`vkd3d-proton`. GitHub Actions does the same on every push and publishes
prebuilt DLLs to [GitHub Releases](../../../releases).

> [!WARNING]
> Research software: use in single-player / offline testing only. Never use a
> modified DLL in games with anti-cheat.

## 1. Cross-compile on Linux

### Prerequisites

- `mingw-w64` (`x86_64-w64-mingw32-g++`), `cmake` ≥ 3.20, `ninja-build`, `python3`
- Microsoft Linux `dxc` (from
  [DirectXShaderCompiler releases](https://github.com/microsoft/DirectXShaderCompiler/releases);
  pick the `linux_dxc_*.x86_x64.tar.gz` asset)
- AMD's MIT-licensed
  [FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)
  checkout (for API headers and the official signed `signedbin` DLL that
  carries the 4.1.2 Lite `t18` weights)

```bash
sudo apt-get install -y mingw-w64 ninja-build cmake python3 jq curl

# Linux DXC: put bin/dxc on PATH and lib/libdxcompiler.so on LD_LIBRARY_PATH
mkdir -p "$HOME/dxc"
curl -fsSL "$(curl -fsSL https://api.github.com/repos/microsoft/DirectXShaderCompiler/releases/latest \
  | jq -r '.assets[] | select(.name | test("linux_dxc.*x86_x64\\.tar\\.gz$")) | .browser_download_url' \
  | head -n1)" -o /tmp/dxc.tar.gz
tar -xzf /tmp/dxc.tar.gz -C "$HOME/dxc"
export PATH="$HOME/dxc/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/dxc/lib:${LD_LIBRARY_PATH:-}"

# Sparse FidelityFX-SDK checkout (only the headers + signedbin DLL)
git clone --depth 1 --branch v2.4.0 --filter=blob:none --sparse \
  https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git "$HOME/ffx-sdk"
cd "$HOME/ffx-sdk"
git sparse-checkout set --no-cone \
  '/Kits/FidelityFX/api/include/' \
  '/Kits/FidelityFX/api/internal/' \
  '/Kits/FidelityFX/upscalers/include/' \
  '/Kits/FidelityFX/upscalers/fsr3/include/gpu/fsr1/' \
  '/Kits/FidelityFX/upscalers/fsr3/include/gpu/spd/' \
  '/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll'
```

### Build the FSR 4.1.2 Lite DLL

```bash
cd /path/to/fsr4-int8-reverse-engineering

python3 provider/scripts/build_412_lite_dll.py \
  --target generic \
  --dll "$HOME/ffx-sdk/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll" \
  --ffx-sdk-root "$HOME/ffx-sdk" \
  --mingw \
  --build-dir build/lite-generic
```

`--mingw` selects `cmake/mingw-w64-x86_64.cmake` and a single-config generator
(`Ninja` when available, otherwise `Unix Makefiles`), passes
`-DCMAKE_BUILD_TYPE=Release`, and never passes `-A x64`. The resulting DLL is
`build/lite-generic/amd_fidelityfx_upscaler_dx12.dll` (no `Release/` subdir).

Repeat with `--target fp32-exact` (alias `vega-opt`) or `--target vega-fix` (legacy) for Vega / RDNA1. All
three targets link the MinGW runtime statically
(`-static -static-libgcc -static-libstdc++`), export the five FFX ordinals from
`provider/host/ffx411.def`, and import no `libgcc` / `libstdc++` /
`libwinpthread` DLLs. Check with:

```bash
x86_64-w64-mingw32-objdump -p build/lite-generic/amd_fidelityfx_upscaler_dx12.dll \
  | grep -E "DLL Name:|ffx(Configure|CreateContext|DestroyContext|Dispatch|Query)"
```

Run the CPU smoke test under Wine:

```bash
python3 provider/scripts/build_412_lite_dll.py \
  --target generic --dll ... --ffx-sdk-root ... --mingw \
  --build-dir build/lite-generic --runner wine --smoke
```

The same `--toolchain` / `--mingw` / `--runner` flags work with
`provider/scripts/build_411_dll.py`.

### Build the standalone tools

```bash
TC="$PWD/cmake/mingw-w64-x86_64.cmake"

# ffx_oracle.exe + ffx411_smoke.exe (no provider DLL needed)
cmake -S provider/host -B build/host-tools \
  -DCMAKE_TOOLCHAIN_FILE="$TC" -DCMAKE_BUILD_TYPE=Release \
  -DFSR411_BUILD_PROVIDER=OFF
cmake --build build/host-tools --parallel

# chain_bench.exe
cmake -S autoresearch/chain_bench -B build/chain-bench \
  -DCMAKE_TOOLCHAIN_FILE="$TC" -DCMAKE_BUILD_TYPE=Release
cmake --build build/chain-bench --parallel
```

`provider/host/com_ptr.h` is a small MIT header-only `ComPtr<T>` so the host
and tools compile with both MSVC and MinGW-w64 without `<wrl/client.h>`.

## 2. Drop the DLL into Linux / Steam Deck games

FSR 4 is a DirectX 12 upscaler, so on Linux it runs through **Proton +
`vkd3d-proton`** (not DXVK). Recent Proton builds ship `vkd3d-proton`; for a
newer version set `PROTON_USE_STEAM_RUNTIME=1` or install a Proton-GE /
`proton-cachyos` build.

1. Find the game's Wine prefix, e.g.
   `~/.steam/steam/steamapps/compatdata/<appid>/pfx/drive_c/...`.
2. Drop `amd_fidelityfx_upscaler_dx12.dll` next to the game executable (or
   into the same folder OptiScaler uses), or point OptiScaler's FSR 4 provider
   path at it.
3. Launch the game with Proton. Force the D3D12 renderer if the game defaults
   to Vulkan/D3D11 (`-dx12` / `WINEDLL` overrides as appropriate).

Diagnostics:

```bash
PROTON_LOG=1 VKD3D_DEBUG=warn %command%   # in Steam launch options
```

## 3. Verify / benchmark on Linux via Wine or Proton

`verify_dll.py` and `eval.py` accept `--runner <cmd>`. The prefix is prepended
to the Windows `.exe`, and absolute paths passed to it (including paths inside
chain JSON fixtures) are translated to Wine's `Z:\...` mapping.

```bash
# V3/V6 correctness suites (--suite legacy|dev|heldout|real|all) + per-pass timings through Wine
python3 provider/scripts/verify_dll.py \
  --dll build/lite-generic/amd_fidelityfx_upscaler_dx12.dll \
  --oracle build/host-tools/ffx_oracle.exe \
  --runner wine \
  --json-out gpu_report.json

# Pass-graph benchmark through Proton
python3 autoresearch/eval.py \
  --baseline autoresearch/tracks/lite_1080_pre/baseline.json \
  --candidate autoresearch/tracks/lite_1080_pre/candidate.json \
  --fixtures-dir /path/to/fixtures \
  --chain-bench build/chain-bench/chain_bench.exe \
  --runner "proton run"
```

If `--runner` is omitted on Linux, `verify_dll.py` / `eval.py` fall back to
`wine` (or `wine64`) when it is on `PATH`. Both scripts also auto-locate
`ffx_oracle.exe` / `chain_bench.exe` in both `<build>/Release/` and
`<build>/` (single-config MinGW output).

## 4. Lock GPU clocks for stable measurements

`SetStablePowerState` (`--stable-power`) is often unavailable under
Wine/Proton, so lock clocks at the OS/driver level before timing runs:

- **AMD (amdgpu / RADV, including Steam Deck):**
  ```bash
  # find the card, e.g. /sys/class/drm/card0/device
  echo high | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level
  # inspect / pin clocks (optional):
  cat /sys/class/drm/card0/device/pp_dpm_sclk
  cat /sys/class/drm/card0/device/pp_dpm_mclk
  ```
  On desktops, [LACT](https://github.com/ilya-zlobintsev/LACT) can apply a
  fixed performance profile (`lact cli` or the GUI) and restore it afterwards.
- **NVIDIA:**
  ```bash
  sudo nvidia-smi -pm 1
  sudo nvidia-smi -lgc <gpu_mhz>       # lock graphics clock
  sudo nvidia-smi -lmc <mem_mhz>       # lock memory clock (if supported)
  # restore later:
  sudo nvidia-smi -rgc; sudo nvidia-smi -rmc
  ```
- **Intel (i915/xe):** pin via
  `/sys/class/drm/card*/gt_min_freq_mhz` and `gt_max_freq_mhz`, or use a
  performance governor / `intel_gpu_top` to confirm the clock is steady.

Record whether timings are clock-locked or boost in any report or PR.

## 5. Dump RADV shader ISA

To inspect the GCN/RDNA ISA that `vkd3d-proton` + RADV generates for a kernel:

```bash
# Dump translated shader code/ISA to stderr
RADV_DEBUG=shaders MESA_SHADER_CACHE_DISABLE=true \
  wine build/host-tools/ffx_oracle.exe --dll build/lite-generic/amd_fidelityfx_upscaler_dx12.dll \
  --render 1280x720 --output 1920x1080 --frames 1 --json

# Dump to files instead (Mesa 24+):
MESA_SHADER_DUMP_PATH=/tmp/radv_dump RADV_DEBUG=shaders \
  wine build/host-tools/ffx_oracle.exe ...
```

Useful `RADV_DEBUG` flags: `shaders` (translated IR/ISA), `asm` (assembly
dump), `llvm` (LLVM IR for ACO). Combine with `VKD3D_DEBUG=warn` when
investigating pipeline creation.

## 6. CI and prebuilt releases

- `.github/workflows/ci-build.yml` cross-compiles the tools and all three
  4.1.2 Lite targets on `ubuntu-latest`, checks Python syntax and privacy
  hygiene, and verifies the DLL export table plus the absence of MinGW runtime
  DLL imports.
- `.github/workflows/release-dlls.yml` runs on `v*` tags and
  `workflow_dispatch`, producing `fsr4-lite-<target>.zip`,
  `fsr4-tools-win64.zip`, and `SHA256SUMS.txt`. Tag builds publish them to
  [GitHub Releases](../../../releases); manual runs upload them as workflow
  artifacts.
