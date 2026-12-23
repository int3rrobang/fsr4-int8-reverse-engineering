# Static analysis scripts

These scripts inspect FSR 4 provider DLLs (the DLL a game loads to run FSR)
without running them. They parse PE headers, locate DXBC containers (DXBC =
compiled D3D12 shader container; DXIL = the LLVM-based IR inside it), and
compare the results. Some scripts also call the FidelityFX shader compiler
(FidelityFX_SC) or DXC (the DirectX shader compiler, `dxc.exe`) to build
reference shaders. None of them loads or executes a provider DLL.

The DLLs and the FidelityFX SDK are not in this repo. You supply your own.

Run everything from `public/`. Default output paths are relative to the
current directory, so `analysis/...` only resolves correctly from there.

## Scripts

| Script | What it does | Inputs | Needs private data or hardware? |
|---|---|---|---|
| `analyze_dlls.py` | **Entry point.** Static PE and DXBC inventory of each DLL you pass. Writes `dll_metadata.json`, `shader_inventory.json` / `.csv`, `cross_dll_shader_matches.json`, and extracted containers. | `--dll LABEL=PATH` (repeatable), optional `--dxc` | Yes: your provider DLL. `--dxc` needs `dxc.exe`. |
| `analyze_source_model.py` | Reads the published FSR 4 HLSL source and lists pass and topology clues. Does not compile. | `--shader-root` (a `.../fsr4/internal/shaders` tree) | Yes: an SDK checkout you supply. |
| `summarize_results.py` | Builds a compact `comparison_summary.json` from the inventory files. | Output of `analyze_dlls.py` and the source-build match files | Yes, indirectly: needs the outputs above. |
| `extract_nonshader_regions.py` | Lists large `.rdata` regions that are not covered by a validated DXBC container. These are candidate tables, not confirmed blob boundaries. Writes `nonshader_regions.json`. | `dll_metadata.json`, `shader_inventory.json` from `analyze_dlls.py` | Yes, indirectly. |
| `dxil_access_map.py` | Disassembles one DXBC container with `dxc -dumpbin` and maps each texture and buffer access to its bound register. Gives the read and write sets per resource. | One `.dxbc` file, `--json` optional | Needs `dxc` on PATH. The `.dxbc` oracles tracked under `legacy/flywheel_tu117/` work as input. |
| `compare_402b_402c.py` | Byte-level comparison of two DLLs (`--b`, `--c`): shader multisets and relocation targets. Reads the DLLs directly, not JSON. | Two DLLs | Yes: two provider DLLs. |
| `compare_source_build.py` | Compiles a deterministic INT8 source sample with FidelityFX_SC and DXC, then matches the output containers against a target DLL. | `--ffx-sc`, `--sdk`, `--dll`, optional `--all` (216 combinations) | Yes: SDK, DLL, and a compiler. Invokes FidelityFX_SC and DXC. |
| `compare_post_source_build.py` | Same as above, for the pass-13 and output variants. Matches a target DLL. | `--ffx-sc`, `--sdk`, `--dll` | Yes: as above. |
| `compare_original_vs_402b.py` | Compares the stock 4.0.2 INT8 artifacts with the 4.0.2b artifacts. Writes `original_vs_402b.json`. | Many files from the scripts above, including `windows_metadata.json` | Yes. See limits. |
| `verify_outputs.py` | Maintainer receipt. Re-hashes the private DLL inventory and checks it against the recorded outputs. | `analysis/` artifacts from the maintainer's own run | Yes. On a fresh clone it exits with code 2 and a message. This is expected. |

## Run it

From `public/`, after you have your own provider DLL and SDK checkout:

```sh
# 1. Inventory one or more DLLs (static, no execution)
python analysis/analyze_dlls.py --dll tu117=path/to/amd_fidelityfx_upscaler_dx12.dll --dxc path/to/dxc.exe

# 2. Summaries built from the inventory
python analysis/extract_nonshader_regions.py
python analysis/summarize_results.py

# 3. Access map for one shader container (needs dxc on PATH)
python analysis/dxil_access_map.py legacy/flywheel_tu117/kernels/fasternet32/backends/hlsl/w_all.dxbc --json w_all.access.json

# 4. Direct DLL-to-DLL comparison
python analysis/compare_402b_402c.py --b b.dll --c c.dll --out analysis/402b_402c.json
```

Check the help text for the other scripts with `python analysis/<script>.py --help`.

## Limits

- Nothing in this repo ships the DLLs, the SDK, or the generated JSON. A
  fresh clone can run `--help` and `dxil_access_map.py` on the tracked
  `.dxbc` oracles. The other scripts need your own inputs.
- `verify_outputs.py` exits 2 when the private archive is absent. That is by
  design.
- `compare_original_vs_402b.py` needs `windows_metadata.json`, and no script in
  this repo writes that file. It also raises a traceback, not a clean message,
  when inputs are missing.
- The generated JSON under `analysis/` is not gitignored (only `extracted/`
  and the binary types are). Check `git status` before committing.
