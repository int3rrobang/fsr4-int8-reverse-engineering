# FSR 4 INT8 bench harness (`fsr4bench`)

This folder holds a small Direct3D 12 program, `fsr4bench.exe`, that runs one
compute pass of the FSR 4 INT8 path on a GPU and reports its timing and its
output hash. The Python scripts in `workloads/` drive it: they generate
inputs, compare a candidate shader against a stock shader, and write result
files. The target GPU is an NVIDIA GTX 1650 (TU117), but any D3D12 GPU with
timestamp queries should run it.

Terms used below:

- **DXBC**: the compiled D3D12 shader container. The harness loads DXBC blobs.
- **DXIL**: the intermediate representation inside newer DXBC containers.
- **DP4A**: a GPU instruction that does a 4-way int8 dot product. The INT8
  model path relies on it.
- **Oracle**: a trusted reference output. A candidate is "exact" only when it
  matches the oracle byte for byte.
- **Epilogue**: the small kernel that runs after each neural pass.
- **Provider**: the FSR DLL a game loads. The harness does not load providers.

## What is in this folder

No stock shaders, PIX captures, or game data are shipped. You bring your own
DXBC blobs. The synthetic corpus and the generated inputs need no private data.

## Files and scripts

| Path | What it does | Inputs | Needs private data or hardware? |
|---|---|---|---|
| `src/main.cpp` | CLI entry point for `fsr4bench.exe` (`micro`, `fuzz`, `bench`, `correctness`, `compare`, `verify-all`, ...) | command line | D3D12 GPU |
| `src/d3d12_context.cpp` | Device, queue, and descriptor setup; prefers a GTX 1650 if present | environment | D3D12 GPU |
| `src/benchmark.cpp` | Input generation, dispatch loops, GPU timestamp timing, statistics | CLI options | D3D12 GPU |
| `CMakeLists.txt` | Builds target `fsr4bench` (Windows, MSVC) | CMake | Visual Studio, Windows SDK |
| `shaders/candidates/` | Example candidate source for the 411 path | none | no |
| `shaders/reimpl411/`, `reimpl2160/`, `reimpl4320/` | Reimplementation HLSL and manifests | none | no |
| `workloads/correctness_fuzz.py` | Seeded fuzz of a candidate against a stock shader, exact-match gate | `--stock`, `--candidate` DXBC | D3D12 GPU; your own DXBC |
| `workloads/evaluate_corpus.py` | Times candidate vs stock across a corpus, checks exactness, writes CSV/JSON | `--stock`, `--candidate` DXBC, a corpus JSON | D3D12 GPU; your own DXBC |
| `workloads/generate_synthetic_corpus.py` | Writes `synthetic_corpus.json` from built-in families | none | no |
| `workloads/synthetic_corpus.json` | Shipped synthetic corpus (14 workloads, DEV / REGRESSION / HOLDOUT splits) | none | no |
| `workloads/validate_determinism.py` | Checks that the same family and seed give the same output hash | built exe, DXBC path inside the script | D3D12 GPU; edit the script to point at your DXBC |
| `workloads/validate_evaluator.py` | Smoke run of `evaluate_corpus.py` | built exe, DXBC path inside the script | D3D12 GPU; edit the script first |
| `workloads/manage_holdout.py` | Creates fresh holdout seeds after a candidate exists | a corpus JSON | no GPU for `--generate`; GPU for `--run-fuzz` |
| `workloads/validate_holdout.py` | Smoke test for `manage_holdout.py` | paths in the script | edit the script first |
| `workloads/generate_real_derived.py` | Mutates a PIX capture (velocity, depth, history) | a PIX fixture directory | yes: a PIX capture of your own |
| `workloads/pix_stats.py` | Statistics over a PIX fixture | a PIX fixture directory | yes: a PIX capture of your own |
| `tools/correctness_taxonomy.py` | Exactness classes (`EXACT_*`, `APPROX_*`, `UNVALIDATED_*`); `python correctness_taxonomy.py` runs its self-test | none | no |
| `tools/build_411_dll.py`, `extract_411_official.py`, `gen_411_pass_table.py`, `gen_411_shader_blobs.py`, `gen_ae_blob.py` | Build helpers for the 411 path | an FSR SDK checkout of your own | yes: your own SDK files |

## Build

From the repository root:

```bat
cmake -S bench -B bench/build -G "Visual Studio 18 2026" -A x64
cmake --build bench/build --config Release
```

The exe lands at `bench/build/Release/fsr4bench.exe`. The Python wrappers
look for it there. Debug builds turn on the D3D12 debug layer. In Release,
set `FSR4BENCH_D3D12_DEBUG=1` to turn it on.

## Run it

Run every command from the repository root. The harness opens input files
with paths relative to the current directory.

```bat
:: 1. One PRE dispatch on your own shader, generated input, JSON output
bench\build\Release\fsr4bench.exe micro pre --shader <your_shader.dxbc> ^
    --generated-workload patho_random --seed 1 --warmup 100 --iterations 1000 --json bench\RESULTS.jsonl

:: 2. Seeded exactness fuzz, one seed (C++ path)
bench\build\Release\fsr4bench.exe fuzz --stock <your_stock.dxbc> --candidate <your_candidate.dxbc> ^
    --generated-workload struct_smooth --seed 7

:: 3. Seeded exactness fuzz across families (Python runner; the C++ --trials/--family form is not implemented)
python bench\workloads\correctness_fuzz.py --stock <your_stock.dxbc> --candidate <your_candidate.dxbc> --families all --trials 200

:: 4. Corpus timing and exactness
python bench\workloads\generate_synthetic_corpus.py --out bench\workloads\synthetic_corpus.json
python bench\workloads\evaluate_corpus.py --stock <your_stock.dxbc> --candidate <your_candidate.dxbc> ^
    --corpus bench\workloads\synthetic_corpus.json --split DEV --warmup 200 --iterations 500
```

Subcommands of `fsr4bench.exe` (run `fsr4bench.exe --help` for full options):

| Subcommand | Purpose |
|---|---|
| `micro pre` | One PRE dispatch: timing, output hash, optional PIX inputs |
| `micro pass6/7/8/9/11`, `micro m411` | One dispatch of a named pass (needs your shader; `m411` needs `--root` and `--dispatch`) |
| `fuzz` | Single-seed fuzz of a candidate vs stock |
| `correctness` | Exact-match check of two shaders on one input |
| `bench` | Timing only |
| `compare`, `stock_vs_patched`, `verify-all` | Comparison runs over your own shader set |

Useful options: `--mode zero|constant|ramp|pseudo` (default `pseudo`, a
deterministic PRNG), `--preset native|quality|balanced|performance|ultraperformance`,
`--warmup N`, `--iterations N`, `--json <file>`.

## Inputs you must supply

- **Shaders**: DXBC files compiled from your own HLSL. The `pass*_stock.dxbc`
  names in the usage text are placeholders; nothing is shipped under those names.
- **Initializers**: the harness reads `bench/data/initializers_quality.bin`
  (relative to the current directory). That file is not in the repo. Put your
  own copy there, or the run falls back to an FSR SDK path that you must have locally.
- **PIX captures** (`--pix-input`, `--pix-contract`, `generate_real_derived.py`,
  `pix_stats.py`): your own captures only. Without them, use `--generated-workload`.

## How timing works

- Each timed iteration is bracketed by GPU timestamp queries, converted to
  microseconds with the queue's timestamp frequency.
- Warmup dispatches run in batches and are not timed.
- Output stats: median, mean, p05, p95, min, max, and population stdev.
- Results print as `median_us=... mean_us=... p05_us=... p95_us=... stdev_us=...`.
- Each run also appends a JSON line to `bench/RESULTS.jsonl` (or the `--json` path).

Clock locking is disabled, so run on an otherwise idle GPU and compare
medians across several runs before trusting a small delta.

## Exactness

A candidate counts as exact when its output hash matches the stock output on
every seed. `tools/correctness_taxonomy.py` maps each result to one class:

| Class | Meaning |
|---|---|
| `EXACT_402` / `EXACT_411` | Oracle matches the target and there are 0 mismatches |
| `APPROX_402` / `APPROX_411` | Oracle matches the target but there are mismatches |
| `UNVALIDATED_*` | No oracle, or the oracle does not match the target |

## Limits

- Windows and D3D12 only. The build uses MSVC and the Windows SDK.
- The synthetic corpus checks timing and correctness on generated inputs. It
  does not represent real game frames. Do not read its numbers as a game result.
- Timing is a single GPU on a single machine. Results are not portable across GPUs.
- Several scripts hardcode paths to shaders or corpora that are not in the repo
  (`validate_determinism.py`, `validate_evaluator.py`, `validate_holdout.py`).
  Edit them before running.
- `fuzz --trials N --family` is printed in the usage text, but the C++ side does
  not implement it. Use `correctness_fuzz.py` for multi-seed runs.
- The `workloads/` PIX tools need captures you made yourself.
