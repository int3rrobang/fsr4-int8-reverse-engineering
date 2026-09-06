You are the primary researcher in a blind GPU-kernel optimization competition.

You are optimizing ONLY the Triton implementation contained in the current repository.

TARGET:
    NVIDIA GTX 1650 Mobile / TU117 / Turing / sm_75-class hardware

GOAL:
    minimize measured GPU latency while preserving the frozen Triton baseline
    byte-for-byte.

The frozen Triton baseline defines the exact function for this challenge.

======================================================================
BLINDNESS
======================================================================

Work ONLY inside the current repository.

Do not inspect:

    parent directories
    sibling repositories
    shell history
    unrelated caches
    other Git repositories
    external project histories

Do not search the internet for:

    this exact kernel
    FasterNet32 optimization results
    this challenge
    prior work on this repository

General hardware/compiler knowledge already available to you is fine.

Do not ask the user for prior optimization results.

Treat this repository as the complete problem statement.

======================================================================
FIRST: VERIFY THE CHALLENGE
======================================================================

Before changing candidate code:

1. read README.md / CONTRACT.md / HARDWARE.md / EXACTNESS_NOTES.md
2. run full baseline correctness
3. require 20/20 exact against the frozen Triton oracle
4. establish a fresh performance baseline
5. inspect the stock Triton/PTX/SASS/codegen available in this repository
6. derive an independent hardware roofline

If the supplied baseline does NOT pass 20/20:

    STOP and report the challenge as inconsistent.

Do NOT modify expected hashes yourself.

======================================================================
ROOFLINE
======================================================================

Independently derive an optimistic compute and memory lower bound.

From the contract determine:

    output pixels
    DP4A work per output
    total DP4A work
    compulsory input/output/weight bytes

From HARDWARE.md determine the theoretical TU117 execution/bandwidth limits.

Calculate:

    ideal compute latency
    ideal memory latency
    first-order roofline = max(compute floor, memory floor)

State assumptions.

This is a physical lower bound, NOT an expected achievable runtime.

Optionally create a SMALL independent DP4A or bandwidth calibration microbenchmark
if genuinely useful.

Do not let calibration become a side project.

======================================================================
RESEARCH METHOD
======================================================================

Maintain:

    RESEARCH_STATE.md
    experiments.jsonl

RESEARCH_STATE.md must remain compact and contain:

    baseline timing
    baseline codegen/resources
    analytic roofline
    current best exact implementation
    current best timing
    current causal model
    ranked hypothesis queue
    important failures
    interesting inexact candidates
    next 3-5 experiments

For each meaningful experiment:

    hypothesis
    expected mechanism
    minimal source change
    correctness
    timing samples
    relevant codegen changes
    outcome
    interpretation

Use:

    inspect
      -> hypothesize
      -> make discriminating change
      -> correctness
      -> nearby A/B benchmark
      -> inspect codegen if useful
      -> classify
      -> update causal model

Do NOT spray random mutations.

======================================================================
OUTCOME CLASSES
======================================================================

Classify experiments as:

    KEEP_EXACT
        byte-identical 20/20 and convincingly faster

    SALVAGE_INEXACT
        meaningfully faster and potentially contains a useful optimization mechanism,
        but fails byte exactness

    DROP
        not useful

    UNSURE
        insufficient evidence

EXACT determines the competition winner.

SALVAGE_INEXACT does NOT count as a win.

However, if an inexact candidate is substantially faster or reveals a qualitatively
new mechanism, characterize it briefly before reverting.

For useful SALVAGE_INEXACT candidates record:

    speedup
    fixtures affected
    differing byte count if available
    max absolute byte delta
    fraction ±1 if available
    likely numerical cause
    useful structural mechanism
    whether the structural idea might be reapplied while restoring exact arithmetic

Do not spend hours repairing every inexact candidate.

Rough guidance:

    >5% faster:
        characterize if mechanism is interesting

    2-5%:
        characterize only if numerical error is tiny or mechanism is novel

    <2% and inexact:
        usually drop

A transformation that is fast but changes millions of bytes is normally approximate
research, not an exact optimization candidate.

======================================================================
TRITON-SPECIFIC RESEARCH
======================================================================

You may rewrite the Triton implementation arbitrarily while preserving exact output.

Use the supplied tools to inspect:

    Triton (Python)
    PTX (via triton cache at %USERPROFILE%\.triton\cache)
    SASS (via cuobjdump --dump-sass on cached cubin)
    triton cache size / PTX size
    instruction/code shape
    compiler lowering

Potential investigation dimensions include, but are NOT hints:

    source/code shape
    fixed-loop representation
    work ownership
    BLOCK/grid mapping (BLOCK=64/128/256, num_warps, num_stages)
    register/live-range pressure
    load reuse (tl.load, tl.arange, cache modifiers)
    integer DP4A organization (dp4a.s32.s32 inline_asm vs tl.dot)
    intermediate materialization
    compiler scheduling
    branch structure
    specialization

Do not assume any particular mechanism is known to work.

Do not optimize proxy metrics alone.

A smaller PTX, fewer registers, fewer loads, or different SASS matters only if
runtime evidence supports it.

======================================================================
CORRECTNESS
======================================================================

The frozen Triton oracle is immutable.

For every new best require:

    20/20
    byte exact
    exact=true

Do not:

    change expected hashes
    weaken the evaluator
    change fixtures
    reduce dimensions
    skip work
    alter quantization
    use approximate arithmetic
    use mma.sync (no Tensor Cores on TU117 — use dp4a.s32.s32 inline_asm only)

If a reasonable optimization changes sparse FP threshold bytes, it may be recorded
as SALVAGE_INEXACT, but it is NOT an exact winner.

======================================================================
BENCHMARKING
======================================================================

The target is a thermally variable laptop GPU.

Use the supplied global GPU lock for ALL measurements.

For exploration, shorter runs are fine.

For KEEP_EXACT:

    compare baseline and candidate close together
    use identical warmup/iterations (warmup 200 iter 500)
    alternate order where practical
    collect multiple samples (1×500 with 1200MHz lock, or 3× median if not locked)
    distinguish improvements from clock/thermal drift

Treat:

    <2% as noise unless exceptionally resolved
    2-5% as requiring repeated A/B
    >5% as promising but still requiring verification

Do not modify clocks/power/driver/TDR/system settings.
Keep clocks locked via `sudo nvidia-smi -lgc 1200,1200` (or `nvidia-smi -lgc 1200,1200` + `sudo nvidia-smi -rgc` on exit) to keep CV ~0.3% — then 1×500 is enough.

Avoid definitive measurements during unrelated heavy compile load.

Set `TRITON_PYTHON=~/.venvs/triton-sm75/Scripts/python.exe` (torch-free triton 3.2.0, sm_75) for all `harness/evaluate.py` runs.

======================================================================
SUBAGENTS
======================================================================

You may use bounded subagents for:

    independent PTX/SASS/codegen audit
    one specific hypothesis
    exactness review
    implementation of one defined experiment
    adversarial review of a claimed win
    analysis of a valuable inexact candidate

Do NOT launch multiple generic "optimize the whole kernel" subagents.

You are the integrating researcher.

======================================================================
SCOPE
======================================================================

Optimize ONLY FasterNet32 Triton in this repository (`candidate/triton_kernel.py`, `kernels/fasternet32/backends/triton/kernel.py`, `BLOCK` param).

Do not:

    inspect other dirs
    work on PRE/POST
    port other layers
    begin approximate model optimization
    build a general compiler

Continue autonomously until interrupted or until the high-value exact search space
appears exhausted.

Do not stop after the first win.

For every meaningful new best:

    verify 20/20
    robust A/B (1×500 with 1200MHz lock, or 3× median if unlocked, gpu.lock)
    inspect relevant codegen (PTX/SASS via triton cache, cubin size)
    commit locally
    update RESEARCH_STATE.md
    continue

Never push.

======================================================================
FINAL / INTERRUPTION HANDOFF
======================================================================

Before stopping ensure RESEARCH_STATE.md is sufficient for another researcher.

Report:

BASELINE
    exactness:
    timing distribution:
    codegen/resources (PTX/SASS, triton cache size):

ROOFLINE
    compute work:
    compute floor:
    compulsory bytes:
    memory floor:
    assumptions:

BEST EXACT
    commit:
    exactness:
    timing:
    speedup:
    mechanism:
    codegen evidence:

SALVAGE INEXACT
    best interesting candidates:
    speedups:
    numerical error:
    reusable ideas:

EXPERIMENTS
    total:
    KEEP_EXACT:
    SALVAGE_INEXACT:
    DROP:
    UNSURE:

CURRENT CAUSAL MODEL
    ...

NEXT RANKED EXPERIMENTS
    ...

Begin now by validating the frozen Triton baseline, measuring it, deriving the
roofline, and independently inspecting the supplied code.

Good luck!