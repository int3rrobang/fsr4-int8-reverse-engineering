#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Scaffold a new plug-and-play GPU target under provider/shaders/targets/<dir>/.

Creates a schema-valid `target.json` (`fsr4_lite_target_v1`), a starter `README.md`,
and optionally copies starter HLSL passes from `reimpl412_lite/` (or `reimpl411/`)
so a contributor or coding agent can start optimizing immediately with zero edits
to build scripts or CI workflows. Scaffolded targets set `"release_default": false`
(CI builds them, releases do not ship them); set it to true only for a verified
shipping target.

Example:
  python3 provider/scripts/new_target.py \\
    --name rdna2-opt --dir rdna2_gfx103 \\
    --gpus "AMD Radeon RX 6600 (gfx1032),AMD Radeon RX 6700 XT (gfx1031)" \\
    --tier exact --copy-pass FFX_FSR4_PASS_2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PROVIDER_DIR = HERE.parent.parent
PUBLIC_ROOT = PROVIDER_DIR.parent
SHADERS_DIR = PROVIDER_DIR / "shaders"
TARGETS_DIR = SHADERS_DIR / "targets"

BUILTIN_TARGETS = {"generic", "vega-fix", "vega-fp16"}
VALID_TIERS = ("exact", "inexact", "approximate")
VALID_T18_LAYOUTS = ("std", "vega_fp32", "vega_fast")

# Canonical starter pass -> source HLSL relative to provider/shaders/
PASS_SOURCES: dict[str, tuple[str, str]] = {
    "FFX_FSR4_PASS_0": ("reimpl411/pre_rev_411.hlsl", "pre_rev_411_{slug}.hlsl"),
    "FFX_FSR4_PASS_2": ("reimpl412_lite/lite_pass1.hlsl", "lite_pass1_{slug}.hlsl"),
    "FFX_FSR4_PASS_4": ("reimpl412_lite/lite_pass2.hlsl", "lite_pass2_{slug}.hlsl"),
    "FFX_FSR4_PASS_6": ("reimpl412_lite/lite_pass3.hlsl", "lite_pass3_{slug}.hlsl"),
    "FFX_FSR4_PASS_26": ("reimpl412_lite/lite_postpass.hlsl", "lite_postpass_{slug}.hlsl"),
}

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,39}$")
DIR_RE = re.compile(r"^[a-z0-9][a-z0-9_]{1,39}$")


def _existing_names(targets_root: Path) -> set[str]:
    names = set(BUILTIN_TARGETS)
    if not targets_root.is_dir():
        return names
    for cfg in targets_root.glob("*/target.json"):
        try:
            data = json.loads(cfg.read_text(encoding="utf8"))
        except Exception:
            continue
        if isinstance(data.get("name"), str):
            names.add(data["name"])
        for alias in data.get("aliases", []):
            if isinstance(alias, str):
                names.add(alias)
    return names


def scaffold_target(
    *,
    name: str,
    dir_name: str,
    gpus: list[str],
    tier: str = "exact",
    t18_layout: str = "std",
    description: str = "",
    aliases: list[str] | None = None,
    copy_passes: list[str] | None = None,
    has_dot4: bool = True,
    targets_root: Path = TARGETS_DIR,
    shaders_root: Path = SHADERS_DIR,
) -> Path:
    if not NAME_RE.match(name):
        raise ValueError(f"invalid target name {name!r} (want lowercase [a-z0-9_-], 2-40 chars)")
    if not DIR_RE.match(dir_name):
        raise ValueError(f"invalid target dir {dir_name!r} (want lowercase [a-z0-9_], 2-40 chars)")
    if tier not in VALID_TIERS:
        raise ValueError(f"invalid accuracy_tier {tier!r} (want one of {VALID_TIERS})")
    if t18_layout not in VALID_T18_LAYOUTS:
        raise ValueError(f"invalid t18_layout {t18_layout!r} (want one of {VALID_T18_LAYOUTS})")

    aliases = [a for a in (aliases or []) if a and a != name]
    for a in aliases:
        if not NAME_RE.match(a):
            raise ValueError(f"invalid alias {a!r}")

    taken = _existing_names(targets_root)
    for candidate in [name, *aliases]:
        if candidate in taken:
            raise ValueError(f"target name or alias already exists: {candidate!r}")

    target_dir = targets_root / dir_name
    if target_dir.exists():
        raise FileExistsError(f"target directory already exists: {target_dir}")

    copy_passes = copy_passes or []
    for p in copy_passes:
        if p not in PASS_SOURCES:
            raise ValueError(f"unknown pass {p!r}; choose from {', '.join(sorted(PASS_SOURCES))}")

    slug = name.replace("-", "_")
    target_dir.mkdir(parents=True, exist_ok=False)

    overrides: dict[str, str] = {}
    for p in copy_passes:
        rel_src, dst_tpl = PASS_SOURCES[p]
        src_path = shaders_root / rel_src
        if not src_path.is_file():
            raise FileNotFoundError(f"starter shader missing: {src_path}")
        dst_name = dst_tpl.format(slug=slug)
        dst_path = target_dir / dst_name
        raw = src_path.read_text(encoding="utf8")
        if "SPDX-License-Identifier:" not in raw[:300]:
            raw = "// SPDX-License-Identifier: MIT\n" + raw
        dst_path.write_text(raw, encoding="utf8")
        overrides[p] = dst_name

    gpu_list = [g.strip() for g in gpus if g.strip()] or [f"{name} GPU"]
    desc = description.strip() or (
        f"Custom FSR 4.1.2 Lite target for {', '.join(gpu_list)} ({tier} accuracy tier)."
    )

    cmake_defines: dict[str, str] = {}
    if t18_layout == "vega_fp32":
        cmake_defines["FSR411_VEGA_OPT"] = "ON"
    elif t18_layout == "vega_fast":
        cmake_defines["FSR411_VEGA_FAST"] = "ON"

    cfg = {
        "schema": "fsr4_lite_target_v1",
        "name": name,
        "aliases": aliases,
        "description": desc,
        "accuracy_tier": tier,
        "gpus": gpu_list,
        "t18_layout": t18_layout,
        # Community/experimental targets are opt-in for releases. Set this to
        # true only after the target is verified on hardware and accepted for
        # default shipping in release-dlls.yml.
        "release_default": False,
        "cmake_defines": cmake_defines,
        "default_build_dir": f"build_lite_{slug}",
        "overrides": overrides,
        "pre_supports_all_scales": True,
        "has_dot4": has_dot4,
    }
    (target_dir / "target.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf8")

    readme = f"""# `{name}` target (`provider/shaders/targets/{dir_name}/`)

- **Accuracy tier:** `{tier}`
- **Target GPUs:** {', '.join(gpu_list)}
- **t18 layout:** `{t18_layout}`
- **Release default:** `false` (opt-in; set `"release_default": true` in `target.json` only after the target is verified on hardware and accepted for releases)
- **Uses `dot4AddPacked`:** `{str(has_dot4).lower()}`

## Build

```bash
python3 provider/scripts/build_412_lite_dll.py \\
  --target {name} \\
  --dll /path/to/official/amd_fidelityfx_upscaler_dx12.dll \\
  --ffx-sdk-root /path/to/FidelityFX-SDK
```

## Verify on GPU

```bash
python3 provider/scripts/verify_dll.py \\
  --dll provider/host/build_lite_{slug}/Release/amd_fidelityfx_upscaler_dx12.dll \\
  --ref /path/to/official/amd_fidelityfx_upscaler_dx12.dll \\
  --tier {tier} \\
  --json-out gpu_report_{slug}.json

python3 provider/scripts/validate_report.py \\
  gpu_report_{slug}.json --target {name} --markdown
```

## Pre-PR Preflight (CPU)

```bash
python3 tests/preflight.py
```

## Design Notes & Measured Results

*(Document what changed in your overridden shaders and paste the `validate_report.py --markdown` table here.)*
"""
    (target_dir / "README.md").write_text(readme, encoding="utf8")
    return target_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="CLI target name (e.g. rdna2-opt)")
    ap.add_argument("--dir", dest="dir_name", default=None,
                    help="Folder name under provider/shaders/targets/ (default: name with '-' -> '_')")
    ap.add_argument("--gpus", default="", help="Comma-separated GPU names (e.g. 'AMD RX 6600,AMD RX 6700 XT')")
    ap.add_argument("--tier", choices=VALID_TIERS, default="exact", help="Accuracy tier (default: exact)")
    ap.add_argument("--t18-layout", choices=VALID_T18_LAYOUTS, default="std", help="Weight layout (default: std)")
    ap.add_argument("--description", default="", help="One-line target description")
    ap.add_argument("--alias", action="append", default=[], help="Optional CLI alias (repeatable)")
    ap.add_argument("--copy-pass", action="append", default=[],
                    help=f"Copy starter HLSL for pass ({', '.join(sorted(PASS_SOURCES))}); repeatable")
    ap.add_argument("--no-dot4", action="store_true", help="Mark target as using zero dot4AddPacked calls")
    args = ap.parse_args(argv)

    dir_name = args.dir_name or args.name.replace("-", "_")
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    try:
        tdir = scaffold_target(
            name=args.name,
            dir_name=dir_name,
            gpus=gpus,
            tier=args.tier,
            t18_layout=args.t18_layout,
            description=args.description,
            aliases=args.alias,
            copy_passes=args.copy_pass,
            has_dot4=not args.no_dot4,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    print(f"Scaffolded target {args.name!r} at {tdir.relative_to(PUBLIC_ROOT).as_posix()}/")
    print("Next steps:")
    print(f"  1. Edit shaders in {tdir.relative_to(PUBLIC_ROOT).as_posix()}/")
    print("  2. Run `python3 tests/preflight.py` to validate schema + CPU tests")
    print(f"  3. Build & benchmark with `--target {args.name}` and attach `validate_report.py --markdown` to your PR")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
