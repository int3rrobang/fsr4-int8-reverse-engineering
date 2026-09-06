#!/usr/bin/env python3
"""Compare FSR4 dispatch metadata in PIX Export-to-C++ projects without compiling them."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

NAME_RE = re.compile(r'GetObject\((\d+)\)->SetName\(LR"\(FFX_FSR4_([^"]+)\)"\)')
PSO_RE = re.compile(r'void CreateComputePipelineState_(\d+)\(\)\s*\{(.*?)\n\}', re.S)
ROOT_RE = re.compile(r'GetRootSignature\((\d+)\)')
READ_RE = re.compile(r'g_resourceReader->Read\(data,\s*(\d+)\)')
CS_RE = re.compile(r'cpsoDesc\.CS\s*=\s*\{[^,]+,\s*(\d+)\s*\}')
SET_RE = re.compile(r'SetPipelineState\(GetPipelineState\((\d+)\)\)')
DISPATCH_RE = re.compile(r'->Dispatch\(([^)]+)\)')


def capture_static(export_dir: Path) -> dict:
    names = {
        int(identifier): name
        for identifier, name in NAME_RE.findall(
            (export_dir / 'FrameResources_000.cpp').read_text(errors='ignore')
        )
    }
    psos = {}
    for identifier, body in PSO_RE.findall((export_dir / 'CreatePSOs.cpp').read_text(errors='ignore')):
        identifier = int(identifier)
        if identifier not in names:
            continue
        root = ROOT_RE.search(body)
        packed = READ_RE.search(body)
        bytecode = CS_RE.search(body)
        psos[names[identifier]] = {
            'pso': identifier,
            'root_signature': int(root.group(1)) if root else None,
            'compressed_block_bytes': int(packed.group(1)) if packed else None,
            'shader_bytecode_bytes': int(bytecode.group(1)) if bytecode else None,
        }

    dispatches = []
    current_pso = None
    for command_list in sorted(export_dir.glob('CommandLists_*.cpp')):
        for line_number, line in enumerate(command_list.read_text(errors='ignore').splitlines(), 1):
            if match := SET_RE.search(line):
                current_pso = int(match.group(1))
            if match := DISPATCH_RE.search(line):
                if current_pso in names:
                    dispatches.append({
                        'pass': names[current_pso],
                        'pso': current_pso,
                        'dispatch': match.group(1).replace(' ', ''),
                        'source': f'{command_list.name}:{line_number}',
                    })
    return {'psos': dict(sorted(psos.items())), 'dispatches': dispatches}


def comparison(left: dict, right: dict) -> dict:
    common = sorted(set(left['psos']) & set(right['psos']))
    same, changed = [], []
    fields = ('compressed_block_bytes', 'shader_bytecode_bytes')
    for name in common:
        record = {'pass': name, 'left': left['psos'][name], 'right': right['psos'][name]}
        (same if all(record['left'][field] == record['right'][field] for field in fields) else changed).append(record)
    return {
        'same_static_pso_metadata': [entry['pass'] for entry in same],
        'changed_static_pso_metadata': changed,
        'dispatches_equal': [
            {'pass': entry['pass'], 'dispatch': entry['dispatch']}
            for entry in left['dispatches']
        ] == [
            {'pass': entry['pass'], 'dispatch': entry['dispatch']}
            for entry in right['dispatches']
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--balanced', type=Path, required=True)
    parser.add_argument('--quality', type=Path, required=True)
    parser.add_argument('--c-quality', type=Path, required=True)
    parser.add_argument('--b-quality', type=Path, required=False, default=None)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        from capture_paths import require_path
        for label in ("balanced", "quality", "c_quality"):
            require_path(getattr(args, label), f"--{label}")
        if args.b_quality is not None:
            require_path(args.b_quality, "--b-quality")
    except ImportError:
        pass
    except FileNotFoundError as e:
        raise SystemExit(f"error: {e}")

    captures = {
        'balanced': capture_static(args.balanced),
        'quality': capture_static(args.quality),
        'c_quality': capture_static(args.c_quality),
    }
    if args.b_quality is not None:
        captures['b_quality'] = capture_static(args.b_quality)
    result = {
        'schema_version': '1.0.0',
        'method': 'Static parse of PIX Export-to-C++ text and metadata; no C++ compilation, replay, or GPU execution.',
        'captures': captures,
        'comparisons': {
            'quality_to_c_quality': comparison(captures['quality'], captures['c_quality']),
            'balanced_to_c_quality': comparison(captures['balanced'], captures['c_quality']),
        },
        'interpretation_limit': (
            'Matching compressed-block and bytecode sizes are strong static metadata, not byte hashes. '
            'The generated resource stream is XPRESS-compressed and is not decoded by this analyzer.'
        ),
    }
    if args.b_quality is not None:
        result['comparisons']['quality_to_b_quality'] = comparison(captures['quality'], captures['b_quality'])
        result['comparisons']['b_quality_to_c_quality'] = comparison(captures['b_quality'], captures['c_quality'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({
        'quality_to_c_quality_changed_passes': [
            entry['pass'] for entry in result['comparisons']['quality_to_c_quality']['changed_static_pso_metadata']
        ],
        'quality_to_c_quality_dispatches_equal': result['comparisons']['quality_to_c_quality']['dispatches_equal'],
    }))


if __name__ == '__main__':
    main()
