#!/usr/bin/env python3
"""Extract PRE replay manifest from PIX Export-to-C++ captures."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCHEMA_VERSION = "1.0.0"

NAME_RE = re.compile(r'GetObject\((\d+)\)->SetName\(LR"\(FFX_FSR4_([^"]+)\)"\)')
ROOT_RE = re.compile(r'GetRootSignature\((\d+)\)')
READ_PSO_RE = re.compile(r'g_resourceReader->Read\(data,\s*(\d+)\)')
READ_RES_RE = re.compile(r'g_resourceReader->Read\(uncompressedData,\s*(\d+)\)')
CS_RE = re.compile(r'cpsoDesc\.CS\s*=\s*\{[^,]+,\s*(\d+)\s*\}')
VS_RE = re.compile(r'psoDesc\.VS\s*=\s*\{[^,]+,\s*(\d+)\s*\}')
PS_RE = re.compile(r'psoDesc\.PS\s*=\s*\{[^,]+,\s*(\d+)\s*\}')
SET_RE = re.compile(r'SetPipelineState\(GetPipelineState\((\d+)\)\)')
DISPATCH_RE = re.compile(r'->Dispatch\(([^)]+)\)')
ROOT_SIG_SET_RE = re.compile(r'SetComputeRootSignature\(GetRootSignature\((\d+)\)\)')
DESC_TABLE_RE = re.compile(r'SetComputeRootDescriptorTable\((\d+),\s*GetGpuDescriptor\(g_descriptorHeap_(\d+)\.Get\(\),\s*(\d+)\)')
CBV_RE = re.compile(r'SetComputeRootConstantBufferView\((\d+),\s*GetGpuva\((\d+),\s*(\d+)\)')
GLOBALID_RE = re.compile(r'//\s*GlobalId\s*=\s*(\d+)')
BARRIER_EMPLACE_RE = re.compile(r'barriers\.emplace_back\(CD3DX12_RESOURCE_BARRIER::(\w+)\(([^;]+)\)\);')
RESOURCE_BARRIER_COUNT_RE = re.compile(r'ResourceBarrier\(\s*(\d+)\s*,')

HEAP_DESC_RE = re.compile(r'D3D12_DESCRIPTOR_HEAP_DESC\s+heapDesc\s*=\s*\{\s*D3D12_DESCRIPTOR_HEAP_TYPE_(\w+)\s*,\s*(\d+)\s*,\s*D3D12_DESCRIPTOR_HEAP_FLAG_(\w+)\s*,\s*(\d+)\s*\}')

def fail(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)

def parse_name_map(frame_resources_000: Path) -> dict[int, str]:
    txt = frame_resources_000.read_text(errors='ignore')
    mp = {}
    for ident, name in NAME_RE.findall(txt):
        mp[int(ident)] = name
    return mp

def find_pre_pso(name_map: dict[int, str]) -> tuple[int, str]:
    matches = [(i, n) for i, n in name_map.items() if n == "PRE_PASS"]
    if len(matches) != 1:
        fail(f"expected uniquely named FFX_FSR4_PRE_PASS PSO, found {len(matches)} matches: {matches}")
    return matches[0]

def parse_pso_details(create_psos_path: Path, pre_id: int) -> dict:
    txt = create_psos_path.read_text(errors='ignore')
    # find block for this id
    pat = re.compile(rf'void CreateComputePipelineState_{pre_id}\(\)\s*\{{(.*?)\n\}}', re.S)
    m = pat.search(txt)
    if not m:
        fail(f"CreateComputePipelineState_{pre_id} not found in {create_psos_path}")
    body = m.group(1)
    root = ROOT_RE.search(body)
    if not root:
        fail(f"root signature not found for PSO {pre_id}")
    root_id = int(root.group(1))
    read = READ_PSO_RE.search(body)
    if not read:
        fail(f"compressed block read not found for PSO {pre_id}")
    compressed = int(read.group(1))
    cs = CS_RE.search(body)
    if not cs:
        fail(f"decoded bytecode size not found for PSO {pre_id}")
    decoded = int(cs.group(1))
    return {
        "id": pre_id,
        "root_signature_id": root_id,
        "compressed_size": compressed,
        "decoded_size": decoded,
        "source_file": create_psos_path.name,
        "body": body,
    }

def parse_root_signature(frame_resources_000: Path, root_id: int) -> dict:
    txt = frame_resources_000.read_text(errors='ignore')
    # find block for root_id
    # Pattern: // ApiObjectId     = <id>  { ... CreateAndTrackRootSignature(<id>,
    pat = re.compile(rf'// ApiObjectId\s+=\s+{root_id}\s*\n\s*\{{(.*?)CreateAndTrackRootSignature\(\s*{root_id}\b', re.S)
    m = pat.search(txt)
    if not m:
        fail(f"root signature {root_id} block not found")
    block = m.group(1)
    # number of rootParameters
    npat = re.search(r'static D3D12_ROOT_PARAMETER\s+rootParameters\[(\d+)\]', block)
    num_params = int(npat.group(1)) if npat else None
    if num_params is None:
        fail(f"rootParameters count not found for {root_id}")
    params = []
    # capture each param index
    for idx in range(num_params):
        # find ParameterType for this idx
        p_pat = re.compile(rf'rootParameters\[{idx}\]\.ParameterType\s*=\s*D3D12_ROOT_PARAMETER_TYPE_(\w+)\s*;\s*rootParameters\[{idx}\]\.ShaderVisibility\s*=\s*D3D12_SHADER_VISIBILITY_(\w+)\s*;', re.S)
        pm = p_pat.search(block)
        if not pm:
            continue
        ptype = pm.group(1)
        vis = pm.group(2)
        entry = {"index": idx, "type": ptype, "visibility": vis}
        if ptype == "DESCRIPTOR_TABLE":
            # find descriptorRanges for this idx - search after this param definition, before next param or sampler
            # locate the block segment for this idx
            # Find the position of this param's definition, then search for descriptorRanges[0] = { ... }
            # We can search within block after the param's position
            pos = pm.end()
            # slice next 2000 chars after pos to find range
            snippet = block[pos:pos+3000]
            rng = re.search(r'descriptorRanges\[0\]\s*=\s*\{\s*D3D12_DESCRIPTOR_RANGE_TYPE_(\w+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}', snippet)
            if rng:
                entry["descriptor_range"] = {
                    "type": rng.group(1),
                    "num_descriptors": int(rng.group(2)),
                    "base_shader_register": int(rng.group(3)),
                    "register_space": int(rng.group(4)),
                    "offset_in_descriptors_from_table_start": int(rng.group(5)),
                }
            # also find DescriptorTable assignment to confirm numRanges
            dt = re.search(r'rootParameters\['+str(idx)+r'\]\.DescriptorTable\s*=\s*\{\s*(\d+)\s*,\s*descriptorRanges\s*\}', snippet)
            if dt:
                entry["num_descriptor_ranges"] = int(dt.group(1))
        elif ptype == "CBV":
            # descriptor register
            # after pm, search for Descriptor = { reg, space }
            pos = pm.end()
            snippet = block[pos:pos+1500]
            pat_cbv = r'rootParameters\[' + str(idx) + r'\]\.Descriptor\s*=\s*\{\s*(\d+)\s*,\s*(\d+)\s*\}'
            d = re.search(pat_cbv, snippet)
            if d:
                entry["descriptor"] = {"shader_register": int(d.group(1)), "register_space": int(d.group(2))}
        params.append(entry)
    # static samplers
    samplers = []
    for sm in re.finditer(r'samplers\[\d+\]\s*=\s*\{\s*D3D12_FILTER_([^,]+)\s*,\s*D3D12_TEXTURE_ADDRESS_MODE_([^,]+)\s*,\s*D3D12_TEXTURE_ADDRESS_MODE_([^,]+)\s*,\s*D3D12_TEXTURE_ADDRESS_MODE_([^,]+)\s*,\s*([0-9\.eE\-]+)f\s*,\s*(\d+)\s*,\s*D3D12_COMPARISON_FUNC_([^,]+)\s*,\s*D3D12_STATIC_BORDER_COLOR_([^,]+)\s*,\s*([0-9\.eE\-]+)f\s*,\s*([^\s,]+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*D3D12_SHADER_VISIBILITY_(\w+)\s*\}', block):
        samplers.append({
            "filter": sm.group(1).strip(),
            "address_u": sm.group(2).strip(),
            "address_v": sm.group(3).strip(),
            "address_w": sm.group(4).strip(),
            "mip_lod_bias": float(sm.group(5)),
            "max_anisotropy": int(sm.group(6)),
            "comparison_func": sm.group(7).strip(),
            "border_color": sm.group(8).strip(),
            "min_lod": sm.group(9).strip(),
            "max_lod": sm.group(10).strip(),
            "shader_register": int(sm.group(11)),
            "register_space": int(sm.group(12)),
            "visibility": sm.group(13).strip(),
        })
    # root signature desc
    rs_desc = re.search(r'D3D12_ROOT_SIGNATURE_DESC\s+rootSignatureDesc\s*=\s*\{\s*(\d+)\s*,\s*rootParameters\s*,\s*(\d+)\s*,\s*(nullptr|samplers)\s*,\s*D3D12_ROOT_SIGNATURE_FLAG_(\w+)\s*\}', block)
    flags = rs_desc.group(4) if rs_desc else "NONE"
    num_sampler_desc = int(rs_desc.group(2)) if rs_desc else len(samplers)
    version = re.search(r'versionedRootSigDesc\.Version\s*=\s*D3D_ROOT_SIGNATURE_VERSION_(\d+_\d+)', block)
    return {
        "id": root_id,
        "source_file": frame_resources_000.name,
        "num_parameters": num_params,
        "parameters": params,
        "static_samplers": samplers,
        "flags": flags,
        "num_static_samplers": num_sampler_desc,
        "version": version.group(1) if version else "1_0",
        "raw_block": block[:4000],
    }

def parse_heap_desc(frame_resources_000: Path, heap_id: int) -> dict:
    txt = frame_resources_000.read_text(errors='ignore')
    pat = re.compile(rf'// ApiObjectId\s+=\s+{heap_id}\s*\n\s*\{{\s*D3D12_DESCRIPTOR_HEAP_DESC\s+heapDesc\s*=\s*\{{\s*D3D12_DESCRIPTOR_HEAP_TYPE_(\w+)\s*,\s*(\d+)\s*,\s*D3D12_DESCRIPTOR_HEAP_FLAG_(\w+)\s*,\s*(\d+)\s*\}}', re.S)
    m = pat.search(txt)
    if not m:
        fail(f"descriptor heap {heap_id} not found in {frame_resources_000.name}")
    return {
        "id": heap_id,
        "type": m.group(1),
        "num_descriptors": int(m.group(2)),
        "flags": m.group(3),
        "node_mask": int(m.group(4)),
        "source_file": frame_resources_000.name,
    }

def parse_commandlists_for_pre(capture: Path, pre_id: int) -> dict:
    # search all CommandLists_*.cpp sorted
    files = sorted(capture.glob("CommandLists_*.cpp"))
    if not files:
        fail(f"no CommandLists_*.cpp in {capture}")
    for f in files:
        lines = f.read_text(errors='ignore').splitlines()
        current_pso = None
        current_root = None
        # track last root, descriptor tables, barriers per window
        # We'll need to detect the sequence: SetComputeRootSignature, SetDescriptorHeaps, SetComputeRootDescriptorTable (0 and 1), ResourceBarrier (pre), SetPipelineState, SetComputeRootConstantBufferView (2,3), Dispatch
        # Approach: when we encounter SetPipelineState for pre_id, capture window backwards and forwards
        for i, line in enumerate(lines):
            m = SET_RE.search(line)
            if m:
                current_pso = int(m.group(1))
            msig = ROOT_SIG_SET_RE.search(line)
            if msig:
                current_root = int(msig.group(1))
            # when we see dispatch with literal 120,68,1 and current_pso == pre_id
            md = DISPATCH_RE.search(line)
            if md:
                dispatch_raw = md.group(1)
                norm = dispatch_raw.replace(" ", "")
                if norm == "120,68,1" and current_pso == pre_id:
                    # found PRE dispatch
                    global_id = None
                    # find GlobalId for dispatch line: search backwards up to 20 lines for // GlobalId
                    for k in range(i, max(-1, i-10), -1):
                        g = GLOBALID_RE.search(lines[k])
                        if g:
                            global_id = int(g.group(1))
                            break
                    # find pipeline set index
                    pipeline_idx = None
                    for k in range(i-1, max(-1, i-20), -1):
                        if f"GetPipelineState({pre_id})" in lines[k]:
                            pipeline_idx = k
                            break
                    if pipeline_idx is None:
                        fail(f"pipeline set not found for PRE dispatch in {f.name}:{i+1}")
                    # heap and tables: scan between current_root setting and pipeline_idx
                    # find last SetComputeRootSignature before pipeline_idx
                    heap_id = None
                    base0 = None
                    base1 = None
                    root_id_for_dispatch = None
                    # search backwards from pipeline_idx to find signature and descriptor tables and pre barriers
                    pre_barrier = None
                    pre_barrier_global = None
                    pre_barrier_count = None
                    pre_barrier_raw = []
                    # collect descriptor tables
                    for k in range(max(0, pipeline_idx-50), pipeline_idx):
                        ms = ROOT_SIG_SET_RE.search(lines[k])
                        if ms:
                            root_id_for_dispatch = int(ms.group(1))
                        mt = DESC_TABLE_RE.search(lines[k])
                        if mt:
                            idx = int(mt.group(1))
                            heap = int(mt.group(2))
                            base = int(mt.group(3))
                            heap_id = heap  # last seen
                            if idx == 0:
                                base0 = base
                            elif idx == 1:
                                base1 = base
                    # pre barrier: find ResourceBarrier block between descriptor tables and pipeline_idx, with preceding GlobalId
                    # Scan for ResourceBarrier in that window
                    for k in range(max(0, pipeline_idx-40), pipeline_idx):
                        if "ResourceBarrier" in lines[k]:
                            # find its GlobalId preceding
                            # look backwards for GlobalId within 10 lines
                            gid = None
                            for kk in range(k, max(-1, k-10), -1):
                                gg = GLOBALID_RE.search(lines[kk])
                                if gg:
                                    gid = int(gg.group(1))
                                    break
                            # capture barrier details: collect barriers.emplace_back lines between gid comment and k inclusive and up to k+15
                            # find start of block: the vector declaration
                            start = k
                            for kk in range(k, max(-1, k-10), -1):
                                if "std::vector<D3D12_RESOURCE_BARRIER> barriers" in lines[kk]:
                                    start = kk
                                    break
                            # capture raw emplace lines
                            raw = []
                            barriers = []
                            # number from ResourceBarrier call param first arg
                            count = None
                            cm = RESOURCE_BARRIER_COUNT_RE.search(lines[k])
                            if cm:
                                count = int(cm.group(1))
                            # collect emplace lines until lines[k]
                            for kk in range(start, k+1):
                                if "barriers.emplace_back" in lines[kk]:
                                    raw.append(lines[kk].strip())
                                    # parse barrier type
                                    bm = re.search(r'CD3DX12_RESOURCE_BARRIER::(\w+)\((.*)\)', lines[kk])
                                    btype = bm.group(1) if bm else "Unknown"
                                    args = bm.group(2) if bm else lines[kk]
                                    # extract resource id if any
                                    rid = re.search(r'GetResource\((\d+)\)', args)
                                    rid_val = int(rid.group(1)) if rid else None
                                    # extract states
                                    states = re.findall(r'D3D12_RESOURCE_STATE_([A-Z_ |]+)', args)
                                    barriers.append({
                                        "raw": lines[kk].strip(),
                                        "type": btype,
                                        "resource": rid_val,
                                        "args": args.strip(),
                                        "states": states,
                                    })
                            # Only keep if this block is just before pipeline (closest)
                            # We'll pick the closest barrier to pipeline_idx (largest k < pipeline_idx)
                            pre_barrier = barriers
                            pre_barrier_global = gid
                            pre_barrier_count = count
                            pre_barrier_raw = raw
                            # there may be only one pre barrier; keep the nearest (break after first found nearest to pipeline)
                            # Since we iterate forward, the last found before pipeline is nearest
                    # cbvs between pipeline_idx and dispatch
                    cbvs = []
                    for k in range(pipeline_idx, i+1):
                        mc = CBV_RE.search(lines[k])
                        if mc:
                            cbvs.append({
                                "root_param": int(mc.group(1)),
                                "resource": int(mc.group(2)),
                                "offset": int(mc.group(3)),
                                "raw": lines[k].strip(),
                                "source_line": k+1,
                            })
                    # post barrier: first ResourceBarrier after dispatch
                    post_barrier = None
                    post_global = None
                    post_count = None
                    post_raw = []
                    for k in range(i+1, min(len(lines), i+40)):
                        if "ResourceBarrier" in lines[k]:
                            # find its GlobalId
                            gid = None
                            for kk in range(k, max(i, k-10), -1):
                                gg = GLOBALID_RE.search(lines[kk])
                                if gg:
                                    gid = int(gg.group(1))
                                    break
                            cm = RESOURCE_BARRIER_COUNT_RE.search(lines[k])
                            count = int(cm.group(1)) if cm else None
                            raw = []
                            barriers = []
                            # find start of vector
                            for kk in range(k-15, k+1):
                                if kk <0 or kk >= len(lines): continue
                                if "barriers.emplace_back" in lines[kk]:
                                    raw.append(lines[kk].strip())
                                    bm = re.search(r'CD3DX12_RESOURCE_BARRIER::(\w+)\((.*)\)', lines[kk])
                                    btype = bm.group(1) if bm else "Unknown"
                                    args = bm.group(2) if bm else lines[kk]
                                    rid = re.search(r'GetResource\((\d+)\)', args)
                                    rid_val = int(rid.group(1)) if rid else None
                                    states = re.findall(r'D3D12_RESOURCE_STATE_([A-Z_ |]+)', args)
                                    barriers.append({
                                        "raw": lines[kk].strip(),
                                        "type": btype,
                                        "resource": rid_val,
                                        "args": args.strip(),
                                        "states": states,
                                    })
                            # Actually need to collect all emplaces between gid and k
                            # Let's brute collect from gid line to k+15
                            # But for simplicity above captures only within 15 lines before
                            # Better to collect from max(gid index) to k
                            # Find gid index
                            gid_idx = None
                            for kk in range(k, max(-1, k-15), -1):
                                if GLOBALID_RE.search(lines[kk]):
                                    gid_idx = kk
                                    break
                            if gid_idx is not None:
                                raw = []
                                barriers = []
                                for kk in range(gid_idx, k+1):
                                    if "barriers.emplace_back" in lines[kk]:
                                        raw.append(lines[kk].strip())
                                        bm = re.search(r'CD3DX12_RESOURCE_BARRIER::(\w+)\((.*)\)', lines[kk])
                                        btype = bm.group(1) if bm else "Unknown"
                                        args = bm.group(2) if bm else lines[kk]
                                        rid = re.search(r'GetResource\((\d+)\)', args)
                                        rid_val = int(rid.group(1)) if rid else None
                                        states = re.findall(r'D3D12_RESOURCE_STATE_([A-Z_ |]+)', args)
                                        barriers.append({
                                            "raw": lines[kk].strip(),
                                            "type": btype,
                                            "resource": rid_val,
                                            "args": args.strip(),
                                            "states": states,
                                        })
                            post_barrier = barriers
                            post_global = gid
                            post_count = count
                            post_raw = raw
                            break
                    # command list id: extract from Dispatch line GetCommandList(<id>)
                    cmd_m = re.search(r'GetCommandList\((\d+)\)', line)
                    cmd_id = int(cmd_m.group(1)) if cmd_m else None
                    # dispatch literal
                    dispatch_vals = [int(x.strip()) for x in dispatch_raw.split(",")]
                    if len(dispatch_vals) != 3 or dispatch_vals != [120,68,1]:
                        fail(f"PRE dispatch literal unexpected {dispatch_vals} in {f.name}:{i+1}")
                    return {
                        "file": f.name,
                        "line": i+1,
                        "command_list": cmd_id,
                        "global_id": global_id,
                        "dispatch": dispatch_vals,
                        "dispatch_raw": dispatch_raw,
                        "root_signature": root_id_for_dispatch,
                        "heap": heap_id,
                        "table0_base": base0,
                        "table1_base": base1,
                        "cbvs": cbvs,
                        "pre_barrier": {"global_id": pre_barrier_global, "count": pre_barrier_count, "barriers": pre_barrier or [], "raw": pre_barrier_raw},
                        "post_barrier": {"global_id": post_global, "count": post_count, "barriers": post_barrier or [], "raw": post_raw},
                        "pipeline_index": pipeline_idx+1 if pipeline_idx is not None else None,
                    }
        # if we reach here no dispatch found in this file, continue
    fail(f"PRE dispatch 120x68x1 for PSO {pre_id} not found in any CommandLists_*.cpp")

def build_offset_map(capture: Path):
    # ordered calls from FrameResources_000.cpp
    fr = capture / "FrameResources_000.cpp"
    if not fr.exists():
        fail(f"FrameResources_000.cpp not found in {capture}")
    txt = fr.read_text(errors='ignore')
    ordered = re.findall(r'(CreateAndInitResource_\d+|CreateGraphicsPipelineState_\d+|CreateComputePipelineState_\d+)', txt)
    # Map function -> compressed sizes and decoded info
    func_map = {}
    # Parse CreateAndInitResources
    for cpp in capture.glob("CreateAndInitResources_*.cpp"):
        t = cpp.read_text(errors='ignore')
        for m in re.finditer(r'void (CreateAndInitResource_\d+)\(\)\s*\{(.*?)(?=\n// ApiObjectId|\nvoid Create)', t, re.S):
            func = m.group(1)
            body = m.group(2)
            comp = READ_RES_RE.findall(body)
            comp = list(map(int, comp))
            # decoded: first Allocate or CopyBytes size after Read
            # Find Allocate sizes
            allocs = re.findall(r'Allocate\((\d+)\)', body)
            allocs = list(map(int, allocs))
            # Also CopyBytes sizes: CopyBytesToMappableResource(&uncompressedData[0], <size>,
            copies = re.findall(r'CopyBytesToMappableResource\([^,]+,\s*(\d+)', body)
            copies = list(map(int, copies))
            # For some resources, resourceDesc size may be decoded via width*height*bpp but we use alloc/copy as proxy
            decoded = None
            if allocs:
                decoded = allocs[0]
            elif copies:
                decoded = copies[0]
            else:
                # For placed resources without read, maybe no decoded
                # try to infer from resourceDesc for buffers: Width
                rd = re.search(r'resourceDesc\s*=\s*\{[^}]*D3D12_RESOURCE_DIMENSION_BUFFER[^}]*,\s*0\s*,\s*(\d+)', body)
                if rd:
                    decoded = int(rd.group(1))
            func_map[func] = {
                "compressed_sizes": comp,
                "decoded_size": decoded,
                "body": body[:3000],
                "cpp": cpp.name,
            }
    # Parse PSOs
    pso_path = capture / "CreatePSOs.cpp"
    if pso_path.exists():
        t = pso_path.read_text(errors='ignore')
        for m in re.finditer(r'void (Create(?:Compute|Graphics)PipelineState_\d+)\(\)\s*\{(.*?)(?=\n// ApiObjectId|\nvoid Create)', t, re.S):
            func = m.group(1)
            body = m.group(2)
            comp = READ_PSO_RE.findall(body)
            comp = list(map(int, comp))
            # also there may be VS/PS/CS sizes as decoded?
            decoded = None
            # Prefer CS size
            cs = CS_RE.search(body)
            if cs:
                decoded = int(cs.group(1))
            else:
                # check VS+PS sizes sum?
                vs = VS_RE.search(body)
                ps = PS_RE.search(body)
                # For graphics, decoded is sum of VS+PS? Actually compressed block contains both+maybe.
                # We'll record individual sizes
                pass
            func_map[func] = {
                "compressed_sizes": comp,
                "decoded_size": decoded,
                "body": body[:3000],
                "cpp": pso_path.name,
                "vs_size": int(VS_RE.search(body).group(1)) if VS_RE.search(body) else None,
                "ps_size": int(PS_RE.search(body).group(1)) if PS_RE.search(body) else None,
            }
    # Build sequential offset map: only for functions with compressed_sizes
    offset = 0
    offset_map = {}  # func -> {offset, compressed, decoded}
    for call in ordered:
        info = func_map.get(call)
        if not info:
            continue
        comp_list = info.get("compressed_sizes", [])
        for comp in comp_list:
            # assign offset for this call's first compressed chunk (if multiple, they'd be sequential but only one per our spec)
            offset_map[call] = {
                "compressed_offset": offset,
                "compressed_size": comp,
                "decoded_size": info.get("decoded_size"),
                "cpp": info.get("cpp"),
            }
            offset += comp
        if not comp_list:
            # no compressed chunk, no offset increment
            offset_map[call] = {
                "compressed_offset": None,
                "compressed_size": 0,
                "decoded_size": info.get("decoded_size"),
                "cpp": info.get("cpp"),
            }
    total_compressed = offset
    # Also need to handle ResourceModification sizes after init? For completeness compute modification offset but not required for PRE.
    # However we should account for modifications following init to match resources.bin size, but not needed for PRE.
    return func_map, offset_map, total_compressed, ordered

def parse_resource_init(capture: Path, resource_id: int, offset_map: dict, func_map: dict) -> dict:
    # Find its CreateAndInitResource file
    # Determine compressed info via offset_map
    func = f"CreateAndInitResource_{resource_id}"
    info = func_map.get(func, {})
    om = offset_map.get(func, {})
    # Parse heap properties and resource desc from body
    body = info.get("body", "")
    # heapProperties
    heap_props = {}
    hm = re.search(r'static D3D12_HEAP_PROPERTIES\s+heapProperties\s*\{\s*([^}]+)\}', body)
    if hm:
        heap_props["raw"] = hm.group(1).strip().replace("\n", " ")
        # extract heap type etc: D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, etc
        parts = [p.strip() for p in hm.group(1).split(",")]
        if len(parts) >= 5:
            heap_props["type"] = parts[0]
            heap_props["cpu_page_property"] = parts[1]
            heap_props["memory_pool"] = parts[2]
            heap_props["creation_node_mask"] = parts[3]
            heap_props["visible_node_mask"] = parts[4]
    # resourceDesc
    desc_raw = None
    desc = {}
    dm = re.search(r'static D3D12_RESOURCE_DESC\s+resourceDesc\s*=\s*\{\s*([^;]+)\}', body, re.S)
    if dm:
        desc_raw = dm.group(1).strip()[:2000]
        # try to extract dimension, width, height, etc. Simplify: split by commas but format includes braces
        # We'll capture raw for loader
        desc["raw"] = desc_raw.replace("\n", " ")
        # Extract dimension
        dim_match = re.search(r'D3D12_RESOURCE_DIMENSION_(\w+)', desc_raw)
        if dim_match:
            desc["dimension"] = dim_match.group(1)
        # width/height
        # For texture2d: { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 1920, 1080, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS }
        # So after dimension, fields are: alignment, width, height ... We'll attempt to parse width as third numeric after dimension?
        # Use regex for width height after alignment
        wh = re.search(r'D3D12_RESOURCE_DIMENSION_\w+\s*,\s*\d+\s*,\s*(\d+)\s*,\s*(\d+)', desc_raw)
        if wh:
            desc["width"] = int(wh.group(1))
            desc["height"] = int(wh.group(2))
        fmt = re.search(r'DXGI_FORMAT_(\w+)', desc_raw)
        if fmt:
            desc["format"] = fmt.group(1)
        # flags
        flags = re.findall(r'D3D12_RESOURCE_FLAG_(\w+)', desc_raw)
        if flags:
            desc["flags"] = flags
    # final states and init info from CapturedAssets.h? We'll leave optional
    # Determine decoded size alternative
    decoded = om.get("decoded_size") if om else info.get("decoded_size")
    # If no decoded, try to infer from resourceDesc
    # For buffer, width is size
    # For texture, width*height*bpp approximation? We'll keep as parsed.
    # Determine compressed
    compressed_offset = om.get("compressed_offset") if om else None
    compressed_size = om.get("compressed_size") if om else (info.get("compressed_sizes", [None])[0] if info.get("compressed_sizes") else None)
    return {
        "id": resource_id,
        "func": func,
        "cpp": info.get("cpp"),
        "compressed_offset": compressed_offset,
        "compressed_size": compressed_size if compressed_size else 0,
        "decoded_size": decoded,
        "heap_properties": heap_props,
        "resource_desc": desc,
        "resource_desc_raw": desc_raw[:2000] if desc_raw else None,
    }

def parse_descriptor_window(capture: Path, heap_id: int, base0: int, base1: int, table0_count: int, table1_count: int) -> dict:
    # Scan Descriptors_*.cpp and ModifyDescriptors_*.cpp for heap window bindings
    # Build mapping from index to descriptor info (type, resource, format, raw)
    txt_all = ""
    heap_str = f"g_descriptorHeap_{heap_id}.Get()"
    for cpp in sorted(capture.glob("Descriptors_*.cpp")):
        t = cpp.read_text(errors='ignore')
        if heap_str in t:
            txt_all += t + "\n"
    for cpp in sorted(capture.glob("ModifyDescriptors*.cpp")):
        t = cpp.read_text(errors='ignore')
        if heap_str in t:
            txt_all += t + "\n"
    # For each index in window, find its creation lines (last occurrence wins? But we capture first found for initial)
    window = {"uav_table": [], "srv_table": []}
    def scan_range(base, count, table_name):
        entries = []
        for idx in range(base, base + count):
            # Find pattern GetCpuDescriptor(g_descriptorHeap_X.Get(), idx)
            # There may be multiple; we want the descriptor creation that defines it initially
            # Use regex to find the line containing that idx
            pat = re.compile(rf'GetCpuDescriptor\(g_descriptorHeap_{heap_id}\.Get\(\),\s*{idx}\)')
            m = pat.search(txt_all)
            if not m:
                entries.append({"index": idx, "bound": False, "descriptor": None, "resource": None, "type": None, "raw": None})
                continue
            # find start of line for context
            start = txt_all.rfind("\n", 0, m.start())
            end = txt_all.find("\n", m.end())
            line = txt_all[start+1:end].strip()
            # Determine resource
            rid = re.search(r'GetResource\((\d+)\)', line)
            rid_val = int(rid.group(1)) if rid else None
            # descriptor type: function name
            func = re.search(r'(Create\w+)\s*\(', line)
            func_val = func.group(1) if func else None
            # format
            fmt = re.search(r'DXGI_FORMAT_(\w+)', line)
            fmt_val = fmt.group(1) if fmt else None
            # dimension
            dim = re.search(r'D3D12_(?:SRV|UAV)_DIMENSION_(\w+)', line)
            dim_val = dim.group(1) if dim else None
            entries.append({
                "index": idx,
                "bound": rid_val is not None or "nullptr" in line,
                "descriptor": func_val,
                "resource": rid_val,
                "format": fmt_val,
                "dimension": dim_val,
                "raw": line[:500],
            })
        return entries
    window["uav_table"] = scan_range(base0, table0_count, "uav")
    window["srv_table"] = scan_range(base1, table1_count, "srv")
    return window

def extract_manifest(capture: Path, repo_root: Path) -> dict:
    capture = capture.resolve()
    if not capture.exists():
        fail(f"capture root not found: {capture}")
    # also handle relative
    try:
        rel_root = capture.relative_to(repo_root)
    except ValueError:
        rel_root = capture
        # try to make relative to cwd
        try:
            rel_root = capture.relative_to(Path.cwd())
        except:
            pass
    rel_root_str = rel_root.as_posix()
    resources_bin = capture / "resources.bin"
    if not resources_bin.exists():
        fail(f"resources.bin not found in {capture}")
    bin_size = resources_bin.stat().st_size

    frame000 = capture / "FrameResources_000.cpp"
    create_psos = capture / "CreatePSOs.cpp"
    if not frame000.exists():
        fail(f"FrameResources_000.cpp missing in {capture}")
    if not create_psos.exists():
        fail(f"CreatePSOs.cpp missing in {capture}")

    name_map = parse_name_map(frame000)
    pre_id, pre_name_full = find_pre_pso(name_map)
    pre_name = f"FFX_FSR4_{pre_name_full}"
    pso_details = parse_pso_details(create_psos, pre_id)
    root_sig = parse_root_signature(frame000, pso_details["root_signature_id"])
    # Validate root signature layout matches expected PRE contract: 4 params, 12 UAV, 18 SRV, CBVs
    if root_sig["num_parameters"] != 4:
        fail(f"PRE root signature {pso_details['root_signature_id']} expected 4 params, got {root_sig['num_parameters']}")
    # Check descriptor ranges for UAV12 SRV18 etc? At least check first two params are descriptor tables with those counts
    try:
        if root_sig["parameters"][0].get("descriptor_range", {}).get("num_descriptors") != 12:
            fail(f"PRE root param0 expected UAV 12, got {root_sig['parameters'][0].get('descriptor_range')}")
        if root_sig["parameters"][1].get("descriptor_range", {}).get("num_descriptors") != 18:
            fail(f"PRE root param1 expected SRV 18, got {root_sig['parameters'][1].get('descriptor_range')}")
        if root_sig["parameters"][2].get("type") != "CBV" or root_sig["parameters"][3].get("type") != "CBV":
            fail(f"PRE root params 2/3 expected CBV")
    except IndexError as e:
        fail(f"PRE root signature params incomplete: {e}")

    dispatch_info = parse_commandlists_for_pre(capture, pre_id)
    # Validate literal dispatch
    if dispatch_info["dispatch"] != [120,68,1]:
        fail(f"PRE dispatch literal expected [120,68,1], got {dispatch_info['dispatch']}")

    # Validate heap/table bases present
    if dispatch_info["heap"] is None or dispatch_info["table0_base"] is None or dispatch_info["table1_base"] is None:
        fail(f"PRE heap/table bases not found for dispatch in {capture}")
    # Validate CBVs: expect two entries (b1 b0)
    if len(dispatch_info["cbvs"]) < 2:
        fail(f"expected 2 CBVs for PRE, got {dispatch_info['cbvs']}")
    # Sort cbvs by root_param to identify b1/b0: root param 2 is b1, 3 is b0
    cbv_b1 = next((c for c in dispatch_info["cbvs"] if c["root_param"] == 2), None)
    cbv_b0 = next((c for c in dispatch_info["cbvs"] if c["root_param"] == 3), None)
    if not cbv_b1 or not cbv_b0:
        fail(f"CBV b0/b1 not correctly identified: {dispatch_info['cbvs']}")
    # Check they share same resource (upload buffer) but different offsets capture-specific
    # Allow different IDs per capture but must be parsed
    heap_info = parse_heap_desc(frame000, dispatch_info["heap"])
    # Build offset map
    func_map, offset_map, total_compressed, ordered = build_offset_map(capture)
    # PSO shader offset
    pso_func = f"CreateComputePipelineState_{pre_id}"
    pso_off = offset_map.get(pso_func)
    if not pso_off or pso_off.get("compressed_offset") is None:
        fail(f"PSO compressed offset not computed for {pso_func}")
    # Resource IDs for PRE: from barriers + descriptor window + cbvs
    pre_resource_ids = set()
    # barriers
    for b in dispatch_info["pre_barrier"]["barriers"]:
        if b["resource"] is not None:
            pre_resource_ids.add(b["resource"])
    for b in dispatch_info["post_barrier"]["barriers"]:
        if b["resource"] is not None:
            pre_resource_ids.add(b["resource"])
    # cbvs resources
    for c in dispatch_info["cbvs"]:
        pre_resource_ids.add(c["resource"])
    # descriptor window resources
    # need table counts from root signature: UAV 12, SRV 18 (already validated)
    window = parse_descriptor_window(capture, dispatch_info["heap"], dispatch_info["table0_base"], dispatch_info["table1_base"], 12, 18)
    for tbl in ["uav_table", "srv_table"]:
        for ent in window[tbl]:
            if ent["resource"] is not None:
                pre_resource_ids.add(ent["resource"])
    # also heap 2510 etc? but limit to PRE window only
    # Build resource initialization details for each PRE resource
    resources_info = []
    for rid in sorted(pre_resource_ids):
        rinfo = parse_resource_init(capture, rid, offset_map, func_map)
        # Try to enrich with descriptor info if in window
        # find its descriptor entry
        desc_entry = None
        for tbl in window:
            for ent in window[tbl]:
                if ent["resource"] == rid:
                    desc_entry = ent
                    break
            if desc_entry:
                break
        if desc_entry:
            rinfo["descriptor_window"] = {"table": tbl, "index": desc_entry["index"], "descriptor": desc_entry["descriptor"], "format": desc_entry["format"], "dimension": desc_entry["dimension"]}
        resources_info.append(rinfo)
    # Also include CBV buffer resource details separately: already in pre_resource_ids but need to specify CBV offsets/sizes
    # For b1/b0 we have offsets; their decoded sizes can be derived from heap? CBV size is 1024 for b1 and 256 for b0 vs padded? In earlier pix_cpp_contract, b1 size 1024, b0 256. Let's infer from resourceDesc for that buffer: 819200 total, with sub allocations?
    # We'll include cbv resource chunks details: need to know decoded target byte counts for b0/b1: typically 256 and 1024 or 112? Let's capture from Modify? We'll use parsed resource's decoded size but also include CBV offsets' sizes? We can approximate: b1 at 218880 etc diff between offsets is 1024, and b0 offset diff maybe 1024 as well? For balanced, b1 321024 vs b0 322048 diff 1024 exactly. For ultra, diff 1024 as well but resource 26339 total 819200? Let's provide sizes as per root param? We'll just record the offsets and note size from root? Provide size 1024 for b1 and 256 for b0 as typical but parsed via? Need to derive from GetGpuva offsets spacing: 321024,322048 difference 1024 suggests b1 may be 1024 and b0 256? Actually difference between 321024 and 322048 is 1024, which would be b1 size? Hard.
    # We will provide CBV info with resource and offset, and decoded size inferred from subsequent offset difference or from heapProperties? We'll just provide offset and state that size is 1024/256 per typical but capture via source? The source shows GetGpuva(resource, offset) with no size param directly; size is in descriptor range? For CBV, size is implicit from constant buffer view descriptor creation? In ModifyDescriptors, CBV creation has size param: CreateConstantBufferView(GetCpuDescriptor(..., ...), GetGpuva(...), 1024) etc. But the dispatch uses root CBV directly via GetGpuva, not descriptor. So size is not in dispatch but in shader expected: b0 256, b1 1024 as per provider. We can infer from root? We'll just record offsets and resource, and include typical sizes 1024 and 256 but note derived from source's CreateConstantBufferView calls for that resource? Might be overkill.

    # For manifest completeness, include per-resource compressed chunks for loader
    chunks = []
    # PSO chunk
    chunks.append({
        "type": "PSO_CS",
        "id": pre_id,
        "func": pso_func,
        "source_file": pso_details["source_file"],
        "compressed_offset": pso_off["compressed_offset"],
        "compressed_size": pso_off["compressed_size"],
        "decoded_size": pso_details["decoded_size"],
        "decoded_source": f"cpsoDesc.CS size {pso_details['decoded_size']}",
    })
    # Resource chunks
    for r in resources_info:
        if r["compressed_size"] and r["compressed_offset"] is not None:
            chunks.append({
                "type": "ResourceInit",
                "id": r["id"],
                "func": r["func"],
                "source_file": r["cpp"] or "CreateAndInitResources",
                "compressed_offset": r["compressed_offset"],
                "compressed_size": r["compressed_size"],
                "decoded_size": r["decoded_size"],
                "decoded_source": f"Allocate/Copy {r['decoded_size']}" if r["decoded_size"] else None,
            })
        else:
            chunks.append({
                "type": "ResourceInit",
                "id": r["id"],
                "func": r["func"],
                "source_file": r["cpp"],
                "compressed_offset": r["compressed_offset"],
                "compressed_size": r["compressed_size"],
                "decoded_size": r["decoded_size"],
                "note": "no initial data (placed resource or alias)",
            })
    # Sort chunks by offset for sequential reading
    chunks_sorted = sorted([c for c in chunks if c.get("compressed_offset") is not None], key=lambda x: x["compressed_offset"])
    # include also chunks without offset at end
    chunks_sorted.extend([c for c in chunks if c.get("compressed_offset") is None])

    # Build final manifest
    # Use capture-root-relative source paths
    # For source_file fields, we already use relative (filename only). To be capture-root-relative, they'd be like "CreatePSOs.cpp" which is already relative. We'll also include "resources.bin" relative
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_from": rel_root_str,
        "capture": {
            "root_relative": rel_root_str,
            "resources_bin": "resources.bin",
            "resources_bin_size": bin_size,
            "resources_bin_relative_path": f"{rel_root_str}/resources.bin",
        },
        "pre_pass": {
            "name": pre_name,
            "pso": {
                "id": pre_id,
                "name": pre_name,
                "source_file": pso_details["source_file"],
                "source_relative_path": f"{rel_root_str}/{pso_details['source_file']}",
                "root_signature_id": pso_details["root_signature_id"],
                "shader": {
                    "compressed_size": pso_details["compressed_size"],
                    "compressed_offset": pso_off["compressed_offset"],
                    "compressed_source": f"g_resourceReader->Read(data, {pso_details['compressed_size']}) in {pso_func}",
                    "decoded_size": pso_details["decoded_size"],
                    "decoded_source": f"cpsoDesc.CS size {pso_details['decoded_size']}",
                },
            },
            "root_signature": {
                "id": root_sig["id"],
                "source_file": root_sig["source_file"],
                "source_relative_path": f"{rel_root_str}/{root_sig['source_file']}",
                "num_parameters": root_sig["num_parameters"],
                "parameters": root_sig["parameters"],
                "static_samplers": root_sig["static_samplers"],
                "flags": root_sig["flags"],
                "version": root_sig["version"],
            },
            "dispatch": {
                "x": dispatch_info["dispatch"][0],
                "y": dispatch_info["dispatch"][1],
                "z": dispatch_info["dispatch"][2],
                "literal": f"{dispatch_info['dispatch'][0]},{dispatch_info['dispatch'][1]},{dispatch_info['dispatch'][2]}",
                "command_list": dispatch_info["command_list"],
                "global_id": dispatch_info["global_id"],
                "source_file": dispatch_info["file"],
                "source_relative_path": f"{rel_root_str}/{dispatch_info['file']}",
                "source_line": dispatch_info["line"],
                "pipeline_state": pre_id,
                "root_signature": dispatch_info["root_signature"],
            },
            "heap": {
                "id": heap_info["id"],
                "type": heap_info["type"],
                "num_descriptors": heap_info["num_descriptors"],
                "flags": heap_info["flags"],
                "node_mask": heap_info["node_mask"],
                "source_file": heap_info["source_file"],
                "descriptor_size_increment": None,
            },
            "descriptor_tables": {
                "uav_table": {
                    "root_param": 0,
                    "base": dispatch_info["table0_base"],
                    "count": 12,
                    "range_type": "UAV",
                    "heap": dispatch_info["heap"],
                    "window": window["uav_table"],
                },
                "srv_table": {
                    "root_param": 1,
                    "base": dispatch_info["table1_base"],
                    "count": 18,
                    "range_type": "SRV",
                    "heap": dispatch_info["heap"],
                    "window": window["srv_table"],
                },
            },
            "cbvs": {
                "b1": {
                    "root_param": 2,
                    "register": "b1",
                    "space": 0,
                    "resource": cbv_b1["resource"],
                    "gpu_va_offset": cbv_b1["offset"],
                    "raw": cbv_b1["raw"],
                    "source_line": cbv_b1["source_line"],
                },
                "b0": {
                    "root_param": 3,
                    "register": "b0",
                    "space": 0,
                    "resource": cbv_b0["resource"],
                    "gpu_va_offset": cbv_b0["offset"],
                    "raw": cbv_b0["raw"],
                    "source_line": cbv_b0["source_line"],
                },
            },
            "barriers": {
                "pre": dispatch_info["pre_barrier"],
                "post": dispatch_info["post_barrier"],
            },
            "resources": resources_info,
            "resource_chunks": chunks_sorted,
        },
        "notes": {
            "method": "Static parse of PIX Export-to-C++ text; no C++ compilation, no decompression, no payload copy. Offsets are sequential XPRESS stream offsets for Windows XPRESS decompression at runtime.",
            "decoded_byte_counts_are_target_uncompressed_sizes": True,
        },
    }
    return manifest

def main():
    parser = argparse.ArgumentParser(description="Extract PRE replay manifests from PIX Export-to-C++ captures")
    parser.add_argument("captures", nargs="+", help="capture root directories")
    parser.add_argument("--out", "-o", "--output", "--output-dir", "--output_directory", dest="out", required=True, help="output directory")
    args = parser.parse_args()
    out_dir = args.out
    if not out_dir:
        fail("output directory required (--out)")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # repo root detection: assume analysis/ is sibling to cp_captures and bench
    # Find repo root by walking up from this script
    script_path = Path(__file__).resolve()
    repo_root = script_path
    for parent in script_path.parents:
        if (parent / "cp_captures").exists() or (parent / "bench").exists():
            repo_root = parent
            break
    else:
        repo_root = Path.cwd()
    for cap_str in args.captures:
        cap = Path(cap_str)
        if not cap.is_absolute():
            # try relative to cwd and repo_root
            if not cap.exists():
                # try relative to repo_root
                cap_alt = repo_root / cap_str
                if cap_alt.exists():
                    cap = cap_alt
        if not cap.exists():
            try:
                from capture_paths import require_path
                require_path(cap, "capture root")
            except ImportError:
                pass
            except FileNotFoundError as e:
                fail(str(e))
            fail(f"capture root does not exist: {cap_str}")
        manifest = extract_manifest(cap, repo_root)
        # Derive output filename: capture name with dots removed, prefixed original_ if needed
        base = Path(cap_str).name if Path(cap_str).name else Path(cap).name
        # sanitize: remove dots
        stem = base.replace(".", "")
        # prefix original_ if not already
        if not stem.startswith("original_"):
            # if numeric start (4) -> prefix
            # For 4.0.2_balanced -> 402_balanced -> original_402_balanced
            # For already original_* keep
            stem = "original_" + stem
        filename = stem + ".json"
        # Also support case where capture is named like 4.0.2_balanced but we want original_402_...
        # Ensure filename matches expected mapping for the three captures
        # Normalize: if base is "4.0.2_balanced", stem as above yields "original_402_balanced" correct
        # Write
        out_file = out_path / filename
        # deterministic formatting
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"Wrote {out_file} from {cap} PRE {manifest['pre_pass']['pso']['id']} dispatch {manifest['pre_pass']['dispatch']['literal']}")

if __name__ == "__main__":
    main()
