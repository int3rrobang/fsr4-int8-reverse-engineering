#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Self-contained CC0 3D synthetic dataset generator for FSR 4.1.2 Lite training.

Uses headless Blender Cycles (`bpy`, GPU OptiX/CUDA on Colab or CPU locally) to
render 100% domain-exact multi-frame training clips:
  - True linear HDR color (unclipped Poly Haven CC0 HDRIs + specular lights)
  - True subpixel camera jitter (`cam.shift_x/y`) on low-res aliased input
  - Crisp denoised high-res ground truth (`512x512` default)
  - Exact per-pixel inverted depth + Cycles `Vector` pass backward motion vectors
    (covers BOTH camera motion and independently moving foreground occluders!)
  - Automatic Poly Haven CC0 asset fetcher (HDRIs, PBR textures, 3D glTF models)
    plus procedural thin-geometry stress elements (fences, slats, checkerboards)
    so every clip exercises moire, specular HDR, and sharp disocclusions.

Output layout (directly consumed by `datasets.py` `RenderedClipDataset`):
  <out>/manifest.json
  <out>/clip_0000/meta.json
  <out>/clip_0000/f00.npz   (lr_color f16, lr_depth f32, lr_mv f16, gt_color f16, jitter f32)
  ...

Usage:
  # Local quick 1-clip CPU smoke test (zero downloads):
  PYTHONPATH=downloads/bpy_pkg python training/render_dataset.py \\
      --out D:/fsr_work/synth_smoke --clips 1 --frames 4 --gt-res 256 --device CPU --no-download

  # Colab GPU full dataset (~100 diverse CC0 clips in ~8-12 min on T4/L4):
  pip install bpy
  python training/render_dataset.py --out /content/data/fsr4_cc0 \\
      --clips 100 --frames 8 --gt-res 512 --device GPU --assets-dir /content/cc0_assets
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

POLYHAVEN_API = "https://api.polyhaven.com"
USER_AGENT = "fsr4-lite-dataset-gen/1.0 (CC0 research training generator)"
_REPORTED_BACKENDS: set = set()

# Curated diverse CC0 Poly Haven asset IDs (fallback to dynamic API listing if any ID changes)
DEFAULT_HDRIS = [
    "kloofendal_48d_partly_cloudy_puresky",
    "studio_small_09",
    "shanghai_bund",
    "autumn_forest_04",
    "industrial_workshop_foundry",
    "venice_sunset",
    "dikhololo_night",
    "brown_photostudio_02",
]
DEFAULT_MODELS = [
    "armchair_01",
    "wooden_crate_01",
    "potted_plant_04",
    "street_lamp_01",
    "antique_ceramic_vase_01",
    "metal_tool_chest",
    "wooden_stool_02",
    "brass_vase_03",
]


def halton(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def _http_get_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_download(url: str, dst: Path, timeout: int = 60) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as r, tmp.open("wb") as out:
        shutil.copyfileobj(r, out)
    tmp.replace(dst)
    return dst


def _list_polyhaven_asset_ids(asset_type: str) -> List[str]:
    """Query the Poly Haven catalog for all CC0 asset IDs of a given type."""
    try:
        data = _http_get_json(f"{POLYHAVEN_API}/assets?t={asset_type}", timeout=45)
    except Exception as e:
        print(f"  [warn] Poly Haven catalog query failed for {asset_type}: {e}")
        return []
    return sorted(data.keys()) if isinstance(data, dict) else []


def _topup_catalog(defaults: List[str], asset_type: str, limit: int, rng: random.Random) -> List[str]:
    """Return `defaults` first, topped up with a seeded shuffle of the full catalog."""
    ids = list(defaults)
    if limit <= len(ids):
        return ids[:limit] if limit > 0 else []
    catalog = _list_polyhaven_asset_ids(asset_type)
    rng.shuffle(catalog)
    for aid in catalog:
        if aid not in ids:
            ids.append(aid)
        if len(ids) >= limit:
            break
    return ids


def fetch_polyhaven_assets(
    assets_dir: Path,
    max_hdris: int = 8,
    max_models: int = 8,
    seed: int = 2026,
) -> dict:
    """Download CC0 HDRIs (1k EXR) and 3D glTF models (1k textures) from Poly Haven API.

    Curated defaults come first; if more assets are requested the full Poly Haven
    catalog is queried and seeded-shuffled to top up diversity. Failed downloads
    are skipped gracefully.
    """
    hdris_dir = assets_dir / "hdris"
    models_dir = assets_dir / "models"
    hdris_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    downloaded_hdris: List[Path] = []
    downloaded_models: List[Path] = []
    rng = random.Random(seed)

    # 1. HDRIs (1k EXR, ~1.5 MB each, true unclipped HDR)
    hdri_ids = _topup_catalog(DEFAULT_HDRIS, "hdris", max_hdris, rng)
    for hid in hdri_ids:
        if len(downloaded_hdris) >= max_hdris:
            break
        cached = next((hdris_dir / f"{hid}{ext}" for ext in (".exr", ".hdr")
                       if (hdris_dir / f"{hid}{ext}").is_file() and (hdris_dir / f"{hid}{ext}").stat().st_size > 0), None)
        if cached is not None:
            downloaded_hdris.append(cached)
            continue
        try:
            meta = _http_get_json(f"{POLYHAVEN_API}/files/{hid}")
            hdri_blk = meta.get("hdri", {})
            res_blk = hdri_blk.get("1k") or hdri_blk.get("2k")
            if not res_blk:
                continue
            fmt = res_blk.get("exr") or res_blk.get("hdr")
            if not fmt or "url" not in fmt:
                continue
            ext = ".exr" if "exr" in res_blk else ".hdr"
            dst = hdris_dir / f"{hid}{ext}"
            _http_download(fmt["url"], dst)
            downloaded_hdris.append(dst)
            print(f"  [cc0 hdri]  {hid} -> {dst.name}")
        except Exception as e:
            print(f"  [warn] hdri {hid} skipped: {e}")

    # 2. Models (glTF + external bins/textures, 1k)
    model_ids = _topup_catalog(DEFAULT_MODELS, "models", max_models, rng)
    for mid in model_ids:
        if len(downloaded_models) >= max_models:
            break
        mdir = models_dir / mid
        main_gltf = mdir / f"{mid}.gltf"
        if main_gltf.is_file() and main_gltf.stat().st_size > 0:
            downloaded_models.append(main_gltf)
            continue
        try:
            meta = _http_get_json(f"{POLYHAVEN_API}/files/{mid}")
            gltf_blk = meta.get("gltf", {})
            res_blk = gltf_blk.get("1k") or gltf_blk.get("2k")
            if not res_blk or "gltf" not in res_blk:
                continue
            entry = res_blk["gltf"]
            _http_download(entry["url"], main_gltf)
            for rel, info in entry.get("include", {}).items():
                _http_download(info["url"], mdir / rel)
            downloaded_models.append(main_gltf)
            print(f"  [cc0 model] {mid} -> {main_gltf.name}")
        except Exception as e:
            print(f"  [warn] model {mid} skipped: {e}")

    return {"hdris": downloaded_hdris, "models": downloaded_models}


def configure_cycles(scene, device: str, res_x: int, res_y: int, samples: int,
                     denoise: bool, pixel_filter: str, filter_width: float) -> None:
    import bpy
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    if device.upper() == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        chosen = None
        for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == backend]
                if gpus:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    chosen = backend
                    break
            except Exception:
                continue
        if chosen:
            cy.device = "GPU"
            if chosen not in _REPORTED_BACKENDS:
                _REPORTED_BACKENDS.add(chosen)
                names = [d.name for d in prefs.devices if d.type == chosen and d.use]
                print(f"[cycles] GPU backend={chosen} devices={names}", flush=True)
        else:
            print("[warn] No Cycles GPU backend found; falling back to CPU")
            cy.device = "CPU"
    else:
        cy.device = "CPU"

    cy.samples = samples
    cy.use_adaptive_sampling = False
    cy.use_denoising = denoise
    if denoise:
        try:
            cy.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
        if hasattr(cy, "denoising_use_gpu"):
            try:
                cy.denoising_use_gpu = (cy.device == "GPU")
            except Exception:
                pass
    cy.max_bounces = 4
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 2
    cy.transmission_bounces = 2
    cy.transparent_max_bounces = 4
    cy.volume_bounces = 0
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 12.0
    cy.pixel_filter_type = pixel_filter
    cy.filter_width = filter_width

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.use_motion_blur = False  # REQUIRED so Cycles Vector pass is populated
    scene.render.use_persistent_data = True  # reuse BVH across GT/LR passes & frames
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.display_settings.display_device = "sRGB"


def _make_pbr_material(name: str, rng: random.Random, pattern: str = "checker"):
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = rng.uniform(0.08, 0.85)
    bsdf.inputs["Metallic"].default_value = rng.uniform(0.0, 0.9) if rng.random() < 0.35 else 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (rng.uniform(2.0, 14.0), rng.uniform(2.0, 14.0), rng.uniform(2.0, 14.0))
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    c1 = (rng.uniform(0.03, 0.85), rng.uniform(0.03, 0.85), rng.uniform(0.03, 0.85), 1.0)
    c2 = (rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95), 1.0)
    if pattern == "plaster":
        # Clean matte architectural plaster/stucco: solid base color with very
        # low-contrast, low-frequency shading variation (<= 6%), no micro-grain.
        base = (rng.uniform(0.22, 0.85), rng.uniform(0.22, 0.85), rng.uniform(0.22, 0.85), 1.0)
        bsdf.inputs["Roughness"].default_value = rng.uniform(0.68, 0.95)
        bsdf.inputs["Metallic"].default_value = 0.0
        mp.inputs["Scale"].default_value = (rng.uniform(1.5, 4.0), rng.uniform(1.5, 4.0), rng.uniform(1.5, 4.0))
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = rng.uniform(1.5, 4.0)
        tex.inputs["Detail"].default_value = 1.0
        tex.inputs["Roughness"].default_value = 0.35
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        contrast = rng.uniform(0.02, 0.06)
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.25
        mr.inputs["From Max"].default_value = 0.75
        mr.inputs["To Min"].default_value = 0.5 - contrast
        mr.inputs["To Max"].default_value = 0.5 + contrast
        nt.links.new(tex.outputs["Fac"], mr.inputs["Value"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = (base[0] * 0.94, base[1] * 0.94, base[2] * 0.94, 1.0)
        mix.inputs["B"].default_value = (min(1.0, base[0] * 1.06), min(1.0, base[1] * 1.06), min(1.0, base[2] * 1.06), 1.0)
        nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    elif pattern == "smooth":
        # Clean painted wall / concrete / satin surface: uniform base color.
        base = (rng.uniform(0.15, 0.88), rng.uniform(0.15, 0.88), rng.uniform(0.15, 0.88), 1.0)
        bsdf.inputs["Base Color"].default_value = base
        bsdf.inputs["Roughness"].default_value = rng.uniform(0.20, 0.85)
        if rng.random() < 0.30:
            bsdf.inputs["Metallic"].default_value = 0.0
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = rng.uniform(0.2, 0.8)
                bsdf.inputs["Coat Roughness"].default_value = rng.uniform(0.03, 0.20)
        elif rng.random() < 0.25:
            bsdf.inputs["Metallic"].default_value = rng.uniform(0.5, 0.95)
        else:
            bsdf.inputs["Metallic"].default_value = 0.0
    elif pattern == "checker":
        tex = nt.nodes.new("ShaderNodeTexChecker")
        tex.inputs["Scale"].default_value = rng.uniform(4.0, 20.0)
        tex.inputs["Color1"].default_value = c1
        tex.inputs["Color2"].default_value = c2
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    elif pattern == "brick":
        tex = nt.nodes.new("ShaderNodeTexBrick")
        tex.inputs["Scale"].default_value = rng.uniform(3.0, 12.0)
        tex.inputs["Color1"].default_value = c1
        tex.inputs["Color2"].default_value = c2
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    elif pattern == "wave":
        tex = nt.nodes.new("ShaderNodeTexWave")
        tex.inputs["Scale"].default_value = rng.uniform(6.0, 24.0)
        tex.inputs["Distortion"].default_value = rng.uniform(0.0, 4.0)
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = c1
        mix.inputs["B"].default_value = c2
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Fac"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = rng.uniform(4.0, 18.0)
        tex.inputs["Detail"].default_value = 8.0
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = c1
        mix.inputs["B"].default_value = c2
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Fac"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    # Occasional HDR emissive strips/accents to exercise highlights > 2.0
    if rng.random() < 0.15:
        bsdf.inputs["Emission Color"].default_value = (rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0), 1.0)
        bsdf.inputs["Emission Strength"].default_value = rng.uniform(1.5, 8.0)
    return mat


def _setup_world(scene, hdri_path: Optional[Path], rng: random.Random) -> None:
    import bpy
    w = bpy.data.worlds.new("ClipWorld")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = rng.uniform(0.6, 2.2)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    if hdri_path and hdri_path.is_file():
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri_path), check_existing=True)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, rng.uniform(0.0, math.tau))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        for st in ("MULTIPLE_SCATTERING", "NISHITA", "HOSEK_WILKIE"):
            try:
                sky.sky_type = st
                break
            except TypeError:
                continue
        if hasattr(sky, "sun_elevation"):
            sky.sun_elevation = math.radians(rng.uniform(8.0, 65.0))
        if hasattr(sky, "sun_rotation"):
            sky.sun_rotation = rng.uniform(0.0, math.tau)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])


def _build_clip_scene(
    rng: random.Random,
    hdris: List[Path],
    models: List[Path],
    nframes: int,
    tmp_dir: Path,
) -> Tuple[object, object, float, float]:
    """Construct a rich 3D stage with thin geometry, CC0 models, and animated movers."""
    import bpy
    import mathutils

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = nframes

    hdri = rng.choice(hdris) if hdris else None
    _setup_world(scene, hdri, rng)

    # Strong directional sun + 2 HDR specular point lights
    sun_d = bpy.data.lights.new("Sun", "SUN")
    sun_d.energy = rng.uniform(2.0, 8.0)
    sun_d.angle = math.radians(rng.uniform(0.5, 3.0))
    sun_o = bpy.data.objects.new("Sun", sun_d)
    scene.collection.objects.link(sun_o)
    sun_o.rotation_euler = (math.radians(rng.uniform(15, 70)), 0.0, rng.uniform(0, math.tau))

    for li in range(2):
        pt_d = bpy.data.lights.new(f"SpecPt{li}", "POINT")
        pt_d.energy = rng.uniform(80.0, 500.0)
        pt_d.color = (rng.uniform(0.7, 1.0), rng.uniform(0.7, 1.0), rng.uniform(0.7, 1.0))
        pt_o = bpy.data.objects.new(f"SpecPt{li}", pt_d)
        scene.collection.objects.link(pt_o)
        pt_o.location = (rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(2.0, 6.0))

    # ~43% smooth/matte architectural surfaces (plaster/smooth) + ~57% textured
    patterns = ("plaster", "smooth", "plaster", "checker", "brick", "wave", "noise")

    # Ground plane + backdrop walls (encloses depth so sky isn't 80% of the frame)
    bpy.ops.mesh.primitive_plane_add(size=30.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.data.materials.append(_make_pbr_material("GroundMat", rng, rng.choice(patterns)))

    for wi, (loc, rot) in enumerate([
        ((0.0, 12.0, 6.0), (math.pi / 2, 0.0, 0.0)),
        ((-12.0, 0.0, 6.0), (math.pi / 2, 0.0, math.pi / 2)),
        ((12.0, 0.0, 6.0), (math.pi / 2, 0.0, -math.pi / 2)),
    ]):
        bpy.ops.mesh.primitive_plane_add(size=24.0, location=loc, rotation=rot)
        wall = bpy.context.active_object
        wall.data.materials.append(_make_pbr_material(f"WallMat{wi}", rng, rng.choice(patterns)))

    # Thin-geometry fence / louver grate (explicit moire & subpixel aliasing stress!)
    # Present in ~70% of clips; the rest emphasize clean architectural walls/edges + movers.
    if rng.random() < 0.70:
        fence_mat = _make_pbr_material("FenceMat", rng, "wave")
        fence_y = rng.uniform(2.5, 6.5)
        n_bars = rng.randint(14, 24)
        spacing = rng.uniform(0.14, 0.28)
        for bi in range(n_bars):
            bx = (bi - n_bars * 0.5) * spacing
            bpy.ops.mesh.primitive_cube_add(
                size=1.0,
                location=(bx, fence_y, 1.6),
                scale=(0.025, 0.025, 3.2),
            )
            bar = bpy.context.active_object
            bar.data.materials.append(fence_mat)
        # Horizontal cross wires
        for zi in (0.6, 1.4, 2.2):
            bpy.ops.mesh.primitive_cube_add(
                size=1.0,
                location=(0.0, fence_y, zi),
                scale=(n_bars * spacing, 0.02, 0.02),
            )
            bpy.context.active_object.data.materials.append(fence_mat)
    else:
        # Clean architectural trim (pilasters + lintel) for crisp edge diversity
        trim_mat = _make_pbr_material("TrimMat", rng, "smooth" if rng.random() < 0.5 else "plaster")
        for px in (-6.0, -2.0, 2.0, 6.0):
            bpy.ops.mesh.primitive_cube_add(
                size=1.0,
                location=(px, 11.65, 3.0),
                scale=(0.35, 0.3, 6.0),
            )
            bpy.context.active_object.data.materials.append(trim_mat)
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(0.0, 11.55, 5.8),
            scale=(13.0, 0.4, 0.35),
        )
        bpy.context.active_object.data.materials.append(trim_mat)

    # Static architectural pillars / crates / CC0 glTF models
    for si in range(rng.randint(8, 14)):
        x = rng.uniform(-7.0, 7.0)
        y = rng.uniform(-1.0, 9.0)
        if models and rng.random() < 0.55:
            mp = rng.choice(models)
            before = set(bpy.data.objects)
            try:
                bpy.ops.import_scene.gltf(filepath=str(mp))
                new_objs = [o for o in bpy.data.objects if o not in before]
                roots = [o for o in new_objs if o.parent is None]
                sc = rng.uniform(0.7, 1.8)
                yaw = rng.uniform(0, math.tau)
                for r in roots:
                    r.location = (x, y, 0.0)
                    r.rotation_euler = (0.0, 0.0, yaw)
                    r.scale = (sc, sc, sc)
                continue
            except Exception:
                pass
        shape = rng.choice(("cube", "cyl", "ico", "torus"))
        z = rng.uniform(0.4, 2.5)
        if shape == "cube":
            bpy.ops.mesh.primitive_cube_add(size=rng.uniform(0.4, 1.6), location=(x, y, z))
        elif shape == "cyl":
            bpy.ops.mesh.primitive_cylinder_add(radius=rng.uniform(0.18, 0.6), depth=rng.uniform(1.0, 4.0), location=(x, y, z))
        elif shape == "ico":
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=rng.uniform(0.3, 0.9), location=(x, y, z))
        else:
            bpy.ops.mesh.primitive_torus_add(major_radius=rng.uniform(0.4, 0.9), minor_radius=rng.uniform(0.08, 0.2), location=(x, y, z))
        obj = bpy.context.active_object
        obj.rotation_euler = (rng.uniform(0, math.tau), rng.uniform(0, math.tau), rng.uniform(0, math.tau))
        obj.data.materials.append(_make_pbr_material(f"StaticMat{si}", rng, rng.choice(patterns)))

    # Independently animated foreground occluders (sharp disocclusions + distinct object MVs!)
    for mi in range(rng.randint(2, 4)):
        x0 = rng.uniform(-2.5, 2.5)
        y0 = rng.uniform(-1.5, 2.5)
        z0 = rng.uniform(0.8, 2.4)
        vx = rng.uniform(-0.35, 0.35)
        vy = rng.uniform(-0.15, 0.15)
        vz = rng.uniform(-0.08, 0.08)
        vrz = rng.uniform(-0.2, 0.2)
        if mi % 2 == 0:
            bpy.ops.mesh.primitive_cylinder_add(radius=rng.uniform(0.15, 0.35), depth=rng.uniform(1.2, 2.5), location=(x0, y0, z0))
        else:
            bpy.ops.mesh.primitive_cube_add(size=rng.uniform(0.35, 0.8), location=(x0, y0, z0))
        mobj = bpy.context.active_object
        mobj.data.materials.append(_make_pbr_material(f"MoverMat{mi}", rng, rng.choice(patterns)))
        for f in range(1, nframes + 1):
            t = f - 1
            mobj.location = (x0 + vx * t, y0 + vy * t, z0 + vz * t)
            mobj.rotation_euler = (0.0, 0.0, vrz * t)
            mobj.keyframe_insert(data_path="location", frame=f)
            mobj.keyframe_insert(data_path="rotation_euler", frame=f)
        # Ensure linear interpolation so velocity is smooth & clean
        if mobj.animation_data and mobj.animation_data.action:
            for fc in getattr(mobj.animation_data.action, "fcurves", []):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    # Camera + animated motion profile (subpixel drift / medium pan / fast pan / dolly)
    near, far = 0.1, 60.0
    cam_d = bpy.data.cameras.new("ClipCam")
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = 36.0
    cam_d.angle_x = math.radians(rng.uniform(48.0, 72.0))
    cam_d.clip_start = near
    cam_d.clip_end = 200.0
    cam = bpy.data.objects.new("ClipCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    motion_tier = rng.choice(("drift", "medium", "fast", "dolly"))
    p0 = mathutils.Vector((rng.uniform(-2.5, 2.5), rng.uniform(-5.5, -3.0), rng.uniform(1.1, 2.6)))
    t0 = mathutils.Vector((rng.uniform(-1.5, 1.5), rng.uniform(2.0, 6.0), rng.uniform(1.0, 2.2)))
    if motion_tier == "drift":
        dp = mathutils.Vector((rng.uniform(-0.008, 0.008), rng.uniform(-0.008, 0.008), rng.uniform(-0.003, 0.003)))
        dt = mathutils.Vector((rng.uniform(-0.01, 0.01), 0.0, rng.uniform(-0.005, 0.005)))
    elif motion_tier == "medium":
        dp = mathutils.Vector((rng.uniform(-0.08, 0.08), rng.uniform(-0.05, 0.05), rng.uniform(-0.02, 0.02)))
        dt = mathutils.Vector((rng.uniform(-0.12, 0.12), 0.0, rng.uniform(-0.04, 0.04)))
    elif motion_tier == "fast":
        dp = mathutils.Vector((rng.uniform(-0.22, 0.22), rng.uniform(-0.1, 0.1), rng.uniform(-0.04, 0.04)))
        dt = mathutils.Vector((rng.uniform(-0.35, 0.35), 0.0, rng.uniform(-0.1, 0.1)))
    else:
        dp = mathutils.Vector((rng.uniform(-0.05, 0.05), rng.uniform(0.08, 0.25), rng.uniform(-0.02, 0.02)))
        dt = mathutils.Vector((rng.uniform(-0.08, 0.08), 0.0, rng.uniform(-0.03, 0.03)))

    up_w = mathutils.Vector((0.0, 0.0, 1.0))
    for f in range(1, nframes + 1):
        k = f - 1
        pos = p0 + dp * k
        tgt = t0 + dt * k
        fwd = (tgt - pos).normalized()
        right = fwd.cross(up_w).normalized()
        up = right.cross(fwd).normalized()
        rot_m = mathutils.Matrix((
            (right.x, up.x, -fwd.x, pos.x),
            (right.y, up.y, -fwd.y, pos.y),
            (right.z, up.z, -fwd.z, pos.z),
            (0.0, 0.0, 0.0, 1.0),
        ))
        cam.matrix_world = rot_m
        cam.keyframe_insert(data_path="location", frame=f)
        cam.keyframe_insert(data_path="rotation_euler", frame=f)

    # Compositor File Output (Blender 5.x node-group API): Combined, Depth, Vector
    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_vector = True

    ct = bpy.data.node_groups.new("ClipComp", "CompositorNodeTree")
    scene.compositing_node_group = ct
    rl = ct.nodes.new("CompositorNodeRLayers")
    rl.scene = scene
    fo = ct.nodes.new("CompositorNodeOutputFile")
    fo.name = "File Output"
    fo.directory = str(tmp_dir)
    fo.file_name = "out_"
    fo.format.media_type = "IMAGE"
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.format.color_mode = "RGBA"
    fo.format.exr_codec = "ZIP"
    fo.file_output_items.new("RGBA", "color")
    fo.file_output_items.new("FLOAT", "depth")
    fo.file_output_items.new("RGBA", "vector")
    ct.links.new(rl.outputs["Image"], fo.inputs[0])
    ct.links.new(rl.outputs["Depth"], fo.inputs[1])
    ct.links.new(rl.outputs["Vector"], fo.inputs[2])

    return scene, cam, near, far


def _load_exr(path: Path) -> np.ndarray:
    import bpy
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape(h, w, 4)[::-1].copy()  # top-down


def _render_pass(scene, tmp_dir: Path, tag: str, frame_1based: int, want_aux: bool) -> dict:
    import bpy
    scene.frame_set(frame_1based)
    fo = scene.compositing_node_group.nodes["File Output"]
    fo.file_name = f"{tag}_"
    bpy.ops.render.render(write_still=False)

    out = {}
    names = ("color", "depth", "vector") if want_aux else ("color",)
    for n in ("color", "depth", "vector"):
        p = tmp_dir / f"{tag}_{n}.exr"
        if n in names:
            if not p.is_file():
                # Blender may append frame number depending on node version
                cands = sorted(tmp_dir.glob(f"{tag}_{n}*.exr"))
                if not cands:
                    raise RuntimeError(f"Missing EXR pass {n} under {tmp_dir}")
                p = cands[-1]
            out[n] = _load_exr(p)
        if p.is_file():
            p.unlink()
        for leftover in tmp_dir.glob(f"{tag}_{n}*.exr"):
            leftover.unlink(missing_ok=True)
    return out


def render_clip(
    clip_idx: int,
    out_dir: Path,
    hdris: List[Path],
    models: List[Path],
    nframes: int,
    gt_res: int,
    ratio: float,
    gt_samples: int,
    lr_samples: int,
    device: str,
    seed: int,
) -> dict:
    rng = random.Random(seed + clip_idx * 1009)
    lr_res = max(64, int(round(gt_res / ratio)) // 2 * 2)
    clip_dir = out_dir / f"clip_{clip_idx:04d}"
    clip_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"fsr4_bpy_{clip_idx}_"))

    try:
        scene, cam, near, far = _build_clip_scene(rng, hdris, models, nframes, tmp_dir)
        j_phase = rng.randint(0, 15)

        # Normalize exposure per clip so p98 luminance lands in [0.8, 3.5] (mix SDR & strong HDR!)
        target_p98 = rng.uniform(0.85, 3.5)
        exp_scale: Optional[float] = None
        frames_meta = []

        for fi in range(nframes):
            f1 = fi + 1
            jidx = ((j_phase + fi) % 16) + 1
            jx = -(halton(jidx, 2) - 0.5)
            jy = -(halton(jidx, 3) - 0.5)

            # 1. High-res unjittered GT (denoised linear HDR)
            cam.data.shift_x = 0.0
            cam.data.shift_y = 0.0
            configure_cycles(scene, device, gt_res, gt_res, gt_samples,
                             denoise=True, pixel_filter="BLACKMAN_HARRIS", filter_width=1.5)
            gt_res_d = _render_pass(scene, tmp_dir, f"gt{fi:02d}", f1, want_aux=False)
            gt_rgb = np.clip(gt_res_d["color"][..., :3], 0.0, 60000.0)

            if exp_scale is None:
                lum = 0.2126 * gt_rgb[..., 0] + 0.7152 * gt_rgb[..., 1] + 0.0722 * gt_rgb[..., 2]
                p98 = float(np.percentile(lum, 98.0))
                exp_scale = target_p98 / max(p98, 1e-3)
            gt_rgb = (gt_rgb * exp_scale).astype(np.float32)

            # 2. Low-res jittered aliased input + exact depth + Vector pass MV
            # Blender camera shift moves the image plane: positive shift_x shifts
            # scene LEFT -> pixel ix samples at +shift_x*w_lr. In FSR4, LR pixel ix
            # maps to (ix - jitter_x) in unjittered LR coordinates, so shift_x = -jx / w_lr
            # and shift_y = +jy / h_lr (Blender Y-up vs screen Y-down).
            cam.data.shift_x = -jx / float(lr_res)
            cam.data.shift_y = +jy / float(lr_res)
            configure_cycles(scene, device, lr_res, lr_res, lr_samples,
                             denoise=False, pixel_filter="BOX", filter_width=1.0)
            lr_res_d = _render_pass(scene, tmp_dir, f"lr{fi:02d}", f1, want_aux=True)
            lr_rgb = np.clip(lr_res_d["color"][..., :3] * exp_scale, 0.0, 60000.0).astype(np.float32)

            # Inverted linear depth in [0, 1] (1 = near, 0 = far/sky)
            z = lr_res_d["depth"][..., 0]
            valid_z = np.isfinite(z) & (z < 1e6) & (z > 0.0)
            inv_depth = np.where(valid_z, np.clip(1.0 - (z - near) / (far - near), 0.0, 1.0), 0.0).astype(np.float32)

            # Cycles Vector pass (empirically verified in Blender 5.x):
            #   R = prev_x - curr_x,  G = prev_y_up - curr_y_up = -(prev_y_down - curr_y_down)
            # (and automatically excludes cam.data.shift_x/y -> unjittered MVs!).
            # So in FSR4 top-down UV units (prev_uv - curr_uv, v down):
            #   mv_u = +vec.x / lr_res,  mv_v = -vec.y / lr_res.
            if fi == 0:
                mv_uv = np.zeros((lr_res, lr_res, 2), dtype=np.float32)
            else:
                vec = np.nan_to_num(lr_res_d["vector"][..., :2], nan=0.0, posinf=0.0, neginf=0.0)
                mv_u = +vec[..., 0] / float(lr_res)
                mv_v = -vec[..., 1] / float(lr_res)
                mv_uv = np.stack([mv_u, mv_v], axis=-1).astype(np.float32)
                mv_uv = np.where(valid_z[..., None], mv_uv, 0.0)

            np.savez_compressed(
                clip_dir / f"f{fi:02d}.npz",
                lr_color=lr_rgb.astype(np.float16),
                lr_depth=inv_depth.astype(np.float32),
                lr_mv=mv_uv.astype(np.float16),
                gt_color=gt_rgb.astype(np.float16),
                jitter=np.array([jx, jy], dtype=np.float32),
            )
            frames_meta.append({"frame": fi, "jitter": [jx, jy], "mv_abs_mean": float(np.abs(mv_uv).mean())})

        meta = {
            "clip": clip_idx,
            "dir": clip_dir.name,
            "frames": nframes,
            "gt_hw": [gt_res, gt_res],
            "lr_hw": [lr_res, lr_res],
            "ratio": round(float(gt_res) / float(lr_res), 4),
            "exp_scale": float(exp_scale or 1.0),
            "frames_meta": frames_meta,
        }
        meta_tmp = clip_dir / f"meta.json.{os.getpid()}.tmp"
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(meta_tmp, clip_dir / "meta.json")
        return meta
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _clip_complete(clip_dir: Path) -> Optional[dict]:
    """Return clip meta if meta.json and all frame npz files exist and are non-empty."""
    meta_p = clip_dir / "meta.json"
    if not meta_p.is_file():
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        nframes = int(meta.get("frames", 0))
        if nframes <= 0:
            return None
        for fi in range(nframes):
            fp = clip_dir / f"f{fi:02d}.npz"
            if not fp.is_file() or fp.stat().st_size <= 0:
                return None
        return meta
    except Exception:
        return None


def _write_manifest(out_dir: Path) -> List[dict]:
    """Rebuild manifest.json from all completed clip_*/meta.json dirs (atomic replace)."""
    clips_meta: List[dict] = []
    for meta_p in sorted(out_dir.glob("clip_*/meta.json")):
        try:
            clips_meta.append(json.loads(meta_p.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"  [warn] unreadable {meta_p}: {e}")
    clips_meta.sort(key=lambda m: int(m.get("clip", 0)))
    manifest = {
        "schema": "fsr4_lite_rendered_dataset_v1",
        "license": "CC0-1.0 / MIT (procedural + Poly Haven CC0 assets)",
        "clips": clips_meta,
    }
    tmp = out_dir / f"manifest.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, out_dir / "manifest.json")
    return clips_meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Render CC0 multi-scene linear-HDR training clips for FSR 4.1.2 Lite.")
    ap.add_argument("--out", type=Path, required=True, help="Output dataset directory")
    ap.add_argument("--assets-dir", type=Path, default=Path("cc0_assets"), help="Cache dir for Poly Haven CC0 assets")
    ap.add_argument("--clips", type=int, default=64, help="Number of clips to render")
    ap.add_argument("--start-clip", type=int, default=0, help="First global clip index (for sharded runs)")
    ap.add_argument("--frames", type=int, default=8, help="Frames per clip")
    ap.add_argument("--gt-res", type=int, default=512, help="Square GT resolution (multiple of 16)")
    ap.add_argument("--ratios", default="1.5,1.7,2.0,2.5,3.0", help="Comma-separated upscale ratios sampled across clips")
    ap.add_argument("--gt-samples", type=int, default=24, help="Cycles spp for denoised GT")
    ap.add_argument("--lr-samples", type=int, default=12, help="Cycles spp for aliased jittered LR")
    ap.add_argument("--max-hdris", type=int, default=16, help="Max CC0 Poly Haven HDRIs to fetch")
    ap.add_argument("--max-models", type=int, default=16, help="Max CC0 Poly Haven glTF models to fetch")
    ap.add_argument("--resume", action="store_true", help="Skip clips whose meta.json and all fNN.npz already exist")
    ap.add_argument("--device", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--no-download", action="store_true", help="Skip Poly Haven downloads (use procedural Nishita sky + meshes)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    hdris: List[Path] = []
    models: List[Path] = []
    if not args.no_download:
        print(f"Fetching CC0 Poly Haven assets -> {args.assets_dir}", flush=True)
        fetched = fetch_polyhaven_assets(args.assets_dir, args.max_hdris, args.max_models, seed=args.seed)
        hdris, models = fetched["hdris"], fetched["models"]
        print(f"  assets ready: {len(hdris)} HDRIs, {len(models)} models", flush=True)
    elif args.assets_dir.is_dir():
        hdris = sorted((args.assets_dir / "hdris").glob("*.*")) if (args.assets_dir / "hdris").is_dir() else []
        models = sorted((args.assets_dir / "models").glob("*/*.gltf")) if (args.assets_dir / "models").is_dir() else []

    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]
    clips_meta = []
    t0 = time.time()
    last_idx = args.start_clip + args.clips
    for ci in range(args.start_clip, last_idx):
        ratio = ratios[ci % len(ratios)]
        tc = time.time()
        clip_dir = args.out / f"clip_{ci:04d}"
        m = _clip_complete(clip_dir) if args.resume else None
        if m is not None:
            print(f"[clip {ci + 1:3d}/{last_idx}] resume: skipping complete {clip_dir.name}", flush=True)
        else:
            m = render_clip(
                ci, args.out, hdris, models,
                nframes=args.frames, gt_res=args.gt_res, ratio=ratio,
                gt_samples=args.gt_samples, lr_samples=args.lr_samples,
                device=args.device, seed=args.seed,
            )
            print(f"[clip {ci + 1:3d}/{last_idx}] ratio={m['ratio']:.2f} ({m['lr_hw'][0]}->{m['gt_hw'][0]}) "
                  f"took {time.time() - tc:.1f}s (total {time.time() - t0:.1f}s)", flush=True)
        clips_meta = _write_manifest(args.out)

    clips_meta = _write_manifest(args.out)
    print(f"Dataset ready: {len(clips_meta)} clips -> {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
