# FSR 4.1.2 Lite Training & Distillation Pipeline

Clean-room differentiable PyTorch twin and unrolled-BPTT trainer for the 27,392-byte FSR 4.1.2 Lite `t18` weight buffer.

## Architecture Presets & Modular Flags

`train_lite.py` uses one shared STE INT8 U-Net + unrolled BPTT loop with swappable PRE/POST architecture presets so you can train drop-in `t18` swaps or algorithmic PRE/POST cuts back-to-back in a single GPU session:

| Preset (`--arch`) | `grid_mode` | `pre_mode` | `dilate_mode` | `post_kernel` | `rec_grid` | `hist_fmt` | Notes |
|---|---|---|---|---|---|---|---|
| `default_1x` | `full` | `catmull9` | `3x3` | `gauss9` | `full` | `fp16` | Exact 1.0x reference / frozen teacher |
| `vega_fast_1x` | `full` | `catmull5` | `3x3` | `gauss9` | `full` | `fp16` | `vega-fast` Default |
| `fast_grid` | `stride05` | `catmull5` | `3x3` | `gauss9` | `full` | `fp16` | **0 new HLSL** — drop-in `t18` swap for promoted `fast_grid` |
| `fast_grid_noreproj` | `stride05` | `bilinear_noreproj` | `3x3` | `gauss9` | `full` | `fp16` | Cut #1: 0.5x PRE, no `reprojTex` (`-33.2 MB/frame`) |
| `fast_grid_v2` | `stride05` | `bilinear_noreproj` | `cross5` | `cross5` | `half` | `r10g10b10a2` | **5.52 ms Vega 8 champion**: 0.5x PRE, no `reprojTex`, 1px/thread `POST_B`, 10-bit uniform MuLaw*0.5 history |
| `fast_grid_slim` | `stride05` | `bilinear_noreproj` | `none` | `cross5` | `half` | `r11g11b10f` | Cuts #1–#4 combined (note: `r11g11b10f` 5-bit blue drifts temporally; prefer `r10g10b10a2` + `cross5` dilate) |

Every axis can also be overridden individually (`--grid-mode`, `--pre-mode`, `--dilate-mode`, `--post-kernel`, `--rec-grid`, `--hist-fmt`).

## Dataset Options (100% Permissive)

- **Self-rendered CC0 Cycles GPU dataset (`render_dataset.py`, recommended primary):** Renders true linear HDR (Poly Haven CC0 HDRIs + CC0 3D models + thin-geometry moire fences + independently moving foreground occluders), true subpixel camera jitter (`cam.shift_x/y`), denoised `512x512` GT, exact inverted depth, and Cycles `Vector` pass motion vectors directly on Colab GPU (~8–12 min for 100 clips, ~1.5 GB total).
- **Spring (`CC-BY-4.0`, optional alternative):** 37 photorealistic 1920x1080 Blender Studio movie sequences (`prepare_spring.py`).
- **Procedural (`ProceduralSequenceDataset`, zero download):** Multi-layer parallax, thin moire gratings, sharp foreground disocclusions, and HDR > 4.0 speculars for instant smoke-testing.
- **Held-out Oracle Clips (`OracleClipDataset`):** Evaluates against the frozen 1.0x teacher on real-scene `vega_fast_v3_clips` binaries without leaking benchmark scenes into training.

## Workflow

1. **Carve seed `t18` locally (27,392 B):**
   ```bash
   python training/t18_io.py <official_412_lite.dll> --out t18_std.bin
   ```
2. **Verify step-0 PyTorch parity vs NumPy reference & smoke-test 2 steps:**
   ```bash
   python training/train_lite.py --arch fast_grid --t18-init t18_std.bin \
       --dataset procedural --verify-step0 --steps 2 --batch-size 1 --crop 128
   ```
3. **Render CC0 dataset & train on Colab GPU (one persistent session):**
   ```bash
   pip install -q bpy
   python training/render_dataset.py --out /content/data/fsr4_cc0 \
       --clips 100 --frames 8 --gt-res 512 --device GPU --assets-dir /content/cc0_assets

   # Run 1: Drop-in fast_grid fine-tune (0 new HLSL)
   python training/train_lite.py --arch fast_grid --t18-init /content/t18_std.bin \
       --dataset rendered --data-root /content/data/fsr4_cc0 \
       --teacher-weight 0.5 --gt-weight 1.0 --unroll 6 --crop 256 --batch-size 4 \
       --steps 4000 --out-dir /content/runs/fast_grid_v1
   ```
4. **Build a DLL with your trained `t18_latest.bin` and benchmark on Vega 8:**
   ```bash
   python provider/scripts/build_412_lite_dll.py --target vega-fast \
       --dll <official_412_lite.dll> --t18-std t18_latest.bin \
       --ffx-sdk-root <sdk> --smoke
   ```
