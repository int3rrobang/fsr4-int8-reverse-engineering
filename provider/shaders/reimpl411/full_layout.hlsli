// SPDX-License-Identifier: MIT
// Resolution-class layout for the FSR 4.1.1 Full kernels.
//
// FULL_K selects the output class:
//   FULL_K=1 -> 1080 class (working tensor 960x540, output 1920x1080)
//   FULL_K=2 -> 2160 class (working tensor 1920x1080, output 3840x2160)
//   FULL_K=4 -> 4320 class (working tensor 3840x2160, output 7680x4320)
//
// Every derived quantity is an exact compile-time constant expression so the
// generated DXBC is byte-identical to the per-class literals it replaces.
#ifndef FULL_K
#define FULL_K 1
#endif

#ifndef FSR411_FULL_LAYOUT_HLSLI
#define FSR411_FULL_LAYOUT_HLSLI

#if FULL_K != 1 && FULL_K != 2 && FULL_K != 4
#error "FULL_K must be 1 (1080), 2 (2160) or 4 (4320)"
#endif

// Working (full-res) tensor dimensions in pixels.
#define FSR411_WORK_W (960u * FULL_K)
#define FSR411_WORK_H (540u * FULL_K)
// Half-res and quarter-res working tensor dimensions.
#define FSR411_HALF_W (480u * FULL_K)
#define FSR411_HALF_H (270u * FULL_K)
#define FSR411_QTR_W  (240u * FULL_K)
#define FSR411_QTR_H  (135u * FULL_K)

// NHWC int8 row pitches in bytes: 16 B/pixel plus 1-pixel padding each side.
#define FSR411_ROW_FULL (15360u * FULL_K + 32u)
#define FSR411_ROW_HALF (7680u * FULL_K + 32u)
#define FSR411_ROW_QTR  (3840u * FULL_K + 32u)

// Arena plane sizes (pitch * (logical height + 2 padding rows)).
#define FSR411_PLANE_FULL (FSR411_ROW_FULL * (FSR411_WORK_H + 2u))
#define FSR411_PLANE_HALF (FSR411_ROW_HALF * (FSR411_HALF_H + 2u))
#define FSR411_PLANE_QTR  (FSR411_ROW_QTR * (FSR411_QTR_H + 2u))

// Scratch-arena plane bases.
#define FSR411_BASE_OUT 0u
#define FSR411_BASE_IN  (FSR411_PLANE_FULL)
#define FSR411_BASE_H1  (FSR411_PLANE_FULL + FSR411_PLANE_HALF)
#define FSR411_BASE_H2  (FSR411_PLANE_FULL + 2u * FSR411_PLANE_HALF)
#define FSR411_BASE_H3  (FSR411_PLANE_FULL + 3u * FSR411_PLANE_HALF)
// Mid-res work planes used by passes 7-10 / 20 / 22 sit after the 4th half
// plane with a small per-class alignment gap.
#define FSR411_BASE_MID  (FSR411_BASE_H3 + 24000u * FULL_K + 192u)
#define FSR411_BASE_MID1 (FSR411_BASE_MID + FSR411_PLANE_HALF)

// Signed-literal aliases for the few expressions written in int arithmetic.
#define FSR411_ROW_FULL_I   ((int)FSR411_ROW_FULL)
#define FSR411_HALF_W_I     ((int)FSR411_HALF_W)
#define FSR411_HALF_H_I     ((int)FSR411_HALF_H)
#define FSR411_WORK_W_I     ((int)FSR411_WORK_W)
#define FSR411_WORK_H_I     ((int)FSR411_WORK_H)
#define FSR411_QTR_W_I      ((int)FSR411_QTR_W)
#define FSR411_QTR_H_I      ((int)FSR411_QTR_H)

#endif // FSR411_FULL_LAYOUT_HLSLI
