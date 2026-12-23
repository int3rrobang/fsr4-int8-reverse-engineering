#!/usr/bin/env python3
"""
PIX capture calibration hooks: measure cheap statistics on PIX fixtures for future generator calibration.

Measures:
  Color/history: value histograms, local variance, edge density, spatial autocorrelation / power-spectrum summaries
  Velocity: near-zero fraction, magnitude distribution, neighborhood coherence, direction distribution
  Depth: histogram, gradient/edge density, piecewise smoothness proxies
  Cross-resource: depth-edge vs velocity-discontinuity alignment, motion-warped history/current correlation, disocclusion/history-invalidity proxies

For now, run on current PIX fixture bench/inputs/pix_reference and output bench/results/pix_reference_stats.json
Do NOT claim one frame defines a representative distribution.

Future procedural generator can be calibrated to observed ranges once multiple real captures exist.
"""
import pathlib, struct, json, math, sys, time, os, argparse, hashlib, statistics

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
PIX_DIR = ROOT / "bench/inputs/pix_reference"
OUT_JSON = ROOT / "bench/results/pix_reference_stats.json"

def parse_dds(path):
    data = pathlib.Path(path).read_bytes()
    if len(data) < 128:
        raise ValueError(f"small {path}")
    fourcc = struct.unpack('<I', data[84:88])[0]
    dx10 = (fourcc == 0x30315844)
    hdr_len = 148 if dx10 else 128
    hdr = data[:hdr_len]
    payload = data[hdr_len:]
    # deduce format via file name for MVP (instead of parsing header fully)
    # we know expected formats per file
    return payload, hdr

def half_to_float_array(payload, w, h, channels):
    # payload is consecutive halfs, little endian
    # channels = 4 for history (RGBA half), 2 for velocity
    arr = np.frombuffer(payload, dtype=np.float16)  # native half
    # need to reshape: h*w*channels
    arr = arr.reshape((h, w, channels))
    # convert to float32 for stats
    return arr.astype(np.float32)

def load_history(path, w=1920,h=1080):
    payload,_ = parse_dds(path)
    # 8 bytes per pixel, 4 halves
    arr = half_to_float_array(payload, w,h,4)
    return arr

def load_velocity(path, w=1280,h=720):
    payload,_ = parse_dds(path)
    arr = half_to_float_array(payload, w,h,2)
    return arr

def load_depth(path, w=1280,h=720):
    payload,_ = parse_dds(path)
    arr = np.frombuffer(payload, dtype=np.float32).reshape((h,w))
    return arr

def load_input_r11(path, w=1280,h=720):
    payload,_ = parse_dds(path)
    # 4 bytes per pixel, 11_11_10 packed
    # unpack to float via manual decode? We'll approximate by unpacking bits and converting via ldexp
    # For stats histogram, we can just treat packed uint32 as value proxy, but better decode to float
    # Use known decode: R11G11B10: 5-bit exponent, 6-bit mantissa for R/G, 5-bit mantissa for B (10b), bias 15, implicit leading 1 unless subnormal
    # Simplified: just histogram of raw packed bits per channel will be proxy
    # For MVP, decode to float approximated via python loop (slow but okay for 1 frame)
    arr = np.frombuffer(payload, dtype=np.uint32).reshape((h,w))
    # decode per pixel to float3 via vectorized approximation
    # Use numpy to extract r,g,b fields
    r_bits = arr & 0x7FF
    g_bits = (arr >> 11) & 0x7FF
    b_bits = (arr >> 22) & 0x3FF
    def decode_11(bits, mant_bits):
        # bits: 11 or 10, mant_bits 6 or 5
        exp_bits = 5
        exp_mask = 0x1F
        if mant_bits==6:
            exp = (bits >> 6) & exp_mask
            mant = bits & 0x3F
            bias=15
        else:
            exp = (bits >> 5) & exp_mask
            mant = bits & 0x1F
            bias=15
        # decode to float
        # vectorized via numpy
        # subnormal, zero, normal, inf/nan
        # Use ldexp: value = (1 + mant/2^mant_bits) * 2^(exp-bias) if 1<=exp<=30, mant/2^mant_bits *2^(1-bias) if exp 0
        # approximate via numpy
        out = np.empty_like(bits, dtype=np.float32)
        # handle zero exp
        # We'll do per-element loop for simplicity? but numpy can do where
        # Create float via iterative? use numba? For MVP, do slow python but okay for 921k pixels
        # Instead use vectorized formula:
        # For exp 0: mant * 2^(-14) / 64? Actually mant/64 *2^-14
        # For exp 1..30: (1+ mant/64)*2^(exp-15) ; for b10 mant/32
        # Let's implement vectorized
        mant_scale = 64 if mant_bits==6 else 32
        normal = (exp != 0) & (exp != 31)
        subnormal = (exp == 0) & (mant != 0)
        zero = (exp == 0) & (mant == 0)
        # compute via where
        # For normal
        val_normal = (1.0 + mant.astype(np.float32)/mant_scale) * np.exp2(exp.astype(np.float32)-bias)
        val_sub = (mant.astype(np.float32)/mant_scale) * np.exp2(1-bias)
        # combine
        out = np.where(normal, val_normal, np.where(subnormal, val_sub, 0.0))
        # clamp inf/nan to 0
        out = np.where(exp==31, 0.0, out)
        return out
    # decode
    rf = decode_11(r_bits, 6)
    gf = decode_11(g_bits, 6)
    bf = decode_11(b_bits, 5)
    rgb = np.stack([rf,gf,bf], axis=-1)  # h*w*3
    return rgb

def load_recurrent(path, w=1920,h=1080):
    payload,_ = parse_dds(path)
    arr = np.frombuffer(payload, dtype=np.uint8).reshape((h,w,4))
    return arr

def histogram_stats(arr, bins=32):
    # arr flat
    flat = arr.reshape(-1)
    # ignore nan/inf
    flat = flat[np.isfinite(flat)]
    if flat.size==0:
        return {"mean":0,"std":0,"min":0,"max":0,"bins":[]}
    hist, edges = np.histogram(flat, bins=bins)
    return {"mean": float(np.mean(flat)), "std": float(np.std(flat)), "min": float(np.min(flat)), "max": float(np.max(flat)), "median": float(np.median(flat)), "hist": hist.tolist(), "edges": edges.tolist()}

def local_variance(arr, block=8):
    # arr 2D float
    h,w = arr.shape[:2]
    # compute per block variance and average
    # use stride
    vars=[]
    for y in range(0, h, block):
        for x in range(0, w, block):
            patch = arr[y:min(y+block,h), x:min(x+block,w)]
            if patch.size>1:
                vars.append(float(np.var(patch)))
    return {"mean_block_var": float(np.mean(vars)) if vars else 0, "p95_block_var": float(np.percentile(vars,95)) if vars else 0, "block": block}

def edge_density(arr, thresh=0.1):
    # gradient magnitude via diff
    if arr.ndim==3:
        # convert to luma approx mean of channels
        arr = np.mean(arr, axis=2)
    gy, gx = np.gradient(arr.astype(np.float32))
    mag = np.sqrt(gx*gx + gy*gy)
    # threshold relative to std
    std = np.std(mag) if np.std(mag)!=0 else 1
    dense = np.mean(mag > thresh*std)  # fraction edges
    # also gradient histogram
    return {"edge_fraction_thresh_0.1std": float(dense), "grad_mean": float(np.mean(mag)), "grad_std": float(np.std(mag)), "grad_p95": float(np.percentile(mag,95))}

def autocorr(arr, shift=1):
    if arr.ndim==3:
        arr = np.mean(arr, axis=2)
    a = arr.astype(np.float32)
    # correlation between a and shifted a
    b = np.roll(a, shift, axis=1)  # shift x
    # compute correlation coeff
    a_flat = a.reshape(-1); b_flat=b.reshape(-1)
    # remove mean
    a_flat = a_flat - np.mean(a_flat)
    b_flat = b_flat - np.mean(b_flat)
    num = np.sum(a_flat*b_flat)
    den = math.sqrt(np.sum(a_flat*a_flat)*np.sum(b_flat*b_flat))
    corr = num/den if den!=0 else 0
    # also power spectrum via FFT magnitude mean
    fft = np.fft.rfft2(a)
    power = np.abs(fft)
    # radial summary: mean power
    return {"shift1_corr": float(corr), "power_mean": float(np.mean(power)), "power_p95": float(np.percentile(power,95))}

def velocity_stats(vel):
    # vel h*w*2 float16->float32 effective pixels (already encoded = displacement)
    mag = np.sqrt(vel[:,:,0]**2 + vel[:,:,1]**2)
    near_zero = np.mean(mag < 0.5)
    hist, edges = np.histogram(mag[np.isfinite(mag)], bins=32, range=(0, np.percentile(mag,99) if np.percentile(mag,99)>0 else 1))
    # direction histogram 8 bins
    ang = np.arctan2(vel[:,:,1], vel[:,:,0])  # -pi..pi
    ang_deg = (ang*180/np.pi) % 360
    dir_hist, dir_edges = np.histogram(ang_deg[np.isfinite(mag) & (mag>0.5)], bins=8, range=(0,360))
    # coherence: neighborhood delta < thresh
    gy0, gx0 = np.gradient(vel[:,:,0].astype(np.float32))
    gy1, gx1 = np.gradient(vel[:,:,1].astype(np.float32))
    # combined gradient magnitude of vector field
    grad_mag = np.sqrt((gx0**2 + gy0**2 + gx1**2 + gy1**2)*0.5)
    coherence = 1.0 - min(1.0, float(np.mean(grad_mag)/10.0))  # heuristic
    # near-zero fraction, magnitude stats
    return {
        "near_zero_fraction_lt0.5px": float(near_zero),
        "mag_mean": float(np.mean(mag[np.isfinite(mag)])),
        "mag_std": float(np.std(mag[np.isfinite(mag)])),
        "mag_median": float(np.median(mag[np.isfinite(mag)])),
        "mag_p95": float(np.percentile(mag[np.isfinite(mag)],95)),
        "mag_hist": hist.tolist(),
        "mag_edges": edges.tolist(),
        "dir_hist_8": dir_hist.tolist(),
        "dir_edges": dir_edges.tolist(),
        "coherence_proxy": float(coherence),
        "grad_mean": float(np.mean(grad_mag)),
    }

def depth_stats(depth):
    vals = depth[np.isfinite(depth)]
    hist, edges = np.histogram(vals, bins=32)
    gy, gx = np.gradient(depth.astype(np.float32))
    mag = np.sqrt(gx**2 + gy**2)
    edge_frac = float(np.mean(mag > np.percentile(mag, 90)))
    # piecewise smoothness proxy: variance of laplacian (second derivatives)
    # gy is d/dy, gx is d/dx; second derivatives: d2y = gradient(gy)[0], d2x = gradient(gx)[1]
    d2y = np.gradient(gy)[0]
    d2x = np.gradient(gx)[1]
    lap = d2y + d2x
    smoothness = float(np.var(lap))
    return {
        "hist": hist.tolist(),
        "edges": edges.tolist(),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "gradient_mean": float(np.mean(mag)),
        "gradient_p95": float(np.percentile(mag,95)),
        "edge_fraction_p90": edge_frac,
        "laplacian_var": smoothness,
        "block_var_mean": local_variance(depth, block=8)["mean_block_var"],
    }

def cross_stats(depth, vel, history, input_color):
    # depth edge vs velocity discontinuity alignment
    # compute depth gradient magnitude and velocity gradient magnitude, correlation
    gy_d, gx_d = np.gradient(depth.astype(np.float32))
    mag_d = np.sqrt(gx_d**2 + gy_d**2)
    # velocity discontinuity as gradient of mag
    mag_v = np.sqrt(vel[:,:,0]**2 + vel[:,:,1]**2)
    gy_v, gx_v = np.gradient(mag_v.astype(np.float32))
    mag_v_grad = np.sqrt(gx_v**2 + gy_v**2)
    # correlation between depth edge and velocity discontinuity (both thresholded)
    # simple: correlation coeff between mag_d and mag_v_grad
    a = mag_d.reshape(-1); b = mag_v_grad.reshape(-1)
    # downsample velocity to depth dims? both 1280x720 now same, ok
    # For cross with history 1920 vs velocity 1280, need resize: for MVP just compute on same res by cropping history to 1280x720 top-left
    # history vs input correlation (without warp)
    # history 1920 vs input 1280: crop history to 1280x720 for comparison proxy
    hist_crop = history[:720, :1280, :3] if history.shape[0]>=720 and history.shape[1]>=1280 else history
    # input_color already 1280x720x3
    # compute correlation per channel
    corr = []
    for c in range(3):
        a2 = hist_crop[:,:,c].reshape(-1).astype(np.float32)
        b2 = input_color[:,:,c].reshape(-1).astype(np.float32)
        # mask finite
        mask = np.isfinite(a2) & np.isfinite(b2)
        a2=a2[mask]; b2=b2[mask]
        if a2.size==0:
            corr.append(0)
            continue
        a2 = a2 - np.mean(a2); b2 = b2 - np.mean(b2)
        den = math.sqrt(np.sum(a2*a2)*np.sum(b2*b2))
        corr.append(float(np.sum(a2*b2)/den) if den!=0 else 0)
    mean_corr = float(np.mean(corr))
    # depth edge vs velocity alignment: correlation between mag_d and mag_v_grad
    a3 = mag_d.reshape(-1); b3 = mag_v_grad.reshape(-1)
    mask3 = np.isfinite(a3) & np.isfinite(b3)
    a3=a3[mask3]; b3=b3[mask3]
    a3 = a3 - np.mean(a3); b3 = b3 - np.mean(b3)
    den3 = math.sqrt(np.sum(a3*a3)*np.sum(b3*b3))
    corr_dv = float(np.sum(a3*b3)/den3) if den3!=0 else 0
    # disocclusion proxy: fraction where depth edge > p90 and velocity mag > p90 (likely disocclusion)
    disoc = float(np.mean((mag_d > np.percentile(mag_d,90)) & (mag_v > np.percentile(mag_v,90))))
    return {
        "depth_edge_vs_velocity_discontinuity_corr": corr_dv,
        "history_input_corr_per_channel": corr,
        "history_input_mean_corr": mean_corr,
        "disocclusion_proxy": disoc,
        "note": "history 1920 cropped to 1280 for input comparison; depth/velocity both 1280 same; future warp would sample history via velocity"
    }

def main():
    ap=argparse.ArgumentParser(description="PIX stats hooks")
    ap.add_argument("--pix-dir", default=str(PIX_DIR))
    ap.add_argument("--out", default=str(OUT_JSON))
    args=ap.parse_args()
    pix = pathlib.Path(args.pix_dir)
    out = pathlib.Path(args.out)
    print(f"[pix_stats] pix_dir {pix} out {out}")
    if not pix.exists():
        print(f"[error] pix_dir missing {pix}", file=sys.stderr); sys.exit(2)
    # load
    print("[load] history_color")
    hist = load_history(pix/"history_color.dds")
    print("[load] velocity")
    vel = load_velocity(pix/"velocity.dds")
    print("[load] depth")
    depth = load_depth(pix/"depth.dds")
    print("[load] input_color")
    inp = load_input_r11(pix/"input_color.dds")
    print("[load] recurrent")
    rec = load_recurrent(pix/"recurrent_0.dds")
    print("[load] history_reprojected")
    repro = load_history(pix/"history_reprojected.dds")
    # compute stats
    print("[stats] history color")
    hist_luma = np.mean(hist[:,:,:3], axis=2)  # ignore alpha
    hist_stats = histogram_stats(hist_luma)
    hist_var = local_variance(hist_luma)
    hist_edge = edge_density(hist_luma)
    hist_corr = autocorr(hist_luma)
    print("[stats] velocity")
    vel_stats = velocity_stats(vel)
    print("[stats] depth")
    d_stats = depth_stats(depth)
    print("[stats] input")
    inp_luma = np.mean(inp, axis=2)
    inp_stats = histogram_stats(inp_luma)
    inp_var = local_variance(inp_luma)
    inp_edge = edge_density(inp_luma)
    inp_corr = autocorr(inp_luma)
    print("[stats] recurrent")
    rec_luma = np.mean(rec[:,:,:3].astype(np.float32), axis=2)
    rec_stats = histogram_stats(rec_luma)
    print("[stats] cross")
    cross = cross_stats(depth, vel, hist, inp)

    result = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pix_dir": str(pix),
        "note": "Single frame stats, do NOT claim representative distribution. Future generator can be calibrated to observed ranges once multiple captures exist.",
        "color_history": {
            "histogram": hist_stats,
            "local_variance": hist_var,
            "edge_density": hist_edge,
            "autocorr": hist_corr,
        },
        "velocity": vel_stats,
        "depth": d_stats,
        "input_color": {
            "histogram": inp_stats,
            "local_variance": inp_var,
            "edge_density": inp_edge,
            "autocorr": inp_corr,
        },
        "recurrent": {
            "histogram": rec_stats,
        },
        "cross_resource": cross,
        "dimensions": {
            "history": "1920x1080 R16G16B16A16",
            "velocity": "1280x720 R16G16",
            "depth": "1280x720 R32",
            "input": "1280x720 R11G11B10",
            "recurrent": "1920x1080 R8G8B8A8",
            "dispatch": "120x68",
        },
        "files": {p.name: {"size": (pix/p.name).stat().st_size if (pix/p.name).exists() else 0, "sha256": hashlib.sha256((pix/p.name).read_bytes()).hexdigest()[:12] if (pix/p.name).exists() else None} for p in [pathlib.Path("history_color.dds"), pathlib.Path("velocity.dds"), pathlib.Path("depth.dds"), pathlib.Path("input_color.dds"), pathlib.Path("recurrent_0.dds")]},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[out] {out} {out.stat().st_size} bytes")
    # also print summary
    print(f"[summary] velocity near_zero {vel_stats['near_zero_fraction_lt0.5px']:.3f} mag_mean {vel_stats['mag_mean']:.2f} coherence {vel_stats['coherence_proxy']:.3f}")
    print(f"[summary] history edge {hist_edge['edge_fraction_thresh_0.1std']:.3f} var {hist_var['mean_block_var']:.4f} corr {hist_corr['shift1_corr']:.3f}")
    print(f"[summary] depth edge {d_stats['edge_fraction_p90']:.3f} hist mean {d_stats['mean']:.3f}")
    print(f"[summary] cross depth-vel corr {cross['depth_edge_vs_velocity_discontinuity_corr']:.3f} hist-input corr {cross['history_input_mean_corr']:.3f}")

if __name__=="__main__":
    main()
