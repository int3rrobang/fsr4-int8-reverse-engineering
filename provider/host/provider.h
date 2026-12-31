// 4.1.1 FFX-compatible provider skeleton - P2 (analysis/PROVIDER_411_INTEGRATION.md)
//
// Ports the five measured root signatures (pre 26176, epi 26033, compute 26039,
// nocbv 26044, post 26065) and the manifest-driven dispatch loop from the
// fsr4bench m411 mode (bench/src/benchmark.cpp) into a standalone compilation
// unit. Shader blobs come from shader_blobs.cpp (generated from
// provider_manifest.json); the pass table from pass_table.h.
//
// Fail-closed policy: passes classified UNVALIDATED_411 refuse to dispatch
// unless Config::allow_unvalidated is set (research opt-in).
#pragma once
#include <stdint.h>
#include <string>
#include <vector>
#include <d3d12.h>
#include <dxgi.h>
#include "cas_variants.h"
// Feature gates. The build defines these from which payloads were produced
// from the user's DLL / sources; an absent lane compiles out and refuses at
// create (fail-closed). Defaults keep the Quality-only build.
#ifndef FSR411_WITH_UP
#define FSR411_WITH_UP 0
#endif
#ifndef FSR411_WITH_DRS
#define FSR411_WITH_DRS 0
#endif
#ifndef FSR411_WITH_COLOR_VARIANTS
#define FSR411_WITH_COLOR_VARIANTS 0
#endif
#ifndef FSR411_LITE_1080
#define FSR411_LITE_1080 0
#endif
#ifndef FSR411_VEGA_OPT
#define FSR411_VEGA_OPT 0
#endif
#ifndef FSR411_VEGA_FAST
#define FSR411_VEGA_FAST 0
#endif
#ifndef FSR411_NEURAL_GRID
#define FSR411_NEURAL_GRID 0
#endif
#ifndef FSR411_CHECKER
#define FSR411_CHECKER 0
#endif

struct ID3D12Device;
struct ID3D12RootSignature;
struct ID3D12PipelineState;
struct ID3D12Resource;
struct ID3D12DescriptorHeap;
struct ID3D12GraphicsCommandList;
struct ID3D12CommandQueue;
struct ID3D12Fence;
struct fsr411_pass_entry;  // defined in pass_table.h (provider.cpp TU)

namespace fsr411 {

// Scratch/initializer geometry per upscale class.
#if FSR411_LITE_1080
constexpr uint64_t kScratchSize = 25027392ull;
constexpr uint64_t kScratchSize2160 = 99820992ull;
constexpr uint64_t kScratchSize4320 = 398707392ull;
#else
constexpr uint64_t kScratchSize = 20880256ull;
constexpr uint64_t kScratchSize2160 = 83232256ull;
constexpr uint64_t kScratchSize4320 = 332352256ull;
#endif
#if FSR411_LITE_1080 && FSR411_VEGA_OPT
constexpr uint64_t kInitializerSize = 294912ull;   // t18 (int8 + POST FP32 + pass1..3 FP32 weights/biases)
#else
constexpr uint64_t kInitializerSize = 131072ull;   // t18 (class-invariant weights)
#endif
constexpr uint64_t kTensorCbSize = 512ull;         // 272 B live (17 x uint4)
constexpr uint32_t kHeapDescriptors = 31;          // 12 UAV (u0..u11) + 19 SRV (t0..t18)
// Create-time class boundary (mirrors AMD ffx_provider_fsr4_dx12.cpp:1424):
// maxUpscale <= 1920x1080 -> 1080 class; <= 3840x2160 -> 2160 class;
// <= 7680x4320 -> 4320 class; above -> REFUSE at creation (rc=6 pattern).
constexpr uint32_t kMaxUpscale1080W = 1920, kMaxUpscale1080H = 1080;
constexpr uint32_t kUltraPerformanceCapturedW = 1920, kUltraPerformanceCapturedH = 1055;
// Second measured UP surface (2026-09-09 1080p capture, adjudication record
// ultraperformance_1080p_adjudication.json): same 28 containers, only dims
// differ; see fsr411_pass_table_up_1080.
constexpr uint32_t kUltraPerformance1080W = 1920, kUltraPerformance1080H = 1080;
// Third + fourth UP surfaces (2026-09-09 1440p capture adjudication +
// law-derived same-class 4K dims; see ultraperformance_up_highres_adjudication.json
// and ultraperformance_2160class_build.json): measured 2560x1440 (render 853x480,
// 3x) and law-derived 3840x2160 (render 1280x720). Same 2160-class payload set,
// dims-only difference; see fsr411_pass_table_up_2160 / _4k.
constexpr uint32_t kUltraPerformance2160W = 2560, kUltraPerformance2160H = 1440;
constexpr uint32_t kUltraPerformance4kW = 3840, kUltraPerformance4kH = 2160;
constexpr uint32_t kMaxUpscale2160W = 3840, kMaxUpscale2160H = 2160;
constexpr uint32_t kMaxUpscale4320W = 7680, kMaxUpscale4320H = 4320;
#if FSR411_VEGA_FAST
constexpr int kPassCountLite = 12;      // AE + PRE + middle passes 1..8 (pass3a+3b) + POST a/b
#else
constexpr int kPassCountLite = 10;      // AE + PRE + numeric middle passes 1..7 + POST
#endif
constexpr int kPassCount2160Full = 27;  // PRE + 12 neurals + 13 epis + POST
constexpr int kPassCount4320Full = 27;  // PRE + 12 neurals + 13 epis + POST

enum class ImgClass { C1080 = 0, C2160 = 1, C4320 = 2 };

enum class PassClass {
    Unvalidated = 0,   // refuses activation unless Config::allow_unvalidated
    ExactReplay = 1,   // AMD container, 0-mismatch replayed vs PIX capture
    Exact411 = 2,      // our kernel, byte-identical to AMD on same prestate
};

enum class RootSig { Pre = 0, Epi, Compute, NoCbv, Post };

struct Config {
    bool allow_unvalidated = false;   // research opt-in (fail-closed gate)
    // Create-time maxima selecting the image class (default = 1080 class;
    // existing callers construct Config{} and keep byte-identical behavior).
    uint32_t maxUpscaleW = kMaxUpscale1080W;
    uint32_t maxUpscaleH = kMaxUpscale1080H;
    // Preset selects are mutually exclusive and pinned for the context
    // lifetime. DRS comes from the dynamic-resolution create flag; Ultra
    // Performance comes from the ordinary 3x create ratio.
    bool isDrs = false;
    bool isUltraPerformance = false;
};

// P3 chain-validation results for one checkpoint.
struct ChainCheck {
    std::string name;          // e.g. "u11_after_pre_5093"
    size_t compared_bytes = 0;
    size_t mismatch_bytes = 0;
    int64_t max_abs_delta = 0; // max |sim - oracle| over differing bytes
    bool exact() const { return mismatch_bytes == 0; }
};

struct PassReport {
    std::string pix_pass;
    std::string role;
    PassClass classification;
    bool pso_created = false;
    bool dispatched = false;
    std::string note;
};

// P2 skeleton: root signatures + resources + PSO cache + manifest-driven
// dispatch loop. The typed PRE/POST texture views (t3/t9/t17, u1/u2/u6) are
// P3; heap slots exist and point at the scratch buffer so PSOs validate.
class Provider {
public:
    // Releases opt-in neural-grid shells (other shells follow process-lifetime ownership).
    ~Provider();
    // Creates root signatures + common resources (scratch arena, t18, CBV).
    bool Init(ID3D12Device* device, const Config& cfg, std::string* err);
    // Creates the compute PSO for every pass in pass_table.h.
    bool CreatePassPSOs(std::string* err, std::vector<PassReport>* reports = nullptr);
    bool CreatePsoForEntry(int index, std::string* err);
    bool CreateCasPso(const unsigned char* dxbc, uint32_t size, std::string* err);
    bool RecreateCasPso(std::string* err);
    // The RCAS container for the current frame. Official 4.1.1 selects RCAS,
    // PRE, and POST by colorspace; SetColorspace changes all three atomically.
    const struct fsr411_cas_blob* CasBlob() const;
    // FFX_MLSR_COLORSPACE for this frame (0 LINEAR, 1 NON_LINEAR, 2 SRGB, 3 PQ),
    // as the app asks for it: NON_LINEAR arrives as a create flag, SRGB/PQ as
    // dispatch flags. A change atomically re-creates PRE, POST, and RCAS.
    bool SetColorspace(int colorspace, bool autoExposure, std::string* err);
    int colorspace() const { return colorspace_; }
    // SRV register at which the selected container of `pix_pass` declares its
    // exposure texture (FSR411_NO_SRV when it declares none). LINEAR PRE/POST
    // use t17; every perceptual PRE/POST variant compiles exposure to 1.0.
    uint32_t ActiveExposureSrv(const char* pix_pass) const;
    bool auto_exposure() const { return autoExposure_; }
    // Records the AUTO_EXPOSURE selection (create-time in every host we have
    // seen) and re-creates the RCAS PSO if it ever changes, because the AE
    // sibling is a different container whose exposure lands at a different
    // register.
    bool SetAutoExposure(bool autoExposure, std::string* err);
    // Records the full PASS_0..PASS_26 dispatch sequence onto an open command
    // list. Fails closed on UNVALIDATED_411 passes unless allowed/skipped.
    bool RecordFrame(ID3D12GraphicsCommandList* cl, bool skip_unvalidated,
                     std::vector<PassReport>* reports, std::string* err);

    // ---- P3: typed PRE/POST resources + frame chain validation ----
    // Immediate-execution support (uploads + one-shot submits).
    bool SetQueue(ID3D12CommandQueue* queue, std::string* err);
    bool UploadBuffer(ID3D12Resource* dst, const uint8_t* data, size_t n,
                      D3D12_RESOURCE_STATES beforeState, D3D12_RESOURCE_STATES afterState,
                      std::string* err);
    bool UploadTexture2D(ID3D12Resource* tex, DXGI_FORMAT fmt, uint32_t w, uint32_t h,
                         const uint8_t* data, size_t n, D3D12_RESOURCE_STATES finalState,
                         bool isUav, std::string* err);
    bool ExecuteAndWait(std::string* err);
    // PRE (26176) typed set: t0 history/t1 velocity/t2 depth/t3 input/t4
    // recurrent/t17 exposure + u3 RGBA16F typed UAV + cbv1 (35584 B export).
    bool CreatePreResources(const std::string& inputsDir, std::string* err);
    // POST (26065) typed set: t3/t9/t17 SRVs + u1/u2/u6 typed UAVs + cbv1
    // (24576 B export).
    bool CreatePostResources(const std::string& inputsDir, std::string* err);
    // Writes the captured CsTensorSizes slice (272 B) into the tensor CBV.
    bool SetTensorCbBytes(const uint8_t* data, size_t n, std::string* err);
    bool SetTensorCbUniform(uint32_t x, uint32_t y, uint32_t z, uint32_t w, std::string* err);
    bool RecordPre(ID3D12GraphicsCommandList* cl, uint32_t dx, uint32_t dy, uint32_t dz, std::string* err);
    bool RecordPost(ID3D12GraphicsCommandList* cl, uint32_t dx, uint32_t dy, uint32_t dz, std::string* err);
    // Dispatches the middle passes PASS_1..PASS_25 in numeric order using the
    // common raw heap; honors the fail-closed gate against cfg_.
    bool RecordMiddlePasses(ID3D12GraphicsCommandList* cl, std::vector<PassReport>* reports, std::string* err);
    // Dispatches a single middle pass (1..25); same semantics as one step of
    // RecordMiddlePasses (bind root + PSO, dispatch, UAV barrier on scratch).
    bool RecordOneMiddlePass(ID3D12GraphicsCommandList* cl, int passNum,
                             std::vector<PassReport>* reports, std::string* err);
    // DRS-2160 per-output dispatch geometry (one shared function; no caller
    // duplicates the rule). The official 2160-class chain (same proven 2160
    // payloads as non-DRS, common a54e552f t18) is selected at both 2560x1440
    // and 3840x2160 output, but the middle grids differ per output
    // (bench/results/411_sample_preset_resolution_matrix_20260909.json and
    // the pix_sample_411_drs_{1440,2160} dispatch inventories):
    //   neural P2/P4/P24   = (ceil(outW/128), outH/2)
    //   neural P6/P8/P10/P20/P22 = (ceil(outW/256), ceil(outH/4))
    //   neural P12/P14/P16/P18   = (ceil(outW/512), ceil(outH/8))
    //     (P14/P16 measure 5x180 at 1440p and 8x270 at 4K: the fixed-table
    //     16x540 values are Quality-2160 reference only and are never used
    //     on the DRS path);
    //   epilogues via the source-grounded tier formula (epi411 kernel: k from
    //     the active tensor tier and class maxima, groups = ceil(k/32);
    //     tiers = aligned upscale/(2,4,8), maxima 1920x1080 / 960x540 /
    //     480x270 for P1/P3/P5/P23/P25, P7/P9/P11/P19/P21, P13/P15/P17).
    //     Yields exactly the measured 216/108/55 at 2560x1440 and 188/94/47
    //     at 3840x2160, and generalizes within class.
    // Returns false (fail-closed, caller reports the pass explicitly) when
    // no rule applies: pass numbers outside 1..25, zero dimensions, outputs
    // above 3840x2160 (4320 DRS stays fail-closed), odd neural heights, and
    // outputs a tier does not divide evenly.
    static bool Drs2160Dispatch(uint32_t pass, uint32_t outW, uint32_t outH,
                                uint32_t* x, uint32_t* y, uint32_t* z);
    // Universal-res UP derivation: same proven laws as Drs2160Dispatch, but
    // (a) neural groups + tier inputs use the 8-ALIGNED output (the UP-1055
    // capture proves aligned-height groups: 1055 -> groups of 1056), and
    // (b) tier maxima are per-class (1080: 960x540/480x270/240x135; 2160:
    // 1920x1080/960x540/480x270; 4320: 3840x2160/1920x1080/960x540). The
    // generalized formula reproduces every measured UP point exactly:
    // 94/47/24 @1920x1055 and 1920x1080, 216/108/55 @2560x1440,
    // 188/94/47 @3840x2160. pass 1..25 only (PRE/POST are ceil(out/16,32),
    // derived in ResolveDispatch).
    static bool UpDerivedDispatch(uint32_t pass, uint32_t outW, uint32_t outH,
                                  ImgClass cls, uint32_t* x, uint32_t* y, uint32_t* z);
    // Latches the active DRS output size the dispatch override below derives
    // grids from. Defaults to the create-time max upscale (Init); the frame
    // path re-latches per dispatch from the actual output texture, so
    // alternating 1440p/4K outputs need no caller action. Refuses zero and
    // above-2160-class sizes explicitly (4320 DRS stays fail-closed).
    bool SetDrsOutputSize(uint32_t w, uint32_t h, std::string* err);
    bool SetLiteOutputSize(uint32_t w, uint32_t h, std::string* err);
    // ORACLE_STAGES debug: enable GPU timestamp queries (no scratch copies).
    void set_dbg_stages(bool v) { dbgStages_ = v; }
    // ORACLE_DUMPSTAGE debug: enable inline scratch snapshots + hash them.
    void set_dbg_stage_copies(bool v) { dbgStageCopy_ = v; }
    bool StageHash(int idx, uint64_t* out, std::string* err);
    bool ReadbackStage(int idx, std::vector<uint8_t>* out, std::string* err);
    bool TsRead(uint64_t* out64, std::string* err);
    bool ReadbackBuffer(ID3D12Resource* res, uint64_t size, std::vector<uint8_t>* out, std::string* err,
                        D3D12_RESOURCE_STATES idleState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    bool ReadbackTexture2D(ID3D12Resource* tex, uint32_t w, uint32_t h, uint32_t bpp,
                           std::vector<uint8_t>* out, std::string* err,
                           D3D12_RESOURCE_STATES idleState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    // Immediate-context helpers for the chain runner.
    bool imm_begin(std::string* err = nullptr);
    ID3D12GraphicsCommandList* imm_list();
    void imm_uav_barrier(ID3D12Resource* res);
    bool imm_submit(std::string* err = nullptr);
    ID3D12Resource* pre_uav(int slot) const { return preUav_[slot]; }
    ID3D12Resource* post_uav(int slot) const { return postUav_[slot]; }
    ID3D12Resource* pre_tex(int slot) const { return preSrv_[slot]; }
    std::vector<uint8_t> pre_cbv_bytes(std::string* err = nullptr);

    // ---- P4: game-driven frame path (FFX-compatible DLL) ----
    // Caller + internal bindings for one frame. All textures must match the
    // measured Quality contract (history/reproj 1920x1080 RGBA16F, recurrent
    // 1920x1080 RGBA8, color 1280x720 R11G11B10F, velocity 1280x720 RG16F,
    // depth 1280x720 R32F, exposure 2x1 R32F, output 1920x1080 UAV).
    struct FrameBindings {
        ID3D12Resource* histTex = nullptr;    // PRE t0 (internal history, also POST u1)
        ID3D12Resource* velTex = nullptr;     // PRE t1 (caller motion vectors)
        ID3D12Resource* depthTex = nullptr;   // PRE t2 (caller depth)
        ID3D12Resource* colorTex = nullptr;   // PRE t3 + POST t3 (caller color)
        ID3D12Resource* recTex = nullptr;     // PRE t4 (internal recurrent, also POST u6)
        ID3D12Resource* expoTex = nullptr;    // PRE/POST t17 (caller exposure or internal ones)
        ID3D12Resource* reprojTex = nullptr;  // PRE u3 (internal reproj, also POST t9)
        ID3D12Resource* outTex = nullptr;     // POST u2 (caller output)
    };
    // Creates the frame-path shells: typed internal textures (uninitialized,
    // sized to the create-time max upscale), ring heaps (3x pre-31 + 3x
    // post-30, views written per dispatch), CBV uploads from measured bytes,
    // tensor init. P3 fixture path untouched.
    // t18Slots/t18SlotCount (optional): multi-slot weight tables baked into
    // the DLL; slot 0 is the primary t18 table. When null/0 the single t18
    // buffer is the only slot. The active slot is swapped per frame from
    // RuntimeConfig::weights (OptiScaler "Weights" dropdown).
    bool CreateFrameShells(const uint8_t* preCbv, size_t npre,
                           const uint8_t* postCbv, size_t npost,
                           const uint8_t* tensor, size_t ntensor,
                           const uint8_t* t18, size_t nt18,
                           const uint8_t* const* t18Slots, int t18SlotCount,
                           std::string* err, uint32_t maxUpW = 1920,
                           uint32_t maxUpH = 1080);
    // Zeros history/recurrent/reproj (first frame + reset) via the immediate
    // queue. Leaves them in UAV state (dispatch-start state).
    bool ZeroFrameState(std::string* err);
    // Writes caller+internal views into ring set [0..2] and activates it for
    // RecordPre/RecordPost. UseFrameHeaps(-1) restores fixture heaps (P3).
    // sharpen=true redirects the POST u2 slot to the internal CAS temp
    // (caller output is written by the CAS pass instead); false leaves every
    // descriptor byte-identical to the no-CAS build.
    bool BuildFrameHeaps(const FrameBindings& b, int ring, std::string* err,
                         bool sharpen);
    void UseFrameHeaps(int ring);
    // P4.1: patches the per-frame live constants (jitter, mv scale/cancel,
    // reset, preExposure pair) into ring set [0..2] from dispatch values.
    // P4.8: also patches the resolution-derived header fields from the
    // dispatch render/upscale sizes (rw,rh,uw,uh).
    bool PatchFrameCbvs(int ring, float jx, float jy, float mvx, float mvy,
                        float mvjcx, float mvjcy, uint32_t reset,
                        float preExp, float prevPreExp,
                        uint32_t rcasEnabled, float rcasSharpness, std::string* err,
                        uint32_t rw = 1280, uint32_t rh = 720,
                        uint32_t uw = 1920, uint32_t uh = 1080);
    // P4.5: maps a caller depth resource's REAL DXGI format to a compatible
    // depth-read SRV view (the FFX declaration can't be trusted for the view:
    // live depth is R32G8X24_TYPELESS declared as R32_FLOAT). Returns false
    // for unknown layouts (fail-closed: no invalid view, no device removal).
    static bool DepthSrvViewFormat(DXGI_FORMAT real, DXGI_FORMAT* view);
    // Records the full frame (PRE -> PASS_1..25 -> POST) onto a caller command
    // list with internal state transitions. Caller resources must already be
    // in SHADER_READ (inputs) / UAV (output) states. PRE/POST dispatch dims
    // derive from the actual output texture (ceil(uw/16),ceil(uh/16) and
    // ceil(uw/32),ceil(uh/32); Quality 1920x1080 -> 120,68,1 / 60,34,1);
    // middle passes keep their fixed working-res dispatches.
    bool RecordFrameDispatch(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                             int ring, std::vector<PassReport>* reports, std::string* err,
                             bool autoExposure = false,
                             bool sharpen = false, float sharpness = 0.0f,
                             float sharpenPreExposure = 1.0f,
                             float aePreExposure = 1.0f,
                             uint32_t renderW = 0, uint32_t renderH = 0);
    // P4.6/AE-live: runs the proven AE kernel (ae_ours, stock ebd1c205 +
    // the viewport bounds guard, exact-size-identical) ahead of PRE when the
    // game sets autoExposure. Owns
    // the 26063-exact root (UAV3 u0-u2 + SRV1 t0 + root CBV b0), the
    // AutoExposureSPDConstants staging (ffxSpdSetup from the actual render
    // size + preExposure), and the 20x12-class dispatch (ceil(w/64),
    // ceil(h/64)). Writes aeTex_ (u2: current/previous exposure), which the
    // caller feeds back as b.expoTex (PRE/POST t17, CAS t6). Untouched when
    // autoExposure is false: the no-AE path is byte-identical to before.
    bool RecordAutoExposure(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                            float preExposure, std::string* err,
                            uint32_t renderW = 0, uint32_t renderH = 0);
    // Stock 2x1 [current, previous] exposure layout: the PRE/POST shaders read
    // r_auto_exposure_texture[int2(1,0)] as the previous exposure for the
    // history/reproj rescale. A 1-wide caller exposure (OptiScaler AE_Dx12
    // writes 1x1, the stock FFX contract) leaves that read out of bounds -> 0
    // -> expRatio inf, which rescales history/reproj into garbage (blocky).
    // Copies the 1x1 texel into a provider-owned 2x1 ping-pong whose texel 1
    // carries the previous frame's value, and returns that as *out.
    bool MirrorGameExposure(ID3D12GraphicsCommandList* cl, ID3D12Resource* src,
                            ID3D12Resource** out, std::string* err);
    // P4.9 CAS sharpen (stock FSR4 RCAS_PASS, linear/no-AE variant): runs
    // ONLY when the dispatch sets enableSharpening AND sharpness > 0.
    // Reads the POST output from the internal temp (casTemp_) + exposure,
    // writes the caller output. Self-contained: owns its heap views, its
    // 32-B CB staging (FsrRcasCon(-2*sharpness+2) + preExposure, mirroring
    // stock's RcasConstants layout), and the temp UAV->SRV->UAV cycle.
    // When never called, the frame path is bit-identical to the no-CAS build.
    bool RecordCasSharpen(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                          float sharpness, float preExposure, std::string* err);
#if FSR411_LITE_1080
    // V4 temporal reuse (FSR411_REUSE_MODE=1, opt-in, default off): on odd
    // frames (never the reset frame) the chain is replaced by one lightweight
    // pass that warps the previous history with the depth-dilated motion
    // vector, clamps it to the local 3x3 low-res neighbourhood and falls back
    // to a 4-tap Gaussian upscale of the current colour off-screen.
    bool RecordReuse(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                     int ring, bool toCasTemp, std::string* err);
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER
    // V5 checkerboard mode 3 (FSR411_REUSE_MODE=3, opt-in, default off): every
    // frame refreshes the active 50% 16x16-cell (half-res) checkerboard tiles
    // through the tiled chain and fills the inactive tiles with an MV-warped
    // previous history/recurrent (RGB + recurrent warp, same math as mode 1).
    // Blobs are compiled against each target's own t18 layout: vega_fast uses
    // its packed-FP16 checker shaders, generic uses tile-mapped generic passes
    // (std int8 t18), and fp32-exact uses tile-mapped fp32_exact passes
    // (vega_fp32 t18). Targets without FSR411_CHECKER never compile this code.
    bool RecordCheckerWarp(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                           int ring, bool toCasTemp, std::string* err);
    // Active-tile dispatch geometry for the tiled passes. vega_fast:
    // pass 2/4/6/7 = pass1/pass2/pass3a/pass3b, 25 = POST_A, 26 = POST_B.
    // generic / fp32-exact: pass 2 = pass1, 4 = pass2, 6 = pass3, 26 = POST.
    // False if the output width does not give an even tile-column count (mode 3
    // falls back).
    bool CheckerTileDispatch(int passNum, uint32_t outW, uint32_t outH,
                             uint32_t dx[3]) const;
    // V6 P6 adaptive checker guard (mode 3 + env FSR411_CHECKER_ADAPT=1): tiny
    // MV-magnitude reduce pass; the host reads its 16-B readback (non-blocking
    // Map, one frame delayed) and runs the untouched full chain on the next
    // frame when the previous frame was a rapid pan / cut.
    bool RecordCheckerGuard(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                            int ring, std::string* err);
    // Lazily creates the mode-3 checkerboard shells (rec2Tex_, tiled/POST_B/
    // warp PSOs for all 4 seam variants, adaptive guard shells). Called from
    // CreateFrameShells when mode 3 is active at create time and from
    // RecordFrameDispatch when a live UI/hot-reload change selects it.
    bool EnsureCheckerShells(uint32_t maxUpW, uint32_t maxUpH, std::string* err);
#endif
    // CPU mirror of stock FsrRcasCon (+preExposure row): fills the 32-B
    // RcasConstants block. Bit-exact vs stock: con[0] is exp2f of the
    // remapped stops (same CRT), con[1] RNE half-pack (shader-dead: the
    // compiled kernel only consumes dword 0), con[2..3]/pad zero.
    static void CasConstants(float sharpness, float preExposure, uint32_t outCon[4],
                             float* outPreExposure);
    ID3D12Resource* aeExposureTex() const { return aeTex_; }
    ID3D12Device* device() const { return device_; }
    ID3D12Resource* frameHistory() const { return histTex_; }
    ID3D12Resource* frameRecurrent() const { return recTex_; }
    ID3D12Resource* frameReproj() const { return reprojTex_; }
    ID3D12Resource* frameExposureOnes() const { return expoOnesTex_; }

    bool is_drs() const { return isDrs_; }
    bool is_ultra_performance() const { return isUltraPerformance_; }
    ID3D12Resource* scratch() const { return scratch_; }
    ID3D12Resource* initializer() const { return initializer_; }
    int weight_slot_count() const { return weightSlotCount_; }
    int active_weight_slot() const { return activeWeightSlot_; }
    ID3D12Resource* active_weight_resource() const {
        return weightSlots_[(activeWeightSlot_ >= 0 && activeWeightSlot_ < weightSlotCount_)
                                ? activeWeightSlot_ : 0];
    }
    ID3D12Resource* tensor_cb() const { return tensorCb_; }
    ID3D12Resource* framePreCbv0() const { return framePreCbv_[0]; }
    ID3D12DescriptorHeap* heap() const { return heap_; }
    ImgClass img_class() const { return imgClass_; }
    uint64_t scratch_size() const { return scratchSize_; }
    int active_pass_count() const { return activeCount_; }
    uint32_t pso_created_count() const { return psoCreated_; }
    uint32_t pso_total() const { return psoTotal_; }

private:
    bool CreateRootSignatures(std::string* err);
    bool CreateCommonResources(std::string* err);
    bool CreateCommonViews(std::string* err);
    bool BuildPsoForEntry(int index, int colorspace, ID3D12PipelineState** out,
                          std::string* err) const;
    bool RecreateColorspacePsos(int colorspace, bool autoExposure, std::string* err);
    void BindRoot(ID3D12GraphicsCommandList* cl, RootSig root);
    int FindPassIndex(const char* pix_pass) const;
    bool CheckClassComplete(std::string* err) const;

    ID3D12Device* device_ = nullptr;
    Config cfg_;
    uint32_t descriptorSize_ = 64;
    // Create-time image class (from cfg maxima): selects the scratch size,
    // the active dispatch table, and the tensor-CBV pyramid. 1080 defaults
    // keep every existing path byte-identical.
    ImgClass imgClass_ = ImgClass::C1080;
    int colorspace_ = 0;        // FFX_MLSR_COLORSPACE for PRE + POST + RCAS
    bool autoExposure_ = false; // create-time FFX_UPSCALE_ENABLE_AUTO_EXPOSURE
    bool isDrs_ = false;  // latched from Config::isDrs at Init; pins DRS tables
    bool isUltraPerformance_ = false;  // latched 3x preset; pins UP table
    // Active DRS output size for the Drs2160Dispatch override (defaults to
    // the create-time max upscale; re-latched per frame from the output
    // texture). Only read when isDrs_ && imgClass_ == C2160; every other
    // path dispatches verbatim table values, byte-identical to before.
    uint32_t drsOutW_ = 0;
    uint32_t drsOutH_ = 0;
    // UP dispatch geometry latch (create-time max upscale; UP outputs are
    // fixed at create, unlike DRS). Only read when isUltraPerformance_.
    uint32_t upOutW_ = 0;
    uint32_t upOutH_ = 0;
    // Lite per-frame output latch for dynamic sub-class dispatch & tensor CBV
    // scaling (e.g. 720p or 1055p inside 1080 class, 1440p inside 2160 class).
    uint32_t liteOutW_ = 0;
    uint32_t liteOutH_ = 0;
    uint32_t liteTensorW_ = 0;
    uint32_t liteTensorH_ = 0;
    bool PatchLiteTensorCb(std::string* err);
    // Resolves one pass dispatch: verbatim table values except on the
    // DRS-2160 path, which derives grids from drsOutW_/drsOutH_ (PRE =
    // ceil(out/16), POST = ceil(out/32), middles via Drs2160Dispatch).
    // Fail-closed with an explicit per-pass message when no rule applies.
    bool ResolveDispatch(int passNum, const struct fsr411_pass_entry& e,
                         uint32_t dx[3], std::string* err);
    // Stages the 17 live tensor-CBV uint4 x/y from drsOutW_/drsOutH_ on the
    // DRS-2160 path, using the capture-decoded slot map (full {1,14,15,16} =
    // upscale; half {0,2,3,12,13} = upscale/2; quarter {4,5,6,10,11} =
    // upscale/4; eighth {7,8,9} = upscale/8; z/w are 0 in every captured
    // slice, verified identical across the 1080/2160/4320 embeddings).
    // No-op (returns true, touches nothing) on every other path. Upload-heap
    // write: lands before the caller submits the recorded list (the frame
    // path records then submits sequential fenced frames).
    bool PatchDrsTensorCb(std::string* err);
    uint64_t scratchSize_ = kScratchSize;
    const struct fsr411_pass_entry* activeTable_ = nullptr;
    int activeCount_ = 0;

    // Root signatures (measured, PIX obj ids in comments)
    ID3D12RootSignature* rootEpi_ = nullptr;      // 26033: UAV12 + root CBV b0
    ID3D12RootSignature* rootCompute_ = nullptr;  // 26039: UAV12 + SRV19 + root CBV b0
    ID3D12RootSignature* rootNoCbv_ = nullptr;    // 26044: UAV12 + SRV19
    ID3D12RootSignature* rootPost_ = nullptr;     // 26065: UAV12 + SRV18 + root CBV b1
    ID3D12RootSignature* rootPre_ = nullptr;      // 26176: UAV12 + SRV19 + root CBV b1 + static sampler (b0 unbound)

    // Resources
    ID3D12Resource* scratch_ = nullptr;       // 20,880,256 B arena (planes 0 / 8,342,464, stride 15,392)
    ID3D12Resource* initializer_ = nullptr;   // t18: 131,072 B (slot 0)
    // Multi-slot weight tables (OptiScaler "Weights" dropdown): slot 0 is
    // initializer_; extra slots are separate kInitializerSize buffers bound
    // into the per-frame heaps by BuildFrameHeaps (instant per-frame swap).
    static constexpr int kMaxWeightSlots = 16;
    ID3D12Resource* weightSlots_[kMaxWeightSlots] = {};
    int weightSlotCount_ = 1;
    int activeWeightSlot_ = 0;
    ID3D12Resource* tensorCb_ = nullptr;      // CsTensorSizes 272/512 B
    ID3D12DescriptorHeap* heap_ = nullptr;    // 31 descriptors: UAV12 [0..11], SRV19 [12..30]

    // PSO cache indexed by pass_table.h order
    std::vector<ID3D12PipelineState*> psos_;
    std::vector<PassClass> classes_;
    uint32_t psoCreated_ = 0;
    uint32_t psoTotal_ = 0;

    // P3: typed PRE/POST sets (raw pointers; created in Create*Resources)
    ID3D12Resource* preSrv_[19] = {};   // t0,t1,t2,t3,t4,t17 typed; others alias initializer_
    ID3D12Resource* preUav_[12] = {};   // u3 typed RGBA16F; others alias scratch_
    ID3D12DescriptorHeap* preHeap_ = nullptr;   // 31
    ID3D12Resource* preCbv1_ = nullptr;         // 35584 B export, bound whole
    ID3D12Resource* postSrv_[18] = {};  // t3,t9,t17 typed; others alias initializer_
    ID3D12Resource* postUav_[12] = {};  // u1/u2/u6 typed; others alias scratch_
    ID3D12DescriptorHeap* postHeap_ = nullptr;  // 30
    ID3D12Resource* postCbv1_ = nullptr;        // 24576 B export, bound whole
    // P4 frame path: internal persistent textures + ring heaps + active select
    ID3D12Resource* histTex_ = nullptr;    // 1920x1080 RGBA16F history (t0/u1)
    ID3D12Resource* recTex_ = nullptr;     // 1920x1080 RGBA8 recurrent (t4/u6)
    ID3D12Resource* reprojTex_ = nullptr;  // 1920x1080 RGBA16F reproj (u3/t9)
    ID3D12Resource* expoOnesTex_ = nullptr;// 2x1 R32F exposure=1.0 fallback
    ID3D12Resource* expoMirror_[2] = {};   // 2x1 [current, previous] mirror of a 1-wide caller exposure (caller format)
    DXGI_FORMAT expoMirrorFmt_ = DXGI_FORMAT_UNKNOWN;
    int expoMirrorCur_ = 0;
    bool expoMirrorValid_ = false;
    ID3D12DescriptorHeap* framePreHeap_[3] = {};
    ID3D12DescriptorHeap* framePostHeap_[3] = {};
    // Middle-pass heap ring (pass1..8 bind the common raw layout: 12 raw UAV
    // scratch + 19 raw SRV weight table). Ring-tripled like the frame heaps so
    // the active weight slot's SRV can be swapped per frame without racing an
    // in-flight command list.
    ID3D12DescriptorHeap* midHeap_[3] = {};
    ID3D12DescriptorHeap* activePreHeap_ = nullptr;   // default: fixture heaps
    ID3D12DescriptorHeap* activePostHeap_ = nullptr;
    ID3D12DescriptorHeap* activeMidHeap_ = nullptr;   // null = common fixture heap_
    // P4.1 live constants: ring-tripled upload CBVs (3x pre 35584 B + 3x post
    // 24576 B) seeded from the measured exports. Per-frame fields (jitter @+24,
    // mv_scale @+32, MV jitter cancellation @+56, reset @+72, preExposure @+84,
    // prevPreExposure @+88; pre has a second header block @+11072) are patched
    // from the dispatch descriptor before recording. Tripled so an in-flight
    // frame's constants are never clobbered by the next dispatch.
    // P4.8: resolution-derived fields share the same headers (1/upscale @+0,
    // ratio @+8, render/upscale @+16, upscale float @+40, render float @+48,
    // upscale/render ints @+64/+76/+80) and are patched from the dispatch
    // render/upscale sizes (decoded from the Quality cbv1.bin capture:
    // row0 = 1/uw,1/uh,uw/rw,uh/rh; row1 = rw/uw,rh/uh,jx,jy; row2 =
    // mvx,mvy,uw,uh; row3 = rw,rh,mvjcx,mvjcy; row4 = uw,uh,reset,rw;
    // row5 = rh,preExp,prevPreExp,0). Tensor CB (960x540 working) and
    // middle-pass dispatches stay fixed: scratch planes are working-res
    // sized for the 1080p class, independent of the render preset.
    ID3D12Resource* framePreCbv_[3] = {};
    ID3D12Resource* framePostCbv_[3] = {};
    ID3D12Resource* activePreCbv_ = nullptr;   // null = P3 fixture buffer
    ID3D12Resource* activePostCbv_ = nullptr;
    // AE-live auto-exposure (flag-gated): the proven kernel (ae_ours,
    // stock ebd1c205 + the viewport bounds guard, exact-size-identical)
    // under the 26063-exact root
    // (UAV table u0-u2 + SRV table t0 + root CBV b0; the EPI-shaped root
    // rejects this shader at PSO create with E_INVALIDARG - no SRV table).
    // u0 = 1x1 R32_UINT atomic, u1 = 80x45 R32_FLOAT tile means (covers every
    // class: 5120x2880 -> 80x45 tiles max), u2 = aeTex_ (2x1 R32F exposure).
    // 4-desc heap rewritten per AE dispatch + 256-B CBV upload staging the
    // 32-B AutoExposureSPDConstants. Idle state: all three UAV (mirrors
    // reproj); aeTex_ flips UAV->SRV for PRE/POST and back per AE frame.
    ID3D12RootSignature* rootAe_ = nullptr;
    ID3D12PipelineState* aePSO_ = nullptr;
    ID3D12Resource* aeTex_ = nullptr;
    ID3D12Resource* aeAtomic_ = nullptr;
    ID3D12Resource* aeMip5_ = nullptr;
    ID3D12Resource* aeCbv_ = nullptr;
    ID3D12DescriptorHeap* aeHeap_ = nullptr;
    // P4.9 CAS sharpen shells (allocated always, dispatched only when the
    // frame asks for sharpening): the shared compute root (26039: UAV12 +
    // SRV19 + root CBV b0) already spans the shader's u11/t6/t18/b0 binding,
    // so no new root signature (a minimal table would NOT cover u11/t18).
    // CAS PSO, RGBA16F temp at max upscale (POST u2 redirect target, mirrors
    // stock rw_output_color_for_rcas), 31-desc heap rewritten per sharpened
    // dispatch (out at u11, expo at t6, temp at t18; dummies elsewhere),
    // 32-B upload CB. Idle state: temp UAV.
    ID3D12PipelineState* casPSO_ = nullptr;
    ID3D12Resource* casTemp_ = nullptr;
    ID3D12DescriptorHeap* casHeap_ = nullptr;
    ID3D12Resource* casCbv_ = nullptr;
    bool BuildCasHeap(const FrameBindings& b, std::string* err);
    bool StageCasCb(float sharpness, float preExposure, std::string* err);
#if FSR411_LITE_1080
    // V4 temporal reuse: PSO per colourspace, 31-desc heap, ping-pong history
    // (histTex_ <-> hist2Tex_ after a reuse frame), env-gated parity counter.
    ID3D12PipelineState* reusePSO_[4] = {};
    ID3D12DescriptorHeap* reuseHeap_ = nullptr;
    ID3D12Resource* hist2Tex_ = nullptr;
    uint32_t reuseCount_ = 0;
    bool reuseMode_ = false;
    bool lastReset_ = false;
#endif
#if FSR411_LITE_1080 && FSR411_CHECKER
    // V5 checkerboard mode 3 (env FSR411_REUSE_MODE=3): PSOs for the tiled
    // neural passes (vega_fast index 0..4 = pass1, pass2, pass3a, pass3b,
    // POST_A; generic / fp32-exact index 0..2 = pass1, pass2, pass3) and the
    // output pass (vega_fast POST_B; generic / fp32-exact POST) / warp per
    // coloursource, each x2 parity; rec2Tex_ is the RGBA8 recurrent ping-pong
    // spare (mode 1 never touches it).
    bool checkerMode_ = false;
    bool checkerActive_ = false;
    uint32_t checkerParity_ = 0;
    uint32_t checkerFrame_ = 0;
    ID3D12Resource* rec2Tex_ = nullptr;
    // V6 P6 adaptive checker guard + warp seam experiment (env-gated, mode 3):
    // checkerAdapt_ = FSR411_CHECKER_ADAPT (guard active), checkerAdaptThr_ =
    // mean |vel|_uv threshold (FSR411_CHECKER_ADAPT_THR, default 0.0125),
    // checkerFeather_ = FSR411_CHECKER_FEATHER bitmask patched into the POST CB
    // pad word (+100): 1 = 1-px boundary feather, 2 = motion/depth disocclusion
    // confidence. guardOut_ (default heap raw UAV) + guardRb_ (readback) hold
    // the 16-B guard result; guardHave_ = at least one guard dispatch recorded.
    bool checkerAdapt_ = false;
    bool checkerAdaptLog_ = false;
    float checkerAdaptThr_ = 0.0125f;
    uint32_t checkerFeather_ = 0;
    bool guardHave_ = false;
    uint32_t checkerFullCount_ = 0;
    uint32_t checkerFrames_ = 0;
    ID3D12PipelineState* guardPSO_ = nullptr;
    ID3D12Resource* guardOut_ = nullptr;
    ID3D12Resource* guardRb_ = nullptr;
    ID3D12DescriptorHeap* guardHeap_ = nullptr;  // own 31-desc heap (the warp
                                                 // shares reuseHeap_ in-frame)
    ID3D12PipelineState* checkerPSO_[5][2] = {};
    // vega_fast: POST_B; generic / fp32-exact: POST (single output pass).
    ID3D12PipelineState* checkerPostPSO_[4][2] = {};
    // [colorspace][parity][seam variant 0..3]; selected by checkerFeather_ & 3.
    ID3D12PipelineState* checkerWarpPSO_[4][2][4] = {};
    bool checkerShellsBuilt_ = false;
#endif
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    // Opt-in 0.5x strided neural grid (fast_grid / FSR411_NEURAL_GRID=1).
    // Shells are created lazily by EnsureGridShells only when enabled; the
    // default and checkerboard paths stay byte-identical.
    int neuralGridMode_ = 0;
    int ghostGuardMode_ = 0;
    int histFilterMode_ = 1;   // 0 = bilinear history (baseline), 1 = lap5 5-tap unsharp
    bool gridShellsBuilt_ = false;
    bool gridActive_ = false;             // latched per frame in RecordFrameDispatch
    uint32_t gridW_ = 0, gridH_ = 0;      // workW x workH reduced cells
    uint32_t steerW_ = 0, steerH_ = 0;    // 2*workW x 2*workH steer grid
    ID3D12Resource* steerTex_ = nullptr;    // RGBA8_UNORM steer grid (u4/t10)
    ID3D12Resource* recGridTex_ = nullptr;  // RGBA8_UNORM rec grid prev (PRE t4)
    ID3D12Resource* recGrid2Tex_ = nullptr; // RGBA8_UNORM rec grid curr (POST_A u5)
    ID3D12Resource* gridHistTex_ = nullptr;  // R10G10B10A2_UNORM history prev (PRE/POST_B t0)
    ID3D12Resource* gridHist2Tex_ = nullptr; // R10G10B10A2_UNORM history curr (POST_B u1)
    ID3D12PipelineState* preGridPSO_[4] = {};   // [colorspace]
    ID3D12PipelineState* postAGridPSO_ = nullptr;
    ID3D12PipelineState* postBGridPSO_[4] = {}; // [colorspace]
    ID3D12PipelineState* postBGridGgPSO_[4] = {}; // [colorspace], 9-tap ghost-guard
    ID3D12PipelineState* postBGridLap5PSO_[4] = {}; // [colorspace], lap5 history filter
    ID3D12PipelineState* postBGridGgLap5PSO_[4] = {}; // [colorspace], ghost-guard + lap5
    bool EnsureGridShells(uint32_t maxUpW, uint32_t maxUpH, std::string* err);
    void ReleaseGridShells();
#endif
    // immediate-execution support
    ID3D12CommandQueue* queue_ = nullptr;
    ID3D12CommandAllocator* alloc_ = nullptr;
    ID3D12GraphicsCommandList* immList_ = nullptr;
    bool immOpen_ = false;   // true while immList_ is open for recording
    // Buffers are created COMMON (UAV/NON_PIXEL initials are ignored for
    // buffers); track the real state across uploads.
    D3D12_RESOURCE_STATES scratchState_ = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES initializerState_ = D3D12_RESOURCE_STATE_COMMON;
    ID3D12Fence* fence_ = nullptr;
    void* fenceEvent_ = nullptr;
    // ORACLE_STAGES debug: GPU timestamp queries only (TsMark/TsResolve).
    bool dbgStages_ = false;
    // ORACLE_DUMPSTAGE debug: per-frame scratch snapshots (0=post-PRE,
    // 1..8=after middle pass N, 9=post-POST_A, 10=post-POST_B), recorded
    // inline on the caller list, hashed/read by the caller after its fence.
    bool dbgStageCopy_ = false;
    uint32_t skipCount_ = 0;  // V3 experiment: frame-skip parity counter
    ID3D12Resource* dbgRb_[16] = {};
    bool RecordStageCopy(ID3D12GraphicsCommandList* cl, int idx, std::string* err);
    // ORACLE_STAGES: GPU timestamp pairs around every pass (prove execution).
    ID3D12QueryHeap* tsHeap_ = nullptr;
    ID3D12Resource* tsResolve_ = nullptr;
    int tsSlot_ = 0;
    bool TsEnsure(std::string* err);
    void TsMark(ID3D12GraphicsCommandList* cl);
    bool ResolveTimestamps(ID3D12GraphicsCommandList* cl, std::string* err);
    uint64_t fenceValue_ = 0;
};

}  // namespace fsr411
