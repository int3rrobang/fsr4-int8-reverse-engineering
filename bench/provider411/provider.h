// 4.1.1 FFX-compatible provider - host dispatch + frame path.
// See docs/PROVIDER_411_INTEGRATION.md for the integration story.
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

struct ID3D12Device;
struct ID3D12RootSignature;
struct ID3D12PipelineState;
struct ID3D12Resource;
struct ID3D12DescriptorHeap;
struct ID3D12GraphicsCommandList;
struct ID3D12CommandQueue;
struct ID3D12Fence;

namespace fsr411 {

// Measured scratch/initializer geometry (Quality 960x540 transaction).
constexpr uint64_t kScratchSize = 20880256ull;
constexpr uint64_t kInitializerSize = 131072ull;   // t18
constexpr uint64_t kTensorCbSize = 512ull;         // 272 B live (17 x uint4)
constexpr uint32_t kHeapDescriptors = 31;          // 12 UAV (u0..u11) + 19 SRV (t0..t18)

enum class PassClass {
    Unvalidated = 0,   // refuses activation unless Config::allow_unvalidated
    ExactReplay = 1,   // AMD container, 0-mismatch replayed vs PIX capture
    Exact411 = 2,      // our kernel, byte-identical to AMD on same prestate
};

enum class RootSig { Pre = 0, Epi, Compute, NoCbv, Post };

struct Config {
    bool allow_unvalidated = false;   // research opt-in (fail-closed gate)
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
    // Creates root signatures + common resources (scratch arena, t18, CBV).
    bool Init(ID3D12Device* device, const Config& cfg, std::string* err);
    // Creates the compute PSO for every pass in pass_table.h.
    bool CreatePassPSOs(std::string* err, std::vector<PassReport>* reports = nullptr);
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
    // Writes the synthesized CsTensorSizes slice (272 B, 17 slots x (w,h,0,0);
    // slot->pyramid-level layout measured, values from the working class) into
    // the tensor CBV.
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
    // ORACLE_STAGES debug: enable inline scratch snapshots + hash them.
    void set_dbg_stages(bool v) { dbgStages_ = v; }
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
    bool CreateFrameShells(const uint8_t* preCbv, size_t npre,
                           const uint8_t* postCbv, size_t npost,
                           const uint8_t* tensor, size_t ntensor,
                           const uint8_t* t18, size_t nt18,
                           std::string* err, uint32_t maxUpW = 1920,
                           uint32_t maxUpH = 1080);
    // Zeros history/recurrent/reproj (first frame + reset) via the immediate
    // queue. Leaves them in UAV state (dispatch-start state).
    bool ZeroFrameState(std::string* err);
    // Writes caller+internal views into ring set [0..2] and activates it for
    // RecordPre/RecordPost. UseFrameHeaps(-1) restores fixture heaps (P3).
    bool BuildFrameHeaps(const FrameBindings& b, int ring, std::string* err);
    void UseFrameHeaps(int ring);
    // P4.1: patches the per-frame live constants (jitter, mv scale/cancel,
    // reset, preExposure pair) into ring set [0..2] from dispatch values.
    // P4.8: also patches the resolution-derived header fields from the
    // dispatch render/upscale sizes (rw,rh,uw,uh).
    bool PatchFrameCbvs(int ring, float jx, float jy, float mvx, float mvy,
                        float mvjcx, float mvjcy, uint32_t reset,
                        float preExp, float prevPreExp, std::string* err,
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
                             bool autoExposure = false);
    // P4.6: runs the approximate AE kernel (color -> aeTex_) ahead of PRE.
    bool RecordAutoExposure(ID3D12GraphicsCommandList* cl, const FrameBindings& b,
                            std::string* err);
    ID3D12Resource* aeExposureTex() const { return aeTex_; }
    ID3D12Device* device() const { return device_; }
    ID3D12Resource* frameHistory() const { return histTex_; }
    ID3D12Resource* frameRecurrent() const { return recTex_; }
    ID3D12Resource* frameReproj() const { return reprojTex_; }
    ID3D12Resource* frameExposureOnes() const { return expoOnesTex_; }

    ID3D12Resource* scratch() const { return scratch_; }
    ID3D12Resource* initializer() const { return initializer_; }
    ID3D12Resource* tensor_cb() const { return tensorCb_; }
    ID3D12Resource* framePreCbv0() const { return framePreCbv_[0]; }
    ID3D12DescriptorHeap* heap() const { return heap_; }
    uint32_t pso_created_count() const { return psoCreated_; }
    uint32_t pso_total() const { return psoTotal_; }

private:
    bool CreateRootSignatures(std::string* err);
    bool CreateCommonResources(std::string* err);
    bool CreateCommonViews(std::string* err);
    void BindRoot(ID3D12GraphicsCommandList* cl, RootSig root);
    int FindPassIndex(const char* pix_pass) const;

    ID3D12Device* device_ = nullptr;
    Config cfg_;
    uint32_t descriptorSize_ = 64;

    // Root signatures (measured, PIX obj ids in comments)
    ID3D12RootSignature* rootEpi_ = nullptr;      // 26033: UAV12 + root CBV b0
    ID3D12RootSignature* rootCompute_ = nullptr;  // 26039: UAV12 + SRV19 + root CBV b0
    ID3D12RootSignature* rootNoCbv_ = nullptr;    // 26044: UAV12 + SRV19
    ID3D12RootSignature* rootPost_ = nullptr;     // 26065: UAV12 + SRV18 + root CBV b1
    ID3D12RootSignature* rootPre_ = nullptr;      // 26176: UAV12 + SRV19 + root CBV b1 + static sampler (b0 unbound)

    // Resources
    ID3D12Resource* scratch_ = nullptr;       // 20,880,256 B arena (planes 0 / 8,342,464, stride 15,392)
    ID3D12Resource* initializer_ = nullptr;   // t18: 131,072 B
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
    ID3D12DescriptorHeap* framePreHeap_[3] = {};
    ID3D12DescriptorHeap* framePostHeap_[3] = {};
    ID3D12DescriptorHeap* activePreHeap_ = nullptr;   // default: fixture heaps
    ID3D12DescriptorHeap* activePostHeap_ = nullptr;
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
    // P4.6 approximate auto-exposure (flag-gated): minimal util root sig
    // (SRV table + UAV table + 2 root constants) + AE PSO + 2x1 R32F target +
    // 2-desc heap rewritten per AE dispatch. Idle state: UAV (mirrors reproj).
    ID3D12RootSignature* rootUtil_ = nullptr;
    ID3D12PipelineState* aePSO_ = nullptr;
    ID3D12Resource* aeTex_ = nullptr;
    ID3D12DescriptorHeap* aeHeap_ = nullptr;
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
    // ORACLE_STAGES debug: per-frame scratch snapshots (post-PRE/MID/POST),
    // recorded inline on the caller list, hashed by the caller after its fence.
    bool dbgStages_ = false;
    ID3D12Resource* dbgRb_[3] = {};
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
