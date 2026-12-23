#pragma once
#include "d3d12_context.h"
#include "pass_config.h"
#include <vector>
#include <string>
#include <cstdint>

struct PreConstants {
    static constexpr uint32_t Width = 1920;
    static constexpr uint32_t Height = 1080;
    static constexpr uint32_t DispatchX = 120;
    static constexpr uint32_t DispatchY = 68;
    static constexpr uint32_t ThreadGroupX = 256;
    static constexpr uint64_t ScratchSize = 20880256ull;
};

struct PreProfile {
    std::string name;
    uint32_t widthLR;
    uint32_t heightLR;
};

PreProfile ParsePreProfile(const std::string& name);

// Velocity divergence modes for pre harness.
// Effective pixel displacement after shader's mv_scale * dstSize math.
// With current harness (mv_scale = 1/1920, 1/1080, dstSize=1920x1080 => factor 1.0), encoded velocity = displacement.
// For low-res MV (mv_scale=1/1280 => factor 1.5), encoded = displacement /1.5. Harness documents current factor and uses direct mapping.
// All modes are deterministic given seed; other pre resources (history/depth/etc) stay fixed unless mode requires otherwise.
enum class PreVelocityMode {
    Zero,
    Uniform,
    Smooth,
    BlockRandom,
    LaneRandomSmall,
    LaneRandomLarge,
    Correlated,
    Worst
};
PreVelocityMode ParsePreVelocityMode(const std::string& s);
std::string ToString(PreVelocityMode m);
uint16_t FloatToHalf(float f);
float HalfToFloat(uint16_t h);

struct Pass9Constants {
    static constexpr uint64_t ScratchSize = 20880256ull;
    static constexpr uint64_t InitializerSize = 89216ull;
    static constexpr uint64_t Input0Offset = 12441600ull; // 240*135*64 input residual
    static constexpr uint64_t Input0Size   = 240ull*135*64; // 2073600
    static constexpr uint64_t InputAddOffset = 8294400ull; // 480*270*32 skip
    static constexpr uint64_t InputAddSize   = 480ull*270*32; // 4147200
    static constexpr uint64_t OutputOffset = 16588800ull;
    static constexpr uint64_t OutputSize   = 480ull*270*32; // 4147200

    static constexpr uint32_t DispatchX = 30;
    static constexpr uint32_t DispatchY = 17;
    static constexpr uint32_t DispatchZ = 1;

    static constexpr uint32_t ThreadGroupX = 8;
    static constexpr uint32_t ThreadGroupY = 8;
    static constexpr uint32_t ThreadGroupZ = 1;
};

struct TimingStats {
    double median_us = 0;
    double mean_us = 0;
    double p05_us = 0;
    double p95_us = 0;
    double min_us = 0;
    double max_us = 0;
    double stdev_us = 0;
    std::vector<double> per_iter_us;
};

struct PixCbvSlice {
    std::string registerName;
    int rootParam = -1;
    int space = 0;
    uint64_t resource = 0;
    uint64_t gpuVaOffset = 0;
    uint64_t sizeBytes = 0;
    std::string sizeBasis;
    bool sizeSupported = false;
};

struct PixContractResource {
    uint64_t id = 0;
    std::string format;
    std::string dimension;
    uint32_t width = 0;
    uint32_t height = 1;
    uint64_t bufferSize = 0;
    bool isBuffer = false;
    std::vector<std::string> flags;
    std::string descriptor;
    std::string descriptorFormat;
    std::string descriptorDimension;
    std::string table;
    int descriptorIndex = -1;
    std::string expectedState;
};

struct PixDescriptorTable {
    uint64_t base = 0;
    uint32_t count = 0;
    int rootParam = -1;
    std::string rangeType;
};

struct PixStateResource {
    uint64_t id = 0;
    std::string filename;
    std::string dataPath;
    std::string format;
    std::string dimension;
    uint32_t width = 0;
    uint32_t height = 1;
    uint64_t bufferSize = 0;
    bool isBuffer = false;
    bool preInput = false;
    bool cbvOnly = false;
    std::string descriptor;
    std::string table;
    std::string phase;
    std::string stage;
    std::vector<PixCbvSlice> cbvSlices;
    std::vector<uint8_t> data;
};

struct PixDescriptorBinding {
    std::string table;
    std::string descriptor;
    std::string format;
    std::string dimension;
    int descriptorIndex = -1;
    uint64_t resource = 0;
};

struct PixCapturePair {
    std::string contractPath;
    std::string stateManifestPath;
    std::string captureIdentity;
    std::string captureRoot;
    uint64_t globalId = 0;
    uint64_t commandList = 0;
    uint64_t pipelineState = 0;
    uint64_t rootSignature = 0;
    uint32_t dispatch[3] = {0, 0, 0};
    uint64_t heapDescriptorCount = 0;
    PixDescriptorTable uavTable;
    PixDescriptorTable srvTable;
    std::vector<PixDescriptorBinding> descriptorBindings;
    std::vector<PixContractResource> resources;
    std::vector<PixCbvSlice> cbvSlices;
    std::vector<PixStateResource> stateResources;
};

PixCapturePair LoadPixContractState(const std::string& contractPath, const std::string& stateManifestPath);

struct BenchmarkResult {
    int pass = 9;
    std::string preset = "n/a";
    std::string shader_path;
    std::string shader_sha256;
    uint64_t shader_size = 0;
    bool correct = false;
    uint32_t mismatches = 0;
    uint64_t first_mismatch_offset = UINT64_MAX;
    int32_t expected_val = 0;
    int32_t actual_val = 0;
    std::string output_sha256;
    // Cross-track semantic taxonomy (m411 populates these; other modes keep their
    // historical JSON shape because WriteResultJson emits them only for pass 411).
    int model_family = 402;
    int semantic_target = 402;
    std::string reference_oracle = "none";
    std::string correctness_class = "UNVALIDATED_402";
    std::string inspiration = "none";
    std::string reference_sha256;
    uint64_t reference_mismatches = 0;
    TimingStats timing;
    uint32_t warmup = 0;
    uint32_t iterations = 0;
    uint64_t scratchSize = Pass9Constants::ScratchSize;
    uint64_t initializerSize = Pass9Constants::InitializerSize;
    uint32_t dispatch[3] = {Pass9Constants::DispatchX, Pass9Constants::DispatchY, Pass9Constants::DispatchZ};
    std::string capture_identity;
    std::string capture_contract;
    std::string capture_state_manifest;
    bool capture_exact = false;
    uint32_t captured_post_resources = 0;
};

class Pass9Benchmark {
public:
    D3D12Context& ctx;
    // Resources
    ComPtr<ID3D12Resource> scratchBuffer;        // default UAV
    ComPtr<ID3D12Resource> scratchInitBuffer;    // default with initial data (for reset)
    ComPtr<ID3D12Resource> scratchUpload;        // upload for init
    ComPtr<ID3D12Resource> scratchReadback;      // readback
    ComPtr<ID3D12Resource> initializerBuffer;    // default SRV
    ComPtr<ID3D12Resource> initializerUpload;
    ComPtr<ID3D12Resource> queryHeapReadback;
    ComPtr<ID3D12QueryHeap> queryHeap;

    // Pass0 synthetic input (t0)
    ComPtr<ID3D12Resource> pass0InputBuffer;      // default SRV t0 33M
    ComPtr<ID3D12Resource> pass0InputUpload;      // upload
    ComPtr<ID3D12DescriptorHeap> heapPass0;       // SRV t0 + UAV u1 for pass0 synthetic
    ComPtr<ID3D12RootSignature> rootSigPass0;     // SRV t0 table + UAV u1 table

    // Pass13 post (if wired) resources — standalone harness 120x68 8x8 -- DCE: buffer_fused u0 unused
    ComPtr<ID3D12Resource> postOutputBuffer;       // UAV buffer_fused_quantized_NHWC_output 33M (1920*1080*8*2) -- DCE'd unused after DCE (post_common.hlsli declared but Fused output never stored, only rw_history/mlsr/recurrent). Kept as null, not allocated.
    ComPtr<ID3D12Resource> postOutputReadback;     // readback for same -- DCE'd unused
    ComPtr<ID3D12Resource> postCBuffer;            // CBV b0 256 MLSR_Optimized_Constants
    ComPtr<ID3D12DescriptorHeap> heapPost;         // CBV/SRV/UAV heap for post (CBV b0, SRV t3/t9, UAV u1/u2/u6/u11) -- 7 descriptors (was 16, u0 removed)
    ComPtr<ID3D12RootSignature> rootSigPost;
    // Post output textures (RWTexture2D)
    ComPtr<ID3D12Resource> postHistoryColorTex;    // RWTexture2D<float3> u1 1920x1080
    ComPtr<ID3D12Resource> postMlsrOutputTex;      // RWTexture2D<float3> u2 1920x1080 (display)
    ComPtr<ID3D12Resource> postRecurrent0Tex;      // RWTexture2D<half4> u6 1920x1080
    ComPtr<ID3D12Resource> postHistoryReadback;    // readback staging for history tex
    ComPtr<ID3D12Resource> postMlsrReadback;       // readback for mlsr out tex (11M)
    ComPtr<ID3D12Resource> postRecurrentReadback;  // readback for recurrent

    ComPtr<ID3D12RootSignature> rootSig;
    ComPtr<ID3D12RootSignature> rootSigUavOnly;
    ComPtr<ID3D12RootSignature> rootSigTiled; // for pass11 tiled (CBV b0 + UAV u1)
    ComPtr<ID3D12RootSignature> rootSigSrvAlias; // SRV t1,t2 + UAV u1 for pass6 SRV alias (additive, preserves original)
    ComPtr<ID3D12Resource> tileCBuffer; // 256 bytes CBV for g_tileOffset
    ComPtr<ID3D12DescriptorHeap> cbvHeapTiled; // heap for tiled CBV+UAV
    // Pre (pre.hlsl:main) resources — quality permutation 63e1bed7...
    ComPtr<ID3D12Resource> preHistoryTex; // R16G16B16A16_FLOAT 1920x1080 SRV t0
    ComPtr<ID3D12Resource> preHistoryTexB; // R16G16B16A16_FLOAT 1920x1080 SRV t0 B alt-history seed 0xA2
    ComPtr<ID3D12Resource> preVelocityTex; // R16G16_FLOAT 1280x720 SRV t1 (exact PIX, 5120 pitch)
    ComPtr<ID3D12Resource> preDepthTex; // R32_FLOAT 1280x720 SRV t2 (5120 pitch)
    ComPtr<ID3D12Resource> preInputColorTex; // R11G11B10_FLOAT 1280x720 SRV t3 (DXGI 26, 5120 pitch, exact PIX)
    ComPtr<ID3D12Resource> preRecurrentTex; // R8G8B8A8_UNORM 1920x1080 SRV t4
    ComPtr<ID3D12Resource> preAutoExposureTex; // R32_FLOAT 2x1 SRV t17 (PIX authoritative 2x1, 8B)
    ComPtr<ID3D12Resource> preReprojectedTex; // R16G16B16A16_FLOAT 1920x1080 UAV u3
    ComPtr<ID3D12Resource> preExposureUpload; // dummy
    std::vector<ComPtr<ID3D12Resource>> preUploads; // per-texture upload buffers
    ComPtr<ID3D12Resource> preMlsrConstantsCB; // CBV b0 256
    ComPtr<ID3D12Resource> prePassWeightsCB; // CBV b1 256+32
    ComPtr<ID3D12DescriptorHeap> heapPre; // CBV_SRV_UAV for pre
    ComPtr<ID3D12RootSignature> rootSigPre;
    ComPtr<ID3D12PipelineState> psoPre;
    PreProfile preProfile{"quality", 1280, 720};
    ComPtr<ID3D12Resource> preReprojectedReadback; // for verification (not used for perf)
    ComPtr<ID3D12PipelineState> psoStock;
    ComPtr<ID3D12PipelineState> psoCandidate;

    std::vector<uint8_t> initializerData; // 89216
    std::vector<uint8_t> scratchInitData; // 20736000
    std::vector<uint8_t> pass0InputData; // 33177600 for pass0 synthetic

    Pass9Benchmark(D3D12Context& c);

    // Setup
    void LoadInitializer(const std::string& path);
    void GenerateScratchInit(const std::string& mode = "pseudo"); // zero, constant, ramp, pseudo
    void LoadScratchInitFile(const std::string& path); // captured oracle pre-state (exact ScratchSize bytes)
    void CreateBuffers();
    void UploadInitialData();
    void CreateRootSignature();
    ComPtr<ID3D12PipelineState> CreatePSO(const std::vector<uint8_t>& dxbc);

    // Helpers
    std::vector<uint8_t> LoadFileBytes(const std::string& path);
    std::string Sha256Hex(const std::vector<uint8_t>& data);
    std::string Sha256Hex(const uint8_t* data, size_t size);

    // Run single dispatch and copy output to CPU vector
    std::vector<uint8_t> RunOnce(const std::vector<uint8_t>& shaderDxbc, bool restoreInputFirst = true);

    // Correctness vs reference
    BenchmarkResult CheckCorrectness(const std::string& stockPath, const std::string& candidatePath);

    // Timing
    TimingStats TimeShader(const std::vector<uint8_t>& shaderDxbc, uint32_t warmup, uint32_t iterations);

    // Combined micro bench that does correctness + timing for one shader
    BenchmarkResult MicroBench(const std::string& shaderPath, const std::string& referencePathOrEmpty, uint32_t warmup, uint32_t iterations);

    // Generic pass-aware variants
    std::vector<uint8_t> RunOnceGeneric(const PassConfig& cfg, const std::vector<uint8_t>& shaderDxbc, bool restoreInputFirst = true);
    BenchmarkResult CheckCorrectnessGeneric(const PassConfig& cfg, const std::string& stockPath, const std::string& candidatePath);
    TimingStats TimeShaderGeneric(const PassConfig& cfg, const std::vector<uint8_t>& shaderDxbc, uint32_t warmup, uint32_t iterations);
    BenchmarkResult MicroBenchGeneric(const PassConfig& cfg, const std::string& shaderPath, const std::string& referencePathOrEmpty, uint32_t warmup, uint32_t iterations);

    void SetPreProfile(const std::string& name);
    void CreatePreResources();
    void CreatePreRootSignature();
    ComPtr<ID3D12PipelineState> CreatePrePSO(const std::vector<uint8_t>& dxbc);
    std::vector<uint8_t> RunPreOnce(const std::vector<uint8_t>& dxbc, bool restoreInputs = true);
    TimingStats TimePreShader(const std::vector<uint8_t>& dxbc, uint32_t warmup, uint32_t iterations);
    BenchmarkResult MicroBenchPre(const std::string& shaderPath, uint32_t warmup, uint32_t iterations);
    void SetPreReset(bool r);
    // Velocity divergence harness
    void SetPreVelocityMode(const std::string& modeStr, float magnitudePixels);
    void SetPreVelocityMode(PreVelocityMode mode, float magnitudePixels);
    void FillPreVelocityTexture(PreVelocityMode mode, float magnitudePixels);
    BenchmarkResult MicroBenchPreWithVelocity(const std::string& shaderPath, PreVelocityMode mode, float magnitudePixels, uint32_t warmup, uint32_t iterations);
    // Expose current velocity mode for manifest/logging
    PreVelocityMode currentVelocityMode = PreVelocityMode::Zero;
    float currentVelocityMagnitude = 0.0f;

    // Generated workload MVP (Phase1 fuzz): deterministic seeded families
    std::string currentGeneratedFamily = "";
    uint64_t currentGeneratedSeed = 0;
    std::string currentGeneratedParams = "";
    std::string generatorVersion = "1.0.0";
    void SetGeneratedWorkload(const std::string& family, uint64_t seed, const std::string& params = "");
    void FillPreHistoryTextureGenerated(const std::string& family, uint64_t seed, const std::string& params);
    void FillPreDepthTextureGenerated(const std::string& family, uint64_t seed, const std::string& params);
    void FillPreInputColorTextureGenerated(const std::string& family, uint64_t seed, const std::string& params);
    void FillPreRecurrentTextureGenerated(const std::string& family, uint64_t seed, const std::string& params);
    void FillPreVelocityTextureGenerated(const std::string& family, uint64_t seed, const std::string& params);
    void FillPreAutoExposureTextureGenerated(const std::string& family, uint64_t seed, const std::string& params);
    BenchmarkResult CheckCorrectnessPreGenerated(const std::string& stockPath, const std::string& candidatePath, const std::string& family, uint64_t seed, const std::string& params);
    // Delta-debug helpers (single-resource baseline)
    void FillPreHistoryTextureZero();
    void FillPreDepthTextureZero();
    void FillPreInputColorTextureZero();
    void FillPreRecurrentTextureZero();
    void FillPreVelocityTextureZero();
    void FillPreAutoExposureTextureZero();
    void SetGeneratedWorkloadWithOverrides(const std::string& family, uint64_t seed, const std::string& params, const std::vector<std::string>& zeroResources);
    BenchmarkResult CheckCorrectnessPreGeneratedWithOverrides(const std::string& stockPath, const std::string& candidatePath, const std::string& family, uint64_t seed, const std::string& params, const std::vector<std::string>& zeroResources);

    // Pollute / cold-first harness (Cycle8 gap 2366us)
    ComPtr<ID3D12Resource> polluteBuffer; // 32MB RAW UAV
    ComPtr<ID3D12DescriptorHeap> heapPollute;
    ComPtr<ID3D12RootSignature> rootSigPollute;
    ComPtr<ID3D12PipelineState> psoPollute;
    static constexpr uint64_t PolluteBufferSize = 32ull*1024*1024;
    void CreatePolluteResources();
    void PolluteL2(uint64_t bytes);
    TimingStats TimePreShaderWithPollute(const std::vector<uint8_t>& dxbc, uint32_t warmup, uint32_t iterations, uint64_t polluteBetweenBytes, bool coldFirst);
    TimingStats TimePreShaderWithAltHistory(const std::vector<uint8_t>& dxbc, uint32_t warmup, uint32_t iterations, bool altHistory);
    // Once-per-frame-like sequence: pollute -> pre A -> delay -> pre B (measure B as per-frame cold)
    void DelayGpu(uint32_t delayUs);
    TimingStats TimePreShaderFrameSeq(const std::vector<uint8_t>& dxbc, uint32_t warmup, uint32_t iterations, uint64_t polluteBytes, uint32_t delayUs, bool altHistory);
    // Barrier/context gap investigation (standalone 1021us vs PIX 4147us = 3125us)
    // Hypotheses: command-list context, barriers, resource residency, driver overhead, PIX timing boundaries
    // Isolated vs pre with 5 barriers as per PIX capture (4 transitions + 1 UAV before dispatch)
    TimingStats TimePreShaderWithBarriers(const std::vector<uint8_t>& dxbc, uint32_t warmup, uint32_t iterations, bool barriersInsideTimestamp);
    struct ChainResult {
        TimingStats preIsolated;
        TimingStats nextIsolated;
        TimingStats chainTotal;
        TimingStats preInChain;
        TimingStats nextInChain;
    };
    ChainResult TimePreChainWithNextPass(const std::vector<uint8_t>& preDxbc, const std::vector<uint8_t>& nextDxbc, int nextPass, uint32_t warmup, uint32_t iterations);
// PIX contract/state replay (fsr4bench micro pre --pix-contract + --pix-state-manifest)
    bool pixContractMode = false;
    PixCapturePair pixContract;
    struct PixRuntimeResource {
        PixContractResource contract;
        const PixStateResource* pre = nullptr;
        const PixStateResource* post = nullptr;
        bool hasPost = false;
        ComPtr<ID3D12Resource> resource;
        ComPtr<ID3D12Resource> upload;
        ComPtr<ID3D12Resource> readback;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT readbackFootprint = {};
        UINT readbackRows = 0;
        UINT64 readbackRowPitch = 0;
        UINT64 readbackTotalBytes = 0;
    };
    std::vector<PixRuntimeResource> pixRuntimeResources;
    void SetPixContract(PixCapturePair pair);
    void CreatePreResourcesFromContract();
    void CreatePreRootSignatureFromContract();
    ComPtr<ID3D12PipelineState> CreateContractPSO(const std::vector<uint8_t>& dxbc);
    void BindContractPre(ID3D12GraphicsCommandList* list);
    void DispatchContractPre(ID3D12GraphicsCommandList* list);
    TimingStats TimePreContractShader(const std::vector<uint8_t>& dxbc, uint32_t warmup, uint32_t iterations);
    BenchmarkResult MicroBenchPreContract(const std::string& shaderPath, uint32_t warmup, uint32_t iterations);

    // PIX real-input replay (fsr4bench micro pre --pix-input)
    bool pixMode = false;
    std::string pixInputDir;
    // PIX ingest cache for validation / replay comparison
    std::vector<uint8_t> pixHistoryReprojectedExpected; // 16588800
    std::vector<uint8_t> pixScratchExpected; // 8294400 (first slice of scratch_buffer.bin)
    // DDS loader: parse legacy DDS + DX10, validate dims/formats, copy payload
    bool LoadDDS(const std::string& path, DXGI_FORMAT &outFmt, uint32_t &outW, uint32_t &outH, std::vector<uint8_t> &outData, uint32_t &outRowPitch);
    bool LoadPixCBVs(const std::string& pixDir, std::vector<uint8_t> &b0Data, std::vector<uint8_t> &b1Data);
    void CreatePreResourcesFromPix(const std::string& pixDir);
    void SetPixInputDir(const std::string& dir);
    // PIX texture readback helpers (normalize RowPitch vs DDS pitch to contiguous)
    std::vector<uint8_t> ReadbackPreReprojectedContiguous();
    std::vector<uint8_t> ReadbackScratchContiguous();
    struct PixReplayResult {
        bool historyExact = false;
        bool scratchExact = false;
        uint64_t historyFirstMismatch = UINT64_MAX;
        uint64_t scratchFirstMismatch = UINT64_MAX;
        int32_t historyExpected = 0;
        int32_t historyActual = 0;
        int32_t scratchExpected = 0;
        int32_t scratchActual = 0;
        uint32_t historyMismatches = 0;
        uint32_t scratchMismatches = 0;
    };
    PixReplayResult ComparePrePixOutputs(const std::string& pixDir, const std::vector<uint8_t>& shaderDxbc);
    void WritePixIngestManifest(const std::string& pixDir);
    void WritePixReplayManifest(const PixReplayResult& r);

    // Post (post.hlsl:main) standalone harness — 120x68 dispatch, 8x8 threads, 33M buffer + textures
    void CreatePostResources();
    void CreatePostRootSignature();
    ComPtr<ID3D12PipelineState> CreatePostPSO(const std::vector<uint8_t>& dxbc);
    std::vector<uint8_t> RunPostOnce(const std::vector<uint8_t>& dxbc, bool restoreInputs = true);
    TimingStats TimePostShader(const std::vector<uint8_t>& dxbc, uint32_t warmup, uint32_t iterations);
    BenchmarkResult MicroBenchPost(const std::string& shaderPath, uint32_t warmup, uint32_t iterations);
    BenchmarkResult CheckCorrectnessPost(const std::string& stockPath, const std::string& candidatePath);

    // 411 INT8 middle (official DLL family; TU117-executed 28-dispatch selection).
    // Scratch arena is reused (411 ScratchBuffer 20880256 == Pass9Constants::ScratchSize).
    // Without --scratch-input/--cbv-input the CsTensorSizes and scratch content are SYNTHETIC
    // (timing + determinism only, never a correctness claim vs game content).
    // With --scratch-input <u11 pre-state> [--cbv-input <captured CBV slice>] [--reference <u11 post-state>]
    // the run becomes an AMD 4.1.1 oracle transaction replay (EXACT_411 gate: 0 mismatches over the
    // full 20880256-byte post-state). Evidence: bench/results/pix_411_abi.json,
    // bench/inputs/411_quality_p4/amd411_quality_p4_transaction.json
    static constexpr uint64_t M411InitializerSize = 131072ull;
    static constexpr uint64_t M411TensorSize = 512ull; // upload; 272B live (17x uint4)
    ComPtr<ID3D12Resource> m411InitBuffer;
    ComPtr<ID3D12Resource> m411InitUpload;
    ComPtr<ID3D12Resource> m411Tensor; // upload heap, bound as root CBV b0/b1
    ComPtr<ID3D12DescriptorHeap> m411Heap; // 12x UAV(scratch) + 19x SRV(initializer)
    ComPtr<ID3D12RootSignature> m411RootEpi;     // UAV12 + CBV b0        (PIX 26033)
    ComPtr<ID3D12RootSignature> m411RootCompute; // UAV12 + SRV19 + CBV b0 (PIX 26039)
    ComPtr<ID3D12RootSignature> m411RootNoCbv;   // UAV12 + SRV19          (PIX 26044)
    ComPtr<ID3D12RootSignature> m411RootPre;     // UAV12 + SRV19 + CBV b1 + static sampler s0 (PIX 26037)
    ComPtr<ID3D12RootSignature> m411RootPost;    // UAV12 + SRV18 + CBV b1              (PIX 26065)
    // PRE (Global 5093) external resources: real per-slot bindings for oracle replay
    ComPtr<ID3D12Resource> m411PreSrv[19];       // t0..t18 (t0 History, t1 velocity, t2 depth, t3 input, t4 Recurrent, t17 AutoExposure, t18 Initializer)
    ComPtr<ID3D12Resource> m411PreUav[12];       // u0..u11 (u3 HistoryReprojected distinct, u11 scratch)
    ComPtr<ID3D12Resource> m411PreCbv;           // b1 MLSR constants export buffer
    ComPtr<ID3D12DescriptorHeap> m411PreHeap;    // 12 UAV + 19 SRV with real per-slot bindings
    UINT m411PreDescriptorSize = 0;
    UINT m411PreU3W = 0, m411PreU3H = 0;         // u3 HistoryReprojected typed dims
    // POST (Global 5132 / FFX_FSR4_PASS_26) external resources: t3 input, t9 HistoryReprojected,
    // t17 AutoExposure SRVs; u1 History RGBA16F, u2 output R11G11B10, u6 Recurrent RGBA8 typed UAVs
    ComPtr<ID3D12Resource> m411PostSrv[18];
    ComPtr<ID3D12Resource> m411PostUav[12];
    ComPtr<ID3D12Resource> m411PostCbv;
    ComPtr<ID3D12DescriptorHeap> m411PostHeap;
    UINT m411PostDescriptorSize = 0;
    void CreateM411PostResources(const std::string& inputsDir);
    void M411PostRun(const std::vector<uint8_t>& dxbc, uint32_t dx, uint32_t dy, uint32_t dz,
                     std::vector<uint8_t>* u11Out, std::string* u11Hash,
                     std::vector<uint8_t>* u1Out, std::string* u1Hash,
                     std::vector<uint8_t>* u2Out, std::string* u2Hash,
                     std::vector<uint8_t>* u6Out, std::string* u6Hash);
    void CreateM411PreResources(const std::string& inputsDir);
    void M411PreRun(const std::vector<uint8_t>& dxbc, uint32_t dx, uint32_t dy, uint32_t dz,
                    std::vector<uint8_t>* u11Out, std::string* u11Hash,
                    std::vector<uint8_t>* u3Out, std::string* u3Hash);
    void CreateM411Resources(const std::string& initBinPath);
    void FillM411Tensor(uint32_t s0x, uint32_t s0y, uint32_t s0z, uint32_t s0w);
    void LoadM411TensorFile(const std::string& path); // captured CBV slice (e.g. 272B ring slice for Global 5105)
    ComPtr<ID3D12PipelineState> CreateM411PSO(const std::vector<uint8_t>& dxbc, const std::string& root);
    void BindM411(const std::string& root);
    // Raw readback used for optional official-AMD-411 oracle comparison.
    std::vector<uint8_t> M411RunBytes(const std::vector<uint8_t>& dxbc, const std::string& root, uint32_t dx, uint32_t dy, uint32_t dz);
    std::string M411RunHash(const std::vector<uint8_t>& dxbc, const std::string& root, uint32_t dx, uint32_t dy, uint32_t dz);
    TimingStats M411Time(const std::vector<uint8_t>& dxbc, const std::string& root, uint32_t dx, uint32_t dy, uint32_t dz, uint32_t warmup, uint32_t iterations);

    // Regression: verify pass9 still matches known hash
    bool VerifyPass9Regression();

    // Utility to compare buffers
    struct CompareResult {
        bool equal = false;
        uint32_t mismatches = 0;
        uint64_t firstOffset = UINT64_MAX;
        int32_t expected = 0;
        int32_t actual = 0;
    };
    CompareResult CompareBuffers(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b);
};
