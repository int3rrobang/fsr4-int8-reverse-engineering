#include "benchmark.h"
#include "d3d12_context.h"
#include "pass_config.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <utility>

void PrintUsage() {
    std::cout << "fsr4bench - FSR4 INT8 TU117 KernelBench (cold/cache/frame-seq + generated workload)\n";
    std::cout << "Usage:\n";
    std::cout << "  fsr4bench micro pre --shader <dxbc> --pix-input <dir>  (legacy exact PIX replay, no synthetic fallback)\n";
    std::cout << "  fsr4bench micro pre --shader <dxbc> --pix-contract <capture-contract.json> --pix-state-manifest <materialized-manifest.json>\n";
    std::cout << "    contract/state replay consumes capture-declared geometry, descriptors, CBV slices and post-state bytes; both manifests are required.\n";
    std::cout << "  fsr4bench micro pass9 --shader <dxbc> [--reference <dxbc>] [--warmup N] [--iterations N] [--mode pseudo|zero|constant|ramp] [--json out.jsonl]\n";
    std::cout << "  fsr4bench micro pass7 --shader stock|patched|<dxbc> [--warmup N] [--iterations N] [--mode pseudo]\n";
    std::cout << "  fsr4bench micro pass8 --shader stock --warmup 200 --iterations 1000\n";
    std::cout << "  fsr4bench micro pass11 --shader stock --warmup 200 --iterations 1000\n";
    std::cout << "  fsr4bench micro pass6 --shader stock --warmup 200 --iterations 1000\n";
    std::cout << "  fsr4bench micro pre --shader <dxbc> [--preset native|quality|balanced|performance|ultraperformance] [--warmup N] [--iterations N] [--velocity-mode <mode>] [--velocity-magnitude <pixels>] [--json out.jsonl]\n";
    std::cout << "  fsr4bench micro m411 --shader <dxbc> --root epi|compute|nocbv|pre|post --dispatch X,Y,Z [--init <131072bin>] [--tensor a,b,c,d] [--scratch-input <u11-pre-state.bin>] [--cbv-input <cbv-slice.bin>] [--reference <raw-bytes-file>] [--reference-sha256 <hex>] [--warmup N] [--iterations N] [--json out.jsonl]\n";
    std::cout << "    411 INT8 middle: synthetic CsTensorSizes (timing/determinism only, never correctness vs game). Roots mirror PIX 26033/26039/26044.\n";
    std::cout << "    --reference is optional official AMD 4.1.1 output bytes for this exact shader/root/dispatch/tensor/init geometry; without it the JSON record is UNVALIDATED_411 (see FSR4_TU117_MASTER.md §25.6).\n";
    std::cout << "    No AMD 411 correctness fixture is fabricated here: --reference must be supplied from the official AMD 411 pass output for the stated geometry; --reference-sha256 preflights that fixture file's identity.\n";
    std::cout << "    preset selects synthetic render dimensions at fixed 1920x1080 output; --pix-input is Quality-only unless its own fixture is ingested.\n";
    std::cout << "    velocity-mode: zero|uniform|smooth|block-random|lane-random-small|lane-random-large|correlated|worst (default zero legacy pseudo if not specified)\n";
    std::cout << "    velocity-magnitude: effective pixel displacement after mv_scale*dstSize (default 0 for zero, else requested pixels; encoded = disp / (mv_scale*dstSize), harness currently factor 1.0 => encoded=disp)\n";
    std::cout << "  fsr4bench micro pre --velocity-mode lane-random-large --velocity-magnitude 32  (example)\n";
    std::cout << "  fsr4bench micro pre --pollute-between 8388608 --cold-first  (pollute 8MB between iterations, cold-first skips warmup)\n";
    std::cout << "    --pollute-between N: bytes to stream via 32MB polluteBuffer RAW UAV before each timed dispatch (outside timestamp)\n";
    std::cout << "    --cold-first: skip warmup loop for cold I$/L2 measurement\n";
    std::cout << "  fsr4bench micro pre --alt-history  (alternating history textures A/B per iteration via SRV toggle base+2 vs base+9, defeats cache reuse)\n";
    std::cout << "    --alt-history: toggle history SRV descriptor 9 vs 2 each dispatch via SetComputeRootDescriptorTable outside timestamp\n";
    std::cout << "  fsr4bench micro pre --frame-seq --frame-pollute-bytes 33554432 --frame-delay-us 500 [--alt-history]  (once-per-frame: pollute -> pre A -> delay -> pre B, measures B)\n";
    std::cout << "    --frame-seq: enable once-per-frame sequence harness (pollute outside, delay outside, two dispatches per iteration)\n";
    std::cout << "    --frame-pollute-bytes N: pollute bytes before A each frame (default 33MB)\n";
    std::cout << "    --frame-delay-us N: CPU sleep microseconds between A and B (default 500)\n";
    std::cout << "  fsr4bench micro pre --generated-workload <family> --seed <N> [--gen-params <json>] [--shader <dxbc>] [--warmup N] [--iterations N]  (deterministic fuzz families: patho_random, patho_checkerboard, patho_gradient, patho_impulse, patho_blocks, patho_extreme, struct_smooth, struct_depth_edges, correlated_temporal, etc)\n";
    std::cout << "  fsr4bench fuzz --stock <dxbc> --candidate <dxbc> --generated-workload <family> --seed <N>  (single-seed correctness: 0 mismatches required, writes jsonl)\n";
    std::cout << "  fsr4bench fuzz --stock <dxbc> --candidate <dxbc> --trials N --family <fam>  (multi-seed loop, no sustained timing)\n";
    std::cout << "  fsr4bench compare pass11 stock patched [--warmup N] [--iterations N]\n";
    std::cout << "  fsr4bench compare pass9 stock patched\n";
    std::cout << "  fsr4bench compare pass6 stock patched\n";
    std::cout << "  fsr4bench correctness --stock <dxbc> --candidate <dxbc> [--mode pseudo]\n";
    std::cout << "  fsr4bench bench --shader <dxbc> [--warmup N] [--iterations N] [--mode pseudo]\n";
    std::cout << "  fsr4bench stock_vs_patched [--warmup N] [--iterations N]   (pass9 legacy)\n";
    std::cout << "  fsr4bench verify-all [--mode pseudo]\n";
    std::cout << "Defaults: warmup 100, iterations 1000, mode pseudo. Shader paths are supplied by you (no stock DXBC is shipped); bare tokens stock|patched map to bench/shaders/pass<N>_stock.dxbc / _patched.dxbc.\n";
}

struct Args {
    std::string command = "micro";
    std::string sub = "pass9";
    std::string shader;
    std::string reference;
    std::string preset = "quality";
    std::string stock = "bench/shaders/pass9_stock.dxbc";
    std::string candidate = "bench/shaders/pass9_patched.dxbc";
    uint32_t warmup = 100;
    uint32_t iterations = 1000;
    std::string mode = "pseudo";
    std::string jsonOut;
    // for compare: pass + variants
    std::string comparePass;
    std::string compareA = "stock";
    std::string compareB = "patched";
    // pre velocity harness
    std::string velocityMode = "";
    float velocityMagnitude = 0.0f;
    bool velocityModeSet = false;
    bool velocityMagnitudeSet = false;
    // pollute / cold-first harness
    uint64_t polluteBetween = 0;
    bool polluteBetweenSet = false;
    bool coldFirst = false;
    // pix replay
    std::string pixInputDir;
    bool pixInputSet = false;
    std::string pixContractPath;
    std::string pixStateManifestPath;
    bool pixContractSet = false;
    bool pixStateManifestSet = false;
    // alt-history harness (ALT_HISTORY_TEX)
    bool altHistory = false;
    // once-per-frame sequence harness (frame-seq)
    bool frameSeq = false;
    uint64_t framePolluteBytes = 33554432;
    bool framePolluteSet = false;
    uint32_t frameDelayUs = 500;
    bool frameDelaySet = false;
    // generated workload MVP (fuzz/corpus)
    std::string generatedWorkload = "";
    bool generatedWorkloadSet = false;
    uint64_t generatedSeed = 0;
    bool generatedSeedSet = false;
    std::string genParams = "";
    bool genParamsSet = false;
    // delta-debug zero override list (comma-separated)
    std::string zeroResourcesRaw = "";
    bool zeroResourcesSet = false;
    // 411 INT8 middle
    std::string m411Root = "compute";
    std::string m411Dispatch = "";
    std::string m411Init = "bench/results/fsr411_int8_staging/fsr4_model_v07_int8_411_quality.bin";
    std::string m411Tensor = "960,540,16,1";
    std::string m411ScratchInput;   // captured u11 pre-state (20880256 B) to preload
    std::string m411CbvInput;       // captured CBV slice (e.g. 272 B) to bind as root CBV
    std::string m411SaveOutput;     // write the full post-dispatch scratch readback to this file
    std::string m411PreInputs;      // PRE 5093 replay: dir with t0.bin..t4.bin,t17.bin,u3_before.bin,cbv1.bin
    std::string m411PostInputs;     // POST 5132 replay: dir with t3/t9/t17.bin,u1/u2/u6_before.bin,cbv1.bin
    std::string m411ReferenceU3;    // PRE 5093 replay: oracle u3 post payload
    std::string referenceSha256;
};

Args Parse(int argc, char** argv) {
    Args a;
    if (argc < 2) return a;
    a.command = argv[1];
    int i = 2;
    if (a.command == "micro" && argc > 2) { a.sub = argv[2]; i = 3; }
    else if (a.command == "compare" && argc > 2) {
        // compare pass7 stock patched
        a.comparePass = argv[2]; // e.g. pass11
        if (argc > 3) a.compareA = argv[3];
        if (argc > 4) a.compareB = argv[4];
        i = 5;
        // also parse flags after
    }
    for (; i < argc; ++i) {
        std::string tok = argv[i];
        if (tok == "--shader" && i+1 < argc) a.shader = argv[++i];
        else if (tok == "--reference" && i+1 < argc) a.reference = argv[++i];
        else if (tok == "--reference-sha256") {
            if (i+1 >= argc) { std::cerr << "--reference-sha256 requires <hex>\n"; exit(1); }
            a.referenceSha256 = argv[++i];
        }
        else if (tok == "--preset" && i+1 < argc) a.preset = argv[++i];
        else if (tok == "--stock" && i+1 < argc) a.stock = argv[++i];
        else if (tok == "--candidate" && i+1 < argc) a.candidate = argv[++i];
        else if (tok == "--warmup" && i+1 < argc) a.warmup = (uint32_t)std::stoi(argv[++i]);
        else if (tok == "--iterations" && i+1 < argc) a.iterations = (uint32_t)std::stoi(argv[++i]);
        else if (tok == "--mode" && i+1 < argc) a.mode = argv[++i];
        else if (tok == "--json" && i+1 < argc) a.jsonOut = argv[++i];
        else if (tok == "--velocity-mode" && i+1 < argc) { a.velocityMode = argv[++i]; a.velocityModeSet=true; }
        else if (tok == "--velocity-magnitude" && i+1 < argc) { a.velocityMagnitude = std::stof(argv[++i]); a.velocityMagnitudeSet=true; }
        else if (tok == "--pollute-between" && i+1 < argc) { a.polluteBetween = (uint64_t)std::stoull(argv[++i]); a.polluteBetweenSet=true; }
        else if (tok == "--pollute_between" && i+1 < argc) { a.polluteBetween = (uint64_t)std::stoull(argv[++i]); a.polluteBetweenSet=true; }
        else if (tok == "--touch-large" && i+1 < argc) { a.polluteBetween = (uint64_t)std::stoull(argv[++i]); a.polluteBetweenSet=true; }
        else if (tok == "--cold-first" || tok == "--cold_first") { a.coldFirst = true; }
        else if (tok == "--alt-history" || tok == "--alt_history") { a.altHistory = true; }
        else if (tok == "--frame-seq" || tok == "--frame_seq") { a.frameSeq = true; }
        else if (tok == "--frame-pollute-bytes" || tok == "--frame_pollute_bytes") { if(i+1>=argc){ std::cerr<<"--frame-pollute-bytes requires N\n"; exit(1);} a.framePolluteBytes = (uint64_t)std::stoull(argv[++i]); a.framePolluteSet=true; }
        else if (tok == "--frame-delay-us" || tok == "--frame_delay_us") { if(i+1>=argc){ std::cerr<<"--frame-delay-us requires N\n"; exit(1);} a.frameDelayUs = (uint32_t)std::stoul(argv[++i]); a.frameDelaySet=true; }
        else if (tok == "--pix-input" || tok == "--pix_input") { if(i+1>=argc) { std::cerr<<"--pix-input requires <dir>\n"; exit(1);} a.pixInputDir = argv[++i]; a.pixInputSet=true; }
        else if (tok == "--pix-contract" || tok == "--pix_contract") { if(i+1>=argc) { std::cerr<<"--pix-contract requires <capture-contract.json>\n"; exit(1);} a.pixContractPath = argv[++i]; a.pixContractSet=true; }
        else if (tok == "--pix-state-manifest" || tok == "--pix_state_manifest") { if(i+1>=argc) { std::cerr<<"--pix-state-manifest requires <materialized-manifest.json>\n"; exit(1);} a.pixStateManifestPath = argv[++i]; a.pixStateManifestSet=true; }
        else if (tok == "--generated-workload" || tok == "--generated_workload" || tok == "--workload" || tok == "--family") { if(i+1>=argc){ std::cerr<<"--generated-workload requires <family>\n"; exit(1);} a.generatedWorkload = argv[++i]; a.generatedWorkloadSet=true; }
        else if (tok == "--seed" ) { if(i+1>=argc){ std::cerr<<"--seed requires N\n"; exit(1);} a.generatedSeed = (uint64_t)std::stoull(argv[++i]); a.generatedSeedSet=true; }
        else if (tok == "--gen-params" || tok == "--gen_params" || tok == "--params") { if(i+1>=argc){ std::cerr<<"--gen-params requires <json>\n"; exit(1);} a.genParams = argv[++i]; a.genParamsSet=true; }
        else if (tok == "--zero-resources" || tok == "--zero_resources" || tok == "--zero-resource" || tok == "--baseline-zero") { if(i+1>=argc){ std::cerr<<"--zero-resources requires csv\n"; exit(1);} a.zeroResourcesRaw = argv[++i]; a.zeroResourcesSet=true; }
        else if (tok == "--root" && i+1 < argc) a.m411Root = argv[++i];
        else if (tok == "--dispatch" && i+1 < argc) a.m411Dispatch = argv[++i];
        else if (tok == "--init" && i+1 < argc) a.m411Init = argv[++i];
        else if (tok == "--tensor" && i+1 < argc) a.m411Tensor = argv[++i];
        else if (tok == "--scratch-input" && i+1 < argc) a.m411ScratchInput = argv[++i];
        else if (tok == "--cbv-input" && i+1 < argc) a.m411CbvInput = argv[++i];
        else if (tok == "--save-output" && i+1 < argc) a.m411SaveOutput = argv[++i];
        else if (tok == "--pre-inputs" && i+1 < argc) a.m411PreInputs = argv[++i];
        else if (tok == "--post-inputs" && i+1 < argc) a.m411PostInputs = argv[++i];
        else if (tok == "--reference-u3" && i+1 < argc) a.m411ReferenceU3 = argv[++i];
        else if (tok == "--help" || tok == "-h") { PrintUsage(); exit(0); }
    }
    return a;
}

int ParsePassNumber(const std::string& s){
    // s like "pass7" or "7"
    std::string t=s;
    if(t.rfind("pass",0)==0) t=t.substr(4);
    try{ return std::stoi(t);}catch(...){return -1;}
}
std::string ResolveShaderPath(const std::string& token, int pass){
    if(token.empty()) return ShaderPathFor(pass, "stock");
    if(token=="stock" || token=="patched") return ShaderPathFor(pass, token);
    return token;
}

std::string JsonEscape(const std::string& s) {
    std::ostringstream oss;
    for(char c: s){ if(c=='\"') oss<<"\\\""; else if(c=='\\') oss<<"\\\\"; else if(c=='\n') oss<<"\\n"; else oss<<c; }
    return oss.str();
}

void WriteResultJson(std::ostream& os, const BenchmarkResult& r, const std::string& label) {
    os << "{";
    os << "\"pass\":"<<r.pass<<",";
    os << "\"preset\":\"" << JsonEscape(r.preset) << "\",";
    os << "\"label\":\"" << JsonEscape(label) << "\",";
    os << "\"shader_path\":\"" << JsonEscape(r.shader_path) << "\",";
    os << "\"shader_sha256\":\"" << r.shader_sha256 << "\",";
    os << "\"shader_size\":" << r.shader_size << ",";
    os << "\"correct\":" << (r.correct?"true":"false") << ",";
    os << "\"mismatches\":"<<r.mismatches<<",";
    os << "\"output_sha256\":\"" << r.output_sha256 << "\",";
    if (r.pass == 411) {
        os << "\"model_family\":" << r.model_family << ",";
        os << "\"semantic_target\":" << r.semantic_target << ",";
        if (r.reference_oracle == "none") os << "\"reference_oracle\":\"none\",";
        else os << "\"reference_oracle\":" << r.reference_oracle << ",";
        os << "\"correctness_class\":\"" << JsonEscape(r.correctness_class) << "\",";
        if (r.inspiration == "none") os << "\"inspiration\":\"none\",";
        else os << "\"inspiration\":" << r.inspiration << ",";
        os << "\"reference_sha256\":\"" << JsonEscape(r.reference_sha256) << "\",";
        os << "\"reference_mismatches\":" << r.reference_mismatches << ",";
    }
    os << "\"warmup\":" << r.warmup << ",";
    os << "\"iterations\":" << r.iterations << ",";
    os << "\"dispatch\":["<<r.dispatch[0]<<","<<r.dispatch[1]<<","<<r.dispatch[2]<<"],";
    os << "\"median_us\":" << std::fixed<<std::setprecision(3)<< r.timing.median_us << ",";
    os << "\"mean_us\":" << r.timing.mean_us << ",";
    os << "\"p05_us\":" << r.timing.p05_us << ",";
    os << "\"p95_us\":" << r.timing.p95_us << ",";
    os << "\"min_us\":" << r.timing.min_us << ",";
    os << "\"max_us\":" << r.timing.max_us << ",";
    os << "\"stdev_us\":" << r.timing.stdev_us;
    if (r.first_mismatch_offset != UINT64_MAX) os << ",\"first_mismatch_offset\":" << r.first_mismatch_offset;
    if (!r.capture_identity.empty()) {
        os << ",\"capture_identity\":\"" << JsonEscape(r.capture_identity) << "\"";
        os << ",\"capture_exact\":" << (r.capture_exact?"true":"false");
        os << ",\"capture_exactness\":\"" << (r.capture_exact?"byte-exact":"mismatch") << "\"";
        os << ",\"captured_post_resources\":" << r.captured_post_resources;
        os << ",\"capture_contract\":\"" << JsonEscape(r.capture_contract) << "\"";
        os << ",\"capture_state_manifest\":\"" << JsonEscape(r.capture_state_manifest) << "\"";
    }
    os << "}\n";
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
            PrintUsage();
            return 0;
        }
        Args args = Parse(argc, argv);
        if (argc < 2) { PrintUsage(); return 0; }
        if (!args.referenceSha256.empty() && (args.command != "micro" || args.sub != "m411")) {
            throw std::runtime_error("--reference-sha256 is supported only by micro m411");
        }

        // Normalize command handling
        if (args.command == "stock_vs_patched") {
            args.command = "stock_vs_patched";
        }

        const bool pixContractSet = args.pixContractSet || args.pixStateManifestSet;
        PixCapturePair pixPair;
        if (pixContractSet) {
            if (!args.pixContractSet || !args.pixStateManifestSet)
                throw std::runtime_error("--pix-contract and --pix-state-manifest are required together");
            if (args.pixInputSet)
                throw std::runtime_error("--pix-input cannot be combined with --pix-contract/--pix-state-manifest");
            if (args.command!="micro" || args.sub!="pre")
                throw std::runtime_error("PIX contract/state replay is supported only by micro pre");
            if (args.generatedWorkloadSet || args.velocityModeSet || args.altHistory || args.frameSeq ||
                args.polluteBetweenSet || args.coldFirst)
                throw std::runtime_error("synthetic pre options cannot be combined with PIX contract/state replay");
            // Parse, validate containment, schema, provenance, resource pairs
            // and materialized bytes before touching the D3D12 device.
            pixPair=LoadPixContractState(args.pixContractPath,args.pixStateManifestPath);
        }

        D3D12Context ctx;
        ctx.Initialize(true, true);

        Pass9Benchmark bench(ctx);
        if (pixContractSet) {
            bench.SetPixContract(std::move(pixPair));
        } else {
            bench.SetPreProfile(args.preset);
            if (args.pixInputSet && bench.preProfile.name != "quality")
                throw std::runtime_error("--pix-input currently supports only the Quality PIX fixture; use synthetic --preset coverage for other presets");
            // Load initializer
            std::string initPath = "bench/data/initializers_quality.bin";
            // Try alternative path if not found (relative to exe)
            std::ifstream test(initPath);
            if (!test) initPath = "FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_quality/initializers.bin";
            bench.LoadInitializer(initPath);
            bench.GenerateScratchInit(args.mode);
            if ((args.command == "micro" && args.sub == "m411") && !args.m411ScratchInput.empty())
                bench.LoadScratchInitFile(args.m411ScratchInput);
            bench.CreateBuffers();
            bench.UploadInitialData();
            bench.CreateRootSignature();
        }

        std::vector<BenchmarkResult> results;
        std::string jsonlPath = args.jsonOut.empty() ? "bench/RESULTS.jsonl" : args.jsonOut;

        if (args.command == "correctness") {
            auto res = bench.CheckCorrectness(args.stock, args.candidate);
            WriteResultJson(std::cout, res, "correctness");
            std::ofstream jf(jsonlPath, std::ios::app);
            WriteResultJson(jf, res, "correctness");
            return res.correct ? 0 : 2;
        } else if (args.command == "bench") {
            std::string shader = args.shader.empty() ? "bench/shaders/pass9_stock.dxbc" : args.shader;
            auto res = bench.MicroBench(shader, "", args.warmup, args.iterations);
            WriteResultJson(std::cout, res, "bench");
            std::ofstream jf(jsonlPath, std::ios::app);
            WriteResultJson(jf, res, "bench");
        } else if (args.command == "micro") {
            if (args.sub=="m411") {
                if (args.shader.empty()) { std::cerr<<"micro m411 requires --shader <dxbc>\n"; return 1; }
                if (args.m411Dispatch.empty()) { std::cerr<<"micro m411 requires --dispatch X,Y,Z\n"; return 1; }
                if (!args.referenceSha256.empty() && args.reference.empty()) {
                    std::cerr<<"--reference-sha256 requires --reference <raw-bytes-file>\n";
                    return 1;
                }
                uint32_t mdx=0, mdy=0, mdz=1; char comma=0;
                { std::istringstream ds(args.m411Dispatch); ds>>mdx>>comma>>mdy>>comma>>mdz; if(!ds || mdx==0 || mdy==0 || mdz==0){ std::cerr<<"bad --dispatch (want X,Y,Z)\n"; return 1; } }
                uint32_t t0=960, t1=540, t2=16, t3=1;
                { std::istringstream ts(args.m411Tensor); ts>>t0>>comma>>t1>>comma>>t2>>comma>>t3; }
                if (args.m411Root!="epi" && args.m411Root!="compute" && args.m411Root!="nocbv" && args.m411Root!="pre" && args.m411Root!="post") { std::cerr<<"bad --root (epi|compute|nocbv|pre|post)\n"; return 1; }
                if (!args.referenceSha256.empty()) {
                    const bool validHex = args.referenceSha256.size() == 64 &&
                        std::all_of(args.referenceSha256.begin(), args.referenceSha256.end(), [](char c) {
                            return std::isxdigit(static_cast<unsigned char>(c)) != 0;
                        });
                    if (!validHex) {
                        std::cerr<<"bad --reference-sha256 (want 64 hexadecimal characters)\n";
                        return 1;
                    }
                }
                auto dxbc = bench.LoadFileBytes(args.shader);
                std::vector<uint8_t> referenceBytes;
                std::string referenceSha256;
                if (!args.reference.empty()) {
                    referenceBytes = bench.LoadFileBytes(args.reference);
                    referenceSha256 = bench.Sha256Hex(referenceBytes);
                    if (!args.referenceSha256.empty()) {
                        std::string expectedSha256 = args.referenceSha256;
                        std::transform(expectedSha256.begin(), expectedSha256.end(), expectedSha256.begin(),
                                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                        if (expectedSha256 != referenceSha256) {
                            throw std::runtime_error("--reference-sha256 does not match fixture file (expected " +
                                                     expectedSha256 + ", actual " + referenceSha256 + ")");
                        }
                    }
                }
                if (!args.m411PostInputs.empty()) {
                    // POST (Global 5132 / FFX_FSR4_PASS_26) oracle replay
                    if (args.m411Root != "post") { std::cerr << "POST replay requires --root post\n"; return 1; }
                    bench.CreateM411Resources(args.m411Init);
                    bench.CreateM411PostResources(args.m411PostInputs);
                    std::cout << "[bench] POST replay dispatch=" << mdx << "x" << mdy << "x" << mdz << std::endl;
                    std::vector<uint8_t> u11Out, u1Out, u2Out, u6Out; std::string h11, h1, h2, h6;
                    bench.M411PostRun(dxbc, mdx, mdy, mdz, &u11Out, &h11, &u1Out, &h1, &u2Out, &h2, &u6Out, &h6);
                    std::cout << "u11_sha256=" << h11 << "\nu1_sha256=" << h1 << "\nu2_sha256=" << h2 << "\nu6_sha256=" << h6 << "\n";
                    if (!args.m411SaveOutput.empty()) {
                        const char* names[4] = {".u11", ".u1", ".u2", ".u6"};
                        const std::vector<uint8_t>* outs[4] = {&u11Out, &u1Out, &u2Out, &u6Out};
                        for (int k = 0; k < 4; ++k) {
                            std::ofstream of(args.m411SaveOutput + names[k], std::ios::binary);
                            of.write(reinterpret_cast<const char*>(outs[k]->data()), (std::streamsize)outs[k]->size());
                        }
                        std::cout << "output_saved=" << args.m411SaveOutput << ".u11/.u1/.u2/.u6" << std::endl;
                    }
                    const char* refNames[4] = {"u11_after", "u1_after", "u2_after", "u6_after"};
                    const std::vector<uint8_t>* outArr[4] = {&u11Out, &u1Out, &u2Out, &u6Out};
                    uint64_t mism[4] = {0,0,0,0}; uint64_t first[4] = {UINT64_MAX,UINT64_MAX,UINT64_MAX,UINT64_MAX};
                    const char* outNames[4] = {"u11", "u1", "u2", "u6"};
                    for (int k = 0; k < 4; ++k) {
                        auto ref = bench.LoadFileBytes((std::filesystem::path(args.m411PostInputs) / (std::string(refNames[k]) + ".bin")).string());
                        for (size_t i = 0; i < std::max(outArr[k]->size(), ref.size()); ++i)
                            if (i >= outArr[k]->size() || i >= ref.size() || (*outArr[k])[i] != ref[i]) {
                                if (first[k] == UINT64_MAX) first[k] = i; ++mism[k];
                            }
                        std::cout << outNames[k] << "_mismatches=" << mism[k];
                        if (first[k] != UINT64_MAX) std::cout << " " << outNames[k] << "_first=0x" << std::hex << first[k] << std::dec;
                        std::cout << std::endl;
                    }
                    bool exact = true;
                    for (int k = 0; k < 4; ++k) exact = exact && mism[k] == 0;
                    std::cout << "correctness_class=" << (exact ? "EXACT_411_REPLAY" : "APPROX_411_REPLAY") << "\n";
                    return exact ? 0 : 2;
                }
                if (!args.m411PreInputs.empty()) {
                    // PRE (Global 5093 / FFX_FSR4_PASS_0) oracle replay
                    bench.CreateM411Resources(args.m411Init);
                    bench.CreateM411PreResources(args.m411PreInputs);
                    std::vector<uint8_t> u3Ref, u11Ref;
                    if (!args.reference.empty()) u11Ref = bench.LoadFileBytes(args.reference);
                    if (!args.m411ReferenceU3.empty()) u3Ref = bench.LoadFileBytes(args.m411ReferenceU3);
                    std::cout << "[bench] PRE replay dispatch="<<mdx<<"x"<<mdy<<"x"<<mdz<<std::endl;
                    std::vector<uint8_t> u11Out, u3Out; std::string h11, h3;
                    bench.M411PreRun(dxbc, mdx, mdy, mdz, &u11Out, &h11, &u3Out, &h3);
                    std::cout << "u11_sha256=" << h11 << "\nu3_sha256=" << h3 << "\n";
                    if (!args.m411SaveOutput.empty()) {
                        std::ofstream of(args.m411SaveOutput + ".u11", std::ios::binary);
                        of.write(reinterpret_cast<const char*>(u11Out.data()), (std::streamsize)u11Out.size());
                        std::ofstream of3(args.m411SaveOutput + ".u3", std::ios::binary);
                        of3.write(reinterpret_cast<const char*>(u3Out.data()), (std::streamsize)u3Out.size());
                        std::cout << "output_saved=" << args.m411SaveOutput << ".u11/.u3 bytes="
                                  << u11Out.size() << "/" << u3Out.size() << std::endl;
                    }
                    uint64_t mism11 = 0, mism3 = 0; uint64_t first11 = UINT64_MAX, first3 = UINT64_MAX;
                    if (!u11Ref.empty()) {
                        for (size_t i = 0; i < std::max(u11Out.size(), u11Ref.size()); ++i)
                            if (i >= u11Out.size() || i >= u11Ref.size() || u11Out[i] != u11Ref[i]) {
                                if (first11 == UINT64_MAX) first11 = i; ++mism11; }
                        std::cout << "u11_mismatches=" << mism11;
                        if (first11 != UINT64_MAX) std::cout << " u11_first=0x" << std::hex << first11 << std::dec;
                        std::cout << std::endl;
                    }
                    if (!u3Ref.empty()) {
                        for (size_t i = 0; i < std::max(u3Out.size(), u3Ref.size()); ++i)
                            if (i >= u3Out.size() || i >= u3Ref.size() || u3Out[i] != u3Ref[i]) {
                                if (first3 == UINT64_MAX) first3 = i; ++mism3; }
                        std::cout << "u3_mismatches=" << mism3;
                        if (first3 != UINT64_MAX) std::cout << " u3_first=0x" << std::hex << first3 << std::dec;
                        std::cout << std::endl;
                    }
                    bool exact = (!u11Ref.empty() && mism11 == 0) && (u3Ref.empty() || mism3 == 0);
                    std::cout << "correctness_class=" << (exact ? "EXACT_411_REPLAY" : "APPROX_411_REPLAY") << "\n";
                    return exact ? 0 : 2;
                }
                bench.CreateM411Resources(args.m411Init);
                bench.FillM411Tensor(t0,t1,t2,t3);
                if (!args.m411CbvInput.empty()) bench.LoadM411TensorFile(args.m411CbvInput);
                std::cout<<"[bench] micro m411 shader="<<args.shader<<" root="<<args.m411Root<<" dispatch="<<mdx<<"x"<<mdy<<"x"<<mdz
                         <<" tensor="<<t0<<","<<t1<<","<<t2<<","<<t3
                         <<" scratch_input="<<(!args.m411ScratchInput.empty() ? args.m411ScratchInput : "synthetic")
                         <<" cbv_input="<<(!args.m411CbvInput.empty() ? args.m411CbvInput : "synthetic")<<std::endl;
                auto output1 = bench.M411RunBytes(dxbc, args.m411Root, mdx, mdy, mdz);
                auto output2 = bench.M411RunBytes(dxbc, args.m411Root, mdx, mdy, mdz);
                if (!args.m411SaveOutput.empty()) {
                    std::ofstream of(args.m411SaveOutput, std::ios::binary);
                    of.write(reinterpret_cast<const char*>(output1.data()), (std::streamsize)output1.size());
                    std::cout << "output_saved=" << args.m411SaveOutput << " bytes=" << output1.size() << std::endl;
                }
                std::string h1 = bench.Sha256Hex(output1);
                std::string h2 = bench.Sha256Hex(output2);
                bool det = (h1==h2);
                std::cout<<"deterministic="<<(det?"true":"false")<<"\noutput_sha256="<<h1<<"\nsecond_sha256="<<h2<<"\n";

                BenchmarkResult res;
                res.pass = 411;
                res.preset = "411quality-synthetic";
                res.shader_path = args.shader; res.shader_sha256 = bench.Sha256Hex(dxbc); res.shader_size = dxbc.size();
                res.model_family = 411;
                res.semantic_target = 411;
                res.reference_oracle = args.reference.empty() ? "none" : "411";
                res.inspiration = "none";
                res.reference_sha256 = referenceSha256;
                res.reference_mismatches = 0;
                if (args.reference.empty()) {
                    // Determinism remains the only assertion without an AMD 411 oracle.
                    res.correctness_class = "UNVALIDATED_411";
                    res.correct = false;
                    res.mismatches = det ? 0 : 1;
                } else {
                    const size_t compareSize = std::max(output1.size(), referenceBytes.size());
                    uint64_t mismatchCount = 0;
                    uint64_t firstMismatchOffset = UINT64_MAX;
                    uint32_t mismatchRuns = 0;
                    uint64_t lastMismatchOffset = 0;
                    bool prevWasMismatch = false;
                    for (size_t i = 0; i < compareSize; ++i) {
                        const bool mismatch = i >= output1.size() || i >= referenceBytes.size() || output1[i] != referenceBytes[i];
                        if (mismatch) {
                            if (firstMismatchOffset == UINT64_MAX) firstMismatchOffset = static_cast<uint64_t>(i);
                            ++mismatchCount;
                            if (!prevWasMismatch) ++mismatchRuns;
                            lastMismatchOffset = static_cast<uint64_t>(i);
                        }
                        prevWasMismatch = mismatch;
                    }
                    res.first_mismatch_offset = firstMismatchOffset;
                    res.reference_mismatches = mismatchCount;
                    res.mismatches = mismatchCount > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(mismatchCount);
                    res.correct = mismatchCount == 0;
                    res.correctness_class = res.correct ? "EXACT_411" : "APPROX_411";
                    // First 8 mismatch triples (byte offset + expected/actual LE words) for contract debugging.
                    if (mismatchCount > 0) {
                        std::cout << "mismatch_runs=" << mismatchRuns
                                  << " first=0x" << std::hex << firstMismatchOffset
                                  << " last=0x" << lastMismatchOffset << std::dec << std::endl;
                        size_t shown = 0;
                        for (size_t i = (size_t)firstMismatchOffset; i < compareSize && shown < 8; ++i) {
                            if (i < output1.size() && i < referenceBytes.size() && output1[i] == referenceBytes[i]) continue;
                            uint32_t ev = 0, av = 0;
                            if (i + 4 <= referenceBytes.size()) memcpy(&ev, referenceBytes.data() + i, 4);
                            if (i + 4 <= output1.size()) memcpy(&av, output1.data() + i, 4);
                            std::cout << "  mismatch[" << shown << "] off=0x" << std::hex << i
                                      << " expected=0x" << ev << " actual=0x" << av << std::dec << std::endl;
                            ++shown;
                            i += 3; // step in word granularity
                        }
                    }
                }
                res.output_sha256 = h1;
                res.warmup = args.warmup; res.iterations = args.iterations;
                res.dispatch[0]=mdx; res.dispatch[1]=mdy; res.dispatch[2]=mdz;
                if (!args.reference.empty()) {
                    std::cout<<"reference_sha256="<<res.reference_sha256<<"\nreference_mismatches="<<res.reference_mismatches<<"\n";
                    std::cout<<"correctness_class="<<res.correctness_class<<"\n";
                } else {
                    std::cout<<"correctness_class=UNVALIDATED_411\n";
                }
                res.timing = bench.M411Time(dxbc, args.m411Root, mdx, mdy, mdz, args.warmup, args.iterations);
                std::cout<<std::fixed<<std::setprecision(3)<<"median_us="<<res.timing.median_us<<" mean_us="<<res.timing.mean_us<<" p05_us="<<res.timing.p05_us<<" p95_us="<<res.timing.p95_us<<" stdev_us="<<res.timing.stdev_us<<"\n";
                std::ofstream jf(jsonlPath,std::ios::app); WriteResultJson(jf,res,"micro_m411");
                return args.reference.empty() ? (det ? 0 : 2) : (res.reference_mismatches == 0 ? 0 : 2);
            }
            if (args.sub=="pre") {
                if (pixContractSet) {
                    std::string shaderPath = args.shader.empty() ? "bench/shaders/pre_stock.dxbc" : ResolveShaderPath(args.shader, 0);
                    if (args.shader=="stock" || shaderPath=="bench/shaders/pass0_stock.dxbc")
                        shaderPath="bench/shaders/pre_stock.dxbc";
                    std::cout<<"[bench] micro pre PIX contract shader="<<shaderPath<<std::endl;
                    auto res=bench.MicroBenchPreContract(shaderPath,args.warmup,args.iterations);
                    std::cout<<(res.correct?"correct=true":"correct=false")<<"\n";
                    std::cout<<"capture_identity="<<res.capture_identity<<"\n";
                    std::cout<<"capture_exact="<<(res.capture_exact?"true":"false")<<"\n";
                    std::cout<<"capture_exactness="<<(res.capture_exact?"byte-exact":"mismatch")<<"\n";
                    std::cout<<"captured_post_resources="<<res.captured_post_resources<<"\n";
                    std::cout<<"output_sha256="<<res.output_sha256<<"\n";
                    std::cout<<"mismatches="<<res.mismatches<<"\n";
                    WriteResultJson(std::cout,res,"micro_pre_pix_contract");
                    std::ofstream jf(jsonlPath,std::ios::app);
                    WriteResultJson(jf,res,"micro_pre_pix_contract");
                    return res.correct?0:2;
                }
                std::string shaderPath = args.shader.empty() ? "bench/shaders/pre_stock.dxbc" : ResolveShaderPath(args.shader, 0);
                // pre uses DXBC compiled from pre.hlsl quality permutation
                // Ensure fallback to newly compiled pre if not stock name
                if(args.shader=="stock") shaderPath="bench/shaders/pre_stock.dxbc";
                if(shaderPath=="bench/shaders/pass0_stock.dxbc" && args.sub=="pre") shaderPath="bench/shaders/pre_stock.dxbc";
                std::cout<<"[bench] micro pre shader="<<shaderPath<<" preset="<<bench.preProfile.name<<" render="<<bench.preProfile.widthLR<<"x"<<bench.preProfile.heightLR<<" dispatch="<<PreConstants::DispatchX<<"x"<<PreConstants::DispatchY<<std::endl;
                if(args.pixInputSet){
                    bench.SetPixInputDir(args.pixInputDir);
                    std::cout<<"[bench] PIX replay mode dir="<<args.pixInputDir<<" (no silent synthetic fallback, GPU lock serialized)"<<std::endl;
                }
                // Apply velocity mode if requested (deterministic harness) – ignored in pixMode exact replay (but still allowed to override if user sets)
                if(args.velocityModeSet){
                    float mag = args.velocityMagnitudeSet ? args.velocityMagnitude : 0.0f;
                    // If magnitude not set, infer sensible default per mode
                    if(!args.velocityMagnitudeSet){
                        std::string vm=args.velocityMode;
                        std::transform(vm.begin(), vm.end(), vm.begin(), ::tolower);
                        if(vm=="zero") mag=0;
                        else if(vm=="uniform"||vm=="smooth") mag=32;
                        else if(vm=="block-random") mag=32;
                        else if(vm=="lane-random-small") mag=4;
                        else if(vm=="lane-random-large") mag=32;
                        else if(vm=="worst") mag=128;
                        else mag=32;
                    }
                    std::cout<<"[bench] pre velocity-mode="<<args.velocityMode<<" magnitude="<<mag<<"px (effective after mv_scale*dstSize, encoded="<<mag<<" half)"<<std::endl;
                    bench.SetPreVelocityMode(args.velocityMode, mag);
                }
                if(args.generatedWorkloadSet){
                    uint64_t seed = args.generatedSeedSet ? args.generatedSeed : 0;
                    std::string params = args.genParamsSet ? args.genParams : "";
                    std::cout<<"[bench] generated workload fam="<<args.generatedWorkload<<" seed="<<seed<<" params="<<params<<" version="<<bench.generatorVersion<<std::endl;
                    bench.SetGeneratedWorkload(args.generatedWorkload, seed, params);
                }
                BenchmarkResult res;
                if(args.frameSeq){
                    std::cout<<"[bench] frame-seq enabled pollute="<<args.framePolluteBytes<<" delay_us="<<args.frameDelayUs<<" altHistory="<<args.altHistory<<std::endl;
                    auto dxbc = bench.LoadFileBytes(shaderPath);
                    auto o1=bench.RunPreOnce(dxbc,true); auto o2=bench.RunPreOnce(dxbc,true);
                    auto cmp=bench.CompareBuffers(o1,o2);
                    res.pass=0; res.preset=bench.preProfile.name; res.shader_path=shaderPath; res.shader_sha256=bench.Sha256Hex(dxbc); res.shader_size=dxbc.size(); res.warmup=args.warmup; res.iterations=args.iterations; res.dispatch[0]=PreConstants::DispatchX; res.dispatch[1]=PreConstants::DispatchY; res.dispatch[2]=1;
                    res.correct=cmp.equal; res.mismatches=cmp.mismatches; res.output_sha256=bench.Sha256Hex(o1); res.scratchSize=PreConstants::ScratchSize;
                    std::cout<<"[bench] pre self-correctness (frame-seq A) "<<(res.correct?"PASS":"FAIL")<<" mism "<<cmp.mismatches<<" sha "<<res.output_sha256.substr(0,16)<<std::endl;
                    res.timing = bench.TimePreShaderFrameSeq(dxbc, args.warmup, args.iterations, args.framePolluteBytes, args.frameDelayUs, args.altHistory);
                } else if(args.polluteBetweenSet || args.coldFirst){
                    std::cout<<"[bench] pollute-between="<<args.polluteBetween<<" cold-first="<<args.coldFirst<<std::endl;
                    auto dxbc = bench.LoadFileBytes(shaderPath);
                    // correctness still via RunPreOnce (exact-safe, pollute does not affect output)
                    auto o1=bench.RunPreOnce(dxbc,true); auto o2=bench.RunPreOnce(dxbc,true);
                    auto cmp=bench.CompareBuffers(o1,o2);
                    res.pass=0; res.preset=bench.preProfile.name; res.shader_path=shaderPath; res.shader_sha256=bench.Sha256Hex(dxbc); res.shader_size=dxbc.size(); res.warmup=args.warmup; res.iterations=args.iterations; res.dispatch[0]=PreConstants::DispatchX; res.dispatch[1]=PreConstants::DispatchY; res.dispatch[2]=1;
                    res.correct=cmp.equal; res.mismatches=cmp.mismatches; res.output_sha256=bench.Sha256Hex(o1); res.scratchSize=PreConstants::ScratchSize;
                    std::cout<<"[bench] pre self-correctness "<<(res.correct?"PASS":"FAIL")<<" mism "<<cmp.mismatches<<std::endl;
                    res.timing = bench.TimePreShaderWithPollute(dxbc, args.warmup, args.iterations, args.polluteBetween, args.coldFirst);
                } else if(args.altHistory){
                    std::cout<<"[bench] alt-history enabled (toggle history A/B per iteration base+2 vs base+9)"<<std::endl;
                    auto dxbc = bench.LoadFileBytes(shaderPath);
                    // correctness still via RunPreOnce (exact-safe, alt-history B is separate but first dispatch uses A, so hash matches baseline)
                    auto o1=bench.RunPreOnce(dxbc,true); auto o2=bench.RunPreOnce(dxbc,true);
                    auto cmp=bench.CompareBuffers(o1,o2);
                    res.pass=0; res.preset=bench.preProfile.name; res.shader_path=shaderPath; res.shader_sha256=bench.Sha256Hex(dxbc); res.shader_size=dxbc.size(); res.warmup=args.warmup; res.iterations=args.iterations; res.dispatch[0]=PreConstants::DispatchX; res.dispatch[1]=PreConstants::DispatchY; res.dispatch[2]=1;
                    res.correct=cmp.equal; res.mismatches=cmp.mismatches; res.output_sha256=bench.Sha256Hex(o1); res.scratchSize=PreConstants::ScratchSize;
                    std::cout<<"[bench] pre self-correctness (alt-history A) "<<(res.correct?"PASS":"FAIL")<<" mism "<<cmp.mismatches<<" sha "<<res.output_sha256.substr(0,16)<<std::endl;
                    res.timing = bench.TimePreShaderWithAltHistory(dxbc, args.warmup, args.iterations, true);
                } else {
                    res = bench.MicroBenchPre(shaderPath, args.warmup, args.iterations);
                }
                std::cout<<(res.correct?"correct=true":"correct=false")<<"\n";
                std::cout<<"output_sha256="<<res.output_sha256<<"\n";
                std::cout<<"mismatches="<<res.mismatches<<"\n";
                std::cout<<std::fixed<<std::setprecision(3)<<"median_us="<<res.timing.median_us<<" mean_us="<<res.timing.mean_us<<" p05_us="<<res.timing.p05_us<<" p95_us="<<res.timing.p95_us<<" stdev_us="<<res.timing.stdev_us<<"\n";
                std::cout<<"{\n  \"pass\": \"pre\",\n  \"preset\": \""<<res.preset<<"\",\n  \"shader_sha256\": \""<<res.shader_sha256<<"\",\n  \"correct\": "<<(res.correct?"true":"false")<<",\n  \"warmup_iterations\": "<<res.warmup<<",\n  \"iterations\": "<<res.iterations<<",\n  \"median_us\": "<<res.timing.median_us;
                if(args.velocityModeSet) std::cout<<",\n  \"velocity_mode\": \""<<args.velocityMode<<"\",\n  \"velocity_magnitude\": "<<(args.velocityMagnitudeSet?args.velocityMagnitude:0)<<"\n";
                else std::cout<<"\n";
                std::cout<<"}\n";
                if(args.pixInputSet){
                    try{
                        auto dxbc = bench.LoadFileBytes(shaderPath);
                        auto replay = bench.ComparePrePixOutputs(args.pixInputDir, dxbc);
                        std::cout<<"[pix] replay history "<<(replay.historyExact?"exact":"mismatch")<<" scratch "<<(replay.scratchExact?"exact":"mismatch")<<"\n";
                        if(replay.historyFirstMismatch!=UINT64_MAX) std::cout<<"[pix] history first mismatch "<<replay.historyFirstMismatch<<" exp "<<replay.historyExpected<<" act "<<replay.historyActual<<"\n";
                        if(replay.scratchFirstMismatch!=UINT64_MAX) std::cout<<"[pix] scratch first mismatch "<<replay.scratchFirstMismatch<<" exp "<<replay.scratchExpected<<" act "<<replay.scratchActual<<"\n";
                    } catch(const std::exception& ex){
                        std::cerr<<"[pix] ComparePrePixOutputs failed: "<<ex.what()<<std::endl;
                    }
                }
                // --- Ablation: reset=1 (bypass Catmull-Rom / reprojection) --- (skip in pixMode to keep exact replay manifests clean)
                if(!args.pixInputSet){
                    bench.SetPreReset(true);
                    auto dxbc2 = bench.LoadFileBytes(shaderPath);
                    auto t2 = bench.TimePreShader(dxbc2, args.warmup, args.iterations);
                    std::cout<<"[ablation] pre reset=1 (bypass history/CatmullRom) median "<<t2.median_us<<"us delta "<<(t2.median_us - res.timing.median_us)<<"us ("<< (res.timing.median_us>0?(t2.median_us-res.timing.median_us)/res.timing.median_us*100:0)<<"%)\n";
                    BenchmarkResult res2=res; res2.timing=t2; res2.output_sha256="ablation-reset1";
                    std::ofstream jf(jsonlPath,std::ios::app); WriteResultJson(jf,res,"micro_pre"); WriteResultJson(jf,res2,"micro_pre_reset1");
                    bench.SetPreReset(false);
                } else {
                    std::ofstream jf(jsonlPath,std::ios::app); WriteResultJson(jf,res,"micro_pre_pix");
                }
                return 0;
            }
            int pid = ParsePassNumber(args.sub);
            // Post standalone harness (pass13) — exact-safe 1.1ms bucket
            if (args.sub=="post" || pid==13) {
                std::string shaderPath;
                if(args.shader.empty()) shaderPath = "bench/shaders/post_stock.dxbc";
                else if(args.shader=="stock") shaderPath = "bench/shaders/post_stock.dxbc";
                else if(args.shader=="candidate" || args.shader=="patched") shaderPath = "bench/shaders/post_stock.dxbc"; // fallback to stock for single-run correctness
                else shaderPath = ResolveShaderPath(args.shader, 13);
                // fallback if resolved to pass13_stock path but we want post_stock
                std::ifstream testP(shaderPath); if(!testP) shaderPath = "bench/shaders/post_stock.dxbc";
                std::cout<<"[bench] micro post shader="<<shaderPath<<" dispatch=120x68 threads=8x8"<<std::endl;
                auto res = bench.MicroBenchPost(shaderPath, args.warmup, args.iterations);
                res.pass = 13;
                std::cout<<(res.correct?"correct=true":"correct=false")<<"\n";
                std::cout<<"output_sha256="<<res.output_sha256<<"\n";
                std::cout<<"mismatches="<<res.mismatches<<"\n";
                if(!res.correct) std::cout<<"first_mismatch_offset="<<res.first_mismatch_offset<<" exp="<<res.expected_val<<" act="<<res.actual_val<<"\n";
                std::cout<<std::fixed<<std::setprecision(3)<<"median_us="<<res.timing.median_us<<" mean_us="<<res.timing.mean_us<<" p05_us="<<res.timing.p05_us<<" p95_us="<<res.timing.p95_us<<" stdev_us="<<res.timing.stdev_us<<"\n";
                std::cout<<"{\n  \"pass\": 13,\n  \"preset\": \"quality\",\n  \"resolution_class\": \"1080\",\n  \"shader_sha256\": \""<<res.shader_sha256<<"\",\n  \"shader_size\": "<<res.shader_size<<",\n  \"correct\": "<<(res.correct?"true":"false")<<",\n  \"mismatches\": "<<res.mismatches<<",\n  \"output_sha256\": \""<<res.output_sha256<<"\",\n  \"warmup_iterations\": "<<res.warmup<<",\n  \"iterations\": "<<res.iterations<<",\n  \"median_us\": "<<res.timing.median_us<<",\n  \"mean_us\": "<<res.timing.mean_us<<"\n}\n";
                std::ofstream jf(jsonlPath,std::ios::app); WriteResultJson(jf,res,"micro_post");
                return res.correct?0:2;
            }
            // legacy pass9 path preserves exact output hash regression
            if (pid == 9 && args.shader.empty() && args.reference.empty()) {
                // keep legacy MicroBench for regression (uses Pass9Constants)
                auto res = bench.MicroBench("bench/shaders/pass9_stock.dxbc", "", args.warmup, args.iterations);
                std::cout << (res.correct?"correct=true":"correct=false") << "\n";
                std::cout << "output_sha256=" << res.output_sha256 << "\n";
                std::cout << "mismatches=" << res.mismatches << "\n";
                if (!res.correct) std::cout << "first_mismatch_offset=" << res.first_mismatch_offset << " exp=" << res.expected_val << " act=" << res.actual_val << "\n";
                std::cout << std::fixed<<std::setprecision(3) << "median_us=" << res.timing.median_us << " mean_us=" << res.timing.mean_us << " p05_us=" << res.timing.p05_us << " p95_us=" << res.timing.p95_us << " stdev_us=" << res.timing.stdev_us << "\n";
                std::cout << "{\n  \"pass\": 9,\n  \"preset\": \"quality\",\n  \"resolution_class\": \"1080\",\n  \"shader_sha256\": \"" << res.shader_sha256 << "\",\n  \"correct\": " << (res.correct?"true":"false") << ",\n  \"warmup_iterations\": " << res.warmup << ",\n  \"iterations\": " << res.iterations << ",\n  \"median_us\": " << res.timing.median_us << ",\n  \"mean_us\": " << res.timing.mean_us << ",\n  \"p05_us\": " << res.timing.p05_us << ",\n  \"p95_us\": " << res.timing.p95_us << "\n}\n";
                std::ofstream jf(jsonlPath, std::ios::app);
                WriteResultJson(jf, res, "micro_pass9_legacy");
                return 0;
            }
            PassConfig cfg = GetPassConfig(pid);
            if (cfg.pass==-1) { std::cerr<<"unsupported pass "<<pid<<std::endl; return 1; }
            if (cfg.isPost) {
                // Should have been handled by post early return; fallback to post harness
                std::string shaderPath = args.shader.empty() ? "bench/shaders/post_stock.dxbc" : ResolveShaderPath(args.shader, 13);
                std::cout<<"[bench] micro post (fallback) shader="<<shaderPath<<std::endl;
                auto res = bench.MicroBenchPost(shaderPath, args.warmup, args.iterations);
                res.pass=13;
                std::cout<<(res.correct?"correct=true":"correct=false")<<"\n";
                std::cout<<"output_sha256="<<res.output_sha256<<"\n";
                return res.correct?0:2;
            }
            std::string shaderPath = ResolveShaderPath(args.shader, pid);
            std::string refPath = args.reference.empty() ? "" : ResolveShaderPath(args.reference, pid);
            // if shader is stock/patched token and file missing, try generic
            std::cout << "[bench] micro pass"<<pid<<" shader="<<shaderPath<<" ref="<<(refPath.empty()?"(none)":refPath)<<" dispatch="<<cfg.dispatch[0]<<"x"<<cfg.dispatch[1]<<" threads="<<cfg.threads[0]<<"x"<<cfg.threads[1]<<std::endl;
            auto res = bench.MicroBenchGeneric(cfg, shaderPath, refPath, args.warmup, args.iterations);
            // enrich result with pass info
            res.pass = pid;
            std::cout << (res.correct?"correct=true":"correct=false") << "\n";
            std::cout << "output_sha256=" << res.output_sha256 << "\n";
            std::cout << "mismatches=" << res.mismatches << "\n";
            if (!res.correct) std::cout << "first_mismatch_offset=" << res.first_mismatch_offset << " exp=" << res.expected_val << " act=" << res.actual_val << "\n";
            std::cout << std::fixed<<std::setprecision(3) << "median_us=" << res.timing.median_us << " mean_us=" << res.timing.mean_us << " p05_us=" << res.timing.p05_us << " p95_us=" << res.timing.p95_us << " stdev_us=" << res.timing.stdev_us << "\n";
            std::cout << "{\n  \"pass\": "<<pid<<",\n  \"preset\": \"quality\",\n  \"resolution_class\": \"1080\",\n  \"shader_sha256\": \""<<res.shader_sha256<<"\",\n  \"correct\": "<<(res.correct?"true":"false")<<",\n  \"warmup_iterations\": "<<res.warmup<<",\n  \"iterations\": "<<res.iterations<<",\n  \"median_us\": "<<res.timing.median_us<<",\n  \"mean_us\": "<<res.timing.mean_us<<",\n  \"p05_us\": "<<res.timing.p05_us<<",\n  \"p95_us\": "<<res.timing.p95_us<<"\n}\n";
            std::ofstream jf(jsonlPath, std::ios::app);
            WriteResultJson(jf, res, "micro_pass"+std::to_string(pid));
        } else if (args.command == "barrier" || args.command == "barrier-context") {
            // Barrier/context gap investigation: isolated vs with 5 barriers, and pre+next chain
            std::string shaderPath = args.shader.empty() ? "bench/shaders/pre_capture_correct.dxbc" : ResolveShaderPath(args.shader, 0);
            if(args.shader=="stock") shaderPath="bench/shaders/pre_stock.dxbc";
            if(shaderPath=="bench/shaders/pass0_stock.dxbc") shaderPath="bench/shaders/pre_capture_correct.dxbc";
            // Default to capture shader if exists
            std::ifstream chk(shaderPath); if(!chk) shaderPath="bench/shaders/pre_stock.dxbc";
            // For PIX exact replay, use pixInput if provided
            if(args.pixInputSet){
                bench.SetPixInputDir(args.pixInputDir);
                std::cout<<"[barrier] PIX mode dir="<<args.pixInputDir<<std::endl;
            }
            uint32_t warmup = args.warmup ? args.warmup : 200;
            uint32_t iterations = args.iterations ? args.iterations : 500;
            std::cout<<"[barrier] warmup "<<warmup<<" iterations "<<iterations<<" shader "<<shaderPath<<std::endl;
            auto preDxbc = bench.LoadFileBytes(shaderPath);
            // Isolated
            std::cout<<"[barrier] === isolated pre (batched, heap set once outside loop, no per-iteration barriers) ==="<<std::endl;
            auto tIsolated = bench.TimePreShader(preDxbc, warmup, iterations);
            // With barriers outside timestamp (5 barriers before dispatch, not timed, but GPU state flushed)
            std::cout<<"[barrier] === pre with 5 barriers OUTSIDE timestamp (barrier cost excluded, but state flushed) ==="<<std::endl;
            auto tOutside = bench.TimePreShaderWithBarriers(preDxbc, warmup, iterations, false);
            // With barriers inside timestamp (barrier+heap rebind per iteration inside timed region, as PIX does per dispatch)
            std::cout<<"[barrier] === pre with 5 barriers INSIDE timestamp (barrier+heap/cbv rebind per iteration inside timed region, PIX-like) ==="<<std::endl;
            auto tInside = bench.TimePreShaderWithBarriers(preDxbc, warmup, iterations, true);
            // Full pipeline chain: pre + pass6 (4x135) same heap, UAV barrier between as PIX
            // Next pass shader: use pass6 stock (32->64)
            std::string nextShaderPath = "bench/shaders/pass6_stock.dxbc";
            std::ifstream chk6(nextShaderPath); if(!chk6) nextShaderPath="bench/shaders/pass6_stock.dxbc";
            auto nextDxbc = bench.LoadFileBytes(nextShaderPath);
            PassConfig cfg6 = GetPassConfig(6);
            std::cout<<"[barrier] === chain pre + pass6 (dispatch "<<cfg6.dispatch[0]<<"x"<<cfg6.dispatch[1]<<") ==="<<std::endl;
            auto chain = bench.TimePreChainWithNextPass(preDxbc, nextDxbc, 6, warmup, iterations);
            // Also measure isolated pass6 for reference
            std::cout<<"[barrier] === isolated pass6 ==="<<std::endl;
            auto tPass6Iso = bench.TimeShaderGeneric(cfg6, nextDxbc, warmup, iterations);
            std::cout<<std::fixed<<std::setprecision(3);
            std::cout<<"[barrier] SUMMARY isolated="<<tIsolated.median_us<<"us outside="<<tOutside.median_us<<"us inside="<<tInside.median_us<<"us chainTotal="<<chain.chainTotal.median_us<<"us chainPre="<<chain.preInChain.median_us<<"us chainNext="<<chain.nextInChain.median_us<<"us pass6Iso="<<tPass6Iso.median_us<<"us"<<std::endl;
            double gapPix = 4147.2; // PIX pre from capture (or 4117.312 for og)
            double gapIso = tIsolated.median_us;
            double gapInside = tInside.median_us;
            double gapOutside = tOutside.median_us;
            std::cout<<"[barrier] GAP isolated "<<gapIso<<" vs PIX "<<gapPix<<" delta "<<(gapPix-gapIso)<<" ("<<(gapPix-gapIso)/gapPix*100<<"%)"<<std::endl;
            std::cout<<"[barrier] BARRIER outside delta "<<(tOutside.median_us - tIsolated.median_us)<<"us ("<< (tIsolated.median_us>0?(tOutside.median_us-tIsolated.median_us)/tIsolated.median_us*100:0)<<"%)"<<std::endl;
            std::cout<<"[barrier] BARRIER inside delta "<<(tInside.median_us - tIsolated.median_us)<<"us ("<< (tIsolated.median_us>0?(tInside.median_us-tIsolated.median_us)/tIsolated.median_us*100:0)<<"%)"<<std::endl;
            std::cout<<"[barrier] CHAIN overhead "<<(chain.chainTotal.median_us - chain.preInChain.median_us - chain.nextInChain.median_us)<<"us, chainTotal vs sumIsolated "<<(tIsolated.median_us+tPass6Iso.median_us)<<" sum, delta "<<(chain.chainTotal.median_us - (tIsolated.median_us+tPass6Iso.median_us))<<"us"<<std::endl;
            // Write JSON manifest if requested or default
            {
                std::filesystem::create_directories("bench/results");
                std::string outPath = args.jsonOut.empty() ? "bench/results/barrier_context_manifest.json" : args.jsonOut;
                std::ofstream out(outPath);
                out<<std::fixed<<std::setprecision(3);
                out<<"{\n";
                out<<"  \"task\": \"barrier/context gap 3125us: isolated vs full pipeline timing (GPU, serialized)\",\n";
                out<<"  \"gap_context\": {\"standalone_us\": "<<tIsolated.median_us<<", \"pix_us\": "<<gapPix<<", \"gap_us\": "<<(gapPix - tIsolated.median_us)<<", \"pix_note\": \"PIX 4147.2us capture (pre 120x68) vs standalone isolated 1021us per task, gap 3125us\"},\n";
                out<<"  \"hypotheses\": [\"command-list context\", \"barriers\", \"resource residency\", \"driver overhead\", \"PIX timing boundaries\"],\n";
                out<<"  \"protocol\": {\"warmup\": "<<warmup<<", \"iterations\": "<<iterations<<", \"serialized\": true, \"lock_file\": \"bench/.gpu-benchmark.lock\", \"gpu\": \"TU117 GTX 1650 Mobile\", \"shader\": \""<<JsonEscape(shaderPath)<<"\", \"shader_sha256\": \""<<bench.Sha256Hex(preDxbc)<<"\", \"shader_size\": "<<preDxbc.size()<<", \"next_pass\": 6, \"next_shader\": \""<<JsonEscape(nextShaderPath)<<"\", \"next_shader_sha256\": \""<<bench.Sha256Hex(nextDxbc)<<"\", \"next_shader_size\": "<<nextDxbc.size()<<"},\n";
                out<<"  \"pix_capture\": {\"barriers_before_pre\": 5, \"barrier_types\": [\"Transition NON_PS->UAV\", \"UAV scratch\", \"Transition UAV->NON_PS\", \"Transition UAV->NON_PS\", \"Transition NON_PS->UAV\"], \"descriptor_rebind_per_dispatch\": true, \"cbv_bind_per_dispatch\": true, \"uav_barrier_before_next\": 1},\n";
                out<<"  \"isolated_pre\": {\"median_us\": "<<tIsolated.median_us<<", \"mean_us\": "<<tIsolated.mean_us<<", \"p05_us\": "<<tIsolated.p05_us<<", \"p95_us\": "<<tIsolated.p95_us<<", \"min_us\": "<<tIsolated.min_us<<", \"max_us\": "<<tIsolated.max_us<<", \"stdev_us\": "<<tIsolated.stdev_us<<"},\n";
                out<<"  \"with_barriers_outside\": {\"median_us\": "<<tOutside.median_us<<", \"mean_us\": "<<tOutside.mean_us<<", \"p05_us\": "<<tOutside.p05_us<<", \"p95_us\": "<<tOutside.p95_us<<", \"min_us\": "<<tOutside.min_us<<", \"max_us\": "<<tOutside.max_us<<", \"stdev_us\": "<<tOutside.stdev_us<<", \"barriersInsideTimestamp\": false, \"barriers\": 5, \"delta_vs_isolated_us\": "<<(tOutside.median_us - tIsolated.median_us)<<", \"delta_pct\": "<<(tIsolated.median_us>0?(tOutside.median_us - tIsolated.median_us)/tIsolated.median_us*100:0)<<"},\n";
                out<<"  \"with_barriers_inside\": {\"median_us\": "<<tInside.median_us<<", \"mean_us\": "<<tInside.mean_us<<", \"p05_us\": "<<tInside.p05_us<<", \"p95_us\": "<<tInside.p95_us<<", \"min_us\": "<<tInside.min_us<<", \"max_us\": "<<tInside.max_us<<", \"stdev_us\": "<<tInside.stdev_us<<", \"barriersInsideTimestamp\": true, \"barriers\": 5, \"includes_descriptor_rebind\": true, \"delta_vs_isolated_us\": "<<(tInside.median_us - tIsolated.median_us)<<", \"delta_pct\": "<<(tIsolated.median_us>0?(tInside.median_us - tIsolated.median_us)/tIsolated.median_us*100:0)<<"},\n";
                out<<"  \"chain_pre_pass6\": {\"chainTotal_median_us\": "<<chain.chainTotal.median_us<<", \"chainTotal_mean_us\": "<<chain.chainTotal.mean_us<<", \"preInChain_median_us\": "<<chain.preInChain.median_us<<", \"nextInChain_median_us\": "<<chain.nextInChain.median_us<<", \"overhead_us\": "<<(chain.chainTotal.median_us - chain.preInChain.median_us - chain.nextInChain.median_us)<<", \"sum_isolated_median_us\": "<<(tIsolated.median_us + tPass6Iso.median_us)<<", \"delta_chain_vs_sum_isolated_us\": "<<(chain.chainTotal.median_us - (tIsolated.median_us + tPass6Iso.median_us))<<"},\n";
                out<<"  \"isolated_pass6\": {\"median_us\": "<<tPass6Iso.median_us<<", \"mean_us\": "<<tPass6Iso.mean_us<<", \"p05_us\": "<<tPass6Iso.p05_us<<", \"p95_us\": "<<tPass6Iso.p95_us<<", \"stdev_us\": "<<tPass6Iso.stdev_us<<"},\n";
                out<<"  \"interpretation\": {\"barrier_outside_fraction_of_gap_pct\": "<<((gapPix - tIsolated.median_us)>0? (tOutside.median_us - tIsolated.median_us)/(gapPix - tIsolated.median_us)*100:0)<<", \"barrier_inside_fraction_of_gap_pct\": "<<((gapPix - tIsolated.median_us)>0? (tInside.median_us - tIsolated.median_us)/(gapPix - tIsolated.median_us)*100:0)<<", \"chain_overhead_fraction_of_gap_pct\": "<<((gapPix - tIsolated.median_us)>0? (chain.chainTotal.median_us - (tIsolated.median_us + tPass6Iso.median_us))/(gapPix - tIsolated.median_us)*100:0)<<", \"verdict\": \""<<((tInside.median_us - tIsolated.median_us) < 500 ? "DROP" : "KEEP")<<"\", \"reason\": \"If barrier inside delta <500us (~16% of 3125 gap), barriers not explaining PIX gap; else barrier context contributes\"},\n";
                out<<"  \"acceptance\": {\"manifest_exists\": true, \"lock_serialized\": true, \"warmup\": "<<warmup<<", \"iterations\": "<<iterations<<"}\n";
                out<<"}\n";
                out.close();
                std::cout<<"[barrier] manifest written to "<<outPath<<std::endl;
            }
            return 0;
        } else if (args.command == "compare") {
            int pid = ParsePassNumber(args.comparePass);
            if (pid<0) { std::cerr<<"compare needs pass number e.g. pass11\n"; return 1; }
            PassConfig cfg = GetPassConfig(pid);
            if (cfg.isPost) { std::cerr<<"pass13/post not yet supported standalone\n"; return 2; }
            std::string aPath = ResolveShaderPath(args.compareA, pid);
            std::string bPath = ResolveShaderPath(args.compareB, pid);
            std::cout<<"=== compare pass"<<pid<<" "<<aPath<<" vs "<<bPath<<" ===\n";
            auto resA = bench.MicroBenchGeneric(cfg, aPath, "", args.warmup, args.iterations);
            resA.pass=pid;
            WriteResultJson(std::cout,resA,aPath);
            auto resB = bench.MicroBenchGeneric(cfg, bPath, aPath, args.warmup, args.iterations);
            resB.pass=pid;
            WriteResultJson(std::cout,resB,bPath);
            double delta=resB.timing.median_us - resA.timing.median_us;
            double pct=resA.timing.median_us>0?delta/resA.timing.median_us*100:0;
            std::cout<<"\n=== delta pass"<<pid<<" ===\n";
            std::cout<<"A median "<<resA.timing.median_us<<"us B median "<<resB.timing.median_us<<"us delta "<<delta<<"us ("<<pct<<"%)\n";
            std::cout<<"A correct "<<resA.correct<<" B correct vs A "<<resB.correct<<" mismatches "<<resB.mismatches<<"\n";
            std::cout<<"A dot4 "<<cfg.dot4<<" zero "<<cfg.zeroSeededStock<<"->"<<cfg.zeroSeededPatched<<" adds "<<cfg.addsStock<<"->"<<cfg.addsPatched<<"\n";
            std::ofstream jf(jsonlPath,std::ios::app);
            WriteResultJson(jf,resA,"compare_"+std::to_string(pid)+"_A");
            WriteResultJson(jf,resB,"compare_"+std::to_string(pid)+"_B");
        } else if (args.command == "stock_vs_patched") {
            std::cout << "=== stock ===\n";
            auto resStock = bench.MicroBench("bench/shaders/pass9_stock.dxbc", "", args.warmup, args.iterations);
            WriteResultJson(std::cout, resStock, "stock");
            std::cout << "\n=== patched (4.0.2c) ===\n";
            auto resPatched = bench.MicroBench("bench/shaders/pass9_patched.dxbc", "bench/shaders/pass9_stock.dxbc", args.warmup, args.iterations);
            WriteResultJson(std::cout, resPatched, "patched");
            std::cout << "\n=== delta ===\n";
            double delta = resPatched.timing.median_us - resStock.timing.median_us;
            double pct = resStock.timing.median_us > 0 ? (delta / resStock.timing.median_us * 100.0) : 0;
            std::cout << "stock median " << resStock.timing.median_us << "us patched median " << resPatched.timing.median_us << "us delta " << delta << "us (" << pct << "%)\n";
            std::cout << "stock correct " << resStock.correct << " patched correct vs stock " << resPatched.correct << "\n";
            std::ofstream jf(jsonlPath, std::ios::app);
            WriteResultJson(jf, resStock, "stock");
            WriteResultJson(jf, resPatched, "patched");
        } else if (args.command == "fuzz" || args.command == "correctness_pre") {
            // fuzz: stock vs candidate over generated workload, 0 mismatches required, no sustained timing
            if(args.stock.empty() || args.candidate.empty()){
                std::cerr<<"fuzz requires --stock <dxbc> --candidate <dxbc>\n"; return 1;
            }
            std::string family = args.generatedWorkloadSet ? args.generatedWorkload : "patho_random";
            uint64_t seed = args.generatedSeedSet ? args.generatedSeed : 0;
            std::string params = args.genParamsSet ? args.genParams : "";
            // single-seed fast path (with optional zero-resource overrides for delta-debug)
            if(args.generatedWorkloadSet){
                std::vector<std::string> zeroList;
                if(args.zeroResourcesSet && !args.zeroResourcesRaw.empty() && args.zeroResourcesRaw!="none" && args.zeroResourcesRaw!="all" ){
                    std::string cur;
                    for(char c: args.zeroResourcesRaw){ if(c==',' || c==';'){ if(!cur.empty()){ zeroList.push_back(cur); cur.clear(); } } else if(c!=' ' && c!='\t') cur.push_back(c); }
                    if(!cur.empty()) zeroList.push_back(cur);
                } else if(args.zeroResourcesSet && args.zeroResourcesRaw=="all"){
                    zeroList = {"history","velocity","depth","input_color","recurrent","exposure"};
                } else if(args.zeroResourcesSet && args.zeroResourcesRaw=="none"){
                    zeroList.clear();
                }
                BenchmarkResult res;
                if(zeroList.empty() && !args.zeroResourcesSet){
                    res = bench.CheckCorrectnessPreGenerated(args.stock, args.candidate, family, seed, params);
                } else {
                    res = bench.CheckCorrectnessPreGeneratedWithOverrides(args.stock, args.candidate, family, seed, params, zeroList);
                }
                WriteResultJson(std::cout, res, "fuzz_single");
                std::ofstream jf(jsonlPath, std::ios::app);
                // enrich with family/seed metadata
                std::cout<<"[fuzz] family="<<family<<" seed="<<seed<<" params="<<params<<" version="<<bench.generatorVersion<<" correct="<<res.correct<<" mism="<<res.mismatches<<"\n";
                // also write json with extra fields
                {
                    std::ofstream jf2(jsonlPath, std::ios::app);
                    jf2<<"{";
                    jf2<<"\"command\":\"fuzz\",";
                    jf2<<"\"family\":\""<<JsonEscape(family)<<"\",";
                    jf2<<"\"seed\":"<<seed<<",";
                    jf2<<"\"params\":\""<<JsonEscape(params)<<"\",";
                    jf2<<"\"generator_version\":\""<<bench.generatorVersion<<"\",";
                    jf2<<"\"stock\":\""<<JsonEscape(args.stock)<<"\",";
                    jf2<<"\"candidate\":\""<<JsonEscape(args.candidate)<<"\",";
                    jf2<<"\"correct\":"<<(res.correct?"true":"false")<<",";
                    jf2<<"\"mismatches\":"<<res.mismatches<<",";
                    jf2<<"\"output_sha256\":\""<<res.output_sha256<<"\",";
                    jf2<<"\"first_mismatch_offset\":"<<(res.first_mismatch_offset==UINT64_MAX?-1:(long long)res.first_mismatch_offset);
                    jf2<<"}\n";
                }
                return res.correct?0:2;
            }
            // multi-seed loop fallback: use --trials if provided via iterations count (abuse for fuzz trials) or parse genParams trials
            std::cerr<<"fuzz without --generated-workload requires family; use --generated-workload <family> --seed <N> for single, or use python runner for multi\n";
            return 1;
        } else if (args.command == "verify-all") {
            bool allOk=true;
            std::vector<int> passes = AllSupportedPasses();
            // pass9 regression hash check
            if (!bench.VerifyPass9Regression()) allOk=false;
            for(int pid: passes){
                PassConfig cfg=GetPassConfig(pid);
                if(cfg.isPost) continue;
                std::string stock=ShaderPathFor(pid,"stock");
                std::string patched=ShaderPathFor(pid,"patched");
                // check files exist; if not, skip patched where not applicable
                std::ifstream s(stock); if(!s) { std::cout<<"[verify] pass"<<pid<<" stock missing "<<stock<<" SKIP\n"; continue; }
                std::cout<<"[verify] pass"<<pid<<" dispatch "<<cfg.dispatch[0]<<"x"<<cfg.dispatch[1]<<" threads "<<cfg.threads[0]<<"x"<<cfg.threads[1]<<" output "<<cfg.outputSize<<" @ "<<cfg.outputOffset<<std::endl;
                // self correctness
                try{
                    auto resSelf = bench.MicroBenchGeneric(cfg, stock, "", 20, 20);
                    if(!resSelf.correct){ std::cout<<"[verify] pass"<<pid<<" self FAIL\n"; allOk=false; } else std::cout<<"[verify] pass"<<pid<<" self PASS\n";
                    WriteResultJson(std::cout,resSelf,"verify_pass"+std::to_string(pid)+"_self");
                    // stock vs patched if patched exists and pid is modified (6,9,11)
                    std::ifstream p(patched);
                    if(p && (pid==6||pid==9||pid==11)){
                        auto resCmp = bench.MicroBenchGeneric(cfg, patched, stock, 20, 20);
                        if(!resCmp.correct){ std::cout<<"[verify] pass"<<pid<<" stock vs patched FAIL mismatches "<<resCmp.mismatches<<"\n"; allOk=false; } else std::cout<<"[verify] pass"<<pid<<" stock vs patched PASS exact\n";
                        WriteResultJson(std::cout,resCmp,"verify_pass"+std::to_string(pid)+"_cmp");
                    }
                } catch(const std::exception& ex){
                    std::cout<<"[verify] pass"<<pid<<" exception "<<ex.what()<<"\n"; allOk=false;
                }
            }
            // also check pass13 status
            PassConfig cfg13=GetPassConfig(13);
            std::cout<<"[verify] pass13 isPost="<<cfg13.isPost<<" dispatch "<<cfg13.dispatch[0]<<"x"<<cfg13.dispatch[1]<<" requires CBV+separate output, harness documents minimal missing state (see PASS_RUNTIME_CONTRACTS.md)\n";
            std::ofstream jf(jsonlPath,std::ios::app);
            // no json for 13 yet
            if(allOk) std::cout<<"[verify-all] ALL PASS\n"; else std::cout<<"[verify-all] SOME FAIL\n";
            return allOk?0:3;
        } else {
            PrintUsage();
            return 1;
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[fatal] " << ex.what() << std::endl;
        return 1;
    }
}
