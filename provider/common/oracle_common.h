// SPDX-License-Identifier: MIT
//
// Backend-agnostic helpers shared by ffx_oracle (D3D12) and ffx_vk_oracle
// (Vulkan): deterministic input generation, R11G11B10/FP16 encoding, clip-dir
// loading, reference frame comparison and report rendering.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct RGB {
    float r, g, b;
};

struct ClipFrameParam {
    float jx = 0.0f;
    float jy = 0.0f;
    float preExposure = 1.0f;
};

struct FrameResult {
    int frame = 0;
    uint32_t rc = 0;
    uint32_t removed = 0;
    uint64_t fnv = 0;
    double nz_ratio = 0.0;
    uint64_t badexp = 0;
    double d_temp = 0.0;
    double wall_ms = 0.0;   // submit->GPU-complete wall time for this frame
    bool readback_ok = false;
    std::vector<uint8_t> bytes;
    std::vector<double> passes_us;
};

struct RunResult {
    bool setup_error = false;
    bool validation_failed = false;
    std::string error;
    std::string dll_name;
    std::string adapter;
    std::string pci_id;
    std::string driver_version;
    std::string provider_version;
    uint64_t provider_version_id = 0;
    uint32_t create_rc = 0;
    uint64_t vram_mb = 0;
    bool uma = false;
    bool stable_power_active = false;
    int warmup_frames = 0;
    int measured_frames = 0;
    std::vector<FrameResult> frames;
};

struct RefFrameCmp {
    uint64_t mismatch_bytes = 0;
    bool exact = false;
    double max_abs_diff = 0.0;
    double rmse = 0.0;
    double psnr_db = 999.0;
    double signed_bias = 0.0;
    double p999_abs_diff = 0.0;
    double q_corr = 1.0;
    double q_resid = 0.0;
    double border_max_abs_diff = 0.0;
    double border_p99_rel = 0.0;
    double border_p99_mulaw = 0.0;
    double border_rmse = 0.0;
    double interior_rmse = 0.0;
    double border_max_rel = 0.0;
    uint64_t nan_inf_count = 0;
};

struct ReportConfig {
    uint32_t renderW = 0, renderH = 0;
    uint32_t outputW = 0, outputH = 0;
    int frames = 0;
    int warmup = 0;
    bool drs = false;
    bool ae = false;
    int colorspace = 0;
    bool hasSharpen = false;
    float sharpen = 0.0f;
    float mvx = 0.0f, mvy = 0.0f;
    bool stages = false;
    std::string gitSha;
    std::string releaseTag;
    std::string targetId;
};

// Hashing / string helpers.
uint64_t Fnv1a(const uint8_t* p, size_t n);
std::string BaseName(const std::string& path);
std::string Lower(std::string s);
std::string FormatPciId(uint32_t vendorId, uint32_t deviceId);

// Deterministic math / encoding helpers.
float Halton(int index, int base);
uint16_t FloatToHalf(float v);
float HalfToFloat(uint16_t h);
uint32_t EncodeUnsignedSmall(float v, int mantBits);
uint32_t EncodeR11G11B10(float r, float g, float b);
float DecodeUnsignedSmall(uint32_t v, int mantBits);
RGB DecodeR11G11B10(uint32_t w);
double LumOfWord(uint32_t w);
double ComputeTempDiff(const std::vector<uint8_t>& prev,
                       const std::vector<uint8_t>& cur);
uint64_t SplitMix64(uint64_t& s);
double Rand01(uint64_t& s);
uint64_t MixHash(uint64_t a, uint64_t b);
float ClampColor(float v);

// CLI value parsing / validation.
bool ParseWH(const char* s, uint32_t& w, uint32_t& h);
bool ParseFloat(const char* s, float& out);
bool ParseMV(const char* s, float& x, float& y);
bool ParseIntStrict(const char* s, int& out);
bool ParseU32Strict(const char* s, uint32_t& out);
bool NormalizeColorFormat(std::string& f);
bool NormalizeExposureFormat(std::string& f);
bool IsValidArchetype(const std::string& av);

// File / clip-dir helpers.
bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& out, std::string* err);
bool WriteFileBytes(const std::string& path, const uint8_t* data, size_t n, std::string* err);
bool LoadClipParams(const std::string& clipDir, uint32_t renderW, uint32_t renderH, int frames,
                    std::vector<ClipFrameParam>& out, std::string* err);

// Deterministic per-frame synthetic inputs: R11G11B10 color, R32F inverted depth
// and R16G16F motion vectors (or raw fNN_*.bin reads when clipDir is set).
bool GenerateFrameInputs(const std::string& clipDir, const std::string& archetype,
                         uint32_t seed, float mvx, float mvy, int frame,
                         uint32_t rw, uint32_t rh,
                         std::vector<uint8_t>& color, std::vector<uint8_t>& depth,
                         std::vector<uint8_t>& mv, std::string* err);

// Encodes a constant exposure texture in the requested format
// (r32f | r16f | r8unorm | rgba16f).
bool EncodeExposureBytes(const std::string& format, uint32_t width, float value,
                         std::vector<uint8_t>& out);

// Reference-frame comparison and report rendering.
std::vector<RefFrameCmp> ComputeRefCmp(const RunResult& primary, const RunResult& ref,
                                       uint32_t ow, uint32_t oh);
bool RunOk(const RunResult& r, int frames);
void JsonString(FILE* f, const std::string& s);
double FiniteOrZero(double v);
void JsonPassArray(FILE* f, const std::vector<double>& passes);
void WriteReportJson(FILE* f, const ReportConfig& cfg, const RunResult& primary,
                     const RunResult& ref, bool haveRef,
                     const std::vector<RefFrameCmp>& cmp,
                     const std::vector<double>* lastPasses, bool ok);
void PrintTextReport(FILE* f, const RunResult& primary, const RunResult& ref, bool haveRef,
                     const std::vector<RefFrameCmp>& cmp, int frames, bool ok,
                     const std::string* preResultLine = nullptr);
