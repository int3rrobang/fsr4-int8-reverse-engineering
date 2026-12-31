// SPDX-License-Identifier: MIT
#include "oracle_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

// ---------------------------------------------------------------------------
// Hashing / string helpers.
// ---------------------------------------------------------------------------

uint64_t Fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::string BaseName(const std::string& path) {
    size_t pos = path.find_last_of("\\/");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

std::string Lower(std::string s) {
    for (char& c : s)
        c = (char)tolower((unsigned char)c);
    return s;
}

std::string FormatPciId(uint32_t vendorId, uint32_t deviceId) {
    char buf[32];
    snprintf(buf, sizeof buf, "0x%04x:0x%04x",
             (unsigned)vendorId, (unsigned)deviceId);
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Deterministic math / encoding helpers.
// ---------------------------------------------------------------------------

float Halton(int index, int base) {
    float f = 1.0f, r = 0.0f;
    while (index > 0) {
        f /= (float)base;
        r += f * (float)(index % base);
        index /= base;
    }
    return r;
}

uint16_t FloatToHalf(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int32_t e = (int32_t)((b >> 23) & 0xFFu) - 112;
    uint32_t m = b & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

float HalfToFloat(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) {
            uint32_t bits = s;
            float f;
            memcpy(&f, &bits, 4);
            return f;
        }
        const float v = (float)m * (1.0f / 16777216.0f);  // 2^-24
        return s ? -v : v;
    }
    if (e == 31) {
        uint32_t bits = s | 0x7F800000u | (m << 13);
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    uint32_t bits = s | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// Pack one unsigned float into a 5-bit-exponent, mantBits-mantissa field
// (R11G11B10: R/G have 6 mantissa bits, B has 5).
uint32_t EncodeUnsignedSmall(float v, int mantBits) {
    if (!(v > 0.0f)) return 0;
    uint32_t bits;
    memcpy(&bits, &v, 4);
    if (bits & 0x80000000u) return 0;  // negative
    int exp32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant32 = bits & 0x7FFFFFu;
    if (exp32 > 15) return (30u << mantBits) | ((1u << mantBits) - 1u);
    if (exp32 < -14) {
        // Denormal in the small format.
        double val = (1.0 + (double)mant32 / 8388608.0) * std::ldexp(1.0, exp32);
        double scaled = val * std::ldexp(1.0, 14) * (double)(1u << mantBits);
        uint32_t m = (uint32_t)(scaled + 0.5);
        if (m >= (1u << mantBits)) return (1u << mantBits);  // smallest normal
        return m;
    }
    uint32_t expField = (uint32_t)(exp32 + 15);
    uint32_t mant = mant32 >> (23 - mantBits);
    return (expField << mantBits) | mant;
}

uint32_t EncodeR11G11B10(float r, float g, float b) {
    return EncodeUnsignedSmall(r, 6) | (EncodeUnsignedSmall(g, 6) << 11) |
           (EncodeUnsignedSmall(b, 5) << 22);
}

float DecodeUnsignedSmall(uint32_t v, int mantBits) {
    uint32_t exp = v >> mantBits;
    uint32_t mant = v & ((1u << mantBits) - 1u);
    if (exp == 0) return (float)((double)mant / (double)(1u << mantBits) * std::ldexp(1.0, -14));
    if (exp == 31) return mant ? NAN : INFINITY;
    return (float)((1.0 + (double)mant / (double)(1u << mantBits)) *
                   std::ldexp(1.0, (int)exp - 15));
}

RGB DecodeR11G11B10(uint32_t w) {
    RGB c;
    c.r = DecodeUnsignedSmall(w & 0x7FFu, 6);
    c.g = DecodeUnsignedSmall((w >> 11) & 0x7FFu, 6);
    c.b = DecodeUnsignedSmall((w >> 22) & 0x3FFu, 5);
    return c;
}

double LumOfWord(uint32_t w) {
    RGB c = DecodeR11G11B10(w);
    const double r = std::isfinite(c.r) ? (double)c.r : 0.0;
    const double g = std::isfinite(c.g) ? (double)c.g : 0.0;
    const double b = std::isfinite(c.b) ? (double)c.b : 0.0;
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

double ComputeTempDiff(const std::vector<uint8_t>& prev,
                       const std::vector<uint8_t>& cur) {
    const size_t npix = std::min(prev.size(), cur.size()) / 4;
    if (npix == 0) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < npix; ++i) {
        uint32_t wa, wb;
        memcpy(&wa, prev.data() + i * 4, 4);
        memcpy(&wb, cur.data() + i * 4, 4);
        sum += std::fabs(LumOfWord(wa) - LumOfWord(wb));
    }
    return sum / (double)npix;
}

uint64_t SplitMix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

double Rand01(uint64_t& s) {
    return (double)(SplitMix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

uint64_t MixHash(uint64_t a, uint64_t b) {
    uint64_t z = a ^ (b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2));
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float ClampColor(float v) {
    if (!(v >= 0.01f)) return 0.01f;
    if (v > 4.0f) return 4.0f;
    return v;
}

// ---------------------------------------------------------------------------
// CLI value parsing / validation.
// ---------------------------------------------------------------------------

bool ParseWH(const char* s, uint32_t& w, uint32_t& h) {
    if (!s) return false;
    char* end = nullptr;
    unsigned long a = strtoul(s, &end, 10);
    if (end == s || (*end != 'x' && *end != 'X')) return false;
    const char* p = end + 1;
    char* end2 = nullptr;
    unsigned long b = strtoul(p, &end2, 10);
    if (end2 == p || *end2 != '\0') return false;
    if (a == 0 || b == 0 || a > 16384 || b > 16384) return false;
    w = (uint32_t)a;
    h = (uint32_t)b;
    return true;
}

bool ParseFloat(const char* s, float& out) {
    if (!s) return false;
    char* end = nullptr;
    float v = strtof(s, &end);
    if (end == s || *end != '\0') return false;
    out = v;
    return true;
}

bool ParseMV(const char* s, float& x, float& y) {
    if (!s) return false;
    char* end = nullptr;
    float vx = strtof(s, &end);
    if (end == s || *end != ',') return false;
    char* end2 = nullptr;
    float vy = strtof(end + 1, &end2);
    if (end2 == end + 1 || *end2 != '\0') return false;
    x = vx;
    y = vy;
    return true;
}

bool ParseIntStrict(const char* s, int& out) {
    if (!s) return false;
    char* end = nullptr;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    out = (int)v;
    return true;
}

bool ParseU32Strict(const char* s, uint32_t& out) {
    if (!s) return false;
    char* end = nullptr;
    const unsigned long long v = strtoull(s, &end, 10);
    if (s[0] == '-' || !end || *end || v > 0xFFFFFFFFull) return false;
    out = (uint32_t)v;
    return true;
}

bool NormalizeColorFormat(std::string& f) {
    return f == "r11g11b10" || f == "rgba16f";
}

bool NormalizeExposureFormat(std::string& f) {
    if (f != "r32f" && f != "r16f" && f != "rgba16f" && f != "r8unorm" && f != "none")
        return false;
    if (f == "none") f.clear();
    return true;
}

bool IsValidArchetype(const std::string& av) {
    if (av == "stress" || av == "random") return true;
    return av.size() == 1 && av[0] >= '0' && av[0] <= '5';
}

// ---------------------------------------------------------------------------
// File / clip-dir helpers.
// ---------------------------------------------------------------------------

bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    in.read(reinterpret_cast<char*>(out.data()), (std::streamsize)out.size());
    if (!in || (size_t)in.gcount() != out.size()) {
        if (err) *err = "short read " + path;
        return false;
    }
    return true;
}

bool WriteFileBytes(const std::string& path, const uint8_t* data, size_t n, std::string* err) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(data), (std::streamsize)n);
    if (!out) {
        if (err) *err = "write failed " + path;
        return false;
    }
    return true;
}

bool LoadClipParams(const std::string& clipDir, uint32_t renderW, uint32_t renderH, int frames,
                    std::vector<ClipFrameParam>& out, std::string* err) {
    if (clipDir.empty()) return true;
    const size_t expected = (size_t)renderW * (size_t)renderH * 4;
    for (int f = 0; f < frames; ++f) {
        for (const char* kind : {"color", "depth", "mv"}) {
            char name[64];
            snprintf(name, sizeof name, "f%02d_%s.bin", f, kind);
            const std::filesystem::path p = std::filesystem::path(clipDir) / name;
            std::error_code ec;
            if (!std::filesystem::exists(p, ec) || ec) {
                if (err) *err = "clip-dir: missing file " + p.string();
                return false;
            }
            const std::uintmax_t sz = std::filesystem::file_size(p, ec);
            if (ec || sz != expected) {
                if (err) *err = "clip-dir: wrong-size file " + p.string();
                return false;
            }
        }
    }
    const std::filesystem::path fpPath = std::filesystem::path(clipDir) / "frame_params.txt";
    std::error_code ec;
    if (std::filesystem::exists(fpPath, ec) && !ec) {
        std::ifstream fpin(fpPath);
        std::string line;
        while (std::getline(fpin, line)) {
            const size_t pos = line.find_first_not_of(" \t\r\n");
            if (pos == std::string::npos || line[pos] == '#') continue;
            ClipFrameParam fp{};
            if (sscanf(line.c_str() + pos, "%f %f %f", &fp.jx, &fp.jy, &fp.preExposure) >= 2) {
                if (!(fp.preExposure > 0.0f)) fp.preExposure = 1.0f;
                out.push_back(fp);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Synthetic frame inputs.
// ---------------------------------------------------------------------------

bool GenerateFrameInputs(const std::string& clipDir, const std::string& archetype,
                         uint32_t seed, float mvx, float mvy, int frame,
                         uint32_t rw, uint32_t rh,
                         std::vector<uint8_t>& color, std::vector<uint8_t>& depth,
                         std::vector<uint8_t>& mv, std::string* err) {
    const size_t npix = (size_t)rw * (size_t)rh;
    color.assign(npix * 4, 0);
    depth.assign(npix * 4, 0);
    mv.assign(npix * 4, 0);

    if (!clipDir.empty()) {
        const char* kinds[3] = {"color", "depth", "mv"};
        std::vector<uint8_t>* dsts[3] = {&color, &depth, &mv};
        for (int k = 0; k < 3; ++k) {
            char name[64];
            snprintf(name, sizeof name, "f%02d_%s.bin", frame, kinds[k]);
            const std::filesystem::path p = std::filesystem::path(clipDir) / name;
            std::string rerr;
            if (!ReadFileBytes(p.string(), *dsts[k], &rerr)) {
                if (err) *err = "clip-dir: " + rerr;
                return false;
            }
        }
        return true;
    }

    const uint16_t mvHalfX = FloatToHalf(mvx);
    const uint16_t mvHalfY = FloatToHalf(mvy);
    const bool constMv = (mvx != 0.0f || mvy != 0.0f);

    const bool isStress = (archetype.empty() || archetype == "stress");
    const bool isRandom = (archetype == "random");
    int arch = 0;
    if (!isStress && !isRandom) arch = atoi(archetype.c_str());

    if (isStress) {
        // Legacy static gradient + checkerboard + bars + speculars.
        for (uint32_t y = 0; y < rh; ++y) {
            for (uint32_t x = 0; x < rw; ++x) {
                const double u = ((double)x + 0.5) / (double)rw;
                const double v = ((double)y + 0.5) / (double)rh;
                float cr = (float)(0.05 + 1.50 * u + 0.35 * v);
                float cg = (float)(0.05 + 1.20 * v + 0.25 * (1.0 - u));
                float cb = (float)(0.10 + 0.80 * 0.5 * (u + v));
                if ((((x >> 2) + (y >> 2)) & 1u) != 0) {
                    cr += 0.40f;
                    cg += 0.25f;
                    cb += 0.15f;
                } else {
                    cr += 0.05f;
                    cg += 0.05f;
                    cb += 0.05f;
                }
                if ((x % 37u) < 3u) cr += 0.60f;
                if ((y % 53u) < 3u) cg += 0.50f;
                {
                    const double dx = u - 0.73, dy = v - 0.31;
                    if (dx * dx + dy * dy < 0.0009) {
                        cr += 2.0f;
                        cg += 2.0f;
                        cb += 2.0f;
                    }
                }
                {
                    const double dx = u - 0.21, dy = v - 0.77;
                    if (dx * dx + dy * dy < 0.0004) {
                        cr += 1.5f;
                        cg += 1.8f;
                        cb += 2.0f;
                    }
                }
                cr = cr < 0.01f ? 0.01f : (cr > 4.0f ? 4.0f : cr);
                cg = cg < 0.01f ? 0.01f : (cg > 4.0f ? 4.0f : cg);
                cb = cb < 0.01f ? 0.01f : (cb > 4.0f ? 4.0f : cb);
                const uint32_t packed = EncodeR11G11B10(cr, cg, cb);
                const size_t idx = ((size_t)y * rw + x) * 4;
                memcpy(color.data() + idx, &packed, 4);

                const bool fg = x >= rw / 4 && x < (3u * rw) / 4 &&
                                y >= rh / 4 && y < (3u * rh) / 4;
                const float dep = fg ? 0.85f : 0.5f;
                memcpy(depth.data() + idx, &dep, 4);

                memcpy(mv.data() + idx, &mvHalfX, 2);
                memcpy(mv.data() + idx + 2, &mvHalfY, 2);
            }
        }
        return true;
    }

    // Dev archetypes 0..5 (optionally randomized from seed).
    double angle = 0.0, speed = 0.25, lo = 0.01, hi = 4.0, exposure = 1.0;
    uint64_t noiseSeed = seed;
    if (isRandom) {
        uint64_t st = (uint64_t)seed ^ 0xD1B54A32D192ED03ull;
        arch = (int)(seed % 6u);
        const double r1 = Rand01(st), r2 = Rand01(st), r3 = Rand01(st), r4 = Rand01(st);
        angle = r1 * 6.283185307179586;
        if (arch == 2) {
            speed = 5.0 + 35.0 * r2;
            lo = 0.01 + 0.04 * r3;
            hi = 2.0 + 2.0 * r4;
        } else if (arch == 5) {
            speed = 0.1 + 0.5 * r2;
            lo = 0.01 + 0.01 * r3;
            hi = 0.08 + 0.10 * r4;
        } else {
            speed = 0.1 + 0.5 * r2;
            lo = 0.01 + 0.04 * r3;
            hi = 1.5 + 2.5 * r4;
        }
        exposure = 0.75 + 0.5 * Rand01(st);
        noiseSeed = SplitMix64(st) ^ ((uint64_t)seed * 0x9E3779B97F4A7C15ull);
    } else {
        if (arch == 0) speed = 0.25;
        else if (arch == 2) speed = 24.0;
        else if (arch == 3) speed = 0.3;
        else speed = 0.25;
        if (arch == 5) hi = 0.15;
    }

    double dxPx = 0.0, dyPx = 0.0;
    double objW = std::max(8.0, (double)rw * 0.25);
    double objH = std::max(8.0, (double)rh * 0.35);
    double objBaseX = (double)rw * 0.72;
    double objBaseY = (double)rh * 0.32;
    if (arch == 2) {
        if (isRandom) {
            dxPx = speed * std::cos(angle);
            dyPx = speed * std::sin(angle);
            objBaseX = (double)rw * 0.5 - objW * 0.5;
            objBaseY = (double)rh * 0.5 - objH * 0.5;
        } else {
            dxPx = 24.0;
            dyPx = 0.0;
        }
    }
    const uint16_t objMvHX = FloatToHalf((float)(-dxPx / (double)rw));
    const uint16_t objMvHY = FloatToHalf((float)(-dyPx / (double)rh));

    static const double kAngles[3] = {0.7853981634, 0.5235987756, -1.0471975512};
    static const double kSpecX[3] = {0.25, 0.55, 0.80};
    static const double kSpecY[3] = {0.30, 0.68, 0.42};
    const uint16_t mvZero = FloatToHalf(0.0f);

    for (uint32_t y = 0; y < rh; ++y) {
        for (uint32_t x = 0; x < rw; ++x) {
            const double u = ((double)x + 0.5) / (double)rw;
            const double v = ((double)y + 0.5) / (double)rh;
            float cr = 0.5f, cg = 0.5f, cb = 0.5f;
            float dep = 0.5f;
            uint16_t mx = mvZero, my = mvZero;

            switch (arch) {
                case 0: {
                    const double drift = (double)frame * speed;
                    const int ix = (int)std::floor((double)x + drift);
                    const int iy = (int)std::floor((double)y + drift * 0.5);
                    const bool chk = ((((ix >> 1) + (iy >> 1)) & 1) != 0);
                    const double base = (chk ? 1.1 : 0.03) * exposure;
                    cr = cg = cb = (float)base;
                    for (int k = 0; k < 3; ++k) {
                        const double a = kAngles[k] + (isRandom ? angle : 0.0);
                        const double dist = (double)x * std::cos(a) + (double)y * std::sin(a) +
                                            drift * (double)(k + 1);
                        double ph = std::fmod(dist, 29.0);
                        if (ph < 0.0) ph += 29.0;
                        if (ph < 1.0) {
                            cr = 3.0f;
                            cg = 2.2f;
                            cb = 1.4f;
                            break;
                        }
                    }
                    break;
                }
                case 1: {
                    const double g = 0.35 + 0.45 * u + 0.2 * v;
                    cr = (float)(g * 0.9);
                    cg = (float)g;
                    cb = (float)(g * 1.1);
                    const double t = (double)frame * speed * 0.5;
                    for (int k = 0; k < 3; ++k) {
                        const double ox = kSpecX[k] + 0.02 * std::sin(t * 0.7 + k) + 0.001 * frame;
                        const double oy = kSpecY[k] + 0.02 * std::cos(t * 0.5 + k);
                        const double ddx = u - ox;
                        const double ddy = v - oy;
                        const double dist = std::sqrt(ddx * ddx + ddy * ddy);
                        const double r = 0.06;
                        if (dist < r) {
                            const double f = 1.0 - dist / r;
                            const float hv = (float)(hi * (0.6 + 0.4 * f));
                            cr = hv;
                            cg = hv * 0.95f;
                            cb = hv * 0.85f;
                        } else {
                            const double sdx = u - (ox + 0.09), sdy = v - (oy + 0.04);
                            if (sdx * sdx + sdy * sdy < 0.0025) {
                                const float lv = (float)(lo * (1.0 + 2.0 * (double)k));
                                cr = lv;
                                cg = lv;
                                cb = lv * 1.2f;
                            }
                        }
                    }
                    break;
                }
                case 2: {
                    const double px0 = objBaseX + (double)frame * dxPx;
                    const double py0 = objBaseY + (double)frame * dyPx;
                    const bool fg = ((double)x >= px0 && (double)x < px0 + objW &&
                                     (double)y >= py0 && (double)y < py0 + objH);
                    const double g = 0.10 + 0.55 * u + 0.25 * v;
                    cr = (float)(g * 0.8);
                    cg = (float)g;
                    cb = (float)(g * 1.2);
                    if (fg) {
                        cr = (float)std::min(hi, 3.0);
                        cg = (float)std::min(hi, 2.2);
                        cb = (float)std::min(hi, 1.1);
                        if (((x / 4u) & 1u) != 0) {
                            cr *= 0.6f;
                            cg *= 0.6f;
                            cb *= 0.6f;
                        }
                        dep = 0.85f;
                        mx = objMvHX;
                        my = objMvHY;
                    }
                    break;
                }
                case 3: {
                    const double sx = (double)x + (double)frame * speed;
                    const double sy = (double)y;
                    const double p = std::fmod(sx, 8.0);
                    const double py = std::fmod(sy, 10.0);
                    bool white;
                    if (p < 1.5) white = true;
                    else if (p >= 4.0 && p < 5.5) white = true;
                    else if (py < 2.0) white = true;
                    else if (py >= 6.0 && py < 7.5) white = false;
                    else white = (((int)std::floor(sx / 8.0) + (int)std::floor(sy / 10.0)) & 1) != 0;
                    const float v0 = white ? (float)std::min(hi, 1.0 * exposure) : (float)lo;
                    cr = v0;
                    cg = v0;
                    cb = v0;
                    break;
                }
                case 4: {
                    const double ramp = std::pow(10.0, std::log10(lo) +
                                                         (std::log10(hi) - std::log10(lo)) * u);
                    double val = ramp;
                    const uint32_t bx = x % 64u;
                    if (bx < 6u) val = hi;
                    else if (bx >= 32u && bx < 38u) val = lo;
                    val *= 0.85 + 0.15 * std::sin(v * 6.2831853 + (double)frame * 0.1);
                    cr = (float)val;
                    cg = (float)(val * 0.98);
                    cb = (float)(val * 1.02);
                    break;
                }
                case 5: {
                    const double g = lo + (hi - lo) * (0.35 * u + 0.65 * v);
                    const uint64_t h = MixHash(noiseSeed,
                        ((uint64_t)(uint32_t)frame << 32) ^ ((uint64_t)y * 0x9E3779B1ull) ^ (uint64_t)x);
                    const double n = ((double)(h >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 0.01;
                    const float fv = (float)(g + n);
                    cr = fv;
                    cg = fv;
                    cb = fv * 1.03f;
                    break;
                }
                default:
                    break;
            }

            cr = ClampColor(cr);
            cg = ClampColor(cg);
            cb = ClampColor(cb);
            if (constMv) {
                mx = mvHalfX;
                my = mvHalfY;
            }
            const uint32_t packed = EncodeR11G11B10(cr, cg, cb);
            const size_t idx = ((size_t)y * rw + x) * 4;
            memcpy(color.data() + idx, &packed, 4);
            memcpy(depth.data() + idx, &dep, 4);
            memcpy(mv.data() + idx, &mx, 2);
            memcpy(mv.data() + idx + 2, &my, 2);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Exposure texture encoding.
// ---------------------------------------------------------------------------

bool EncodeExposureBytes(const std::string& format, uint32_t width, float value,
                         std::vector<uint8_t>& out) {
    if (format == "r32f") {
        out.assign((size_t)width * 4, 0);
        for (uint32_t c = 0; c < width; ++c) memcpy(out.data() + c * 4, &value, 4);
        return true;
    }
    if (format == "r16f") {
        const uint16_t hv = FloatToHalf(value);
        out.assign((size_t)width * 2, 0);
        for (uint32_t c = 0; c < width; ++c) memcpy(out.data() + c * 2, &hv, 2);
        return true;
    }
    if (format == "r8unorm") {
        const float c01 = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
        const uint8_t u = (uint8_t)(c01 * 255.0f + 0.5f);
        out.assign((size_t)width, u);
        return true;
    }
    if (format == "rgba16f") {
        const uint16_t hv = FloatToHalf(value);
        out.assign((size_t)width * 8, 0);
        for (uint32_t c = 0; c < width * 4; ++c) memcpy(out.data() + c * 2, &hv, 2);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Reference-frame comparison.
// ---------------------------------------------------------------------------

std::vector<RefFrameCmp> ComputeRefCmp(const RunResult& primary, const RunResult& ref,
                                       uint32_t ow, uint32_t oh) {
    const size_t n = std::max(primary.frames.size(), ref.frames.size());
    std::vector<RefFrameCmp> cmp(n);
    auto fabsdiff = [](double x, double y) {
        const double d = std::fabs(x - y);
        return std::isfinite(d) ? d : 1e30;
    };
    auto lumOf = [](const RGB& c) {
        const double r = std::isfinite(c.r) ? (double)c.r : 0.0;
        const double g = std::isfinite(c.g) ? (double)c.g : 0.0;
        const double b = std::isfinite(c.b) ? (double)c.b : 0.0;
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    auto mulawCh = [](float v) {
        const double x = std::isfinite((double)v) ? std::min(std::max((double)v, 0.0), 10.0) : 0.0;
        return std::log1p(150.0 * x) / std::log1p(150.0 * 4.0);
    };
    auto relCh = [](float av, float bv) {
        const double aD = (double)av, bD = (double)bv;
        if (!std::isfinite(aD) || !std::isfinite(bD)) return 1e30;
        const double d = std::fabs(aD - bD);
        if (!std::isfinite(d)) return 1e30;
        return d / (std::fabs(bD) + 0.25);
    };

    for (size_t i = 0; i < n; ++i) {
        RefFrameCmp c;
        const bool haveA = i < primary.frames.size() && primary.frames[i].readback_ok;
        const bool haveB = i < ref.frames.size() && ref.frames[i].readback_ok;
        if (haveA && haveB) {
            const std::vector<uint8_t>& a = primary.frames[i].bytes;
            const std::vector<uint8_t>& b = ref.frames[i].bytes;
            const size_t common = std::min(a.size(), b.size());
            uint64_t mism = (uint64_t)(a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
            for (size_t j = 0; j < common; ++j)
                if (a[j] != b[j]) ++mism;
            c.mismatch_bytes = mism;
            c.exact = (mism == 0 && a.size() == b.size());

            const size_t npix = common / 4;
            std::vector<double> abs_diffs;
            abs_diffs.reserve(npix);
            std::vector<double> lum_a, lum_b;
            lum_a.reserve(npix);
            lum_b.reserve(npix);
            double maxd = 0.0, border_max = 0.0;
            double sq = 0.0, signed_sum = 0.0, ref_peak = 0.0;
            uint64_t channel_count = 0;
            std::vector<double> border_rel;
            std::vector<double> border_mulaw;
            double border_sq = 0.0, interior_sq = 0.0, border_max_rel = 0.0;
            uint64_t border_n = 0, interior_n = 0, nan_inf = 0;

            for (size_t j = 0; j < npix; ++j) {
                uint32_t wa, wb;
                memcpy(&wa, a.data() + j * 4, 4);
                memcpy(&wb, b.data() + j * 4, 4);
                RGB ca = DecodeR11G11B10(wa);
                RGB cb = DecodeR11G11B10(wb);
                if (!std::isfinite(ca.r)) ++nan_inf;
                if (!std::isfinite(ca.g)) ++nan_inf;
                if (!std::isfinite(ca.b)) ++nan_inf;
                if (!std::isfinite(cb.r)) ++nan_inf;
                if (!std::isfinite(cb.g)) ++nan_inf;
                if (!std::isfinite(cb.b)) ++nan_inf;
                const double la = lumOf(ca);
                const double lb = lumOf(cb);
                lum_a.push_back(la);
                lum_b.push_back(lb);
                if (std::isfinite(cb.r)) ref_peak = std::max(ref_peak, (double)cb.r);
                if (std::isfinite(cb.g)) ref_peak = std::max(ref_peak, (double)cb.g);
                if (std::isfinite(cb.b)) ref_peak = std::max(ref_peak, (double)cb.b);
                channel_count += 3;

                const double dr = fabsdiff(ca.r, cb.r);
                const double dg = fabsdiff(ca.g, cb.g);
                const double db = fabsdiff(ca.b, cb.b);
                double rel = std::max(relCh(ca.r, cb.r),
                                      std::max(relCh(ca.g, cb.g), relCh(ca.b, cb.b)));
                if (!std::isfinite(rel)) rel = 1e30;
                const size_t x = j % ow;
                const size_t y = j / ow;
                const bool isBorder = (x < 4 || x + 4 >= ow || y < 4 || y + 4 >= oh);
                const double d2 = dr * dr + dg * dg + db * db;
                if (isBorder) {
                    border_rel.push_back(relCh(ca.r, cb.r));
                    border_rel.push_back(relCh(ca.g, cb.g));
                    border_rel.push_back(relCh(ca.b, cb.b));
                    const double mrel = std::max(std::fabs(mulawCh(ca.r) - mulawCh(cb.r)),
                                                 std::max(std::fabs(mulawCh(ca.g) - mulawCh(cb.g)),
                                                          std::fabs(mulawCh(ca.b) - mulawCh(cb.b))));
                    border_mulaw.push_back(std::isfinite(mrel) ? mrel : 1e30);
                    if (rel > border_max_rel) border_max_rel = rel;
                    border_sq += d2;
                    ++border_n;
                } else {
                    interior_sq += d2;
                    ++interior_n;
                }

                if (wa == wb) {
                    abs_diffs.push_back(0.0);
                    continue;
                }
                const double dp = std::max(dr, std::max(dg, db));
                if (dp > maxd) maxd = dp;
                sq += dr * dr + dg * dg + db * db;
                const double sr = std::isfinite((double)ca.r - (double)cb.r) ? (double)ca.r - (double)cb.r : 1e30;
                const double sg = std::isfinite((double)ca.g - (double)cb.g) ? (double)ca.g - (double)cb.g : 1e30;
                const double sb = std::isfinite((double)ca.b - (double)cb.b) ? (double)ca.b - (double)cb.b : 1e30;
                signed_sum += sr + sg + sb;
                abs_diffs.push_back(dp);
                if (isBorder && dp > border_max) border_max = dp;
            }
            c.max_abs_diff = std::isfinite(maxd) ? maxd : 1e30;
            c.rmse = channel_count ? std::sqrt(sq / (double)channel_count) : 0.0;
            c.psnr_db = (c.rmse > 0.0 && std::isfinite(c.rmse))
                            ? 20.0 * std::log10(std::max(1.0, ref_peak) / c.rmse)
                            : 999.0;
            c.signed_bias = channel_count ? signed_sum / (double)channel_count : 0.0;
            c.border_max_abs_diff = border_max;
            c.nan_inf_count = nan_inf;
            c.border_max_rel = std::isfinite(border_max_rel) ? border_max_rel : 1e30;
            c.border_rmse = border_n ? std::sqrt(border_sq / (3.0 * (double)border_n)) : 0.0;
            c.interior_rmse = interior_n ? std::sqrt(interior_sq / (3.0 * (double)interior_n)) : 0.0;
            if (!border_rel.empty()) {
                std::sort(border_rel.begin(), border_rel.end());
                size_t idx = (size_t)std::floor(0.99 * (double)(border_rel.size() - 1));
                if (idx >= border_rel.size()) idx = border_rel.size() - 1;
                c.border_p99_rel = border_rel[idx];
            }
            if (!border_mulaw.empty()) {
                std::sort(border_mulaw.begin(), border_mulaw.end());
                size_t idx = (size_t)std::floor(0.99 * (double)(border_mulaw.size() - 1));
                if (idx >= border_mulaw.size()) idx = border_mulaw.size() - 1;
                c.border_p99_mulaw = border_mulaw[idx];
            }
            if (!abs_diffs.empty()) {
                std::sort(abs_diffs.begin(), abs_diffs.end());
                size_t idx = (size_t)std::floor(0.999 * (double)(abs_diffs.size() - 1));
                if (idx >= abs_diffs.size()) idx = abs_diffs.size() - 1;
                c.p999_abs_diff = abs_diffs[idx];
            }
            if (!lum_a.empty()) {
                std::sort(lum_a.begin(), lum_a.end());
                std::sort(lum_b.begin(), lum_b.end());
                const int Q = 64;
                const size_t last = lum_a.size() - 1;
                std::vector<double> qc(Q), qr(Q), rel(Q);
                for (int q = 0; q < Q; ++q) {
                    size_t idx = (size_t)std::llround((double)q * (double)last / (double)(Q - 1));
                    if (idx > last) idx = last;
                    qc[q] = lum_a[idx];
                    qr[q] = lum_b[idx];
                }
                double mc = 0.0, mr = 0.0;
                for (int q = 0; q < Q; ++q) { mc += qc[q]; mr += qr[q]; }
                mc /= (double)Q;
                mr /= (double)Q;
                double cov = 0.0, vc = 0.0, vr = 0.0;
                for (int q = 0; q < Q; ++q) {
                    const double x = qc[q] - mc, y = qr[q] - mr;
                    cov += x * y;
                    vc += x * x;
                    vr += y * y;
                }
                if (vc <= 0.0 || vr <= 0.0) {
                    c.q_corr = (vc <= 0.0 && vr <= 0.0 && std::fabs(mc - mr) <= 1e-12) ? 1.0 : 0.0;
                } else {
                    c.q_corr = cov / std::sqrt(vc * vr);
                }
                for (int q = 0; q < Q; ++q)
                    rel[q] = std::fabs(qc[q] - qr[q]) / std::max(std::fabs(qr[q]), 1e-4);
                std::sort(rel.begin(), rel.end());
                c.q_resid = (Q % 2) ? rel[Q / 2] : 0.5 * (rel[Q / 2 - 1] + rel[Q / 2]);
            }
        } else {
            c.exact = false;
            c.mismatch_bytes = haveA ? (uint64_t)primary.frames[i].bytes.size() : 0;
            c.max_abs_diff = 0.0;
        }
        cmp[i] = c;
    }
    return cmp;
}

bool RunOk(const RunResult& r, int frames) {
    if (r.setup_error || r.validation_failed || r.create_rc != 0) return false;
    if ((int)r.frames.size() != frames) return false;
    for (const FrameResult& fr : r.frames) {
        if (fr.rc != 0 || fr.removed != 0 || fr.badexp != 0 || !fr.readback_ok) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Report rendering (JSON and plain text).
// ---------------------------------------------------------------------------

void JsonString(FILE* f, const std::string& s) {
    fputc('"', f);
    for (unsigned char c : s) {
        switch (c) {
            case '"': fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\b': fputs("\\b", f); break;
            case '\f': fputs("\\f", f); break;
            case '\n': fputs("\\n", f); break;
            case '\r': fputs("\\r", f); break;
            case '\t': fputs("\\t", f); break;
            default:
                if (c < 0x20) fprintf(f, "\\u%04x", (unsigned)c);
                else fputc((int)c, f);
        }
    }
    fputc('"', f);
}

double FiniteOrZero(double v) {
    return std::isfinite(v) ? v : 0.0;
}

void JsonPassArray(FILE* f, const std::vector<double>& passes) {
    fputc('[', f);
    for (size_t i = 0; i < passes.size(); ++i) {
        if (i) fputs(", ", f);
        fprintf(f, "%.3f", passes[i]);
    }
    fputc(']', f);
}

void WriteReportJson(FILE* f, const ReportConfig& cfg, const RunResult& primary,
                     const RunResult& ref, bool haveRef,
                     const std::vector<RefFrameCmp>& cmp,
                     const std::vector<double>* lastPasses, bool ok) {
    fputs("{\n", f);
    fprintf(f, "  \"report_schema_version\": 1,\n");
    fprintf(f, "  \"schema\": \"ffx_oracle_v1\",\n");
    fprintf(f, "  \"ok\": %s,\n", ok ? "true" : "false");
    fprintf(f, "  \"adapter\": "); JsonString(f, primary.adapter); fputs(",\n", f);
    fprintf(f, "  \"pci_id\": "); JsonString(f, primary.pci_id); fputs(",\n", f);
    fprintf(f, "  \"driver_version\": "); JsonString(f, primary.driver_version); fputs(",\n", f);
    fprintf(f, "  \"vram_mb\": %llu,\n", (unsigned long long)primary.vram_mb);
    fprintf(f, "  \"uma\": %s,\n", primary.uma ? "true" : "false");
    fprintf(f, "  \"stable_power_active\": %s,\n",
            primary.stable_power_active ? "true" : "false");
    fprintf(f, "  \"warmup_frames\": %d,\n", primary.warmup_frames);
    fprintf(f, "  \"measured_frames\": %d,\n", primary.measured_frames);
    fprintf(f, "  \"git_sha\": "); JsonString(f, cfg.gitSha); fputs(",\n", f);
    fprintf(f, "  \"release_tag\": "); JsonString(f, cfg.releaseTag); fputs(",\n", f);
    fprintf(f, "  \"target_id\": "); JsonString(f, cfg.targetId); fputs(",\n", f);
    fprintf(f, "  \"dll\": "); JsonString(f, primary.dll_name); fputs(",\n", f);
    fprintf(f, "  \"provider_version\": "); JsonString(f, primary.provider_version); fputs(",\n", f);
    fprintf(f, "  \"provider_version_id\": %llu,\n", (unsigned long long)primary.provider_version_id);
    fprintf(f, "  \"create_rc\": %u,\n", primary.create_rc);
    fprintf(f, "  \"config\": {\n");
    fprintf(f, "    \"render_width\": %u, \"render_height\": %u,\n", cfg.renderW, cfg.renderH);
    fprintf(f, "    \"output_width\": %u, \"output_height\": %u,\n", cfg.outputW, cfg.outputH);
    fprintf(f, "    \"frames\": %d, \"warmup\": %d, \"drs\": %s, \"ae\": %s, \"colorspace\": %d,\n",
            cfg.frames, cfg.warmup, cfg.drs ? "true" : "false", cfg.ae ? "true" : "false", cfg.colorspace);
    if (cfg.hasSharpen) fprintf(f, "    \"sharpen\": %.6g,\n", cfg.sharpen);
    else fprintf(f, "    \"sharpen\": null,\n");
    fprintf(f, "    \"mv_x\": %.6g, \"mv_y\": %.6g, \"stages\": %s\n",
            cfg.mvx, cfg.mvy, cfg.stages ? "true" : "false");
    fprintf(f, "  },\n");
    fprintf(f, "  \"frames\": [\n");
    for (size_t i = 0; i < primary.frames.size(); ++i) {
        const FrameResult& fr = primary.frames[i];
        fprintf(f, "    {\"frame\": %d, \"reset\": %s, \"rc\": %u, \"removed\": %u, "
                   "\"fnv\": \"%016llx\", \"nz_ratio\": %.6f, \"badexp\": %llu, \"d_temp\": %.9g, \"wall_ms\": %.5f, \"passes_us\": ",
                fr.frame, fr.frame == 0 ? "true" : "false", fr.rc, fr.removed,
                (unsigned long long)fr.fnv, FiniteOrZero(fr.nz_ratio),
                (unsigned long long)fr.badexp, FiniteOrZero(fr.d_temp), FiniteOrZero(fr.wall_ms));
        JsonPassArray(f, fr.passes_us);
        fprintf(f, "}%s\n", i + 1 < primary.frames.size() ? "," : "");
    }
    fprintf(f, "  ],\n");
    fprintf(f, "  \"passes_us\": ");
    if (lastPasses) JsonPassArray(f, *lastPasses);
    else fputs("[]", f);
    if (haveRef) {
        fprintf(f, ",\n  \"ref\": {\n");
        fprintf(f, "    \"dll\": "); JsonString(f, ref.dll_name); fputs(",\n", f);
        fprintf(f, "    \"provider_version\": "); JsonString(f, ref.provider_version); fputs(",\n", f);
        fprintf(f, "    \"create_rc\": %u,\n", ref.create_rc);
        fprintf(f, "    \"ok\": %s,\n", RunOk(ref, cfg.frames) ? "true" : "false");
        fprintf(f, "    \"frames\": [\n");
        for (size_t i = 0; i < cmp.size(); ++i) {
            const RefFrameCmp& c = cmp[i];
            const bool haveRefFrame = i < ref.frames.size();
            fprintf(f, "      {\"frame\": %zu, \"rc\": %u, \"removed\": %u, \"fnv\": \"%016llx\", "
                       "\"badexp\": %llu, \"mismatch_bytes\": %llu, \"exact\": %s, "
                       "\"max_abs_diff\": %.9g, \"rmse\": %.9g, \"psnr_db\": %.9g, "
                       "\"signed_bias\": %.9g, \"p999_abs_diff\": %.9g, \"q_corr\": %.9g, "
                       "\"q_resid\": %.9g, \"border_max_abs_diff\": %.9g, "
                       "\"border_p99_rel\": %.9g, \"border_p99_mulaw\": %.9g, "
                       "\"border_rmse\": %.9g, "
                       "\"interior_rmse\": %.9g, \"border_max_rel\": %.9g, "
                       "\"nan_inf_count\": %llu}%s\n",
                    i,
                    haveRefFrame ? ref.frames[i].rc : 0,
                    haveRefFrame ? ref.frames[i].removed : 0,
                    (unsigned long long)(haveRefFrame ? ref.frames[i].fnv : 0),
                    (unsigned long long)(haveRefFrame ? ref.frames[i].badexp : 0),
                    (unsigned long long)c.mismatch_bytes,
                    c.exact ? "true" : "false",
                    FiniteOrZero(c.max_abs_diff),
                    FiniteOrZero(c.rmse),
                    FiniteOrZero(c.psnr_db),
                    FiniteOrZero(c.signed_bias),
                    FiniteOrZero(c.p999_abs_diff),
                    FiniteOrZero(c.q_corr),
                    FiniteOrZero(c.q_resid),
                    FiniteOrZero(c.border_max_abs_diff),
                    FiniteOrZero(c.border_p99_rel),
                    FiniteOrZero(c.border_p99_mulaw),
                    FiniteOrZero(c.border_rmse),
                    FiniteOrZero(c.interior_rmse),
                    FiniteOrZero(c.border_max_rel),
                    (unsigned long long)c.nan_inf_count,
                    i + 1 < cmp.size() ? "," : "");
        }
        fprintf(f, "    ]\n  }\n");
    } else {
        fprintf(f, "\n");
    }
    fputs("}\n", f);
}

void PrintTextReport(FILE* f, const RunResult& primary, const RunResult& ref, bool haveRef,
                     const std::vector<RefFrameCmp>& cmp, int frames, bool ok,
                     const std::string* preResultLine) {
    fprintf(f, "adapter: %s  pci_id: %s  driver_version: %s\n",
            primary.adapter.c_str(), primary.pci_id.c_str(),
            primary.driver_version.c_str());
    fprintf(f, "dll: %s  provider_version: %s  create_rc: %u\n",
            primary.dll_name.c_str(), primary.provider_version.c_str(), primary.create_rc);
    for (const FrameResult& fr : primary.frames) {
        fprintf(f, "frame %d: rc=%u removed=0x%x fnv=%016llx nz=%.6f badexp=%llu d_temp=%.6g",
                fr.frame, fr.rc, fr.removed, (unsigned long long)fr.fnv,
                FiniteOrZero(fr.nz_ratio), (unsigned long long)fr.badexp,
                FiniteOrZero(fr.d_temp));
        for (size_t p = 0; p < fr.passes_us.size(); ++p)
            fprintf(f, " pass%zu=%.1fus", p, fr.passes_us[p]);
        fprintf(f, "\n");
    }
    if (haveRef) {
        fprintf(f, "ref: %s  provider_version: %s  create_rc: %u  ok=%s\n",
                ref.dll_name.c_str(), ref.provider_version.c_str(), ref.create_rc,
                RunOk(ref, frames) ? "yes" : "no");
        for (size_t i = 0; i < cmp.size(); ++i) {
            const RefFrameCmp& c = cmp[i];
            const uint64_t rfnv = i < ref.frames.size() ? ref.frames[i].fnv : 0;
            fprintf(f, "ref frame %zu: fnv=%016llx mismatch_bytes=%llu exact=%s max_abs_diff=%.9g "
                       "rmse=%.9g psnr_db=%.9g signed_bias=%.9g p999_abs_diff=%.9g "
                       "q_corr=%.9g q_resid=%.9g border_max_abs_diff=%.9g "
                       "border_p99_rel=%.9g border_p99_mulaw=%.9g border_rmse=%.9g interior_rmse=%.9g "
                       "border_max_rel=%.9g nan_inf_count=%llu\n",
                       i, (unsigned long long)rfnv, (unsigned long long)c.mismatch_bytes,
                       c.exact ? "yes" : "no", FiniteOrZero(c.max_abs_diff),
                       FiniteOrZero(c.rmse), FiniteOrZero(c.psnr_db),
                       FiniteOrZero(c.signed_bias), FiniteOrZero(c.p999_abs_diff),
                       FiniteOrZero(c.q_corr), FiniteOrZero(c.q_resid),
                       FiniteOrZero(c.border_max_abs_diff),
                       FiniteOrZero(c.border_p99_rel), FiniteOrZero(c.border_p99_mulaw),
                       FiniteOrZero(c.border_rmse),
                       FiniteOrZero(c.interior_rmse), FiniteOrZero(c.border_max_rel),
                       (unsigned long long)c.nan_inf_count);
        }
    }
    if (preResultLine) fputs(preResultLine->c_str(), f);
    fprintf(f, "result: %s\n", ok ? "PASS" : "FAIL");
}
