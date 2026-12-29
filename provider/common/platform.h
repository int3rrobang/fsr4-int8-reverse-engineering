// SPDX-License-Identifier: MIT
// Cross-platform host helpers for the Vulkan FFX provider: thread-safe file
// logging in the system temp directory, environment-variable parsing, and a
// secure fopen wrapper.
#ifndef FSR411_PLATFORM_H
#define FSR411_PLATFORM_H

#include <cctype>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fsr411::platform {

// fopen wrapper using the MSVC secure variant when available.
inline FILE* Fopen(const char* filename, const char* mode)
{
#if defined(_MSC_VER)
    FILE* f = nullptr;
    if (fopen_s(&f, filename, mode) != 0)
        return nullptr;
    return f;
#else
    return std::fopen(filename, mode);
#endif
}

// Thread-safe append-only log. Writes to %TEMP%/<filename> on Windows and
// /tmp/<filename> on POSIX. Each call appends one formatted line.
inline void FileLog(const char* filename, const char* fmt, ...)
{
    if (!filename || !fmt)
        return;

    static std::mutex logMutex;
    std::lock_guard<std::mutex> lock(logMutex);

    char path[1024];
#if defined(_WIN32)
    DWORD n = GetTempPathA(static_cast<DWORD>(sizeof(path)), path);
    if (n == 0 || static_cast<size_t>(n) >= sizeof(path))
        return;
    const size_t plen = static_cast<size_t>(n);
    if (std::snprintf(path + plen, sizeof(path) - plen, "%s", filename) < 0)
        return;
#else
    if (std::snprintf(path, sizeof(path), "/tmp/%s", filename) < 0)
        return;
#endif

    FILE* f = Fopen(path, "a");
    if (!f)
        return;

    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(f, fmt, ap);
    va_end(ap);
    std::fputc('\n', f);
    std::fclose(f);
}

// Reads environment variable `name` into `*out`. Returns false when the
// variable is unset (or when an argument is null).
inline bool GetEnvString(const char* name, std::string* out)
{
    if (!name || !out)
        return false;
#if defined(_WIN32)
    const DWORD needed = GetEnvironmentVariableA(name, nullptr, 0);
    if (needed == 0)
        return false;
    std::string value(needed, '\0');
    const DWORD written = GetEnvironmentVariableA(name, &value[0], needed);
    if (written >= needed)
        return false;
    value.resize(written);
    out->swap(value);
    return true;
#else
    const char* value = std::getenv(name);
    if (!value)
        return false;
    out->assign(value);
    return true;
#endif
}

// Parses environment variable `name` as a float; returns defVal when unset or
// malformed.
inline float GetEnvFloat(const char* name, float defVal)
{
    std::string s;
    if (!GetEnvString(name, &s) || s.empty())
        return defVal;

    char* end = nullptr;
    const float value = std::strtof(s.c_str(), &end);
    if (end == s.c_str())
        return defVal;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)) != 0)
        ++end;
    if (*end != '\0')
        return defVal;
    return value;
}

// Parses environment variable `name` as a base-10 int; returns defVal when
// unset, malformed, or out of int range.
inline int GetEnvInt(const char* name, int defVal)
{
    std::string s;
    if (!GetEnvString(name, &s) || s.empty())
        return defVal;

    char* end = nullptr;
    const long value = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str())
        return defVal;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)) != 0)
        ++end;
    if (*end != '\0' || value < INT_MIN || value > INT_MAX)
        return defVal;
    return static_cast<int>(value);
}

}  // namespace fsr411::platform

#endif  // FSR411_PLATFORM_H
