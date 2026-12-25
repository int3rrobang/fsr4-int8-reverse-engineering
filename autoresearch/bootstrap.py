#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-toolchain preflight and bootstrapper for FSR 4 autoresearch.

Probes the local GPU, OS, clock-control state, and installed profilers, and
optionally downloads prebuilt Windows/Linux tools (`chain_bench.exe`, `dxc`,
MIT FidelityFX-SDK v2.4.0 signedbin DLL, and optional portable AMD RGA) into
untracked `.tools/` and `.fixtures/` directories so casual users can run
`autoresearch/eval.py` with only Python 3 installed.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parent.parent
TOOLS_DIR = PUBLIC_ROOT / ".tools"
FIXTURES_DIR = PUBLIC_ROOT / ".fixtures"

REPO_SLUG = "int3rrobang/fsr4-int8-reverse-engineering"
DXC_REPO = "microsoft/DirectXShaderCompiler"
RGA_REPO = "GPUOpen-Tools/radeon_gpu_analyzer"
FFX_SDK_TAG = "v2.4.0"
FFX_SIGNEDBIN_URL = (
    f"https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/"
    f"{FFX_SDK_TAG}/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll"
)
USER_AGENT = "fsr4-autoresearch-bootstrap/1.0"


def _http_get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _github_latest_asset(repo: str, pattern: str) -> tuple[str, str]:
    rx = re.compile(pattern, re.IGNORECASE)
    for endpoint in (
        f"https://api.github.com/repos/{repo}/releases/latest",
        f"https://api.github.com/repos/{repo}/releases",
    ):
        try:
            data = json.loads(_http_get(endpoint).decode("utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        releases = data if isinstance(data, list) else [data]
        for rel in releases:
            for asset in rel.get("assets", []):
                name = str(asset.get("name", ""))
                if rx.search(name):
                    return name, str(asset["browser_download_url"])
    raise RuntimeError(f"no release asset matching /{pattern}/ found in {repo}")


def _detect_gpus() -> list[dict[str, str]]:
    gpus: list[dict[str, str]] = []
    if os.name == "nt":
        cmd = [
            "powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID,DriverVersion | ConvertTo-Json -Compress",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if proc.returncode == 0 and proc.stdout.strip():
                raw = json.loads(proc.stdout)
                items = raw if isinstance(raw, list) else [raw]
                for item in items:
                    name = str(item.get("Name") or "").strip()
                    pnp = str(item.get("PNPDeviceID") or "").upper()
                    vendor = "unknown"
                    if "VEN_1002" in pnp or "AMD" in name.upper() or "RADEON" in name.upper():
                        vendor = "amd"
                    elif "VEN_10DE" in pnp or "NVIDIA" in name.upper() or "GEFORCE" in name.upper():
                        vendor = "nvidia"
                    elif "VEN_8086" in pnp or "INTEL" in name.upper() or "ARC" in name.upper():
                        vendor = "intel"
                    if name:
                        gpus.append({
                            "name": name,
                            "vendor": vendor,
                            "driver_version": str(item.get("DriverVersion") or ""),
                        })
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            pass
    else:
        lspci = shutil.which("lspci")
        if lspci:
            try:
                proc = subprocess.run([lspci, "-nn"], capture_output=True, text=True, timeout=5)
                for line in proc.stdout.splitlines():
                    if any(k in line for k in ("VGA compatible controller", "3D controller", "Display controller")):
                        low = line.lower()
                        vendor = "unknown"
                        if "amd" in low or "ati" in low or "[1002:" in low:
                            vendor = "amd"
                        elif "nvidia" in low or "[10de:" in low:
                            vendor = "nvidia"
                        elif "intel" in low or "[8086:" in low:
                            vendor = "intel"
                        gpus.append({"name": line.split(":", 2)[-1].strip(), "vendor": vendor})
            except (OSError, subprocess.SubprocessError):
                pass
    return gpus


def _windows_developer_mode() -> bool | None:
    if os.name != "nt":
        return None
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "AllowDevelopmentWithoutDevLicense")
            return bool(val)
    except OSError:
        return False


def enable_windows_developer_mode() -> bool:
    """Opt-in: enable Windows Developer Mode via an elevated registry write.

    Launches a UAC prompt through PowerShell `Start-Process -Verb RunAs`.
    Never raises: returns False when cancelled, denied, or not on Windows, so
    callers can continue (probe/install must work with Dev Mode off).
    """
    if os.name != "nt":
        print("[bootstrap] --enable-dev-mode is only applicable on Windows", file=sys.stderr)
        return False
    if _windows_developer_mode():
        print("[bootstrap] Windows Developer Mode is already enabled", file=sys.stderr)
        return True
    reg_cmd = (
        'reg add "HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\AppModelUnlock" '
        '/t REG_DWORD /f /v "AllowDevelopmentWithoutDevLicense" /d "1"'
    )
    ps_script = (
        "Start-Process -Verb RunAs -Wait powershell "
        "-ArgumentList '-NoProfile','-Command',"
        f"'{reg_cmd}'"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True, text=True, timeout=180,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(
            f"[bootstrap] warning: could not enable Windows Developer Mode ({exc}); "
            "continuing with --stable-power unavailable",
            file=sys.stderr,
        )
        return False
    if proc.returncode != 0 or not _windows_developer_mode():
        detail = (proc.stderr or proc.stdout or "").strip()
        print(
            "[bootstrap] warning: Windows Developer Mode was not enabled "
            "(UAC cancelled/denied?)"
            + (f": {detail.splitlines()[0]}" if detail else "")
            + "; continuing — --stable-power will warn and run unlocked",
            file=sys.stderr,
        )
        return False
    print("[bootstrap] Windows Developer Mode enabled (--stable-power available)", file=sys.stderr)
    return True


def _find_tool(names: list[str], extra_paths: list[Path] | None = None) -> str | None:
    for name in names:
        hit = shutil.which(name)
        if hit:
            return hit
    for p in extra_paths or []:
        if p.is_file():
            return str(p)
    return None


def probe_environment(tools_dir: Path = TOOLS_DIR, fixtures_dir: Path = FIXTURES_DIR) -> dict[str, Any]:
    sys.path.insert(0, str(PUBLIC_ROOT / "provider" / "scripts"))
    import dxc_cache  # noqa: E402
    sys.path.insert(0, str(HERE.parent))
    import eval as eval_mod  # noqa: E402

    gpus = _detect_gpus()
    vendors = sorted({g["vendor"] for g in gpus if g["vendor"] != "unknown"})
    dev_mode = _windows_developer_mode()

    dxc = dxc_cache.find_dxc()
    if not dxc:
        for rel in ("dxc/bin/x64/dxc.exe", "dxc/bin/dxc.exe", "dxc/bin/dxc"):
            cand = tools_dir / rel
            if cand.is_file():
                dxc = str(cand)
                break
    cb = eval_mod.find_chain_bench(None)
    if not cb.is_file():
        alt = tools_dir / "fsr4-tools" / "chain_bench.exe"
        if alt.is_file():
            cb = alt
    chain_bench = str(cb) if cb.is_file() else None
    oracle_candidates = [
        tools_dir / "fsr4-tools" / "ffx_oracle.exe",
        PUBLIC_ROOT / "provider/host/build/Release/ffx_oracle.exe",
        PUBLIC_ROOT / "build/host-tools/ffx_oracle.exe",
    ]
    ffx_oracle = next((str(p) for p in oracle_candidates if p.is_file()), None)
    vk_candidates = [
        tools_dir / "vk_shader_stats" / ("vk_shader_stats.exe" if os.name == "nt" else "vk_shader_stats"),
        PUBLIC_ROOT / "autoresearch/vk_shader_stats/build/Release/vk_shader_stats.exe",
        PUBLIC_ROOT / "autoresearch/vk_shader_stats/build/vk_shader_stats.exe",
        PUBLIC_ROOT / "autoresearch/vk_shader_stats/build/vk_shader_stats",
    ]
    if os.name == "nt":
        vk_candidates.insert(0, tools_dir / "fsr4-tools" / "vk_shader_stats.exe")
    vk_shader_stats = _find_tool(["vk_shader_stats", "vk_shader_stats.exe"], vk_candidates)

    rga = _find_tool(
        ["rga", "rga.exe"],
        [tools_dir / "rga" / "rga.exe", tools_dir / "rga" / "rga"],
    )
    pixtool = _find_tool(
        ["pixtool", "pixtool.exe"],
        [Path(r"C:\Program Files\Microsoft PIX\pixtool.exe")],
    )
    ngfx = _find_tool(["ngfx", "ngfx.exe", "nv-nsight-gfx", "nv-nsight-gfx.exe"])
    rgp = _find_tool(["RadeonDeveloperServiceCLI", "RadeonDeveloperServiceCLI.exe"])
    gpa = _find_tool(["gpa-frame-analyzer", "gpa-frame-analyzer.exe", "iga64", "iga64.exe"])
    nvidia_smi = _find_tool(["nvidia-smi", "nvidia-smi.exe"])
    rocm_smi = _find_tool(["rocm-smi", "lact"])
    cmake = _find_tool(["cmake", "cmake.exe"])
    cxx = _find_tool(["cl.exe", "x86_64-w64-mingw32-g++", "g++", "clang++"])

    has_fixtures = (fixtures_dir / "u11_synth_structured.bin").is_file() and (
        fixtures_dir / "t18_lite_std.bin"
    ).is_file()

    # Determine Level 2 (80/20 Pareto) and Level 3 (deep trace) readiness
    if os.name != "nt":
        clock_ready = True
    elif "nvidia" in vendors and nvidia_smi:
        clock_ready = True  # nvidia-smi -lgc locks clocks without Developer Mode
    else:
        clock_ready = bool(dev_mode)

    # Level 2 profiler: RGA on AMD Windows (~250 MB portable zip); 0 MB on NVIDIA/Intel/Linux
    if os.name != "nt":
        profiler_ready = True  # Mesa RADV_DEBUG / INTEL_DEBUG or nvidia-smi available
    elif "amd" in vendors:
        profiler_ready = bool(rga)
    else:
        profiler_ready = True  # NVIDIA/Intel Level 2 is 0-MB clock lock; PIX/Nsight/GPA are Level 3

    level3_ready = bool(
        pixtool
        or ("amd" in vendors and rgp)
        or ("nvidia" in vendors and ngfx)
        or ("intel" in vendors and gpa)
    )

    recommendations: list[str] = []
    if os.name == "nt":
        if "nvidia" in vendors and nvidia_smi:
            recommendations.append(
                "Lock a conservative sustained GPU clock (well below max boost to avoid throttling) via Admin PowerShell: `nvidia-smi -lgc <MHz>,<MHz>` (reset with `nvidia-smi -rgc`)"
            )
        elif not dev_mode:
            recommendations.append(
                r'Enable Windows Developer Mode for --stable-power (`python autoresearch/bootstrap.py --enable-dev-mode`, or `start ms-settings:developers`, or Admin PowerShell: `reg add "HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock" /t REG_DWORD /f /v "AllowDevelopmentWithoutDevLicense" /d "1"`)'
            )
        if "amd" in vendors and not rga:
            recommendations.append("Download portable AMD RGA (~250 MB zip, zero admin — pass --with-rga to bootstrap.py) for 1-second VGPR/SGPR/spill/ISA stats")

    return {
        "schema": "fsr4_bootstrap_probe_v1",
        "os": platform.system(),
        "arch": platform.machine(),
        "gpus": gpus,
        "vendors": vendors,
        "windows_developer_mode": dev_mode,
        "tools": {
            "dxc": dxc,
            "chain_bench": chain_bench,
            "ffx_oracle": ffx_oracle,
            "vk_shader_stats": vk_shader_stats,
            "rga": rga,
            "pixtool": pixtool,
            "ngfx": ngfx,
            "rgp": rgp,
            "gpa": gpa,
            "nvidia_smi": nvidia_smi,
            "rocm_smi": rocm_smi,
            "cmake": cmake,
            "cxx": cxx,
        },
        "fixtures_dir": str(fixtures_dir),
        "fixtures_ready": has_fixtures,
        "level1_ready": bool(dxc and chain_bench and vk_shader_stats and has_fixtures),
        "level2_ready": bool(dxc and chain_bench and vk_shader_stats and has_fixtures and clock_ready and profiler_ready),
        "level3_ready": bool(dxc and chain_bench and vk_shader_stats and has_fixtures and clock_ready and level3_ready),
        "level2_recommendations": recommendations,
    }


def _download_fsr4_tools(tools_dir: Path) -> Path:
    dest = tools_dir / "fsr4-tools"
    if (dest / "chain_bench.exe").is_file() and (dest / "vk_shader_stats.exe").is_file():
        return dest / "chain_bench.exe"
    try:
        name, url = _github_latest_asset(REPO_SLUG, r"fsr4-tools-win64\.zip$")
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc}. No prebuilt tool bundle is published yet — trigger the "
            "'Release Prebuilt DLLs' workflow on a v* tag, or build chain_bench from "
            "source with CMake (see autoresearch/README.md)."
        ) from exc
    print(f"[bootstrap] downloading {name} ...", file=sys.stderr)
    raw = _http_get(url)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        zf.extractall(dest)
    return dest / "chain_bench.exe"


def _build_vk_shader_stats(tools_dir: Path, cmake: str) -> Path:
    src = PUBLIC_ROOT / "autoresearch" / "vk_shader_stats"
    build = tools_dir / "vk_shader_stats_build"
    exe_name = "vk_shader_stats.exe" if os.name == "nt" else "vk_shader_stats"
    print("[bootstrap] building vk_shader_stats from source ...", file=sys.stderr)
    cfg = [cmake, "-S", str(src), "-B", str(build)]
    if os.name == "nt":
        cfg += ["-A", "x64"]
    subprocess.run(cfg, check=True)
    bld = [cmake, "--build", str(build)]
    if os.name == "nt":
        bld += ["--config", "Release"]
    subprocess.run(bld, check=True)
    hits = list(build.rglob(exe_name))
    if not hits:
        raise RuntimeError(f"{exe_name} not found after building vk_shader_stats")
    dest = tools_dir / "vk_shader_stats"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / exe_name
    shutil.copy2(hits[0], out)
    return out


def _download_dxc(tools_dir: Path) -> Path:
    dest = tools_dir / "dxc"
    if os.name == "nt":
        exe = dest / "bin" / "x64" / "dxc.exe"
        if exe.is_file():
            return exe
        name, url = _github_latest_asset(DXC_REPO, r"dxc_\d{4}_\d{2}_\d{2}\.zip$")
        print(f"[bootstrap] downloading {name} ...", file=sys.stderr)
        raw = _http_get(url)
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            zf.extractall(dest)
        if not exe.is_file():
            hits = list(dest.rglob("dxc.exe"))
            if not hits:
                raise RuntimeError("dxc.exe not found inside downloaded archive")
            return hits[0]
        return exe
    exe = dest / "bin" / "dxc"
    if exe.is_file():
        return exe
    name, url = _github_latest_asset(DXC_REPO, r"linux_dxc.*x86_?64\.tar\.gz$")
    print(f"[bootstrap] downloading {name} ...", file=sys.stderr)
    raw = _http_get(url)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(dest)
    return exe


def _download_rga(tools_dir: Path) -> Path:
    dest = tools_dir / "rga"
    exe_name = "rga.exe" if os.name == "nt" else "rga"
    existing = list(dest.rglob(exe_name)) if dest.exists() else []
    if existing:
        return existing[0]
    pat = r"rga-windows-x64.*\.zip$" if os.name == "nt" else r"rga-linux.*\.tgz$"
    name, url = _github_latest_asset(RGA_REPO, pat)
    print(f"[bootstrap] downloading {name} ...", file=sys.stderr)
    raw = _http_get(url, timeout=120.0)
    dest.mkdir(parents=True, exist_ok=True)
    if name.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            zf.extractall(dest)
    else:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            tf.extractall(dest)
    hits = list(dest.rglob(exe_name))
    if not hits:
        raise RuntimeError(f"{exe_name} not found inside downloaded RGA archive")
    return hits[0]


def _download_signedbin_dll(tools_dir: Path) -> Path:
    dest = tools_dir / "ffx-sdk" / "amd_fidelityfx_upscaler_dx12.dll"
    if dest.is_file():
        return dest
    print(f"[bootstrap] downloading MIT FidelityFX-SDK {FFX_SDK_TAG} signedbin DLL ...", file=sys.stderr)
    raw = _http_get(FFX_SIGNEDBIN_URL, timeout=120.0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-only", action="store_true", help="Only inspect GPU/tools and print JSON")
    ap.add_argument("--install", action="store_true", help="Download missing Level 1 tools + generate fixtures")
    ap.add_argument("--with-rga", action="store_true", help="Also download portable AMD RGA (Level 2 for AMD)")
    ap.add_argument("--expand-fp32", action="store_true", help="Also generate expanded FP32 t18 fixtures (Vega/RDNA1)")
    ap.add_argument(
        "--enable-dev-mode",
        action="store_true",
        help="Opt-in: enable Windows Developer Mode (elevated UAC prompt) so --stable-power "
             "can lock GPU clocks; probe/install continue gracefully if declined",
    )
    ap.add_argument("--fixtures-dir", type=Path, default=FIXTURES_DIR)
    ap.add_argument("--tools-dir", type=Path, default=TOOLS_DIR)
    args = ap.parse_args()

    tools_dir = args.tools_dir.expanduser().resolve()
    fixtures_dir = args.fixtures_dir.expanduser().resolve()

    if args.enable_dev_mode:
        # Best-effort: never fail probe/install if UAC is declined or Dev Mode is off.
        enable_windows_developer_mode()

    if args.probe_only or not (args.install or args.with_rga):
        print(json.dumps(probe_environment(tools_dir, fixtures_dir), indent=2))
        return 0

    probe = probe_environment(tools_dir, fixtures_dir)
    try:
        if args.install:
            if not probe["tools"]["chain_bench"] or not probe["tools"]["vk_shader_stats"]:
                _download_fsr4_tools(tools_dir)
            if not probe["tools"]["dxc"]:
                _download_dxc(tools_dir)
            bundled_vk = os.name == "nt" and (tools_dir / "fsr4-tools" / "vk_shader_stats.exe").is_file()
            if not probe["tools"]["vk_shader_stats"] and not bundled_vk:
                if probe["tools"]["cmake"]:
                    _build_vk_shader_stats(tools_dir, probe["tools"]["cmake"])
                else:
                    print(
                        "[bootstrap] warning: vk_shader_stats is unavailable (not in the release "
                        "bundle and CMake is not installed); per-pass timings and DXIL inspection still work.",
                        file=sys.stderr,
                    )
            if not (fixtures_dir / "u11_synth_structured.bin").is_file() or not (fixtures_dir / "t18_lite_std.bin").is_file():
                dll = _download_signedbin_dll(tools_dir)
                cmd = [
                    sys.executable,
                    str(HERE.parent / "prepare_fixtures.py"),
                    "--dll", str(dll),
                    "--out-dir", str(fixtures_dir),
                ]
                if args.expand_fp32:
                    cmd.append("--expand-fp32")
                print("[bootstrap] generating local synthetic fixtures ...", file=sys.stderr)
                subprocess.run(cmd, check=True, stdout=sys.stderr)

        if args.with_rga and not probe["tools"]["rga"]:
            _download_rga(tools_dir)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"[bootstrap] error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(probe_environment(tools_dir, fixtures_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
