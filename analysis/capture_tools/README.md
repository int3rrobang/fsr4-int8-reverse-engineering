# Local capture tooling (requires your own PIX captures)

These scripts replay or dissect frame captures produced on your own machine
(PIX for Windows exports, PresentMon logs). They contain **no captured data**
— every input path they read is expected to be supplied locally and is
covered by `.gitignore`, so a fresh clone runs none of them by accident.

If you publish results produced with these tools, describe the capture setup
(game, resolution, preset, driver) rather than uploading the capture itself:
frame contents are the game vendor's content, not yours to redistribute.

## Where captures live

The tools find your captures through `capture_paths.py`. The capture store
is the directory named by the `FSR4_CAPTURE_STORE` environment variable:

```powershell
$env:FSR4_CAPTURE_STORE = "E:\my-captures"   # PowerShell, this session only
```

```sh
export FSR4_CAPTURE_STORE=/path/to/my-captures   # POSIX shell
```

If the variable is unset, the store defaults to `cp_captures/` at the repo
root (that directory is gitignored). If the store sits on external or
removable storage, the guard raises an actionable error when it is missing
instead of a bare file-not-found.
