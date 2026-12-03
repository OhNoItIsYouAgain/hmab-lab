# Agent rules for hmab-lab

Shared by every agent working in this repository (Codex reads this file; `CLAUDE.md` imports it). Project overview: [README.md](README.md); benchmark contract: [docs/hmab-protocol.md](docs/hmab-protocol.md).

## 1. Before every commit: no secrets, no personal data

1. Stage the change, then run `make secrets`. It scans the lines added in the staged diff against [tools/secret-patterns.txt](tools/secret-patterns.txt) and exits non-zero on a hit. `make secrets-all` runs the same patterns over every tracked file.
2. Covered: password / passwd / token / secret / api_key assignments with a quoted value, GitHub tokens (`ghp_`, `gho_`, `github_pat_`), OpenAI-style `sk-` keys, AWS `AKIA` access keys, PEM private key blocks, Slack tokens (`xox?-`) and Slack webhook URLs.
3. On a hit: do not commit. Remove the value (environment variable or local untracked config instead) and rerun. Never weaken the patterns or bypass the check to get a commit through; a false positive is reported to the user, who decides.
4. Beyond the patterns, check the diff by eye for personal data: home directories and user names (`/Users/<name>`, `C:\Users\<name>`), machine names, private e-mail addresses, chat or conversation URLs and IDs. Hardware specs and the public GitHub identity are fine.
5. Commit identity is repo-local: `OhNoItIsYouAgain <statsy77@gmail.com>`. Check `git config user.email` before the first commit on a machine; a wrong address leaves commits unlinked to the GitHub account.

## 2. Makefile is the entry point

- Building, running, testing and measuring are Makefile targets. Every lab exposes the same names: `all`, `run`, `check`, `sweep`, `sweep-all`, `help`, `clean`. The root `Makefile` forwards them to the lab chosen by `LAB` (default `metal-lab`), e.g. `make check LAB=cuda-lab`.
- New automation starts as a Makefile target, not as a loose command in a README.
- Where `make` is not available (plain Windows PowerShell), `cuda-lab/build.ps1 -Action <target>` mirrors the same target names. Keep the two in sync when adding or renaming a target.

## 3. The project runs on macOS and Windows

- `metal-lab` runs on macOS (Apple Silicon). `cuda-lab` runs on Windows (tested) and Linux (not run yet).
- `common/` and `docs/hmab-protocol.md` are shared: code in `common/` must compile with clang (C++ and Metal) and with MSVC and nvcc. No POSIX-only or Windows-only API there; platform code stays in the labs.
- Python scripts use the standard library only and `pathlib` for paths; they run with any Python 3.9+ on both systems.
- Line endings are LF everywhere (repository and working trees), enforced by [.gitattributes](.gitattributes) regardless of `core.autocrlf`. Scripts that write files write LF themselves: `csv` writers get `lineterminator="\n"` (the default is CRLF on every OS) and text files are opened with `newline="\n"`. Never commit a whole-file line-ending rewrite together with a content change.
- Both labs keep the same CLI flags, CSV columns and preset grids, so results can be joined row by row. A change to one is a protocol change and lands in both labs and in `docs/hmab-protocol.md` together.

## 4. Reference environments

Results depend on the OS, the GPU driver and the shader compiler, not only on the hardware. Record the environment with every result; when it changes, rerun the baselines before comparing against older numbers.

Record only public release numbers and model names. Never record device identifiers: serial numbers, hardware or platform UUIDs, provisioning UDIDs, MAC addresses, host or computer names, user names (for example the output of `system_profiler SPHardwareDataType`, `ioreg`, `hostname`, `whoami`, `wmic bios`).

### macOS - metal-lab

| Component | Version |
|---|---|
| macOS | 26.7.3 (build 25G342) |
| Xcode | 27.2 (build 27B52) |
| macOS SDK | 27.2 |
| Metal compiler | Apple metal 32023.922 (metalfe-32023.922.4) |
| Metal support | Metal 4 |
| Hardware | Apple M1, 8-core GPU, 16 GB unified memory |

The Metal compiler version sets shader code generation (fast-math is on by default), and the macOS version sets the GPU driver: dispatch overhead, command buffer completion latency and power management all moved measurably in our results (see `docs/findings.md`, H6 and H7). Check with `sw_vers`, `xcodebuild -version` and `xcrun metal --version`.

### Windows - cuda-lab

To be filled in on the Windows machine: Windows version and build, NVIDIA driver, CUDA toolkit, MSVC, Windows SDK, CPU, GPU and the PCIe link observed under load.
