# Agent rules for hmab-lab

Shared by every agent working in this repository (Codex reads this file; `CLAUDE.md` imports it). Project overview: [README.md](README.md); benchmark contract: [docs/hmab-protocol.md](docs/hmab-protocol.md).

## 1. Before every commit: no secrets, no personal data

1. Stage the change, then run `make secrets`. It scans the lines added in the staged diff against [tools/secret-patterns.txt](tools/secret-patterns.txt) and exits non-zero on a hit. `make secrets-all` runs the same patterns over every tracked file.
2. Covered: password / passwd / token / secret / api_key assignments with a quoted value, GitHub tokens (`ghp_`, `gho_`, `github_pat_`), OpenAI-style `sk-` keys, AWS `AKIA` access keys, PEM private key blocks, Slack tokens (`xox?-`) and Slack webhook URLs.
3. On a hit: do not commit. Remove the value (environment variable or local untracked config instead) and rerun. Never weaken the patterns or bypass the check to get a commit through; a false positive is reported to the user, who decides.
4. Beyond the patterns, check the diff by eye for personal data: home directories and user names (`/Users/<name>`, `C:\Users\<name>`), machine names, private e-mail addresses, chat or conversation URLs and IDs. Hardware specs and the public GitHub identity are fine.
5. Commit identity is repo-local: `OhNoItIsYouAgain <statsy77@gmail.com>`. Check `git config user.email` before the first commit on a machine; a wrong address leaves commits unlinked to the GitHub account.
6. Licensing: code is MIT (`LICENSE`), documentation and results are CC BY 4.0 (`LICENSE-CC-BY-4.0`); see the README section "License". Code from outside the repository goes in only under a license compatible with MIT (MIT, BSD, Apache-2.0, ISC, public domain); GPL code does not, because it would turn the whole harness into GPL. Quoted third-party text keeps its author's rights and is marked as a quote.

## 2. Makefile is the entry point

- Building, running, testing and measuring are Makefile targets. Every lab exposes the same names: `all`, `run`, `check`, `sweep`, `sweep-all`, `help`, `clean`. The root `Makefile` forwards them to the lab chosen by `LAB` (default `metal-lab`), e.g. `make check LAB=cuda-lab`.
- New automation starts as a Makefile target, not as a loose command in a README.
- Where `make` is not available (plain Windows PowerShell), `cuda-lab/build.ps1 -Action <target>` and `vulkan-lab/build.ps1 -Action <target>` mirror the same target names. Keep the two in sync when adding or renaming a target.
- Lab-specific extras are allowed next to the common names: `diag` runs the diagnostic tools (cuda-lab: `STEP=build|cpu|mem|gpu|pattern|sched|rebar|nvapi|all`, tools in `cuda-lab/diag/`; metal-lab: `STEP=cpu|phase|all`, builds `cuda-lab/diag/cpu_bench.cpp` with Apple clang and `metal-lab/diag/cpu_phase.mm`). `profile` records one run with the platform profiler (`ARGS="<flags>"`; metal-lab: Instruments, Metal System Trace; cuda-lab: `PROFILER=nsys|ncu`, `KERNEL=<name>`) into `<lab>/profiles/profile-<stamp>.*`, not `results/`. vulkan-lab has neither yet: its `diag` and `profile` print a note and exit with an error. Every lab's `profiles/` is git-ignored and never committed: recordings contain device identifiers and paths. See `docs/TWEAK_REFERENCE.md`.
- cuda-lab on Windows builds two binaries that differ only in the host compiler of the CPU phase: `hmab.exe` (clang-cl, main) and `hmab-msvc.exe` (MSVC, reference). `CPU_BUILD=clang|msvc` (`build.ps1 -CpuBuild`) selects the one that `run`, `check`, `sweep`, `sweep-all` and `help` use; sweeps of the reference build are written as `<preset>[-wait-spin]-cpu-msvc-<stamp>.csv`. The CPU-phase compiler flags live only in `cuda-lab/cpu-flags.txt`, read by both `CMakeLists.txt` and `make diag`; change them there, never in one of the two.

## 3. The project runs on macOS and Windows

- `metal-lab` runs on macOS (Apple Silicon). `cuda-lab` runs on Windows (tested) and Linux (not run yet). `vulkan-lab` runs on Windows (tested), Linux and macOS through MoltenVK (not run yet); it shares cuda-lab's CPU phase (`cuda-lab/src/cpu_phase.cpp`, built with the flags of `cuda-lab/cpu-flags.txt`), and has variant F `rebar`, also with rounds in flight (`docs/work/PLAN_vulkan.md`).
- `d3d12-lab` is not a lab: one D3D12 diagnostic on Windows (`make diag LAB=d3d12-lab`, `diag/d3d12copy.cpp`), outside the workload contract and the shared CLI, CSV columns and presets; the rules above for keeping labs in step do not apply to it. It links cuda-lab's CPU phase with the flags of `cuda-lab/cpu-flags.txt`. Turning it into a lab is a decision of the user's (newest report in `docs/work/`).
- `common/` and `docs/hmab-protocol.md` are shared: code in `common/` must compile with clang (C++ and Metal), with MSVC and nvcc, and as HLSL with `dxc` (vulkan-lab). No POSIX-only or Windows-only API there; platform code stays in the labs.
- Python scripts use the standard library only and `pathlib` for paths; they run with any Python 3.9+ on both systems.
- Line endings are LF everywhere (repository and working trees), enforced by [.gitattributes](.gitattributes) regardless of `core.autocrlf`. Scripts that write files write LF themselves: `csv` writers get `lineterminator="\n"` (the default is CRLF on every OS) and text files are opened with `newline="\n"`. Never commit a whole-file line-ending rewrite together with a content change.
- All labs keep the same CLI flags, CSV columns and preset grids, so results can be joined row by row. A change to one is a protocol change and lands in every lab and in `docs/hmab-protocol.md` together. Lab-only options, variants and presets (`--track writewatch` in cuda-lab and vulkan-lab, Windows only; vulkan-lab variant F with presets `rebar` and `rebar-threads`; `usecase` in metal-lab and cuda-lab) are marked in the protocol.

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

Measure on AC power with Low Power Mode off, and record the power source with every result (`pmset -g batt`, `pmset -g | grep lowpowermode`; the metal-lab diag metadata does it). On this M1, battery with Low Power Mode off measured within run-to-run noise of AC ([docs/work/findings_0312_2340.md](docs/work/findings_0312_2340.md)), so the earlier battery baselines stay valid; Low Power Mode on would not.

### Windows - cuda-lab

vulkan-lab runs on the same machine and toolchain, plus the Vulkan SDK row below.

| Component | Version |
|---|---|
| Windows | 10 Pro 22H2 (build 19045.6466), WDDM |
| Power plan | Balanced |
| NVIDIA driver | 621.47 (Game Ready WHQL, Windows driver 32.0.16.2147; installed 2026-12-04 15:45, CUDA UMD 13.5). PC results before that used 610.88; the baselines compared in `docs/work/findings_0412_1600.md` |
| CUDA toolkit | 12.6 (nvcc V12.6.85) |
| Visual Studio Build Tools | 2022 17.12.3, toolset 14.42.34433 |
| MSVC | 19.42.34435, x64 |
| clang-cl | 18.1.8 (VS component "C++ Clang tools for Windows", installed 2026-12-03); compiles the CPU phase of `hmab.exe` with `-msse4.2` since 2026-12-04, and `make diag` |
| Windows SDK | 10.0.22621.0, selected by vcvars (installed with clang-cl on 2026-12-03 23:45). Results before that used 10.0.22000.0, which is still installed |
| CMake / GNU Make / Python | 3.31.6 / 4.4.1 / 3.10.11 |
| CPU | Intel Core i5-14500 (6 P-cores with HT + 8 E-cores, 20 threads) |
| GPU | NVIDIA GeForce RTX 3090, 24 GB, PCIe 4.0 x16 (observed under load) |
| Resizable BAR | on: BAR1 32768 MiB; Vulkan CPU-visible VRAM heap 24322 MiB (memory type 5). Checked 2026-12-04, step 3d |
| Vulkan | loader 1.4.363.1 from the LunarG Vulkan SDK 1.4.363.1, installed 2026-12-04 20:45 (before that 1.4.357 with driver 621.47 and 1.4.341 with 610.88); headers v1.4.341 vendored in `third_party/vulkan-headers`, used by vulkan-lab and by cuda-lab's `make diag STEP=rebar` |
| Vulkan SDK | LunarG 1.4.363.1 in `C:\VulkanSDK\1.4.363.1` (`VULKAN_SDK`), for the Vulkan lab: `dxc` 1.9.0.5512 with SPIR-V code generation (the Windows SDK `dxc` has none), `glslc` (shaderc v2026.4), `spirv-val`, and the validation layer (`HMAB_VK_VALIDATION=1`) |
| NVAPI | SDK commit `51e5aae` (R620-Developer SDK, MIT) vendored in `third_party/nvapi` (headers + `amd64/nvapi64.lib`) for `make diag STEP=nvapi`; runtime `nvapi64.dll` from the driver |

Windows 10 has no hybrid-aware scheduling (Thread Director support arrived in Windows 11); an E-core runs the HMAB CPU phase about 1.85x slower than a P-core (`cuda-lab/results/diag-cpu-*.csv`). The CPU phase of `hmab.exe` (`cuda-lab/src/cpu_phase.cpp`) is compiled by clang-cl `-msse4.2`, the rest by nvcc with MSVC as host compiler; `hmab-msvc.exe` is the reference build with the CPU phase compiled by MSVC. Reason: on the CPU phase MSVC neither hoists the loop-invariant spawn hash nor vectorizes the loop, and clang-cl on the same source and core is 4.3x faster (`docs/work/findings_0312_2350.md`). PC sweep results whose JSON has no `cpu_phase_build` (all before 2026-12-04) used the MSVC CPU phase. Check with `winver`, `nvidia-smi`, `nvcc --version`, `cl`, `clang-cl --version`, `powercfg /getactivescheme`, and `WindowsSDKVersion` inside the vcvars environment.

## 5. Work log, handoff between machines, measurement method

Two machines (M1 and the Windows PC), often two agents, share one plan through this repository. The plan lives in the work log, not in a chat.

### Start and end of a session

1. Start: `git pull`, then read the newest `docs/work/findings_*.md` (highest stamp), section "Status and next steps". Take the open steps marked for your machine (or `both`), in order.
2. End: write a report (below), update the status table, commit and push, so the other machine sees the new state on its next pull. Work that exists only locally does not exist for the other side.

### Reports: `docs/work/findings_<DDMM>_<HHMM>.md`

- One report per completed piece of work. The stamp is the local date and time of writing (`findings_0312_2315.md` = 3 December, 23:15). Written in English.
- Structure, in this order:
  1. Date and the report it follows (link).
  2. How to reproduce: the exact Makefile targets.
  3. Raw data: a table of the result files used, each with what it contains.
  4. Verdict: the conclusions first, in a few numbered points.
  5. One section per question or open issue, with the numbers and the CSV each number comes from.
  6. **Status and next steps**: a table `Step | Machine | Status | What`, statuses such as `done`, `open`, `next`, `candidate`, `planned`, `parked`, or a condition it waits for (`wait for DirectDough`, `routine check only`). A step for the other machine is written so that an agent there can do it without asking: files to touch, command to run, where results go, expected checksums, how to read the outcome.
- The status table of the newest report is the only current plan. A new report carries the still-open steps over from the previous one.
- When a report supersedes an earlier one, add one status line at the top of the earlier report pointing to the new one. Otherwise old reports and `docs/findings.md` predictions are not rewritten: they are the record of what was believed when.

### Measuring

- Raw results are never edited or deleted. A rerun is a new file; superseded files can move to `results/archive/`. Every CSV has its JSON metadata (environment, frames, source hashes).
- Compare machines only at equal frames, warmup and workload. Short exploratory runs are labelled as smoke runs and not used for verdicts.
- One measurement at a time per machine: no builds, sweeps or diagnostics in parallel with a sweep. Long sweeps run in the background; do the analysis or writing meanwhile.
- Correctness before timing: every variant of a workload must end with the same checksum (and, across labs, the same checksum as the other machine when frames match). A timing from a run whose checksum differs is not reported.

### Diagnosing

- A surprising number is an open issue, not a result. List candidate causes, then build one experiment per candidate that changes one variable at a time (compiler, core, memory kind, access pattern, launch size, scheduling).
- Diagnostic tools live in `<lab>/diag/`, run through a Makefile target (`make diag STEP=...`) and write `results/diag-<step>-<stamp>.csv` with metadata. Code copied from the lab for isolation is copied verbatim; a modified variant (e.g. `--impl hoisted`) must produce the same bytes and says so in the output.
- In reports, keep three kinds of statements apart: measured (with the file), **estimate** (computed from measurements, method stated) and **hypothesis** (consistent with the data, not tested). Rule a candidate out only with a measurement.
- A fix found by diagnosis goes into the plan as a step; it is applied to the measurement code in its own commit, followed by a rerun of the affected baselines.

### Commits

- Separate commits for separate concerns: repository hygiene (line endings, tooling, rules) never shares a commit with code or results.
- Commit messages say what changed and why, and name the report when the commit belongs to one.
- No agent attribution: no `Co-Authored-By:` trailer for an AI agent (Claude, Codex or any other) and no "Generated with ..." line, in commit messages or pull request descriptions. Commits carry only the repository identity from section 1. This overrides any default attribution the agent's tooling suggests.
