#!/usr/bin/env python3
"""Step 0 diagnosis for cuda-lab (standard library only).

  diag.py build   build diag binaries into build/diag (needs the MSVC + CUDA environment)
  diag.py cpu     CPU phase: host compiler x core class      -> results/diag-cpu-<stamp>.csv
  diag.py mem     CPU phase: host memory kind x preceding op -> results/diag-mem-<stamp>.csv
  diag.py gpu     integrate / streaming bandwidth, VRAM vs mapped host memory
                                                             -> results/diag-gpu-<stamp>.csv
  diag.py rebar   CPU writes/reads of CPU-visible VRAM (Resizable BAR, via Vulkan) vs host
                  memory, HMAB mutate on both, and the upload C spans needs instead
                                                             -> results/diag-rebar-<stamp>.csv
                  blockfill grid: CPU writes into VRAM (3 store patterns) vs RAM + copies
                                                             -> results/diag-rebar-blockfill-<stamp>.csv
  diag.py nvapi   step 3d-F probe: CPU-visible VRAM through NVIDIA's NVAPI D3D12 extension,
                  shared with CUDA? One row per call       -> results/diag-nvapi-<stamp>.csv
  diag.py all     build + cpu + mem + gpu + pattern + sched + rebar + nvapi

On Windows run it through `build.ps1 -Action diag` (or `make diag`), which loads vcvars.
Do not run it next to a sweep: both measure the same machine.
"""
import csv
import io
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hmab  # noqa: E402  (metadata helper, paths)

ROOT = hmab.ROOT
OUT = ROOT / 'build' / 'diag'
COMMON = ROOT.parent / 'common'
VULKAN = ROOT.parent / 'third_party' / 'vulkan-headers' / 'include'
NVAPI = ROOT.parent / 'third_party' / 'nvapi'
EXE = '.exe' if os.name == 'nt' else ''
ARCH = os.environ.get('ARCH', '86')

# Two CPU-phase workloads: the crossover row with the largest PC/M1 gap
# (dirty 0.5, readback 0: no download at all) and the `ab` workload.
CPU_WORKLOADS = {
    'crossover d0.5 rb0': ['--state-mb', '32', '--rounds', '8', '--span', '65536', '--dirty', '0.5', '--readback', '0'],
    'ab': ['--state-mb', '64', '--rounds', '8', '--span', '256', '--dirty', '0.2', '--readback', '1'],
}


def sh(args, **kw):
    print('  $ ' + ' '.join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=True, **kw)


def clang_cl():
    found = shutil.which('clang-cl')
    if found:
        return found
    vc = os.environ.get('VCINSTALLDIR')
    for base in ([Path(vc)] if vc else []) + [Path(r'C:\BuildTools\VC')]:
        p = base / 'Tools' / 'Llvm' / 'x64' / 'bin' / 'clang-cl.exe'
        if p.is_file():
            return str(p)
    return None


def cpu_binaries():
    """name -> path of every cpu_bench build that exists."""
    names = ['nvcc', 'msvc', 'msvc-avx2', 'clang-cl', 'clang-cl-sse42', 'clang-cl-avx2']
    return {n: OUT / f'cpu_bench-{n}{EXE}' for n in names if (OUT / f'cpu_bench-{n}{EXE}').is_file()}


def cpu_flags():
    """name -> flag list from cpu-flags.txt, shared with CMakeLists.txt."""
    flags = {}
    for line in (ROOT / 'cpu-flags.txt').read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if ':' in line:
            name, value = line.split(':', 1)
            flags[name.strip()] = value.split()
    for name in ('clang-cl', 'clang-cl-isa', 'msvc'):
        if name not in flags:
            sys.exit(f'cpu-flags.txt: missing "{name}:" line')
    return flags


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    src = ROOT / 'diag' / 'cpu_bench.cpp'
    inc = f'-I{COMMON}'
    flags = cpu_flags()
    # Same host flags as the CPU phase of hmab-msvc.exe (cpu-flags.txt).
    nvcc_host = '-Xcompiler=' + ','.join(flags['msvc'])
    sh(['nvcc', '-std=c++17', '--fmad=false', f'-arch=sm_{ARCH}', inc, nvcc_host, '-x', 'cu', src, '-o', OUT / f'cpu_bench-nvcc{EXE}'])
    sh(['nvcc', '-std=c++17', '--fmad=false', f'-arch=sm_{ARCH}', inc, nvcc_host, ROOT / 'diag' / 'zc.cu', '-o', OUT / f'zc{EXE}'])
    # rebar: Vulkan headers vendored, loader opened at run time. rebar-msvc: CPU phase built by
    # cl like hmab-msvc.exe; rebar (below, needs clang-cl): built like hmab.exe.
    rebar_nvcc = ['nvcc', '-std=c++17', '--fmad=false', f'-arch=sm_{ARCH}', inc, f'-I{ROOT / "src"}', '-isystem', VULKAN,
                  nvcc_host, ROOT / 'diag' / 'rebar.cu']
    sh([*rebar_nvcc, ROOT / 'src' / 'cpu_phase.cpp', '-o', OUT / f'rebar-msvc{EXE}'])
    # nvapi_probe: NVAPI headers and import library vendored (MIT); D3D12 / DXGI from the Windows SDK.
    sh(['nvcc', '-std=c++17', f'-arch=sm_{ARCH}', f'-I{NVAPI}', nvcc_host, ROOT / 'diag' / 'nvapi_probe.cu',
        NVAPI / 'amd64' / 'nvapi64.lib', '-ld3d12', '-ldxgi', '-o', OUT / f'nvapi_probe{EXE}'])
    for name, extra in [('msvc', []), ('msvc-avx2', ['/arch:AVX2'])]:
        sh(['cl', '/nologo', '/std:c++17', *flags['msvc'], *extra, inc, src,
            f'/Fe{OUT / f"cpu_bench-{name}{EXE}"}', f'/Fo{OUT}\\'])
    cc = clang_cl()
    if not cc:
        print('  clang-cl not found, skipping clang builds', flush=True)
        return
    # sse42: 128-bit vectors with a 32-bit integer multiply (pmulld), the x86 counterpart of
    # the M1's NEON; plain SSE2 has no pmulld, AVX2 has 256-bit vectors. hmab.exe uses the
    # clang-cl-isa line of cpu-flags.txt; it must be one of these variants.
    isas = [('clang-cl', []), ('clang-cl-sse42', ['-msse4.2']), ('clang-cl-avx2', ['/arch:AVX2'])]
    if flags['clang-cl-isa'] not in [extra for _, extra in isas]:
        sys.exit(f'cpu-flags.txt: clang-cl-isa {flags["clang-cl-isa"]} has no make diag variant; add one here')
    for name, extra in isas:
        sh([cc, '/nologo', '/std:c++17', *flags['clang-cl'], *extra, inc, src,
            f'/Fe{OUT / f"cpu_bench-{name}{EXE}"}', f'/Fo{OUT}\\'])
    # The CPU phase of hmab.exe: the custom command in CMakeLists.txt, but /MT, nvcc's default
    # runtime here (the runtime library does not change the code generated for the CPU phase).
    obj = OUT / 'cpu_phase_clang.obj'
    sh([cc, '/nologo', '/c', '/std:c++17', *flags['clang-cl'], '/MT', '/DNDEBUG', *flags['clang-cl-isa'], inc,
        f'-I{ROOT / "src"}', ROOT / 'src' / 'cpu_phase.cpp', f'/Fo{obj}'])
    sh([*rebar_nvcc, obj, '-o', OUT / f'rebar{EXE}'])


def rows_of(args):
    out = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f'{" ".join(map(str, args))} failed:\n{out.stderr}')
    return list(csv.DictReader(io.StringIO(out.stdout)))


def core_classes():
    """(fastest logical cpu, slowest logical cpu) by EfficiencyClass; slowest None if not hybrid."""
    exe = next(iter(cpu_binaries().values()))
    classes = {}
    for cpu in range(os.cpu_count() or 1):
        row = rows_of([exe, '--header', '--cpu', cpu, '--frames', '1', '--warmup', '0', '--dirty', '0', '--state-mb', '1'])[0]
        classes[cpu] = int(row['eff_class'])
    hi, lo = max(classes.values()), min(classes.values())
    p = min(c for c, v in classes.items() if v == hi)
    e = max(c for c, v in classes.items() if v == lo) if lo != hi else None
    print(f'  efficiency classes: {classes} -> P-core cpu {p}, E-core cpu {e}', flush=True)
    return p, e


def write(kind, rows, note, extra=None):
    hmab.RESULTS.mkdir(exist_ok=True)
    path = hmab.RESULTS / f'diag-{kind}-{time.strftime("%Y%m%d-%H%M%S")}.csv'
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    hmab.metadata(path, f'diag-{kind}', 0, 0)
    meta = path.with_suffix('.json')
    import hashlib
    import json
    data = json.loads(meta.read_text())
    data['note'] = note
    if extra:
        data.update(extra)
    data['diag_sources_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted((ROOT / 'diag').iterdir()) if p.is_file()}
    with meta.open('w', newline='\n') as f:
        f.write(json.dumps(data, indent=2) + '\n')
    print(f'written {path.relative_to(ROOT)}', flush=True)


def cpu():
    bins = cpu_binaries()
    if not bins:
        sys.exit('no cpu_bench binaries; run diag.py build first')
    p, e = core_classes()
    cores = [('any', None), ('P', p)] + ([('E', e)] if e is not None else [])
    rows = []
    for wl, args in CPU_WORKLOADS.items():
        for name, exe in bins.items():
            for impl in ('ref', 'hoisted'):
                for core, cpu_id in cores:
                    extra = ['--cpu', cpu_id] if cpu_id is not None else []
                    row = rows_of([exe, '--header', '--frames', '30', '--warmup', '5', '--impl', impl, *args, *extra])[0]
                    row = {'workload': wl, 'build': name, 'core': core, **row}
                    rows.append(row)
                    print(f"  {wl:20} {name:14} {impl:8} {core:4} mutate {float(row['mutate_ms_med']):8.3f} ms  "
                          f"count {float(row['count_ms_med']):7.3f} ms  {row['checksum']}", flush=True)
    for wl in CPU_WORKLOADS:
        sums = {r['checksum'] for r in rows if r['workload'] == wl}
        if len(sums) != 1:
            sys.exit(f'checksum differs across builds/cores for {wl}: {sums}')
    write('cpu', rows, 'cpu_bench: main.cu cpu_mutate/cpu_count on pageable memory, per host compiler and core class; '
          'mutate/count are per-frame sums over rounds (medians). Checksums are equal across all rows of a workload.')


def mem():
    exe = OUT / f'zc{EXE}'
    p, _ = core_classes()
    combos = [('pageable', 'none'), ('pinned', 'none'), ('pinned', 'h2d'), ('pinned', 'd2h'),
              ('mapped', 'none'), ('mapped', 'kernel')]
    rows = []
    for wl, args in CPU_WORKLOADS.items():
        # zc picks span itself (64 KB); keep dirty/readback/size/rounds of the workload.
        keep = []
        for flag in ('--state-mb', '--rounds', '--dirty', '--readback'):
            keep += [flag, args[args.index(flag) + 1]]
        for core, cpu_id in [('any', None), ('P', p)]:
            for m, pre in combos:
                extra = ['--cpu', cpu_id] if cpu_id is not None else []
                row = rows_of([exe, 'cpu', '--header', '--mem', m, '--pre', pre, *keep, *extra])[0]
                row = {'workload': wl, 'core': core, **row}
                rows.append(row)
                print(f"  {wl:20} {core:4} {m:9} {pre:7} mutate {float(row['mutate_ms_med']):8.3f} ms  "
                      f"count {float(row['count_ms_med']):7.3f} ms", flush=True)
    write('mem', rows, 'zc cpu: CPU phase (span fixed at 64 KB) on pageable/pinned/mapped memory, after the operation '
          'that precedes it in each variant (none, full H2D, full D2H, integrate kernel on the mapped buffer).')


def gpu():
    rows = rows_of([OUT / f'zc{EXE}', 'gpu', '--header'])
    for r in rows:
        print(f"  {r['kernel']:18} {r['mem']:7} {float(r['state_mb']):6.2f} MB  {float(r['ms_med']):9.4f} ms  {float(r['gbps']):7.2f} GB/s", flush=True)
    write('gpu', rows, 'zc gpu: kernel/copy time (CUDA events, median of 10) over state size; gbps counts bytes read + '
          'written by the kernel (integrate and rmw: 2x size; x8 row: 8 back-to-back launches).')


def pattern():
    rows = rows_of([OUT / f'zc{EXE}', 'pattern', '--header'])
    for r in rows:
        print(f"  {r['kernel']:16} {r['mem']:7} {float(r['state_mb']):6.2f} MB  {float(r['ms_med']):9.4f} ms  {float(r['gbps']):7.2f} GB/s", flush=True)
    write('pattern', rows, 'zc pattern: integrate-like access patterns (one thread per 32-byte particle as two 16-byte '
          'halves; rmw_staged moves each block\'s particles as contiguous float4 via shared memory), VRAM vs mapped.')


def rebar_info(exe):
    """rebar info as a dict, minus cpu_phase_build, which goes to the JSON's top-level field."""
    out = subprocess.run([str(exe), 'info'], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f'{exe} info failed:\n{out.stderr}')
    vulkan = dict(line.split('=', 1) for line in out.stdout.splitlines() if '=' in line)
    return vulkan.pop('cpu_phase_build', 'unknown'), vulkan


def print_blockfill(rows):
    for r in rows:
        print(f"  span {r['span']:>4} dirty {r['dirty']:>4} {r['threads']} thr {r['path']:17} cpu {float(r['cpu_ms']):7.3f}  "
              f"prep {float(r['prep_ms']):6.3f}  issue {float(r['issue_ms']):7.3f}  copy {float(r['copy_ms']):8.3f}  "
              f"total {float(r['total_ms']):8.3f} ms  ({r['copies']} copies, {float(r['copy_mb']):.1f} MB)", flush=True)


BLOCKFILL_NOTE = (
    'rebar blockfill (step 3d): one round of CPU writes on the blockfill grid (32 MB state, '
    'spans 256 B / 4 KiB, dirty = fill 0.01-0.9, 64 KiB blocks), medians of 7 rounds after 1 warmup. rebar-direct: '
    'hmab_cpu_mutate writes into CPU-visible VRAM; rebar-memcpy / rebar-nt: each span generated in an L1 buffer '
    '(bit-identical values, checked) and copied into VRAM with memcpy / 16-byte non-temporal stores, then sfence. '
    'cuda-spans / cuda-blocks: hmab_cpu_mutate into pinned RAM, one cudaMemcpyAsync per range + stream sync; '
    'cuda-gather-*: hmab_cpu_mutate into pinned RAM, the ranges split into items of at most 4 KiB (prep_ms), the item '
    'list uploaded with one cudaMemcpyAsync and one gather kernel (a warp per item reads pinned RAM over PCIe, writes '
    'VRAM) + stream sync; VRAM cleared before the path and read back after every row to check the ranges; vk-*: hmab_cpu_mutate into '
    'a Vulkan host-visible (cached) buffer, copies to a device-local buffer in one submission + fence wait, either one '
    'vkCmdCopyBuffer per range (cmds) or all ranges as regions of one vkCmdCopyBuffer (regions). Ranges: merged '
    'written spans (spans) or runs of dirty 64 KiB blocks (blocks), built from the slot list (prep_ms). issue_ms: '
    'enqueueing the copies; copy_ms includes issue_ms and the wait. Times exclude the GPU integrate and any readback. ')


def rebar():
    # rebar: CPU phase built like hmab.exe (clang-cl); rebar-msvc: like hmab-msvc.exe (cl),
    # run on the blockfill grid too, so the compiler's share is measured in the same session.
    exe, exe_msvc = OUT / f'rebar{EXE}', OUT / f'rebar-msvc{EXE}'
    if not exe.is_file():
        sys.exit('no rebar binary (needs clang-cl); run diag.py build first')
    build, vulkan = rebar_info(exe)
    print(f'  cpu_phase_build: {build}', flush=True)
    for k, v in vulkan.items():
        print(f'  {k}: {v}', flush=True)
    extra = {'vulkan': vulkan, 'cpu_phase_build': build}
    rows = rows_of([exe, 'import'])
    for r in rows:
        print(f"  {r['test']:13} {r['call']:48} {r['result']:10} {r['detail']}", flush=True)
    write('rebar-import', rows, 'rebar import (step 3d-F path (a)): the Vulkan -> CUDA chain of variant F, one row per '
          'call; a failed call is a result. Per memory type (bar: the CPU-visible VRAM type, DEVICE_LOCAL|HOST_VISIBLE|'
          'HOST_COHERENT; vram-control: the largest DEVICE_LOCAL-only type): a 64 MiB buffer created exportable '
          '(OPAQUE_WIN32) and its memoryTypeBits, a dedicated exported allocation (with the change of CUDA free device '
          'memory), vkGetMemoryWin32HandleKHR, cudaImportExternalMemory (OpaqueWin32, dedicated), '
          'cudaExternalMemoryGetMappedBuffer; for a host-visible type the CPU writes all 64 MiB through the Vulkan '
          'mapping and a kernel checks every word, then a kernel writes and the CPU reads every word back '
          '(cpu_read_rate is that read); gpu_read_rate: a kernel reads 64 MiB through the imported pointer (best of 5). '
          'References: the same kernel on cudaMalloc VRAM and on zero-copy pinned RAM.', extra)
    rows = rows_of([exe, 'bw', '--header'])
    for r in rows:
        print(f"  {r['test']:8} {r['mem']:9} {r['workload']:14} {r['threads']:>2} thr  {float(r['mb']):8.3f} MB  "
              f"{float(r['ms_med']):10.4f} ms  {float(r['gbps']):7.2f} GB/s", flush=True)
    write('rebar', rows, 'rebar bw (step 3d): CPU access to CPU-visible VRAM (Vulkan DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT, '
          'mapped write-combined; mem=rebar) vs pinned and pageable host memory; medians. write/read/read_nt: 16-byte '
          'sequential stores/loads/MOVNTDQA split over threads (reads of rebar over 1 MB only); count: hmab_cpu_count; '
          f'mutate: one hmab_cpu_mutate round on a 32 MB state (mb = bytes written; cpu_phase.cpp built by {build}); '
          'upload: the merged spans of one round copied pinned -> VRAM (cudaMemcpyAsync each + sync); copy: 64 MB in one copy. '
          'gbps = mb * 2^20 / time.', extra)
    rows = rows_of([exe, 'blockfill', '--header'])
    print_blockfill(rows)
    write('rebar-blockfill', rows, BLOCKFILL_NOTE + f'cpu_phase.cpp built by {build} (as in hmab.exe).', extra)
    if exe_msvc.is_file():
        build_msvc, _ = rebar_info(exe_msvc)
        print(f'  rebar-msvc, cpu_phase_build: {build_msvc}', flush=True)
        rows = rows_of([exe_msvc, 'blockfill', '--header'])
        print_blockfill(rows)
        write('rebar-blockfill-msvc', rows, BLOCKFILL_NOTE + f'cpu_phase.cpp built by {build_msvc} (as in hmab-msvc.exe); '
              'the same grid as diag-rebar-blockfill, run right after it.', {**extra, 'cpu_phase_build': build_msvc})


def nvapi():
    exe = OUT / f'nvapi_probe{EXE}'
    if not exe.is_file():
        sys.exit('no nvapi_probe binary; run diag.py build first')
    rows = rows_of([exe])
    for r in rows:
        print(f"  {r['test']:17} {r['call']:42} {r['result']:28} {r['detail']}", flush=True)
    driver = next((r['detail'] for r in rows if r['call'] == 'NvAPI_SYS_GetDriverAndBranchVersion'), 'unknown')
    write('nvapi', rows, 'nvapi probe (step 3d-F): can CUDA import CPU-visible VRAM allocated through the NVAPI '
          'D3D12 extension on Windows 10? One row per call, in order: NvAPI_D3D12_QueryCpuVisibleVidmem; a 64 MiB '
          'upload heap (NvAPI_D3D12_CreateHeap2) and upload buffer (NvAPI_D3D12_CreateCommittedResource) with the '
          'CPU-visible VRAM hint, without and with D3D12_HEAP_FLAG_SHARED; for the shared ones CreateSharedHandle, '
          'cudaImportExternalMemory (D3D12 heap / resource), cudaExternalMemoryGetMappedBuffer, then CPU writes via Map '
          'checked by a CUDA kernel and kernel writes read back by the CPU (cpu_write_gpu_read / gpu_write_cpu_read). '
          'For the unshared NVAPI allocations: cudaHostRegister of their CPU mapping (Mapped, Mapped|IoMemory), '
          'cudaHostGetDevicePointer, the same two checks and the kernel read rate through that pointer. Placement: change '
          'of the process DXGI video memory usage, local (VRAM) vs non-local (system), and the CPU read rate of the mapped '
          'buffer (4 MiB). Controls: plain upload heaps (unshared, shared), CreateHeap2 with the hint off, a shared default '
          'heap imported into CUDA, D3D12 custom heaps in the GPU memory pool (L1) with CPU write-combine access; '
          'reference: kernel read rate of cudaMalloc VRAM and of zero-copy pinned RAM. A failed call is a result, not an error.',
          {'nvapi_driver': driver, 'nvapi_sdk': 'github.com/NVIDIA/nvapi 51e5aae (R620-Developer SDK), MIT'})


# Real hmab runs where scheduling could matter: long blocking waits (D, 1 dispatch),
# the largest CPU-phase gap (crossover dirty 0.5, readback 0) and ab C full.
SCHED_CASES = {
    'crossover C spans d0.5 rb0': ['--state-mb', '32', '--rounds', '8', '--span', '65536', '--dirty', '0.5', '--readback', '0',
                                   '--variant', 'dual', '--upload', 'spans', '--download', 'readback'],
    'ab C full': ['--state-mb', '64', '--rounds', '8', '--variant', 'dual', '--upload', 'full', '--download', 'full'],
    'dispatches D 1': ['--state-mb', '32', '--rounds', '4', '--dispatches', '1', '--variant', 'zerocopy'],
    'dispatches D 100': ['--state-mb', '32', '--rounds', '4', '--dispatches', '100', '--variant', 'zerocopy'],
}


def sched():
    """Default scheduling vs the process pinned to P-cores at HIGH priority (no code change:
    the affinity mask is inherited from this process, the priority class is a creation flag)."""
    if os.name != 'nt':
        sys.exit('sched is Windows-only')
    import ctypes
    p, e = core_classes()
    exe = OUT / f'cpu_bench-msvc{EXE}'
    pmask = 0
    for cpu in range(os.cpu_count() or 1):
        row = rows_of([exe, '--header', '--cpu', cpu, '--frames', '1', '--warmup', '0', '--dirty', '0', '--state-mb', '1'])[0]
        if row['eff_class'] == rows_of([exe, '--header', '--cpu', p, '--frames', '1', '--warmup', '0', '--dirty', '0', '--state-mb', '1'])[0]['eff_class']:
            pmask |= 1 << cpu
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    proc = k32.GetCurrentProcess()
    full, system = ctypes.c_size_t(), ctypes.c_size_t()
    k32.GetProcessAffinityMask(ctypes.c_void_p(proc), ctypes.byref(full), ctypes.byref(system))
    print(f'  P-core mask {pmask:#x}, default mask {full.value:#x}', flush=True)
    rows = []
    for mode in ('default', 'P-only+high'):
        mask = pmask if mode != 'default' else full.value
        if not k32.SetProcessAffinityMask(ctypes.c_void_p(proc), ctypes.c_size_t(mask)):
            sys.exit('SetProcessAffinityMask failed')
        flags = subprocess.HIGH_PRIORITY_CLASS if mode != 'default' else 0
        for name, args in SCHED_CASES.items():
            out = subprocess.run([str(hmab.BIN), '--csv', '--csv-header', '--frames', '30', '--warmup', '5', *args],
                                 capture_output=True, text=True, creationflags=flags)
            if out.returncode:
                sys.exit(out.stderr)
            r = list(csv.DictReader(io.StringIO(out.stdout)))[0]
            rows.append({'case': name, 'mode': mode, **r})
            print(f"  {name:28} {mode:12} frame {float(r['frame_ms_med']):8.2f} ms  cpu {float(r['cpu_ms']):7.2f}  "
                  f"wait {float(r['wait_ms']):8.2f}  {r['checksum']}", flush=True)
    k32.SetProcessAffinityMask(ctypes.c_void_p(proc), full)
    write('sched', rows, 'hmab.exe, 30+5 frames: default scheduling vs process affinity limited to P-cores '
          '(EfficiencyClass max) with HIGH_PRIORITY_CLASS. Windows 10, Balanced power plan.')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    steps = {'build': [build], 'cpu': [cpu], 'mem': [mem], 'gpu': [gpu], 'pattern': [pattern], 'sched': [sched],
             'rebar': [rebar], 'nvapi': [nvapi], 'all': [build, cpu, mem, gpu, pattern, sched, rebar, nvapi]}
    if cmd not in steps:
        sys.exit(__doc__)
    for step in steps[cmd]:
        print(f'== {step.__name__}', flush=True)
        step()
