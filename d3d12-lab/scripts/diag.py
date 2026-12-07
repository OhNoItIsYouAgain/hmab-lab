"""d3d12-lab diagnostics (README.md): the CopyBufferRegion cost test of findings_0712_1515.

  diag.py info       adapter, driver, queue features              -> stdout
  diag.py d3d12copy  cost of one CopyBufferRegion against a gather dispatch
                                                                    -> results/diag-d3d12copy-<stamp>.csv + .json
Run through build.ps1 (make diag LAB=d3d12-lab), which builds the binary and sets D3D12COPY_BIN.
"""
import csv
import datetime
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
RESULTS = ROOT / 'results'
BIN = Path(os.environ.get('D3D12COPY_BIN', ROOT / 'build' / 'd3d12copy.exe'))
SOURCES = [ROOT / 'diag' / 'd3d12copy.cpp', REPO / 'cuda-lab' / 'src' / 'cpu_phase.cpp',
           REPO / 'cuda-lab' / 'src' / 'cpu_phase.h', REPO / 'common' / 'hmab_spec.h',
           REPO / 'common' / 'hmab_ranges.h', REPO / 'common' / 'hmab_pool.h']
NOTE = ('d3d12copy: cost of one ID3D12GraphicsCommandList::CopyBufferRegion. Ranges of the rebar blockfill grid, '
        'spans paths (findings_0412_1100 Q3): 32 MB state, spans 256 B / 4 KiB, fills 0.01-0.9, slots of '
        'hmab_cpu_mutate(frame 0, round 0, 1 thread) merged into runs; copyq-blocks: runs of dirty 64 KiB blocks. '
        'Source UPLOAD heap (system RAM), destination DEFAULT heap (VRAM). copyq-*: one CopyBufferRegion per range on a '
        'COPY queue; direct-spans: the same on a DIRECT queue; gather-spans: one compute dispatch, 4 KiB items, one '
        '64-thread group per item, item list written into an UPLOAD buffer during the recording. record_ms: recording '
        'only; issue_ms: allocator reset to ExecuteCommandLists + Signal; copy_ms: to fence completion; gpu_ms: '
        'timestamps around the copies in the list. Medians of 7 runs after 1 checked warmup (every range compared). '
        'copyq-regions / direct-regions: every range in one ID3D12GraphicsCommandList12::CopyBufferRegions call '
        '(Agility SDK, build with HMAB_AGILITY_SDK), the region arrays filled inside record_ms; run only when '
        'd3d12.async_commands is NATIVE.')


def command(args):
    if not shutil.which(args[0]):
        return None
    p = subprocess.run(args, capture_output=True, text=True)
    return (p.stdout + p.stderr).strip()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def info():
    out = subprocess.run([str(BIN), 'info'], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f'd3d12copy info failed: {out.stderr.strip()}')
    return dict(line.split('=', 1) for line in out.stdout.splitlines() if '=' in line)


def cpu_name():
    if os.name == 'nt':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return platform.processor()


def d3d12copy():
    meta_info = info()
    for k, v in meta_info.items():
        print(f'  {k}: {v}', flush=True)
    out = subprocess.run([str(BIN), 'grid', '--header'], stdout=subprocess.PIPE, text=True)
    if out.returncode:
        sys.exit(f'd3d12copy grid failed (exit {out.returncode})')
    rows = list(csv.DictReader(io.StringIO(out.stdout)))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f'diag-d3d12copy-{time.strftime("%Y%m%d-%H%M%S")}.csv'
    with path.open('w', newline='\n') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    data = {
        'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'preset': 'diag-d3d12copy', 'note': NOTE,
        'platform': platform.platform(), 'cpu': cpu_name(), 'python': platform.python_version(),
        'gpu': command(['nvidia-smi', '--query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current,memory.total',
                        '--format=csv']),
        'd3d12': meta_info,
        'cpu_phase_build': meta_info.get('cpu_phase_build'),
        'binary_sha256': digest(BIN),
        'sources_sha256': {f.name: digest(f) for f in SOURCES},
    }
    with path.with_suffix('.json').open('w', newline='\n') as f:
        f.write(json.dumps(data, indent=2) + '\n')
    print(f'  -> {path.relative_to(REPO)}', flush=True)


if __name__ == '__main__':
    step = sys.argv[1] if len(sys.argv) > 1 else 'd3d12copy'
    if step == 'info':
        for k, v in info().items():
            print(f'{k}: {v}')
    elif step == 'd3d12copy':
        d3d12copy()
    else:
        sys.exit(__doc__)
