"""Measurement metadata for metal-lab results (standard library only).

Every result CSV gets a JSON next to it with the environment that produced it:
public release numbers only, never device identifiers (AGENTS.md section 4).
"""
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent


def run(cmd):
    out = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"{' '.join(map(str, cmd))} failed:\n{out.stderr}")
    return out.stdout


def tool(cmd):
    return run(cmd).strip().splitlines()[0]


def power():
    """Power source and Low Power Mode; Apple Silicon may clock differently on battery."""
    batt = run(["pmset", "-g", "batt"]).splitlines()
    source = batt[0].split("'")[1] if "'" in batt[0] else batt[0]
    charge = next((w.rstrip(";") for line in batt[1:] for w in line.split() if w.endswith("%;")), "")
    low = next((line.split()[1] for line in run(["pmset", "-g"]).splitlines() if line.split()[:1] == ["lowpowermode"]), "?")
    return {"source": source, "charge": charge, "lowpowermode": low}


def power_label(pw):
    return f"{'ac' if pw['source'].startswith('AC') else 'battery'}{'-lowpower' if pw['lowpowermode'] == '1' else ''}"


def write(path, preset, pw, binaries, sources, **fields):
    """Write <path>.json: environment, power, hashes of the binaries and sources, extra fields."""
    def digest(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "preset": preset,
        **fields,
        "power": pw,
        "platform": f"macOS {platform.mac_ver()[0]} ({tool(['sw_vers', '-buildVersion'])})",
        "chip": tool(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cores": f"{tool(['sysctl', '-n', 'hw.perflevel0.physicalcpu'])} performance + "
                 f"{tool(['sysctl', '-n', 'hw.perflevel1.physicalcpu'])} efficiency",
        "xcode": " ".join(run(["xcodebuild", "-version"]).split()),
        "compiler": tool(["clang++", "--version"]),
        "metal_compiler": tool(["xcrun", "-sdk", "macosx", "metal", "--version"]),
        "python": platform.python_version(),
        "binaries_sha256": {Path(p).name: digest(p) for p in binaries if Path(p).is_file()},
        "sources_sha256": {Path(p).name: digest(p) for p in sources},
    }
    with Path(path).with_suffix(".json").open("w", newline="\n") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
