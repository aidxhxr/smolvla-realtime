"""What machine a measurement ran on, and whether anything else was using the GPU at the time."""

from __future__ import annotations

import platform
import subprocess

import torch


def _smi(query: str, kind: str = "gpu") -> list[list[str]]:
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"{flag}={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def gpu_snapshot() -> dict:
    """Utilisation and memory of GPU 0, and the other processes holding memory on it."""
    gpu = _smi("utilization.gpu,memory.used,memory.total,clocks.sm,temperature.gpu,power.draw")
    apps = _smi("pid,process_name,used_memory", kind="apps")
    snap = {}
    if gpu:
        util, used, total, sm, temp, power = gpu[0]
        snap = {"util_pct": util, "mem_used_mib": used, "mem_total_mib": total}
        snap |= {"sm_mhz": sm, "temp_c": temp, "power_w": power}
    # keep the executable and its parent folder, not the full path (home directories are private)
    snap["processes"] = [{"pid": a[0], "name": "/".join(a[1].split("/")[-3:]), "mem_mib": a[2]} for a in apps]
    return snap


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        drv = _smi("driver_version")
        env["driver"] = drv[0][0] if drv else None
    try:
        import lerobot
        import transformers

        env["lerobot"] = getattr(lerobot, "__version__", None)
        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    return env


def gpu_slug(name: str | None = None) -> str:
    name = name or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    name = name.lower().replace("nvidia", "").replace("geforce", "").replace("blackwell", "")
    name = name.replace("server edition", "").replace("workstation edition", "")
    return "-".join(name.split())
