"""Real hardware telemetry (GPU, VRAM, RAM, Disk) for Nexus Video Studio.

Never fabricates GPU metrics when CUDA is unavailable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import psutil

GIB = 1024 ** 3


@dataclass(frozen=True)
class HardwareSnapshot:
    """Measured host hardware snapshot."""

    gpu_name: Optional[str]
    vram_used_gib: Optional[float]
    vram_total_gib: Optional[float]
    ram_used_gib: float
    ram_total_gib: float
    ram_available_gib: float
    disk_free_gib: float
    cpu_count: int
    tier: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probe_nvidia_smi() -> tuple[Optional[str], Optional[float], Optional[float]]:
    if shutil.which("nvidia-smi") is None:
        return None, None, None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None, None, None
    if not out:
        return None, None, None
    first = out.splitlines()[0].split(",")
    if len(first) < 3:
        return None, None, None
    name = first[0].strip()
    try:
        used_mib = float(first[1].strip())
        total_mib = float(first[2].strip())
    except ValueError:
        return name or None, None, None
    return name or None, round(used_mib / 1024.0, 2), round(total_mib / 1024.0, 2)


def _classify_tier(vram_total_gib: Optional[float]) -> str:
    if vram_total_gib is None:
        return "cpu"
    if vram_total_gib >= 70.0:
        return "a100_80gb"
    if vram_total_gib >= 35.0:
        return "a100_40gb"
    if vram_total_gib >= 20.0:
        return "l4_24gb"
    return "consumer_gpu"


def detect_hardware(disk_path: Optional[Path] = None) -> HardwareSnapshot:
    """Measure real GPU, RAM, and disk availability."""
    gpu_name, vram_used, vram_total = _probe_nvidia_smi()
    vm = psutil.virtual_memory()
    target = disk_path if (disk_path is not None and disk_path.exists()) else Path.cwd()
    try:
        disk_free = round(shutil.disk_usage(target).free / GIB, 2)
    except OSError:
        disk_free = 0.0

    return HardwareSnapshot(
        gpu_name=gpu_name,
        vram_used_gib=vram_used,
        vram_total_gib=vram_total,
        ram_used_gib=round((vm.total - vm.available) / GIB, 2),
        ram_total_gib=round(vm.total / GIB, 2),
        ram_available_gib=round(vm.available / GIB, 2),
        disk_free_gib=disk_free,
        cpu_count=os.cpu_count() or 4,
        tier=_classify_tier(vram_total),
    )
