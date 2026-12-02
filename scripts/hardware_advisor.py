#!/usr/bin/env python3
"""Zero-dependency cross-platform hardware inspector & recommender for Gemma 4 + CellGemma.

Run directly with standard Python 3.10+ BEFORE installing any heavy ML packages:
    python scripts/hardware_advisor.py
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


def _ram_gb() -> float:
    sys_name = platform.system()
    if sys_name == "Linux" and Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / (1024 * 1024), 1)
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return round(int(out) / (1024**3), 1)
        except Exception:
            pass
    if sys_name == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 1)
        except Exception:
            pass
    return 0.0


def _nvidia_gpus() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        res = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                res.append({"name": parts[0], "vram_gb": round(float(parts[1]) / 1024.0, 1)})
        return res
    except Exception:
        return []


def main() -> int:
    os_name = platform.system()
    arch = platform.machine()
    ram = _ram_gb()
    disk_free = round(shutil.disk_usage(".").free / (1024**3), 1)
    gpus = _nvidia_gpus()
    apple_silicon = os_name == "Darwin" and arch.lower() in ("arm64", "aarch64")
    max_vram = max((g["vram_gb"] for g in gpus), default=0.0)

    if max_vram >= 16.0:
        tier = "TIER_S_CUDA_BF16"
        cg_backend = "transformers"
        cg_extra = "torch"
        cg_model = "google/cellgemma-e4b"
        gemma4 = "Gemma 4 E4B (GPU DX12/Vulkan)"
    elif apple_silicon and ram >= 32.0:
        tier = "TIER_S_APPLE_MLX8"
        cg_backend = "mlx"
        cg_extra = "mlx"
        cg_model = "pratikgx/cellgemma-e4b-MLX-8bit"
        gemma4 = "Gemma 4 E4B (Metal GPU)"
    elif max_vram >= 7.5:
        tier = "TIER_A_CUDA_4BIT"
        cg_backend = "transformers-4bit"
        cg_extra = "cuda-quant"
        cg_model = "google/cellgemma-e4b"
        gemma4 = "Gemma 4 E2B vagy E4B (GPU DX12/Vulkan)"
    elif apple_silicon and ram >= 16.0:
        tier = "TIER_A_APPLE_MLX4"
        cg_backend = "mlx"
        cg_extra = "mlx"
        cg_model = "pratikgx/cellgemma-e4b-MLX-4bit"
        gemma4 = "Gemma 4 E2B vagy E4B (Metal GPU)"
    elif ram >= 14.0:
        tier = "TIER_B_CPU_GGUF"
        cg_backend = "openai"
        cg_extra = ""
        cg_model = "Omega-Factory/CellGemma-E4B-Turbo-GGUF"
        gemma4 = "Gemma 4 E2B (DX12/Vulkan GPU vagy CPU / Intel NPU)"
    else:
        tier = "TIER_C_MINIMAL"
        cg_backend = "mock"
        cg_extra = ""
        cg_model = "Omega-Factory/CellGemma-E4B-Turbo-GGUF"
        gemma4 = "Gemma 4 E2B (CPU)"

    report = {
        "os": os_name,
        "arch": arch,
        "cpu_cores": os.cpu_count() or 1,
        "ram_total_gb": ram,
        "disk_free_gb": disk_free,
        "nvidia_gpus": gpus,
        "apple_silicon": apple_silicon,
        "recommended_tier": tier,
        "cellgemma_backend": cg_backend,
        "cellgemma_pip_extra": cg_extra,
        "cellgemma_model": cg_model,
        "gemma4_recommendation": gemma4,
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
