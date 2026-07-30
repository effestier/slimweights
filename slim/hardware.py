"""
Hardware Detector -- Detects system specs and recommends optimal compression settings.
"""

import os
import platform
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class HardwareSpecs:
    total_ram_gb: float = 0
    available_ram_gb: float = 0
    vram_gb: float = 0
    has_cuda: bool = False
    has_rocm: bool = False
    has_metal: bool = False
    has_mps: bool = False
    cpu_cores: int = 0
    cpu_threads: int = 0
    is_apple_silicon: bool = False
    os_type: str = ""

    @property
    def inference_backend(self) -> str:
        if self.has_cuda:
            return "cuda"
        if self.has_rocm:
            return "rocm"
        if self.has_mps:
            return "mps"
        if self.is_apple_silicon:
            return "metal"
        return "cpu"

    @property
    def max_model_size_gb(self) -> float:
        """Maximum model size that can fit in memory (80% of available)."""
        if self.inference_backend != "cpu" and self.vram_gb > 0:
            return self.vram_gb * 0.85
        return self.total_ram_gb * 0.6

    @property
    def recommended_quantization(self) -> str:
        """Recommend best quantization based on hardware."""
        max_gb = self.max_model_size_gb

        if max_gb >= 48:
            return "Q8_0"  # 8-bit, almost no quality loss
        if max_gb >= 24:
            return "Q6_K"  # 6-bit, very minor loss
        if max_gb >= 16:
            return "Q5_K_M"  # 5-bit, good balance
        if max_gb >= 10:
            return "Q4_K_M"  # 4-bit, recommended for most
        if max_gb >= 6:
            return "Q3_K_M"  # 3-bit, noticeable but usable
        if max_gb >= 4:
            return "Q2_K"  # 2-bit, significant loss but runs
        return "IQ2_XXS"  # Extreme compression, runs on anything

    def quantization_tier(self) -> Dict[str, str]:
        """Map quantization levels to hardware tiers."""
        return {
            "ultra-low": "IQ1_S,IQ2_XXS,IQ2_XS",
            "low": "Q2_K,Q2_K_S",
            "medium": "Q3_K_M,Q3_K_L,Q4_0",
            "balanced": "Q4_K_M,Q4_K_S,Q5_0",
            "high": "Q5_K_M,Q5_K_S,Q6_K",
            "ultra": "Q8_0,F16",
        }


def detect() -> HardwareSpecs:
    """Detect current hardware specs."""
    specs = HardwareSpecs()
    specs.os_type = platform.system()

    # RAM detection
    try:
        if specs.os_type == "Linux":
            import psutil
            specs.total_ram_gb = psutil.virtual_memory().total / (1024**3)
            specs.available_ram_gb = psutil.virtual_memory().available / (1024**3)
            specs.cpu_cores = psutil.cpu_count(logical=False) or os.cpu_count() or 4
            specs.cpu_threads = psutil.cpu_count(logical=True) or os.cpu_count() or 8
        elif specs.os_type == "Windows":
            result = subprocess.run(
                ["wmic", "memorychip", "get", "capacity"],
                capture_output=True, text=True, timeout=5
            )
            lines = result.stdout.strip().split("\n")[1:]
            if lines:
                total_bytes = sum(int(line.strip()) for line in lines if line.strip().isdigit())
                specs.total_ram_gb = total_bytes / (1024**3)
            specs.available_ram_gb = specs.total_ram_gb * 0.5  # rough estimate
            specs.cpu_cores = os.cpu_count() or 4
            specs.cpu_threads = specs.cpu_cores * 2
        else:
            # macOS
            result = subprocess.run(
                ["sysctl", "hw.memsize"], capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                specs.total_ram_gb = int(result.stdout.split()[-1]) / (1024**3)
            specs.available_ram_gb = specs.total_ram_gb * 0.5
            import multiprocessing
            specs.cpu_cores = multiprocessing.cpu_count() // 2 or 4
            specs.cpu_threads = multiprocessing.cpu_count() or 8
    except Exception:
        specs.total_ram_gb = 8.0
        specs.available_ram_gb = 4.0
        specs.cpu_cores = 4
        specs.cpu_threads = 8

    # Apple Silicon
    if specs.os_type == "Darwin":
        try:
            result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                   capture_output=True, text=True, timeout=5)
            specs.is_apple_silicon = "Apple" in result.stdout
        except Exception:
            specs.is_apple_silicon = platform.machine() == "arm64"

    # CUDA detection
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            specs.has_cuda = True
            lines = [l for l in result.stdout.strip().split("\n") if l]
            if lines:
                specs.vram_gb = sum(int(l.strip()) for l in lines if l.strip().isdigit()) / 1024
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # ROCm detection
    try:
        result = subprocess.run(["rocm-smi"], capture_output=True, text=True, timeout=3)
        specs.has_rocm = result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # MPS (Apple GPU)
    if specs.is_apple_silicon:
        try:
            import torch
            specs.has_mps = torch.backends.mps.is_available()
            if specs.has_mps:
                # Apple Silicon unified memory -- use RAM as VRAM
                specs.vram_gb = specs.total_ram_gb * 0.5
        except ImportError:
            pass

    # Fallback VRAM for CUDA
    if specs.has_cuda and specs.vram_gb == 0:
        try:
            import torch
            specs.vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        except (ImportError, RuntimeError):
            specs.vram_gb = 8.0  # educated guess

    return specs


def print_specs(specs: HardwareSpecs):
    """Print hardware specs in a readable format."""
    from rich.table import Table
    from rich.console import Console
    console = Console()

    table = Table(title="Hardware Detection", style="cyan")
    table.add_column("Component", style="green")
    table.add_column("Value", style="yellow")

    table.add_row("OS", specs.os_type)
    table.add_row("CPU Cores/Threads", f"{specs.cpu_cores}/{specs.cpu_threads}")
    table.add_row("Total RAM", f"{specs.total_ram_gb:.1f} GB")
    table.add_row("Available RAM", f"{specs.available_ram_gb:.1f} GB")
    table.add_row("VRAM", f"{specs.vram_gb:.1f} GB" if specs.vram_gb > 0 else "N/A")
    table.add_row("Inference Backend", specs.inference_backend)
    table.add_row("Apple Silicon", "Yes" if specs.is_apple_silicon else "No")
    table.add_row("CUDA", "Yes" if specs.has_cuda else "No")
    table.add_row("ROCm", "Yes" if specs.has_rocm else "No")
    table.add_row("MPS", "Yes" if specs.has_mps else "No")
    table.add_row("Max Model Size", f"{specs.max_model_size_gb:.1f} GB")
    table.add_row("Recommended Quant", specs.recommended_quantization)

    console.print(table)
