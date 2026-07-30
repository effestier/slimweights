"""
GGUF Quantization Backend -- Uses llama.cpp for model compression.
Supports all GGUF quantization types from Q2_K to Q8_0.
"""

import os
import json
import shutil
import asyncio
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from .base import QuantizationBackend, CompressionResult


# llama.cpp supports these GGUF quant types
GGUF_QUANTS = [
    "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0",
    "Q4_K_M", "Q4_K_S", "Q4_0",
    "Q3_K_L", "Q3_K_M", "Q3_K_S",
    "Q2_K", "Q2_K_S",
    "IQ4_XS", "IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ1_S",
]

# Size multipliers relative to FP16 (approximate)
GGUF_SIZES = {
    "Q8_0": 0.50, "Q6_K": 0.38, "Q5_K_M": 0.33, "Q5_K_S": 0.31,
    "Q5_0": 0.30, "Q4_K_M": 0.27, "Q4_K_S": 0.26, "Q4_0": 0.25,
    "Q3_K_L": 0.23, "Q3_K_M": 0.22, "Q3_K_S": 0.20,
    "Q2_K": 0.18, "Q2_K_S": 0.17,
    "IQ4_XS": 0.24, "IQ3_XXS": 0.20, "IQ2_XXS": 0.16,
    "IQ2_XS": 0.16, "IQ1_S": 0.13,
}


class GGUFRunner(QuantizationBackend):
    """
    GGUF quantizer using llama.cpp.
    Requires llama.cpp compiled with `quantize` tool available.
    """

    name = "gguf"
    supported_quants = GGUF_QUANTS

    def __init__(self, llama_cpp_path: Optional[str] = None):
        self.llama_cpp_path = llama_cpp_path or os.getenv("LLAMA_CPP_PATH", "")

    def _find_quantize_binary(self) -> Optional[str]:
        """Find the llama.cpp quantize binary."""
        candidates = [
            self.llama_cpp_path + "/quantize",
            self.llama_cpp_path + "/quantize.exe",
            shutil.which("quantize"),
            shutil.which("llama-quantize"),
        ]
        for c in candidates:
            if c and Path(c).exists():
                return str(c)
        return None

    def is_available(self) -> bool:
        return self._find_quantize_binary() is not None

    async def quantize(
        self,
        model_path: str,
        output_path: str,
        quant_type: str = "Q4_K_M",
        **kwargs,
    ) -> CompressionResult:
        """Quantize a GGUF model using llama.cpp."""
        quantize_bin = self._find_quantize_binary()
        if not quantize_bin:
            return CompressionResult(
                model_name=Path(model_path).stem,
                original_size_gb=0,
                compressed_size_gb=0,
                quantization=quant_type,
                format="gguf",
                success=False,
                error="llama.cpp quantize tool not found. Install llama.cpp first.",
            )

        if quant_type not in self.supported_quants:
            return CompressionResult(
                model_name=Path(model_path).stem,
                original_size_gb=0,
                compressed_size_gb=0,
                quantization=quant_type,
                format="gguf",
                success=False,
                error=f"Unsupported quant type: {quant_type}. Supported: {self.supported_quants}",
            )

        model_path_obj = Path(model_path)
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)

        # Get original size
        original_size = model_path_obj.stat().st_size / (1024**3)

        try:
            cmd = [quantize_bin, str(model_path_obj), str(output_path_obj), quant_type]

            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()

            if process.returncode != 0:
                return CompressionResult(
                    model_name=model_path_obj.stem,
                    original_size_gb=original_size,
                    compressed_size_gb=0,
                    quantization=quant_type,
                    format="gguf",
                    success=False,
                    error=f"Quantization failed: {stderr.decode()[:500]}",
                )

            # Get compressed size
            if output_path_obj.exists():
                compressed_size = output_path_obj.stat().st_size / (1024**3)
            else:
                compressed_size = 0

            return CompressionResult(
                model_name=model_path_obj.stem,
                original_size_gb=round(original_size, 3),
                compressed_size_gb=round(compressed_size, 3),
                quantization=quant_type,
                format="gguf",
                size_reduction_pct=round((1 - compressed_size / original_size) * 100, 1),
                output_path=str(output_path_obj),
                success=True,
            )

        except Exception as e:
            return CompressionResult(
                model_name=model_path_obj.stem,
                original_size_gb=original_size,
                compressed_size_gb=0,
                quantization=quant_type,
                format="gguf",
                success=False,
                error=str(e),
            )

    def estimate_size(self, model_size_gb: float, quant_type: str) -> float:
        """Estimate compressed size for a given GGUF quant."""
        mult = GGUF_SIZES.get(quant_type, 0.27)
        return round(model_size_gb * mult, 2)

    @staticmethod
    def recommended_for_hardware(total_ram_gb: float, vram_gb: float = 0) -> str:
        """Recommend quantization based on available memory."""
        usable = vram_gb if vram_gb > 4 else total_ram_gb * 0.6

        if usable >= 48: return "Q8_0"
        if usable >= 32: return "Q6_K"
        if usable >= 20: return "Q5_K_M"
        if usable >= 12: return "Q4_K_M"
        if usable >= 8:  return "Q3_K_M"
        if usable >= 6:  return "Q2_K"
        return "IQ2_XXS"
