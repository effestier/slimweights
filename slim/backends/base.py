"""
Base interface for all quantization backends.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CompressionResult:
    """Result of a compression operation."""
    model_name: str
    original_size_gb: float
    compressed_size_gb: float
    quantization: str
    format: str
    size_reduction_pct: float = 0.0
    output_path: str = ""
    success: bool = False
    error: str = ""
    metadata: Dict = field(default_factory=dict)

    @property
    def savings_gb(self) -> float:
        return self.original_size_gb - self.compressed_size_gb


QUANT_LEVELS = {
    # GGUF quantization types sorted by quality (highest to lowest)
    "F16":       {"quality": 1.00, "size_mult": 2.0,  "desc": "16-bit float, no compression"},
    "Q8_0":      {"quality": 0.995,"size_mult": 1.0,  "desc": "8-bit, near-lossless"},
    "Q6_K":      {"quality": 0.985,"size_mult": 0.75, "desc": "6-bit, very minor quality loss"},
    "Q5_K_M":    {"quality": 0.975,"size_mult": 0.65, "desc": "5-bit medium, good balance"},
    "Q5_K_S":    {"quality": 0.970,"size_mult": 0.62, "desc": "5-bit small, slightly less quality"},
    "Q5_0":      {"quality": 0.968,"size_mult": 0.61, "desc": "5-bit, legacy format"},
    "Q4_K_M":    {"quality": 0.960,"size_mult": 0.54, "desc": "4-bit medium, recommended"},
    "Q4_K_S":    {"quality": 0.955,"size_mult": 0.52, "desc": "4-bit small"},
    "Q4_0":      {"quality": 0.950,"size_mult": 0.50, "desc": "4-bit, legacy format"},
    "Q3_K_L":    {"quality": 0.930,"size_mult": 0.46, "desc": "3-bit large"},
    "Q3_K_M":    {"quality": 0.920,"size_mult": 0.44, "desc": "3-bit medium"},
    "Q3_K_S":    {"quality": 0.905,"size_mult": 0.41, "desc": "3-bit small"},
    "Q2_K":      {"quality": 0.870,"size_mult": 0.36, "desc": "2-bit, noticeable loss"},
    "Q2_K_S":    {"quality": 0.860,"size_mult": 0.34, "desc": "2-bit small"},
    "IQ4_XS":    {"quality": 0.940,"size_mult": 0.48, "desc": "4-bit importance matrix"},
    "IQ3_XXS":   {"quality": 0.890,"size_mult": 0.40, "desc": "3-bit extreme"},
    "IQ2_XXS":   {"quality": 0.830,"size_mult": 0.31, "desc": "2-bit extreme"},
    "IQ2_XS":    {"quality": 0.840,"size_mult": 0.32, "desc": "2-bit extra small"},
    "IQ1_S":     {"quality": 0.750,"size_mult": 0.25, "desc": "1-bit, extreme compression"},
}


def get_quant_info(quant: str) -> Dict:
    """Get info about a quantization level."""
    return QUANT_LEVELS.get(quant, {"quality": 0.0, "size_mult": 1.0, "desc": "Unknown"})


def estimate_size(model_size_gb: float, quant: str) -> float:
    """Estimate compressed model size for a quantization level."""
    info = get_quant_info(quant)
    # F16 is ~16 bits per weight. Q4_K_M is ~4.5 bits per weight
    # So compression ratio ~ quant_bits / 16
    return model_size_gb * info["size_mult"] / 2.0  # relative to F16


def estimate_quality(quant: str) -> float:
    """Estimate retained quality (0-1) for a quantization level."""
    return get_quant_info(quant)["quality"]


class QuantizationBackend(ABC):
    """Abstract base for quantization backends."""

    name: str = ""
    supported_quants: List[str] = []

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is available on the system."""
        ...

    @abstractmethod
    async def quantize(
        self,
        model_path: str,
        output_path: str,
        quant_type: str,
        **kwargs,
    ) -> CompressionResult:
        """Quantize a model."""
        ...
