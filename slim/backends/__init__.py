"""Quantization backends for model compression."""

from .gguf import GGUFRunner
from .base import QuantizationBackend, CompressionResult
