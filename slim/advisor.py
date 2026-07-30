"""
Smart Advisor -- Analyzes hardware and model to recommend optimal compression.
"""

from typing import Dict, List, Optional, Tuple
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from .hardware import HardwareSpecs, detect
from .backends.base import QUANT_LEVELS, estimate_size, estimate_quality
from .downloader import MODEL_RECOMMENDATIONS, MODEL_SIZES

console = Console()


class CompressionAdvisor:
    """
    Analyzes your hardware + target model and suggests the best
    compression settings for your specific setup.
    """

    def __init__(self, hardware: Optional[HardwareSpecs] = None):
        self.hardware = hardware or detect()

    def analyze(self, model_name: str, model_size_gb: Optional[float] = None) -> Dict:
        """Get complete analysis for a model on current hardware."""
        model_info = MODEL_RECOMMENDATIONS.get(model_name, {})

        if not model_info and model_size_gb is None:
            # Try to guess from name
            for key, info in MODEL_SIZES.items():
                if key in model_name.lower():
                    model_size_gb = info["fp16_gb"]
                    break

        if model_size_gb is None:
            model_size_gb = model_info.get("size_gb_fp16", 7.0)

        usable_ram = self.hardware.max_model_size_gb
        hw_quant = self.hardware.recommended_quantization

        # Find best compatible quantization
        recommendations = []
        for qname, qinfo in sorted(QUANT_LEVELS.items(),
                                   key=lambda x: x[1]["quality"], reverse=True):
            est = estimate_size(model_size_gb, qname)
            if est <= usable_ram * 0.85:
                recommendations.append({
                    "quant": qname,
                    "size_gb": round(est, 1),
                    "quality": qinfo["quality"],
                    "desc": qinfo["desc"],
                })

        best = recommendations[0] if recommendations else None
        max_compression = recommendations[-1] if len(recommendations) > 1 else None

        # Default recommendation
        default_quant = model_info.get("default_quant", "Q4_K_M")
        default_size = estimate_size(model_size_gb, default_quant)
        can_run_default = default_size <= usable_ram

        return {
            "model_name": model_name,
            "model_size_fp16_gb": round(model_size_gb, 1),
            "usable_ram_gb": round(usable_ram, 1),
            "backend": self.hardware.inference_backend,
            "can_run_default": can_run_default,
            "default_quant": default_quant,
            "default_size_gb": round(default_size, 1),
            "best_quality": best,
            "max_compression": max_compression,
            "all_options": recommendations,
            "hardware": {
                "ram_gb": round(self.hardware.total_ram_gb, 1),
                "vram_gb": round(self.hardware.vram_gb, 1),
                "cpu_cores": self.hardware.cpu_cores,
                "has_cuda": self.hardware.has_cuda,
            },
        }

    def print_analysis(self, model_name: str, model_size_gb: Optional[float] = None):
        """Print a comprehensive analysis report."""
        analysis = self.analyze(model_name, model_size_gb)

        if not analysis["all_options"]:
            console.print(
                Panel(
                    f"[red][FAIL] This model ({analysis['model_size_fp16_gb']}GB FP16) is too large "
                    f"for your system ({analysis['usable_ram_gb']}GB usable).[/red]\n\n"
                    f"Try a smaller model (e.g., 7B instead of 70B) or upgrade your RAM/VRAM.",
                    box=box.ROUNDED,
                )
            )
            return

        console.print(Panel(
            f"[bold cyan]SlimWeights Analysis[/bold cyan]\n"
            f"[green]{model_name}[/green] on {self.hardware.os_type} ({self.hardware.inference_backend})",
            box=box.ROUNDED
        ))

        # Hardware Summary
        hw_table = Table(box=box.SIMPLE, show_header=False)
        hw_table.add_column("Component", style="cyan")
        hw_table.add_column("Value", style="yellow")
        hw_table.add_row("RAM", f"{self.hardware.total_ram_gb:.0f} GB")
        hw_table.add_row("VRAM", f"{self.hardware.vram_gb:.0f} GB" if self.hardware.vram_gb else "N/A")
        hw_table.add_row("Usable for Model", f"{analysis['usable_ram_gb']:.0f} GB")
        hw_table.add_row("Model Size (FP16)", f"{analysis['model_size_fp16_gb']} GB")
        hw_table.add_row("GPU", "Yes" if self.hardware.has_cuda else "No")
        hw_table.add_row("Recommended Quant", self.hardware.recommended_quantization)
        console.print(hw_table)

        # Best recommendation
        best = analysis["best_quality"]
        console.print(Panel(
            f"[bold green]Best Choice: {best['quant']}[/bold green]\n"
            f"  Size: {best['size_gb']} GB -> {best['desc']}\n"
            f"  Quality retained: {best['quality']*100:.1f}%",
            title="Recommendation", box=box.ROUNDED
        ))

        # All options table
        table = Table(title="All Compatible Quantization Levels", box=box.ROUNDED)
        table.add_column("Quant", style="green")
        table.add_column("Size", justify="right")
        table.add_column("Quality", justify="right")
        table.add_column("Description", style="dim")
        table.add_column("Saving vs FP16", justify="right")

        for opt in analysis["all_options"]:
            saving = (
                1 - (opt["size_gb"] / analysis["model_size_fp16_gb"])
            ) * 100
            quality_bar = "#" * int(opt["quality"] * 20) + "." * (20 - int(opt["quality"] * 20))
            table.add_row(
                f"[bold]{opt['quant']}[/bold]",
                f"{opt['size_gb']} GB",
                f"{quality_bar} {opt['quality']*100:.0f}%",
                opt["desc"],
                f"{saving:.0f}% smaller",
            )

        console.print(table)

        # Speed estimate
        console.print(Panel(
            f"[bold cyan]Performance Estimate[/bold cyan]\n"
            f"  Inference: ~{self._estimate_tokens_per_sec(analysis)} tokens/sec\n"
            f"  Backend: {self.hardware.inference_backend}\n"
            f"  CPU Threads: {self.hardware.cpu_threads}",
            box=box.ROUNDED,
        ))

        # Sample command
        best_quant = best["quant"]
        console.print(Panel(
            f"[bold]Quick Start Command:[/bold]\n"
            f"  slim quantize {model_name} --quant {best_quant}\n\n"
            f"[dim]This will create a ~{best['size_gb']}GB model "
            f"that runs on {self.hardware.inference_backend}.[/dim]",
            box=box.ROUNDED,
        ))

    def _estimate_tokens_per_sec(self, analysis: Dict) -> int:
        """Rough tokens/sec estimate based on hardware and quantization."""
        base_speed = 10  # baseline CPU tokens/sec

        if self.hardware.has_cuda:
            base_speed = 60
        elif self.hardware.has_mps:
            base_speed = 30
        elif self.hardware.is_apple_silicon:
            base_speed = 25

        # Adjust for quant level
        quant = analysis["best_quality"]["quant"] if analysis["best_quality"] else "Q4_K_M"
        high_quality_quants = ["Q8_0", "Q6_K", "Q5_K_M", "F16"]
        if quant in high_quality_quants:
            base_speed = int(base_speed * 0.7)

        # Adjust for model size
        size = analysis["model_size_fp16_gb"]
        if size > 80:
            base_speed = int(base_speed * 0.3)
        elif size > 30:
            base_speed = int(base_speed * 0.6)

        return max(base_speed, 3)
