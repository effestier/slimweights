"""
Quantizer Orchestrator -- Coordinates model compression across backends.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich import box

from .backends.base import CompressionResult, QUANT_LEVELS, estimate_size, estimate_quality
from .backends.gguf import GGUFRunner
from .hardware import detect
from .downloader import MODEL_RECOMMENDATIONS, estimate_storage

console = Console()


# Size listing for popular GGUF quants
QUANT_SIZES = {
    "F16": 2.0, "Q8_0": 1.0, "Q6_K": 0.75, "Q5_K_M": 0.65,
    "Q5_K_S": 0.62, "Q5_0": 0.61, "Q4_K_M": 0.54, "Q4_K_S": 0.52,
    "Q4_0": 0.50, "Q3_K_L": 0.46, "Q3_K_M": 0.44, "Q3_K_S": 0.41,
    "Q2_K": 0.36, "Q2_K_S": 0.34, "IQ4_XS": 0.48, "IQ3_XXS": 0.40,
    "IQ2_XXS": 0.31, "IQ2_XS": 0.32, "IQ1_S": 0.25,
}


class Quantizer:
    """
    Main orchestrator for model quantization.
    Auto-selects backend, runs compression, and reports results.
    """

    def __init__(self):
        self.backends = {
            "gguf": GGUFRunner(),
        }
        self.hardware = detect()

    def list_available_backends(self) -> Dict[str, bool]:
        """Check which backends are available."""
        return {name: backend.is_available() for name, backend in self.backends.items()}

    def estimate(self, model_size_gb: float) -> Dict:
        """
        Estimate compressed sizes across all quantization levels.
        Useful when you don't have the actual model yet.
        """
        results = []
        for qname in sorted(QUANT_LEVELS.keys(), key=lambda x: QUANT_LEVELS[x]["quality"], reverse=True):
            est = estimate_size(model_size_gb, qname)
            quality = estimate_quality(qname)
            saving = (1 - est / model_size_gb) * 100
            results.append({
                "quant": qname,
                "size_gb": round(est, 2),
                "quality_pct": round(quality * 100, 1),
                "saving_pct": round(saving, 1),
                "description": QUANT_LEVELS[qname]["desc"],
            })

        return {
            "model_size_gb": model_size_gb,
            "estimates": results,
            "hardware_ram_gb": round(self.hardware.total_ram_gb, 1),
            "hardware_vram_gb": round(self.hardware.vram_gb, 1),
            "recommended": self.hardware.recommended_quantization,
        }

    def print_estimate_table(self, model_size_gb: float, max_rows: int = 12):
        """Print size estimates as a table."""
        data = self.estimate(model_size_gb)
        usable = self.hardware.max_model_size_gb

        console.print(Panel(
            f"[bold cyan]Compression Estimates for {model_size_gb}GB Model[/bold cyan]\n"
            f"Ram: {self.hardware.total_ram_gb:.0f}GB | VRAM: {self.hardware.vram_gb:.0f}GB | "
            f"Usable: {usable:.0f}GB",
            box=box.ROUNDED,
        ))
        console.print(f"[dim]Target size to fit hardware: <={usable:.1f}GB[/dim]\n")

        table = Table(box=box.ROUNDED)
        table.add_column("Quant", style="green")
        table.add_column("Size", justify="right")
        table.add_column("Saving", justify="right")
        table.add_column("Quality", justify="right")
        table.add_column("Fits?", justify="center")
        table.add_column("Notes", style="dim")

        for row in data["estimates"][:max_rows]:
            size = row["size_gb"]
            fits = size <= usable

            quant_display = f"[bold]{row['quant']}[/bold]"
            if row["quant"] == data["recommended"]:
                quant_display = f"[cyan]{quant_display} *[/cyan]"

            table.add_row(
                quant_display,
                f"{size} GB",
                f"{row['saving_pct']}%",
                f"{'#' * int(row['quality_pct']/5)}{'.' * (20 - int(row['quality_pct']/5))} {row['quality_pct']}%",
                "[green][OK][/green]" if fits else "[red][X][/red]",
                "[bold]RECOMMENDED[/bold]" if row["quant"] == data["recommended"] else row["description"],
            )

        console.print(table)
        console.print(f"\n[cyan]* Recommended: {data['recommended']}[/cyan]")

    async def quantize_model(
        self,
        model_path: str,
        output_dir: Optional[str] = None,
        quant_type: str = "Q4_K_M",
        backend: str = "gguf",
    ) -> CompressionResult:
        """
        Quantize a model file.

        Args:
            model_path: Path to the model file (GGUF)
            output_dir: Output directory for compressed model
            quant_type: Quantization type (Q4_K_M, Q8_0, etc.)
            backend: Backend to use (gguf, etc.)
        """
        path = Path(model_path)
        if not path.exists():
            return CompressionResult(
                model_name=path.stem,
                original_size_gb=0,
                compressed_size_gb=0,
                quantization=quant_type,
                format=backend,
                success=False,
                error=f"Model not found: {model_path}",
            )

        if backend not in self.backends:
            return CompressionResult(
                model_name=path.stem,
                original_size_gb=0,
                compressed_size_gb=0,
                quantization=quant_type,
                format=backend,
                success=False,
                error=f"Unknown backend: {backend}. Available: {list(self.backends.keys())}",
            )

        runner = self.backends[backend]
        original_size = path.stat().st_size / (1024**3)
        est_compressed = estimate_size(original_size, quant_type)

        console.print(f"[cyan]Quantizing {path.name} ({original_size:.2f}GB) -> {quant_type} (~{est_compressed:.2f}GB)[/cyan]")

        if not runner.is_available():
            console.print("[yellow]llama.cpp quantize tool not found.[/yellow]")
            console.print("[yellow]Install llama.cpp first, or download a pre-quantized GGUF from Hugging Face.[/yellow]")
            console.print("\nQuick fix:")
            console.print("  1. Download pre-quantized: https://huggingface.co/models?search=gguf")
            console.print("  2. Or compile llama.cpp: https://github.com/ggerganov/llama.cpp")
            console.print("\n[dim]Dry-run mode -- showing what WOULD happen:[/dim]")

            with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as p:
                p.add_task("[cyan]Analyzing...", total=None)

            return CompressionResult(
                model_name=path.stem,
                original_size_gb=round(original_size, 3),
                compressed_size_gb=round(est_compressed, 3),
                quantization=quant_type,
                format=backend,
                size_reduction_pct=round((1 - est_compressed / original_size) * 100, 1),
                output_path="",
                success=False,
                error="llama.cpp not installed. Dry-run estimate above.",
                metadata={
                    "estimated": True,
                    "estimated_size_gb": est_compressed,
                },
            )

        # Run actual quantization
        output_path = output_dir or f"models/{path.stem}-{quant_type}.gguf"
        result = await runner.quantize(model_path, output_path, quant_type)
        return result

    async def quantize_with_progress(self, model_path: str, output_dir: str = "models/",
                                      quant_type: str = "Q4_K_M") -> CompressionResult:
        """Quantize with a progress indicator."""
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console,
        ) as progress:
            progress.add_task(f"[cyan]Quantizing to {quant_type}...", total=None)
            result = await self.quantize_model(model_path, output_dir, quant_type)

        return result

    def print_result(self, result: CompressionResult):
        """Print compression result in a nice format."""
        if result.success or result.metadata.get("estimated"):
            savings = result.savings_gb
            table = Table(box=box.ROUNDED)
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="yellow")

            table.add_row("Model", result.model_name)
            table.add_row("Original Size", f"{result.original_size_gb:.2f} GB")
            table.add_row("Compressed Size", f"{result.compressed_size_gb:.2f} GB")
            table.add_row("Savings", f"[green]{savings:.2f} GB ({result.size_reduction_pct:.0f}%)[/green]")
            table.add_row("Quantization", result.quantization)
            table.add_row("Format", result.format)

            if result.output_path:
                table.add_row("Output", result.output_path)

            console.print(table)

            if result.success:
                speedup = 0
                if result.quantization in QUANT_LEVELS:
                    quality = QUANT_LEVELS[result.quantization]["quality"] * 100
                    console.print(f"[green][OK] Quality retained: ~{quality:.0f}%[/green]")
                    console.print(f"[green][OK] Size reduced by {result.size_reduction_pct:.0f}%[/green]")

        if result.error and not result.success:
            console.print(f"[red][X] Error: {result.error}[/red]")
