"""
SlimWeights CLI -- Model Compression & Optimization Toolkit.
"""

import asyncio
import json
from pathlib import Path
from typing import Optional, List

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box
from rich.prompt import Prompt, Confirm

from . import __version__
from .hardware import detect, print_specs, HardwareSpecs
from .quantizer import Quantizer, QUANT_SIZES
from .advisor import CompressionAdvisor
from .downloader import (
    MODEL_RECOMMENDATIONS, MODEL_SIZES,
    download_hf_model, get_download_instructions, estimate_storage,
)
from .benchmark import QualityBenchmark
from .backends.base import QUANT_LEVELS

app = typer.Typer(
    name="slim",
    help="SlimWeights -- Compress AI models without losing quality",
    no_args_is_help=True,
)
console = Console()


def _get_quantizer() -> Quantizer:
    return Quantizer()


# ─── Analyze / Advisor ─────────────────────────────────────────────

@app.command("analyze")
def analyze(
    model: str = typer.Argument(..., help="Model name (e.g., llama-3.1-8b, mistral-7b) or size in GB"),
    size: Optional[float] = typer.Option(None, "--size", "-s", help="Model size in GB (FP16)"),
):
    """Analyze hardware and recommend optimal compression."""
    advisor = CompressionAdvisor()

    # If model arg looks like a number, treat as GB size
    try:
        gb = float(model)
        advisor.print_analysis(f"{gb}GB Model", model_size_gb=gb)
        return
    except ValueError:
        pass

    advisor.print_analysis(model, model_size_gb=size)


@app.command("hardware")
def hardware_check():
    """Detect and display hardware specs."""
    specs = detect()
    print_specs(specs)
    console.print(f"\n[bold cyan]Best for your system:[/bold cyan] {specs.recommended_quantization}")


# ─── Estimate ──────────────────────────────────────────────────────

@app.command("estimate")
def estimate(
    size: float = typer.Argument(..., help="Model size in GB (FP16)"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Known model name for reference"),
    json_output: bool = typer.Option(False, "--json", "-j", help="Output as JSON"),
):
    """Estimate compressed sizes at different quantization levels."""
    quantizer = _get_quantizer()

    if json_output:
        data = quantizer.estimate(size)
        console.print(json.dumps(data, indent=2))
        return

    if model:
        rec = MODEL_RECOMMENDATIONS.get(model)
        if rec:
            console.print(f"[cyan]Model:[/cyan] {model} ({rec.get('size_gb_fp16', '?')}GB FP16)")

    quantizer.print_estimate_table(size)


@app.command("list-models")
def list_models(
    min_ram: Optional[float] = typer.Option(None, "--min-ram", help="Filter by minimum RAM needed"),
    max_ram: Optional[float] = typer.Option(None, "--max-ram", help="Filter by maximum RAM available"),
):
    """List supported models with size info."""
    table = Table(title="Supported Models", box=box.ROUNDED)
    table.add_column("Model", style="green")
    table.add_column("FP16 Size", justify="right")
    table.add_column("Q4 Size", justify="right")
    table.add_column("Q3 Size", justify="right")
    table.add_column("Q2 Size", justify="right")
    table.add_column("RAM Needed (Q4)", justify="right")

    for mname, info in sorted(MODEL_RECOMMENDATIONS.items()):
        fp16 = info["size_gb_fp16"]
        q4 = round(fp16 * 0.27, 1)
        q3 = round(fp16 * 0.22, 1)
        q2 = round(fp16 * 0.18, 1)
        ram_needed = info.get("ram_needed_4bit", q4 * 1.3)

        if min_ram and ram_needed < min_ram:
            continue
        if max_ram and ram_needed > max_ram:
            continue

        table.add_row(
            mname,
            f"{fp16:.0f} GB",
            f"{q4} GB",
            f"{q3} GB",
            f"{q2} GB",
            f"{ram_needed:.0f} GB",
        )

    console.print(table)
    console.print(f"\n[dim]Total: {len(table.rows)} models[/dim]")


# ─── Quantize ──────────────────────────────────────────────────────

@app.command("quantize")
def quantize_cmd(
    model_path: str = typer.Argument(..., help="Path to model file (.gguf)"),
    quant: str = typer.Option("Q4_K_M", "--quant", "-q", help="Quantization type"),
    output: str = typer.Option("models/", "--output", "-o", help="Output directory"),
    backend: str = typer.Option("gguf", "--backend", "-b", help="Quantization backend"),
    list_quants: bool = typer.Option(False, "--list-quants", help="List available quantization types"),
):
    """Compress a model to a smaller size."""
    if list_quants:
        _list_quant_types()
        return

    quantizer = _get_quantizer()

    async def _run():
        # Check if it's a known model name (download first)
        if model_path in MODEL_RECOMMENDATIONS and not Path(model_path).exists():
            console.print(f"[yellow]Model '{model_path}' not found locally.[/yellow]")
            console.print(f"[yellow]Use 'slim download {model_path}' to download it first.[/yellow]")
            info = MODEL_RECOMMENDATIONS[model_path]
            advisor = CompressionAdvisor()
            advisor.print_analysis(model_path, model_size_gb=info["size_gb_fp16"])
            return

        result = await quantizer.quantize_with_progress(
            model_path=model_path,
            output_dir=output,
            quant_type=quant,
        )
        quantizer.print_result(result)

    asyncio.run(_run())


@app.command("download")
def download(
    model_id: str = typer.Argument(..., help="Hugging Face model ID (e.g., meta-llama/Llama-3.1-8B)"),
    output: str = typer.Option("models/", "--output", "-o", help="Output directory"),
    token: Optional[str] = typer.Option(None, "--token", "-t", help="Hugging Face token"),
):
    """Download a model from Hugging Face."""
    console.print(f"[cyan]Downloading {model_id}...[/cyan]")

    async def _run():
        success, result = await download_hf_model(model_id, output, token)
        if success:
            console.print(f"[green][OK] Model downloaded to: {result}[/green]")
            console.print(f"\nNow quantize it:")
            console.print(f"  slim quantize {result}/ --quant Q4_K_M")
        else:
            console.print(f"[yellow][X] {result}[/yellow]")
            instructions = get_download_instructions(model_id, output)
            console.print(instructions)

    asyncio.run(_run())


# ─── Benchmark ─────────────────────────────────────────────────────

@app.command("benchmark")
def benchmark_cmd(
    original: str = typer.Argument(..., help="Original model path"),
    quantized: str = typer.Argument(..., help="Quantized model path"),
    prompts: int = typer.Option(3, "--prompts", "-n", help="Number of test prompts"),
):
    """Compare quality between original and quantized models."""
    engine = QualityBenchmark()

    from .benchmark import TEST_PROMPTS
    test_prompts = TEST_PROMPTS[:prompts]

    async def _run():
        results = await engine.run(
            original_model_path=original,
            quantized_model_path=quantized,
            prompts=test_prompts,
        )
        engine.print_report()

    asyncio.run(_run())


# ─── Compare / Interactive ─────────────────────────────────────────

@app.command("compare")
def compare_quants(
    model_size: float = typer.Argument(..., help="Model size in GB (FP16)"),
    quants: str = typer.Option("Q8_0,Q4_K_M,Q3_K_M,Q2_K", "--quants", "-q", help="Comma-separated quants to compare"),
):
    """Compare multiple quantization levels side by side."""
    quant_list = quants.split(",")
    advisor = CompressionAdvisor()

    table = Table(title=f"Quantization Comparison for {model_size}GB Model", box=box.ROUNDED)
    table.add_column("Quant", style="green")
    table.add_column("Size", justify="right")
    table.add_column("Saving", justify="right")
    table.add_column("Quality", justify="right")
    table.add_column("Fits 8GB?", justify="center")
    table.add_column("Fits 16GB?", justify="center")
    table.add_column("Fits 32GB?", justify="center")

    for q in quant_list:
        if q not in QUANT_LEVELS:
            continue

        size = model_size * QUANT_SIZES.get(q, 0.5)
        saving = (1 - size / model_size) * 100
        quality = QUANT_LEVELS[q]["quality"] * 100

        table.add_row(
            q,
            f"{size:.1f} GB",
            f"{saving:.0f}%",
            f"{quality:.0f}%",
            "[green][OK][/green]" if size <= 6.5 else "[red][X][/red]",
            "[green][OK][/green]" if size <= 13 else "[red][X][/red]",
            "[green][OK][/green]" if size <= 26 else "[red][X][/red]",
        )

    console.print(table)


# ─── Info / Helpers ────────────────────────────────────────────────

@app.command("info")
def info_cmd(quant: str = typer.Argument(..., help="Quantization type (e.g., Q4_K_M)")):
    """Show details about a specific quantization type."""
    if quant not in QUANT_LEVELS:
        console.print(f"[red]Unknown quantization: {quant}[/red]")
        _list_quant_types()
        return

    info = QUANT_LEVELS[quant]
    size = QUANT_SIZES.get(quant, 0.5)

    console.print(Panel(
        f"[bold cyan]{quant}[/bold cyan]\n\n"
        f"[green]Description:[/green] {info['desc']}\n"
        f"[green]Quality Score:[/green] {info['quality']*100:.1f}%\n"
        f"[green]Relative Size:[/green] {size * 100:.0f}% of FP16\n"
        f"[green]Typical Use:[/green] " + {
            "Q8_0": "Near-lossless, for high-end GPUs",
            "Q6_K": "High quality, 32GB+ GPUs",
            "Q5_K_M": "Good quality, 16GB+ GPUs",
            "Q4_K_M": "Best balance, 8GB+ GPUs (RECOMMENDED)",
            "Q3_K_M": "Runs on 6GB, some quality loss",
            "Q2_K": "Runs on 4GB, noticeable degradation",
            "IQ2_XXS": "Ultra-compact, runs anywhere",
            "IQ1_S": "Extreme compression, experimental",
        }.get(quant, "General purpose"),
        box=box.ROUNDED,
    ))


def _list_quant_types():
    """Display all available quantization types."""
    table = Table(title="Available Quantization Types", box=box.ROUNDED)
    table.add_column("Type", style="green")
    table.add_column("Quality", justify="right")
    table.add_column("Size Factor", justify="right")
    table.add_column("Example (7B)", justify="right")
    table.add_column("Description", style="dim")

    for qname in sorted(QUANT_LEVELS.keys(), key=lambda x: QUANT_LEVELS[x]["quality"], reverse=True):
        info = QUANT_LEVELS[qname]
        size_factor = QUANT_SIZES.get(qname, 0.5)
        example_size = 13.5 * size_factor  # 7B FP16 is ~13.5GB

        table.add_row(
            qname,
            f"{info['quality']*100:.0f}%",
            f"{size_factor:.2f}x",
            f"{example_size:.1f} GB",
            info["desc"],
        )

    console.print(table)
    console.print("\n[dim]RECOMMENDED: Q4_K_M (best quality/size balance)[/dim]")


# ─── Version ──────────────────────────────────────────────────────

@app.command("version")
def version():
    """Show version information."""
    console.print(f"[cyan]SlimWeights[/cyan] v{__version__}")
    hw = detect()
    console.print(f"[dim]OS: {hw.os_type} | RAM: {hw.total_ram_gb:.0f}GB | "
                  f"{'CUDA' if hw.has_cuda else 'CPU'} | "
                  f"Recommended: {hw.recommended_quantization}[/dim]")


@app.command("quickstart")
def quickstart():
    """Interactive guide to compress your first model."""
    from .hardware import detect

    hw = detect()
    console.print(Panel(
        "[bold cyan]SlimWeights Quickstart[/bold cyan]\n\n"
        "Step 1: Check your hardware\n"
        "  [dim]slim hardware[/dim]\n\n"
        "Step 2: See what models fit your system\n"
        "  [dim]slim list-models --max-ram 16[/dim]\n\n"
        "Step 3: Analyze a model for your hardware\n"
        "  [dim]slim analyze llama-3.1-8b[/dim]\n\n"
        "Step 4: Download a model\n"
        "  [dim]slim download meta-llama/Llama-3.1-8B[/dim]\n\n"
        "Step 5: Quantize it\n"
        "  [dim]slim quantize models/Llama-3.1-8B.gguf --quant Q4_K_M[/dim]\n\n"
        f"[green]Your system: {hw.total_ram_gb:.0f}GB RAM, {hw.inference_backend} backend[/green]\n"
        f"[green]Best quantization: {hw.recommended_quantization}[/green]",
        box=box.ROUNDED,
    ))


if __name__ == "__main__":
    app()
