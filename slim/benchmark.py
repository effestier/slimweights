"""
Quality Benchmark -- Compare original vs quantized model outputs.
"""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from .backends.base import QUANT_LEVELS, CompressionResult

console = Console()


TEST_PROMPTS = [
    "Explain what is 42 in 2 sentences.",
    "Write a Python function to check if a number is prime.",
    "What is the capital of France?",
    "Solve: 2 + 2 * 2 = ?",
    "Name three colors in the rainbow.",
    "Write a haiku about coding.",
    "What is machine learning? Explain simply.",
    "Translate 'hello' to Spanish.",
    "What comes after 99?",
    "Is Pluto a planet? Explain.",
]


@dataclass
class QualityTest:
    prompt: str
    original_response: str = ""
    quantized_response: str = ""
    original_tokens: int = 0
    quantized_tokens: int = 0
    original_latency_ms: float = 0.0
    quantized_latency_ms: float = 0.0
    passed: bool = False
    similarity: float = 0.0


class QualityBenchmark:
    """
    Compare model outputs before and after quantization.
    Tests if compressed model retains quality.
    """

    def __init__(self):
        self.results: List[QualityTest] = []

    async def run(
        self,
        original_model_path: str,
        quantized_model_path: str,
        prompts: Optional[List[str]] = None,
        llama_cpp_path: Optional[str] = None,
    ) -> List[QualityTest]:
        """
        Run quality comparison tests.
        Uses llama.cpp to run inference on both models and compare outputs.
        """
        test_prompts = prompts or TEST_PROMPTS[:3]
        runner = self._get_runner(llama_cpp_path)

        if not runner:
            console.print("[yellow]Can't run inference -- no llama.cpp found. Doing dry-run comparison.[/yellow]")
            return self._dry_run(test_prompts)

        console.print(f"[cyan]Testing {len(test_prompts)} prompts on both models...[/cyan]")

        for prompt in test_prompts:
            test = QualityTest(prompt=prompt)

            # Run on original model
            orig_ok, orig_resp, orig_tokens, orig_lat = await self._run_inference(
                runner, original_model_path, prompt
            )
            if orig_ok:
                test.original_response = orig_resp
                test.original_tokens = orig_tokens
                test.original_latency_ms = orig_lat

            # Run on quantized model
            quant_ok, quant_resp, quant_tokens, quant_lat = await self._run_inference(
                runner, quantized_model_path, prompt
            )
            if quant_ok:
                test.quantized_response = quant_resp
                test.quantized_tokens = quant_tokens
                test.quantized_latency_ms = quant_lat

            # Compare
            if orig_ok and quant_ok:
                test.similarity = self._calculate_similarity(orig_resp, quant_resp)
                test.passed = test.similarity >= 0.7

            self.results.append(test)

            # Progress
            status = "[OK]" if test.passed else "[X]" if orig_ok and quant_ok else "?"
            console.print(f"  {test.prompt[:40]:40s} -> {status} (sim: {test.similarity:.2f})")

        return self.results

    def _get_runner(self, llama_cpp_path=None):
        """Find llama.cpp main binary to run inference."""
        import shutil
        candidates = [
            llama_cpp_path + "/main" if llama_cpp_path else None,
            llama_cpp_path + "/main.exe" if llama_cpp_path else None,
            shutil.which("llama-cli"),
            shutil.which("main"),
        ]
        for c in candidates:
            if c and Path(c).exists():
                return c
        return None

    async def _run_inference(self, runner: str, model_path: str, prompt: str) -> Tuple[bool, str, int, float]:
        """Run inference with llama.cpp and get output."""
        import time
        try:
            start = time.monotonic()
            proc = await asyncio.create_subprocess_exec(
                runner,
                "-m", model_path,
                "-p", prompt,
                "-n", "128",
                "--temp", "0.1",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate(timeout=30)
            latency = (time.monotonic() - start) * 1000

            if proc.returncode != 0:
                return False, "", 0, 0

            output = stdout.decode().strip()
            tokens = len(output.split())
            return True, output, tokens, latency

        except asyncio.TimeoutError:
            return False, "", 0, 0
        except Exception:
            return False, "", 0, 0

    def _dry_run(self, prompts: List[str]) -> List[QualityTest]:
        """Dry run when inference not available -- just creates test objects."""
        for prompt in prompts:
            self.results.append(QualityTest(prompt=prompt))
        return self.results

    def _calculate_similarity(self, a: str, b: str) -> float:
        """Calculate simple text similarity score."""
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0

        # Token overlap
        set_a = set(a.lower().split())
        set_b = set(b.lower().split())
        if not set_a or not set_b:
            return 0.0

        intersection = set_a & set_b
        union = set_a | set_b
        jaccard = len(intersection) / len(union)

        # Length similarity (shorter vs longer)
        len_ratio = min(len(a), len(b)) / max(len(a), len(b)) if a and b else 0

        return (jaccard * 0.7 + len_ratio * 0.3)

    def print_report(self):
        """Print a detailed quality comparison report."""
        if not self.results:
            console.print("[yellow]No benchmark results to show.[/yellow]")
            return

        passed = sum(1 for r in self.results if r.passed)
        failed = sum(1 for r in self.results if not r.passed and r.original_response and r.quantized_response)
        skipped = sum(1 for r in self.results if not r.original_response or not r.quantized_response)

        console.print(Panel(
            f"[bold cyan]Quality Benchmark Report[/bold cyan]\n"
            f"  Tests: {len(self.results)} | Passed: [green]{passed}[/green] | "
            f"Failed: [red]{failed}[/red] | Skipped: [yellow]{skipped}[/yellow]",
            box=box.ROUNDED
        ))

        table = Table(box=box.ROUNDED)
        table.add_column("Prompt", style="cyan")
        table.add_column("Result", justify="center")
        table.add_column("Similarity", justify="right")
        table.add_column("Original", justify="right")
        table.add_column("Quantized", justify="right")
        table.add_column("Speedup", justify="right")

        for test in self.results:
            result = "[OK]" if test.passed else "[X]" if test.original_response else "?"
            result_style = "green" if test.passed else "red" if test.original_response else "yellow"

            speedup = ""
            if test.original_latency_ms > 0 and test.quantized_latency_ms > 0:
                ratio = test.original_latency_ms / max(test.quantized_latency_ms, 1)
                speedup = f"{ratio:.1f}x"
                if ratio > 1:
                    speedup = f"[green]{speedup}[/green]"
                else:
                    speedup = f"[red]{speedup}[/red]"

            table.add_row(
                test.prompt[:40],
                f"[{result_style}]{result}[/{result_style}]",
                f"{test.similarity:.2f}" if test.original_response else "-",
                f"{test.original_tokens}tok/{test.original_latency_ms:.0f}ms" if test.original_response else "-",
                f"{test.quantized_tokens}tok/{test.quantized_latency_ms:.0f}ms" if test.quantized_response else "-",
                speedup,
            )

        console.print(table)

        if passed > 0:
            avg_sim = sum(r.similarity for r in self.results if r.passed) / passed
            console.print(f"\n[green]Average similarity: {avg_sim:.2f} ({avg_sim*100:.1f}%)[/green]")
