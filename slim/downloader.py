"""
Model Downloader -- Downloads models from Hugging Face and other sources.
"""

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from rich.console import Console
from rich.progress import (
    Progress, TextColumn, BarColumn, DownloadColumn,
    TransferSpeedColumn, TimeRemainingColumn,
)

console = Console()


# Common model sizes (FP16) for estimation
MODEL_SIZES = {
    # Llama family
    "7b":  {"fp16_gb": 13.5, "params": 7,  "desc": "7 billion params"},
    "8b":  {"fp16_gb": 16.0, "params": 8,  "desc": "8 billion params"},
    "13b": {"fp16_gb": 25.0, "params": 13, "desc": "13 billion params"},
    "20b": {"fp16_gb": 40.0, "params": 20, "desc": "20 billion params"},
    "30b": {"fp16_gb": 60.0, "params": 30, "desc": "30 billion params"},
    "34b": {"fp16_gb": 65.0, "params": 34, "desc": "34 billion params"},
    "70b": {"fp16_gb": 140.0,"params": 70, "desc": "70 billion params"},
    "120b":{"fp16_gb": 240.0,"params": 120,"desc": "120 billion params"},
    # MoE
    "8x7b":{"fp16_gb": 90.0, "params": 56, "desc": "8x7B MoE (56B active)"},
    "8x22b":{"fp16_gb": 260.0,"params": 176,"desc": "8x22B MoE (176B total)"},
}

# Popular models with their recommended quants
MODEL_RECOMMENDATIONS = {
    "llama-3.1-8b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 16.0,
        "ram_needed_4bit": 6.5,
        "ram_needed_8bit": 12.0,
        "url": "https://huggingface.co/meta-llama/Llama-3.1-8B",
    },
    "llama-3.1-70b": {
        "default_quant": "Q3_K_M",
        "size_gb_fp16": 140.0,
        "ram_needed_4bit": 40.0,
        "url": "https://huggingface.co/meta-llama/Llama-3.1-70B",
    },
    "mistral-7b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 14.5,
        "ram_needed_4bit": 6.0,
        "url": "https://huggingface.co/mistralai/Mistral-7B-v0.3",
    },
    "mixtral-8x7b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 90.0,
        "ram_needed_4bit": 28.0,
        "url": "https://huggingface.co/mistralai/Mixtral-8x7B-v0.1",
    },
    "deepseek-coder-6.7b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 13.0,
        "ram_needed_4bit": 5.5,
        "url": "https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-instruct",
    },
    "gemma-2-9b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 17.0,
        "ram_needed_4bit": 7.0,
        "url": "https://huggingface.co/google/gemma-2-9b-it",
    },
    "phi-3-mini": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 7.8,
        "ram_needed_4bit": 4.0,
        "url": "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct",
    },
    "qwen2.5-7b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 15.0,
        "ram_needed_4bit": 6.0,
        "url": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct",
    },
    "qwen2.5-32b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 65.0,
        "ram_needed_4bit": 22.0,
        "url": "https://huggingface.co/Qwen/Qwen2.5-32B-Instruct",
    },
    "llama-3.2-3b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 6.0,
        "ram_needed_4bit": 3.0,
        "url": "https://huggingface.co/meta-llama/Llama-3.2-3B",
    },
    "llama-3.2-11b": {
        "default_quant": "Q4_K_M",
        "size_gb_fp16": 22.0,
        "ram_needed_4bit": 9.0,
        "url": "https://huggingface.co/meta-llama/Llama-3.2-11B-Vision",
    },
}


def estimate_storage(model_size_b: str) -> Dict:
    """Estimate storage needs for different quantization levels."""
    model_key = model_size_b.lower().replace(".", "")
    for key, info in MODEL_SIZES.items():
        if key.startswith(model_key):
            fp16 = info["fp16_gb"]
            estimates = {}
            for quant, mult in [
                ("Q8_0", 0.50), ("Q6_K", 0.38), ("Q5_K_M", 0.33),
                ("Q4_K_M", 0.27), ("Q4_0", 0.25), ("Q3_K_M", 0.22),
                ("Q2_K", 0.18), ("IQ2_XXS", 0.16), ("IQ1_S", 0.13),
            ]:
                estimates[quant] = round(fp16 * mult, 1)

            return {
                "param_count": info["params"],
                "description": info["desc"],
                "fp16_gb": fp16,
                "quantized": estimates,
                "recommended": "Q4_K_M",
            }

    return {"fp16_gb": 0, "quantized": {}, "recommended": "Q4_K_M"}


async def download_hf_model(
    model_id: str,
    output_dir: str = "models/",
    token: Optional[str] = None,
    progress_callback: Optional[Callable] = None,
) -> Tuple[bool, str]:
    """
    Download a model from Hugging Face.
    Falls back to instructions if huggingface_hub not installed.
    """
    from huggingface_hub import snapshot_download
    import asyncio

    output_path = Path(output_dir) / model_id.replace("/", "_")
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        console.print(f"[cyan]Downloading {model_id}...[/cyan]")
        console.print(f"[dim]Output: {output_path}[/dim]")

        def progress_wrapper(current, total, status=""):
            if progress_callback:
                progress_callback(current, total)

        path = snapshot_download(
            repo_id=model_id,
            local_dir=str(output_path),
            token=token or os.getenv("HF_TOKEN"),
            resume_download=True,
        )

        return True, str(path)

    except ImportError:
        return False, "huggingface_hub not installed. Run: pip install huggingface_hub"
    except Exception as e:
        return False, str(e)


def get_download_instructions(model_id: str, output_dir: str = "models") -> str:
    """Get manual download instructions when huggingface_hub unavailable."""
    return f"""
To download {model_id}:

Option 1: Use huggingface_hub (recommended)
  pip install huggingface_hub
  huggingface-cli download {model_id} --local-dir {output_dir}/{model_id.replace('/', '_')}

Option 2: Use git LFS
  git lfs install
  git clone https://huggingface.co/{model_id} {output_dir}/{model_id.replace('/', '_')}

Option 3: Manual
  Visit: https://huggingface.co/{model_id}
  Download the .gguf or .safetensors files manually to {output_dir}/
"""
