# SlimWeights 🏋️→🪶

**Compress AI model weights. Keep the quality. Run on any laptop.**

Base models (FP16) are huge — a 70B model is ~140GB. SlimWeights shrinks them down so they actually fit on your PC/laptop while keeping ~95% of the quality.

## The Problem

| Model | FP16 Size | Q4_K_M Size | Runs On |
|-------|-----------|-------------|---------|
| Llama 3.1 8B | 16 GB | **4.3 GB** | Any laptop |
| Mistral 7B | 14.5 GB | **3.9 GB** | Any laptop |
| Llama 3.1 70B | 140 GB | **38 GB** | 48GB workstation |
| Mixtral 8x7B | 90 GB | **24 GB** | 32GB workstation |
| Qwen 2.5 32B | 65 GB | **17.6 GB** | 24GB PC |
| DeepSeek Coder 6.7B | 13 GB | **3.5 GB** | 8GB laptop |
| Phi-3 Mini | 7.8 GB | **2.1 GB** | 4GB laptop |

## Quick Start

```bash
# Install
pip install -e .

# Check your hardware
slim hardware

# Analyze what compression works for your system
slim analyze llama-3.1-8b

# Estimate sizes at different quantization levels
slim estimate 16

# Download a model
slim download meta-llama/Llama-3.1-8B

# Quantize it (compresses by ~70%)
slim quantize models/model.gguf --quant Q4_K_M

# Compare quantization levels
slim compare 16 --quants Q8_0,Q4_K_M,Q3_K_M,Q2_K
```

## How Quantization Works

**FP16 (16-bit float)** — Original format. Each weight uses 16 bits. Full precision, massive size.

**INT4 / Q4_K_M (4-bit)** — Each weight uses ~4.5 bits. ~73% smaller, ~96% quality retained. **Best balance.**

**INT8 / Q8_0 (8-bit)** — Each weight uses 8 bits. ~50% smaller, ~99.5% quality. Near-lossless.

**Q2_K (2-bit)** — Each weight uses ~2.5 bits. ~82% smaller, ~87% quality. Runs on anything.

### Quality Scale

```
F16      ████████████████████ 100%  — No compression
Q8_0     ███████████████████▌  99.5% — Near-lossless
Q6_K     █████████████████▊   98.5% — Very minor loss
Q5_K_M   ████████████████▊   97.5% — Great balance
Q4_K_M   ███████████████▌    96.0% — ★ RECOMMENDED
Q3_K_M   █████████████▋      92.0% — Usable
Q2_K     ███████████▊        87.0% — Noticeable but functional
IQ2_XXS  ██████████▋         83.0% — Extreme compression
IQ1_S    █████████▋          75.0% — Experimental
```

## CLI Commands

| Command | What it does |
|---------|-------------|
| `slim hardware` | Detect your RAM/VRAM/GPU |
| `slim analyze <model>` | Recommend best compression for YOUR hardware |
| `slim estimate <size_gb>` | Show sizes at all quant levels |
| `slim list-models` | Browse supported models with sizes |
| `slim compare <size> --quants ...` | Side-by-side comparison |
| `slim download <hf-model>` | Download from Hugging Face |
| `slim quantize <model> --quant Q4_K_M` | Compress a model |
| `slim benchmark <original> <quantized>` | Compare quality before/after |
| `slim info Q4_K_M` | Details about a quant type |
| `slim quickstart` | Interactive guide |

## Installation

```bash
git clone https://github.com/yourname/slimweights
cd slimweights
pip install -e .
```

Optional dependencies:
```bash
pip install huggingface_hub    # For downloading models
pip install torch              # For advanced analysis
```

For actual quantization, you need **llama.cpp** compiled:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && make -j
export LLAMA_CPP_PATH=/path/to/llama.cpp
```

Or just download pre-quantized GGUFs from Hugging Face — no compilation needed.

## How to Use Quantized Models

Once you've compressed a model to GGUF format, you can run it with:

**llama.cpp (C++)** — Fastest option
```bash
./main -m model-Q4_K_M.gguf -p "Hello" -n 256
```

**llama-cpp-python (Python)**
```python
from llama_cpp import Llama
llm = Llama("model-Q4_K_M.gguf")
print(llm("Hello", max_tokens=256)["choices"][0]["text"])
```

**Ollama** — Easiest
```bash
ollama run <model-name>
```

## Architecture

```
slim/
├── slim/
│   ├── cli.py           # Typer CLI (11 commands)
│   ├── quantizer.py      # Compression orchestrator
│   ├── advisor.py        # Smart hardware-aware recommendations
│   ├── hardware.py       # RAM/VRAM/GPU detection
│   ├── downloader.py     # Hugging Face model downloads
│   ├── benchmark.py      # Quality comparison tool
│   └── backends/
│       ├── base.py       # Quantization type definitions
│       └── gguf.py       # llama.cpp GGUF integration
├── setup.py
├── requirements.txt
└── README.md
```
