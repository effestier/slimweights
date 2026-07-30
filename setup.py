from setuptools import setup, find_packages

setup(
    name="slimweights",
    version="1.0.0",
    description="Model Compression Toolkit — Compress AI models without losing quality. Runs on any PC/laptop.",
    author="SlimWeights",
    packages=find_packages(include=["slim", "slim.*"]),
    install_requires=[
        "typer>=0.9.0",
        "rich>=13.0.0",
        "psutil>=5.9.0",
    ],
    extras_require={
        "download": ["huggingface_hub>=0.20.0"],
        "all": ["huggingface_hub>=0.20.0", "torch>=2.0.0"],
    },
    entry_points={
        "console_scripts": [
            "slim=slim.cli:app",
        ],
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
    ],
)
