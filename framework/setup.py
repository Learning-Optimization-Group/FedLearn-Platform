from pathlib import Path
from setuptools import find_packages, setup

_ROOT = Path(__file__).resolve().parent


def read_long_description() -> str:
    """Read long description from README.md."""
    readme_path = _ROOT / "README.md"
    if readme_path.exists():
        return readme_path.read_text(encoding="utf-8")
    return ""


CORE_REQUIREMENTS = [
    "numpy>=2.1.2,<3.0",
    "grpcio>=1.75.1",
    "grpcio-health-checking>=1.62.3",
    "protobuf>=5.29.0,<6.0.0",
    "googleapis-common-protos>=1.70.0",
    "safetensors>=0.6.2",
    "PyJWT>=2.8,<3",
    "cryptography>=50.0.1,<51.0",
    "requests>=2.33.0,<3.0",
    "PyYAML>=6.0,<7.0",
    "packaging>=23.0,<26.0",
    "typing_extensions>=4.8,<5.0",
    "pydantic>=2.5,<3.0",
]

_NLP_EXTRAS = [
    "transformers==4.55.2",
    "tokenizers==0.21.4",
    "peft>=0.11",
    "accelerate==1.10.0",
    "datasets==5.0.1",
    "fsspec==2026.6.0",
    "huggingface-hub>=0.20,<1.0",
    "regex>=2023.0,<2026.0",
]

EXTRAS_REQUIRE = {
    "nlp": list(_NLP_EXTRAS),
    "llm": list(_NLP_EXTRAS),
    "vision": [
        "pillow>=12.2.0,<13.0",
        "timm>=1.0.29",
    ],
    "tabular": [
        "pandas>=2.3.1,<3.0",
        "pyarrow",
        "scikit-learn",
    ],
    "tree": [
        'xgboost-cpu==3.4.1; platform_system == "Linux"',
        'xgboost==3.4.1; platform_system != "Linux"',
        "scikit-learn",
    ],
    "xgboost": [
        'xgboost-cpu==3.4.1; platform_system == "Linux"',
        'xgboost==3.4.1; platform_system != "Linux"',
    ],
    "compression": [
        "lz4>=4.3,<5.0",
        "msgpack>=1.0,<2.0",
        "xxhash>=3.0,<4.0",
    ],
    "vfl": [
        # Pure-Python Montgomery NIST P-256 ECDH-PSI and SplitNN use stdlib + NumPy only.
    ],
    "byzfl": ["byzfl==0.0.11"],
    "audit": [
        "scikit-learn",
        "matplotlib>=3.7,<3.10",
        "seaborn>=0.12,<0.14",
    ],
    "telemetry": [
        "psutil>=5.9,<8.0",
        "pynvml==12.0.0",
        "nvidia-ml-py==12.575.51",
        "prometheus_client",
        "opentelemetry-api==1.36.0",
        "opentelemetry-sdk==1.36.0",
        "opentelemetry-exporter-prometheus==0.57b0",
        "opentelemetry-proto==1.36.0",
        "opentelemetry-semantic-conventions==0.57b0",
        "opencensus==0.11.4",
        "opencensus-context==0.1.3",
    ],
    "runtime": [
        "psutil>=5.9,<8.0",
        "aiohttp>=3.14.0,<4.0",
        "aiohttp-cors==0.8.1",
        "filelock>=3.12,<4.0",
        "tqdm>=4.65,<5.0",
        "rich>=13.0,<14.0",
        "typer>=0.9,<0.13",
        "click==8.3.3",
        "ray",
    ],
    "gpu": [
        # PyTorch with CUDA support is installed from the matched PyTorch index.
    ],
    "dev": [
        "pytest>=7.4.0",
        "pytest-asyncio>=0.21.0",
        "pytest-cov>=4.1.0",
        "ruff>=0.6.0",
    ],
}

setup(
    name="fedlearn",
    version="0.1.0",
    description="Distributed Federated Learning Framework with DeComFL Integration",
    long_description=read_long_description(),
    long_description_content_type="text/markdown",
    author="Learning Optimization Group",
    author_email="haibo.yang@rit.edu",
    url="https://github.com/Learning-Optimization-Group/FedLearn-Platform",
    license="Apache-2.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=CORE_REQUIREMENTS,
    extras_require=EXTRAS_REQUIRE,
    entry_points={
        "console_scripts": [],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    keywords="federated-learning machine-learning deep-learning distributed-computing pytorch",
    include_package_data=True,
    zip_safe=False,
    project_urls={
        "Documentation": "https://github.com/Learning-Optimization-Group/FedLearn-Platform/tree/main/framework/docs",
        "Source": "https://github.com/Learning-Optimization-Group/FedLearn-Platform",
        "Bug Reports": "https://github.com/Learning-Optimization-Group/FedLearn-Platform/issues",
    },
)
