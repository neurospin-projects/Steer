#!/bin/bash
# Create and set up the Python environment on Jean-Zay.
# Run this on a Jean-Zay LOGIN NODE (not a compute node — needs internet).
#
#   bash setup_env_jeanzay.sh

set -e

ENV_DIR="$SCRATCH/env_jeanzay"
CUDA_VERSION="cu124"   # CUDA 12.4 — matches H100 nodes on Jean-Zay

export PIP_CACHE_DIR="$SCRATCH/pip_cache"
mkdir -p "$PIP_CACHE_DIR"

echo "=== Creating virtualenv at $ENV_DIR ==="
module purge
module load python/3.12.7

python --version   # confirm 3.12.x before continuing

rm -rf "$ENV_DIR"
python -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"

echo "=== Upgrading pip ==="
pip install --upgrade pip

echo "=== Installing PyTorch (CUDA 12.4) ==="
pip install torch==2.6.0 torchvision==0.21.0 --index-url "https://download.pytorch.org/whl/${CUDA_VERSION}"

echo "=== Installing project dependencies ==="
pip install transformers==5.11.0 huggingface_hub==1.20.1 "tokenizers==0.22.2" safetensors==0.7.0 accelerate==1.14.0
pip install numpy==2.5.0 Pillow==10.2.0 scikit-learn==1.8.0 scipy==1.17.0 pandas==3.0.0
pip install cvxpy==1.9.1
pip install PyYAML==6.0.3 tqdm==4.67.1 einops==0.8.2 omegaconf==2.3.0 hydra-core==1.3.2
pip install pytorch-lightning==2.1.3 torchmetrics==1.8.2
pip install wandb==0.24.0 matplotlib==3.10.8

echo "=== Pre-downloading HuggingFace models (needs internet, login node only) ==="
export HF_HOME="$SCRATCH/hf_cache"
huggingface-cli download Salesforce/blip2-opt-2.7b
huggingface-cli download bert-base-uncased

echo ""
echo "=== Setup complete ==="
echo "Activate with: source $ENV_DIR/bin/activate"
