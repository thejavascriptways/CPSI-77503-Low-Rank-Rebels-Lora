#!/bin/bash
# One-time setup on a Mac. Run:  bash setup.sh
set -e
python3 -m venv lora-env
source lora-env/bin/activate
pip install --upgrade pip
pip install torch transformers datasets peft accelerate
python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
echo "Done. Next: source lora-env/bin/activate"
echo "Then a quick test: python train_lora_e2e.py --train_n 1000 --epochs 1 --test_n 20"
