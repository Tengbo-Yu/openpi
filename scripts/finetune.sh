#!/bin/bash

# Wait for 1 hour before starting
# echo "Waiting for 1 hour before starting training..."
# sleep 3600
# echo "Starting training now..."

# Activate virtual environment
source .venv/bin/activate

# CUDA_VISIBLE_DEVICES=3,4,5 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py pi0_usb_low_mem_finetune --exp-name=usb_plug --overwrite

# CUDA_VISIBLE_DEVICES=0 python scripts/compute_norm_stats.py --config-name pi05_franka_low_mem_finetune

# uv run scripts/compute_norm_stats.py --config-name pi05_car

# CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py pi05_car --exp-name=pi05_car_1031 --overwrite

# CUDA_VISIBLE_DEVICES=0  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py pi05_full_yellow_and_blue --exp-name=pi05_yellow_1117 --overwrite

# CUDA_VISIBLE_DEVICES=1  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py pi05_full_tube --exp-name=pi05_tube_1117 --overwrite

# CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py pi05_full_ruler --exp-name=pi05_ruler_500 --overwrite
CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py pi05_full_ruler --exp-name=pi05_ruler_500 --resume


# CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py pi0_lora_chicken_package --exp-name=pi0_lora_chicken_package_1029 --overwrite