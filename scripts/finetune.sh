#!/bin/bash

GPU_ID=4
THRESHOLD_MB=30000  # 30GB

echo "Checking GPU ${GPU_ID} free memory, will start training when free >= ${THRESHOLD_MB} MB..."

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found, cannot check GPU memory. Exiting."
    exit 1
  fi

  FREE_MEM=$(nvidia-smi --id=${GPU_ID} --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1)

  if [ -z "$FREE_MEM" ]; then
    echo "Failed to query GPU memory for GPU ${GPU_ID}. Retrying in 30s..."
    sleep 30
    continue
  fi

  echo "GPU ${GPU_ID} free memory: ${FREE_MEM} MB"

  if [ "$FREE_MEM" -ge "$THRESHOLD_MB" ]; then
    echo "GPU ${GPU_ID} free memory (${FREE_MEM} MB) >= ${THRESHOLD_MB} MB, starting training..."
    break
  fi

  echo "GPU ${GPU_ID} free memory is less than ${THRESHOLD_MB} MB, waiting 60 seconds..."
  sleep 60
done

# Activate virtual environment
source .venv/bin/activate

# CUDA_VISIBLE_DEVICES=${GPU_ID} XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py pi05_conveyor_400 --exp-name=pi05_conveyor_400_1208 --resume

export CUDA_VISIBLE_DEVICES=${GPU_ID}
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  


# python scripts/train.py pi05_robotwin_test_2 --exp-name=pi05_robotwin_test_0202 --resume

# python scripts/train.py pi05_lora_yellow_and_blue --exp-name=pi05_lora_yellow_and_blue_0202 --resume


# python scripts/train.py pi05_robotwin_place_dual_shoes --exp-name=pi05_robotwin_place_dual_shoes_0202 --resume

# python scripts/train.py pi05_robotwin_place_object_scale --exp-name=pi05_robotwin_place_object_scale_0202 --resume

# python scripts/train.py pi05_robotwin_hanging_mug --exp-name=pi05_robotwin_hanging_mug_0202 --resume

python scripts/train.py pi05_robotwin_blocks_ranking_size --exp-name=pi05_robotwin_blocks_ranking_size_0202 --resume

# torchrun --nproc_per_node=2 scripts/train_pytorch.py pi05_debug --exp-name=pi05_debug