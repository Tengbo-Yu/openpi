#!/bin/bash

GPU_ID=0,1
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

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export NCCL_IB_DISABLE=1              # 禁用 IB，使用 TCP socket
export NCCL_NET_GDR_LEVEL=2  
export NCCL_SOCKET_IFNAME=ens35f0

python scripts/train.py pi05_robotwin_test_2 --exp-name=pi05_robotwin_test_0202 --resume
