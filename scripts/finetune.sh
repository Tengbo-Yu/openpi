#!/bin/bash

GPU_ID=1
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
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  # 降低到 60%，给 NCCL 留更多显存

# JAX GPU 通信优化
# export JAX_ENABLE_X64=False
# export JAX_USE_PJRT_C_API_ON_GPU=1
# export PJRT_CUDA_ASYNC_STREAM_DEFAULT=0  # 同步 CUDA 流
# export CUDA_VISIBLE_DEVICES=${GPU_ID}

# # 关闭 NCCL 调试（调试信息可能影响性能）
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=ALL

# # NCCL 调优参数
# export NCCL_IB_DISABLE=1              
# export NCCL_NET_GDR_LEVEL=2           
# export NCCL_SOCKET_IFNAME=ens35f0
# export NCCL_IB_TIMEOUT=22
# export NCCL_IB_RETRY_COUNT=10
# export NCCL_SHM_DISABLE=0
# export CUDA_MODULE_LOADING=LAZY
# export NCCL_P2P_LEVEL=NVL            
# export NCCL_GRAPH_MIXING_SUPPORT=FORCE 

# python scripts/train.py pi05_robotwin_test_2 --exp-name=pi05_robotwin_test_0202 --resume

# python scripts/train.py pi05_lora_yellow_and_blue --exp-name=pi05_lora_yellow_and_blue_0202 --resume

# python scripts/train.py pi05_robotwin_place_object_scale --exp-name=pi05_robotwin_place_object_scale_0202 --resume
python scripts/train.py pi05_robotwin_place_dual_shoes --exp-name=pi05_robotwin_place_dual_shoes_0202 --resume


# torchrun --nproc_per_node=2 scripts/train_pytorch.py pi05_debug --exp-name=pi05_debug