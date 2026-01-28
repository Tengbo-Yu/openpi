import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
import os

def allocate_multi_gpu_memory(target_gb_per_gpu=10):
    """
    在多个GPU上分配显存
    
    Args:
        target_gb_per_gpu: 每个GPU目标显存大小(GB)
    """
    if not torch.cuda.is_available():
        print("CUDA不可用!")
        return
    
    num_gpus = torch.cuda.device_count()
    print(f"检测到 {num_gpus} 个GPU")
    
    tensors = []
    
    for gpu_id in range(num_gpus):
        device = f'cuda:{gpu_id}'
        gpu_name = torch.cuda.get_device_name(gpu_id)
        total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / (1024**3)
        
        print(f"\nGPU {gpu_id}: {gpu_name}")
        print(f"总显存: {total_memory:.2f}GB")
        
        try:
            # 计算需要的元素数量
            bytes_per_gb = 1024 ** 3
            target_bytes = target_gb_per_gpu * bytes_per_gb
            num_elements = target_bytes // 4  # float32
            
            # 在指定GPU上分配显存
            with torch.cuda.device(gpu_id):
                tensor = torch.randn(num_elements, dtype=torch.float32, device=device)
                tensors.append(tensor)
                
                allocated = torch.cuda.memory_allocated(gpu_id) / (1024 ** 3)
                reserved = torch.cuda.memory_reserved(gpu_id) / (1024 ** 3)
                
                print(f"已分配显存: {allocated:.2f}GB")
                print(f"已保留显存: {reserved:.2f}GB")
                
        except RuntimeError as e:
            print(f"GPU {gpu_id} 显存分配失败: {e}")
    
    print("\n按Ctrl+C退出并释放显存...")
    
    import time
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n正在释放显存...")
        tensors.clear()
        torch.cuda.empty_cache()
        print("显存已释放")

if __name__ == "__main__":
    allocate_multi_gpu_memory(target_gb_per_gpu=10)