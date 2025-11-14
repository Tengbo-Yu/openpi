#!/usr/bin/env python3
"""GPU 占用测试程序 - 使用 JAX 在 GPU 上进行矩阵运算"""

import jax
import jax.numpy as jnp
import time

def main():
    print("=" * 60)
    print("GPU 占用测试程序")
    print("=" * 60)
    
    # 显示 JAX 配置信息
    print(f"\nJAX 版本: {jax.__version__}")
    print(f"可用设备: {jax.devices()}")
    print(f"默认后端: {jax.default_backend()}")
    print(f"设备数量: {jax.device_count()}")
    
    # 创建大矩阵来占用 GPU 显存
    print("\n" + "=" * 60)
    print("开始在 GPU 上分配显存和计算...")
    print("=" * 60)
    
    # 创建一个较大的矩阵 (大约占用显存)
    size = 8192  # 8192 x 8192 的 float32 矩阵约占用 256MB
    print(f"\n创建 {size} x {size} 的矩阵 (约 256MB 显存)...")
    
    # 在每个 GPU 上创建矩阵
    devices = jax.devices()
    matrices = []
    
    for i, device in enumerate(devices):
        print(f"\n在设备 {i} ({device}) 上分配显存...")
        with jax.default_device(device):
            # 创建随机矩阵
            key = jax.random.PRNGKey(i)
            matrix = jax.random.normal(key, (size, size))
            matrices.append(matrix)
            print(f"  ✓ 矩阵已创建,形状: {matrix.shape}, 设备: {matrix.devices()}")
    
    print("\n" + "=" * 60)
    print("开始进行矩阵乘法运算 (这会持续 30 秒)...")
    print("请在另一个终端运行: watch -n 1 nvidia-smi")
    print("=" * 60)
    
    # 持续计算 30 秒,让 GPU 保持忙碌
    start_time = time.time()
    iteration = 0
    
    while time.time() - start_time < 30:
        iteration += 1
        for i, (matrix, device) in enumerate(zip(matrices, devices)):
            with jax.default_device(device):
                # 矩阵乘法
                result = jnp.dot(matrix, matrix)
                # 强制同步,确保计算完成
                result.block_until_ready()
        
        elapsed = time.time() - start_time
        print(f"\r迭代 {iteration} - 已运行 {elapsed:.1f}s / 30s", end="", flush=True)
        
    print(f"\n\n计算完成! 总迭代次数: {iteration}")
    
    print("\n" + "=" * 60)
    print("保持显存占用 10 秒 (不进行计算)...")
    print("=" * 60)
    
    # 保持显存占用但不计算
    time.sleep(10)
    
    print("\n程序结束,显存将被释放。")
    print("=" * 60)

if __name__ == "__main__":
    main()

