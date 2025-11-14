#!/usr/bin/env python3
"""
逐个文件上传到 ModelScope，保持文件树结构
"""
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


def find_all_files(source_dir: str) -> List[str]:
    """查找源目录下的所有文件"""
    all_files = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            file_path = os.path.join(root, file)
            all_files.append(file_path)
    return sorted(all_files)  # 排序以便有序上传


def get_relative_path(file_path: str, base_dir: str) -> str:
    """获取文件相对于基础目录的相对路径"""
    return os.path.relpath(file_path, base_dir)


def upload_file_to_modelscope(
    repo_id: str,
    local_file: str,
    remote_path: str,
    token: str
) -> Tuple[bool, str]:
    """
    上传单个文件到 ModelScope
    
    Args:
        repo_id: ModelScope 仓库ID (如 "Turboyuuuu/pi05")
        local_file: 本地文件完整路径
        remote_path: 远程路径（保持文件树结构）
        token: ModelScope API token
    
    Returns:
        (success, message): 上传是否成功和消息
    """
    try:
        # 使用 modelscope upload 命令上传单个文件
        # 位置参数: repo_id local_path path_in_repo
        cmd = [
            "modelscope",
            "upload",
            repo_id,
            local_file,
            remote_path,
            "--token", token
        ]
        
        print(f"正在上传: {remote_path}")
        print(f"命令: modelscope upload {repo_id} {local_file} {remote_path} --token [隐藏]")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False
        )
        
        if result.returncode == 0:
            return True, f"✓ 成功: {remote_path}"
        else:
            error_msg = result.stderr or result.stdout
            return False, f"✗ 失败: {remote_path}\n错误: {error_msg}"
            
    except Exception as e:
        return False, f"✗ 异常: {remote_path}\n错误: {str(e)}"


def main():
    # 配置参数
    REPO_ID = "Turboyuuuu/pi05"
    SOURCE_DIR = "/home/tengbo/openpi/checkpoints/pi05_lora_chicken_package/pi05_lora_chicken_package_1028/29999"
    TOKEN = "ms-047e5c75-7b44-425f-9fd7-eb4d82aa43e6"
    
    # 远程基础路径（保持原目录结构的最后几级）
    # 这里使用 "29999" 作为远程根目录
    REMOTE_BASE = "29999"
    
    print(f"开始上传到 ModelScope 仓库: {REPO_ID}")
    print(f"源目录: {SOURCE_DIR}")
    print(f"远程基础路径: {REMOTE_BASE}")
    print("=" * 80)
    
    # 查找所有文件
    all_files = find_all_files(SOURCE_DIR)
    total_files = len(all_files)
    
    print(f"\n找到 {total_files} 个文件需要上传\n")
    
    # 记录上传结果
    success_count = 0
    failed_files = []
    
    # 逐个上传文件
    for idx, file_path in enumerate(all_files, 1):
        # 获取相对路径
        rel_path = get_relative_path(file_path, SOURCE_DIR)
        
        # 构建远程路径（保持目录结构）
        remote_path = os.path.join(REMOTE_BASE, rel_path)
        
        print(f"\n[{idx}/{total_files}] 处理文件:")
        print(f"  本地: {file_path}")
        print(f"  远程: {remote_path}")
        
        # 上传文件
        success, message = upload_file_to_modelscope(
            REPO_ID, file_path, remote_path, TOKEN
        )
        
        print(f"  {message}")
        
        if success:
            success_count += 1
        else:
            failed_files.append((file_path, message))
        
        # 每上传10个文件显示进度
        if idx % 10 == 0:
            print(f"\n{'='*80}")
            print(f"进度: {idx}/{total_files} ({idx*100//total_files}%)")
            print(f"成功: {success_count}, 失败: {len(failed_files)}")
            print(f"{'='*80}")
    
    # 最终总结
    print(f"\n\n{'='*80}")
    print("上传完成!")
    print(f"{'='*80}")
    print(f"总文件数: {total_files}")
    print(f"成功上传: {success_count}")
    print(f"失败数量: {len(failed_files)}")
    
    if failed_files:
        print(f"\n失败的文件列表:")
        for file_path, error_msg in failed_files:
            print(f"\n  文件: {file_path}")
            print(f"  错误: {error_msg}")
    
    # 返回适当的退出码
    sys.exit(0 if len(failed_files) == 0 else 1)


if __name__ == "__main__":
    main()

