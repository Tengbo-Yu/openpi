#!/usr/bin/env python3
"""
逐个文件上传到 Hugging Face，保持文件树结构
"""
import os
import sys
from pathlib import Path
from typing import List, Tuple

try:
    from huggingface_hub import HfApi, create_repo
except ImportError:
    print("错误: 未安装 huggingface_hub 库")
    print("请运行: pip install huggingface_hub")
    sys.exit(1)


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


def upload_file_to_huggingface(
    api: HfApi,
    repo_id: str,
    local_file: str,
    remote_path: str,
    repo_type: str = "model"
) -> Tuple[bool, str]:
    """
    上传单个文件到 Hugging Face
    
    Args:
        api: HfApi 实例
        repo_id: Hugging Face 仓库ID (如 "username/model-name")
        local_file: 本地文件完整路径
        remote_path: 远程路径（保持文件树结构）
        repo_type: 仓库类型 ("model", "dataset", "space")
    
    Returns:
        (success, message): 上传是否成功和消息
    """
    try:
        print(f"正在上传: {remote_path}")
        
        api.upload_file(
            path_or_fileobj=local_file,
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type=repo_type,
        )
        
        return True, f"✓ 成功: {remote_path}"
            
    except Exception as e:
        return False, f"✗ 失败: {remote_path}\n错误: {str(e)}"


def upload_folder_to_huggingface(
    api: HfApi,
    repo_id: str,
    folder_path: str,
    path_in_repo: str = None,
    repo_type: str = "model"
) -> Tuple[bool, str]:
    """
    上传整个文件夹到 Hugging Face（更高效的方式）
    
    Args:
        api: HfApi 实例
        repo_id: Hugging Face 仓库ID
        folder_path: 本地文件夹路径
        path_in_repo: 远程路径前缀
        repo_type: 仓库类型
    
    Returns:
        (success, message): 上传是否成功和消息
    """
    try:
        print(f"正在上传文件夹: {folder_path}")
        print(f"远程路径: {path_in_repo or '(根目录)'}")
        
        api.upload_folder(
            folder_path=folder_path,
            repo_id=repo_id,
            repo_type=repo_type,
            path_in_repo=path_in_repo,
        )
        
        return True, f"✓ 成功上传文件夹"
            
    except Exception as e:
        return False, f"✗ 失败: {str(e)}"


def main():
    # ============ 配置参数 ============
    # 请修改以下参数
    REPO_ID = "JackYuuuu/pi05_ruler"  # 修改为你的 Hugging Face 仓库ID
    SOURCE_DIR = "/data0/tengbo/openpi/checkpoints/pi05_full_ruler/pi05_ruler_500/20000"
    TOKEN = None  # 可以设置为你的 token，或使用 huggingface-cli login
    
    # 远程基础路径（可以为 None 表示上传到根目录，或指定子目录如 "20000"）
    REMOTE_BASE = "20000"
    
    # 上传模式: "folder" (整个文件夹一次上传，推荐) 或 "file" (逐个文件上传)
    UPLOAD_MODE = "folder"
    
    REPO_TYPE = "model"  # "model", "dataset", 或 "space"
    # ==================================
    
    # 检查源目录是否存在
    if not os.path.exists(SOURCE_DIR):
        print(f"错误: 源目录不存在: {SOURCE_DIR}")
        sys.exit(1)
    
    print(f"开始上传到 Hugging Face 仓库: {REPO_ID}")
    print(f"源目录: {SOURCE_DIR}")
    print(f"远程基础路径: {REMOTE_BASE or '(根目录)'}")
    print(f"上传模式: {UPLOAD_MODE}")
    print("=" * 80)
    
    # 初始化 HfApi
    try:
        api = HfApi(token=TOKEN)
        # 测试连接
        user_info = api.whoami()
        print(f"已登录用户: {user_info['name']}")
    except Exception as e:
        print(f"错误: 无法连接到 Hugging Face")
        print(f"详细信息: {str(e)}")
        print("\n请确保:")
        print("1. 已安装 huggingface_hub: pip install huggingface_hub")
        print("2. 已登录: huggingface-cli login")
        print("3. 或在脚本中设置 TOKEN 变量")
        sys.exit(1)
    
    # 尝试创建仓库（如果不存在）
    try:
        print(f"\n检查/创建仓库: {REPO_ID}")
        create_repo(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            exist_ok=True,
            token=TOKEN
        )
        print(f"✓ 仓库准备就绪")
    except Exception as e:
        print(f"警告: 创建仓库时出错: {str(e)}")
        print("继续尝试上传...")
    
    print("\n" + "=" * 80)
    
    if UPLOAD_MODE == "folder":
        # 文件夹模式：一次性上传整个文件夹（推荐，更快）
        print("\n使用文件夹模式上传（推荐）\n")
        success, message = upload_folder_to_huggingface(
            api=api,
            repo_id=REPO_ID,
            folder_path=SOURCE_DIR,
            path_in_repo=REMOTE_BASE,
            repo_type=REPO_TYPE
        )
        
        print(f"\n{message}")
        
        if success:
            print(f"\n{'='*80}")
            print("上传完成!")
            print(f"{'='*80}")
            print(f"仓库地址: https://huggingface.co/{REPO_ID}")
            sys.exit(0)
        else:
            sys.exit(1)
    
    else:
        # 文件模式：逐个文件上传
        print("\n使用逐文件模式上传\n")
        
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
            if REMOTE_BASE:
                remote_path = os.path.join(REMOTE_BASE, rel_path)
            else:
                remote_path = rel_path
            
            print(f"\n[{idx}/{total_files}] 处理文件:")
            print(f"  本地: {file_path}")
            print(f"  远程: {remote_path}")
            
            # 上传文件
            success, message = upload_file_to_huggingface(
                api=api,
                repo_id=REPO_ID,
                local_file=file_path,
                remote_path=remote_path,
                repo_type=REPO_TYPE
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
        print(f"\n仓库地址: https://huggingface.co/{REPO_ID}")
        
        if failed_files:
            print(f"\n失败的文件列表:")
            for file_path, error_msg in failed_files:
                print(f"\n  文件: {file_path}")
                print(f"  错误: {error_msg}")
        
        # 返回适当的退出码
        sys.exit(0 if len(failed_files) == 0 else 1)


if __name__ == "__main__":
    main()
