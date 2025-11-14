#!/usr/bin/env python3
"""
合并多个数据文件夹的脚本
参数：
- output_dir: 合并后的输出目录
- input_dirs: 需要合并的各个文件夹路径列表
python scripts/merge.py data/tube_merge data/tube_1110 data/tube_1111
"""

import os
import json
import shutil
import argparse
from typing import List, Dict, Tuple
import glob
import pyarrow as pa
import pyarrow.parquet as pq


def merge_data_chunks(input_dirs: List[str], output_dir: str):
    """合并data/chunk目录下的parquet文件，仅保留chunk-000"""
    output_data_dir = os.path.join(output_dir, "data")
    os.makedirs(output_data_dir, exist_ok=True)

    target_chunk_path = os.path.join(output_data_dir, "chunk-000")
    os.makedirs(target_chunk_path, exist_ok=True)

    # 统计已有episode数量（仅基于chunk-000）
    existing_parquet_files = sorted(
        glob.glob(os.path.join(target_chunk_path, "episode_*.parquet"))
    )
    episode_offset = len(existing_parquet_files)

    for input_dir in input_dirs:
        data_dir = os.path.join(input_dir, "data")
        if not os.path.exists(data_dir):
            print(f"Warning: {data_dir} does not exist, skipping...")
            continue

        # 找到所有chunk目录并收集其中的parquet文件
        chunk_dirs = sorted(
            d
            for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d)) and d.startswith("chunk-")
        )

        for chunk_dir in chunk_dirs:
            source_chunk_path = os.path.join(data_dir, chunk_dir)
            parquet_files = sorted(
                glob.glob(os.path.join(source_chunk_path, "episode_*.parquet"))
            )

            for parquet_file in parquet_files:
                new_filename = f"episode_{episode_offset:06d}.parquet"
                target_file = os.path.join(target_chunk_path, new_filename)
                # 读取并重写 Parquet 中的 episode_index 列，确保与新文件名一致
                try:
                    table = pq.read_table(parquet_file)
                    # 如果不存在 episode_index 列，则创建；否则覆盖为新的索引值
                    num_rows = table.num_rows
                    new_index_array = pa.array([episode_offset] * num_rows, type=pa.int64())
                    if "episode_index" in table.schema.names:
                        col_idx = table.schema.get_field_index("episode_index")
                        table = table.set_column(col_idx, "episode_index", new_index_array)
                    else:
                        table = table.append_column("episode_index", new_index_array)
                    pq.write_table(table, target_file)
                except Exception as e:
                    print(f"Error rewriting episode_index for {parquet_file}: {e}")
                    print("Falling back to raw copy without rewrite.")
                    shutil.copy2(parquet_file, target_file)
                episode_offset += 1

    return episode_offset


def merge_videos(input_dirs: List[str], output_dir: str):
    """合并videos/chunk目录下的视频文件，仅保留chunk-000"""
    output_videos_dir = os.path.join(output_dir, "videos")
    os.makedirs(output_videos_dir, exist_ok=True)

    target_chunk_path = os.path.join(output_videos_dir, "chunk-000")
    os.makedirs(target_chunk_path, exist_ok=True)

    # 统计已有episode数量（从第一个camera目录获取）
    episode_offset = 0
    existing_camera_dirs = sorted(
        d
        for d in os.listdir(target_chunk_path)
        if os.path.isdir(os.path.join(target_chunk_path, d))
    )
    if existing_camera_dirs:
        reference_camera = existing_camera_dirs[0]
        existing_videos = sorted(
            glob.glob(os.path.join(target_chunk_path, reference_camera, "episode_*.mp4"))
        )
        episode_offset = len(existing_videos)

    for input_dir in input_dirs:
        videos_dir = os.path.join(input_dir, "videos")
        if not os.path.exists(videos_dir):
            print(f"Warning: {videos_dir} does not exist, skipping...")
            continue

        # 找到所有chunk目录
        chunk_dirs = sorted(
            d
            for d in os.listdir(videos_dir)
            if os.path.isdir(os.path.join(videos_dir, d)) and d.startswith("chunk-")
        )

        for chunk_dir in chunk_dirs:
            source_chunk_path = os.path.join(videos_dir, chunk_dir)
            camera_dirs = sorted(
                d
                for d in os.listdir(source_chunk_path)
                if os.path.isdir(os.path.join(source_chunk_path, d))
            )

            if not camera_dirs:
                continue

            # 收集每个camera的文件列表，使用第一个camera作为参考顺序
            camera_files = {}
            reference_camera = camera_dirs[0]
            reference_files = sorted(
                glob.glob(os.path.join(source_chunk_path, reference_camera, "episode_*.mp4"))
            )
            if not reference_files:
                continue
            camera_files[reference_camera] = reference_files

            for camera_dir in camera_dirs[1:]:
                files = sorted(
                    glob.glob(os.path.join(source_chunk_path, camera_dir, "episode_*.mp4"))
                )
                camera_files[camera_dir] = files

            for idx, _ in enumerate(reference_files):
                new_episode_index = episode_offset
                for camera_dir, files in camera_files.items():
                    if idx >= len(files):
                        print(
                            f"Warning: {camera_dir} in {source_chunk_path} lacks episode {idx}, skipping..."
                        )
                        continue
                    source_file = files[idx]
                    target_camera_path = os.path.join(target_chunk_path, camera_dir)
                    os.makedirs(target_camera_path, exist_ok=True)
                    new_filename = f"episode_{new_episode_index:06d}.mp4"
                    target_file = os.path.join(target_camera_path, new_filename)
                    shutil.copy2(source_file, target_file)

                episode_offset += 1

    return episode_offset


def merge_meta_info(input_dirs: List[str], output_dir: str):
    """合并meta/info.json文件"""
    output_meta_dir = os.path.join(output_dir, "meta")
    os.makedirs(output_meta_dir, exist_ok=True)
    
    output_info_file = os.path.join(output_meta_dir, "info.json")
    
    # 如果输出文件已存在，先读取已有数据
    merged_info = None
    total_episodes = 0
    total_frames = 0
    total_videos = 0
    total_tasks = 0
    split_segments: Dict[str, List[Tuple[int, int]]] = {}
    
    if os.path.exists(output_info_file):
        with open(output_info_file, 'r') as f:
            merged_info = json.load(f)
            total_episodes = merged_info.get("total_episodes", 0)
            total_frames = merged_info.get("total_frames", 0)
            total_videos = merged_info.get("total_videos", 0)
            total_tasks = merged_info.get("total_tasks", 0)
            for split_name, range_str in merged_info.get("splits", {}).items():
                segments = []
                for part in str(range_str).split(','):
                    part = part.strip()
                    if not part:
                        continue
                    start_str, end_str = part.split(':')
                    segments.append((int(start_str), int(end_str)))
                if segments:
                    split_segments[split_name] = segments
    
    # 收集所有输入目录的info.json
    for input_dir in input_dirs:
        info_file = os.path.join(input_dir, "meta", "info.json")
        if not os.path.exists(info_file):
            print(f"Warning: {info_file} does not exist, skipping...")
            continue
        
        with open(info_file, 'r') as f:
            info = json.load(f)
        
        if merged_info is None:
            merged_info = info.copy()
        
        dataset_offset = total_episodes
        total_episodes += info.get("total_episodes", 0)
        total_frames += info.get("total_frames", 0)
        total_videos += info.get("total_videos", 0)
        total_tasks += info.get("total_tasks", 0)

        splits = info.get("splits", {})
        for split_name, range_str in splits.items():
            for part in str(range_str).split(','):
                part = part.strip()
                if not part:
                    continue
                start_str, end_str = part.split(':')
                start = int(start_str)
                end = int(end_str)
                new_start = dataset_offset + start
                new_end = dataset_offset + end
                split_segments.setdefault(split_name, []).append((new_start, new_end))
    
    # 更新合并后的统计信息
    if merged_info:
        merged_info["total_episodes"] = total_episodes
        merged_info["total_frames"] = total_frames
        merged_info["total_videos"] = total_videos
        merged_info["total_chunks"] = 1 if total_episodes > 0 else 0
        merged_info["total_tasks"] = total_tasks
        
        # 合并并排序split区间
        merged_splits: Dict[str, str] = {}
        for split_name, segments in split_segments.items():
            if not segments:
                continue
            sorted_segments = sorted(segments, key=lambda x: x[0])
            merged_ranges = []
            for start, end in sorted_segments:
                if not merged_ranges:
                    merged_ranges.append([start, end])
                    continue
                last_start, last_end = merged_ranges[-1]
                if start <= last_end:
                    merged_ranges[-1][1] = max(last_end, end)
                else:
                    merged_ranges.append([start, end])
            merged_splits[split_name] = ",".join(f"{start}:{end}" for start, end in merged_ranges)

        merged_info["splits"] = merged_splits
        
        # 保存合并后的info.json
        output_info_file = os.path.join(output_meta_dir, "info.json")
        with open(output_info_file, 'w') as f:
            json.dump(merged_info, f, indent=4)
    
    return merged_info


def merge_episodes(input_dirs: List[str], output_dir: str):
    """合并meta/episodes.jsonl文件"""
    output_meta_dir = os.path.join(output_dir, "meta")
    os.makedirs(output_meta_dir, exist_ok=True)
    
    output_episodes_file = os.path.join(output_meta_dir, "episodes.jsonl")
    
    # 如果文件已存在，先读取已有数据
    existing_episodes = []
    if os.path.exists(output_episodes_file):
        with open(output_episodes_file, 'r') as f:
            for line in f:
                if line.strip():
                    existing_episodes.append(json.loads(line))
    
    episode_offset = 0

    # 写入已有数据和新数据，重新分配连续的episode_index
    with open(output_episodes_file, 'w') as out_f:
        for episode_data in existing_episodes:
            episode_data["episode_index"] = episode_offset
            out_f.write(json.dumps(episode_data) + '\n')
            episode_offset += 1

        for input_dir in input_dirs:
            episodes_file = os.path.join(input_dir, "meta", "episodes.jsonl")
            if not os.path.exists(episodes_file):
                print(f"Warning: {episodes_file} does not exist, skipping...")
                continue

            with open(episodes_file, 'r') as in_f:
                for line in in_f:
                    if line.strip():
                        episode_data = json.loads(line)
                        episode_data["episode_index"] = episode_offset
                        out_f.write(json.dumps(episode_data) + '\n')
                        episode_offset += 1

    return episode_offset


def merge_episodes_stats(input_dirs: List[str], output_dir: str):
    """合并meta/episodes_stats.jsonl文件"""
    output_meta_dir = os.path.join(output_dir, "meta")
    os.makedirs(output_meta_dir, exist_ok=True)
    
    output_stats_file = os.path.join(output_meta_dir, "episodes_stats.jsonl")
    
    # 如果文件已存在，先读取已有数据
    existing_stats = []
    if os.path.exists(output_stats_file):
        with open(output_stats_file, 'r') as f:
            for line in f:
                if line.strip():
                    existing_stats.append(json.loads(line))
    
    episode_offset = 0

    # 写入已有数据和新数据，重新分配连续的episode_index
    with open(output_stats_file, 'w') as out_f:
        for stats_data in existing_stats:
            stats_data["episode_index"] = episode_offset
            out_f.write(json.dumps(stats_data) + '\n')
            episode_offset += 1

        for input_dir in input_dirs:
            stats_file = os.path.join(input_dir, "meta", "episodes_stats.jsonl")
            if not os.path.exists(stats_file):
                print(f"Warning: {stats_file} does not exist, skipping...")
                continue

            with open(stats_file, 'r') as in_f:
                for line in in_f:
                    if line.strip():
                        stats_data = json.loads(line)
                        stats_data["episode_index"] = episode_offset
                        out_f.write(json.dumps(stats_data) + '\n')
                        episode_offset += 1

    return episode_offset


def merge_tasks(input_dirs: List[str], output_dir: str):
    """合并meta/tasks.jsonl文件"""
    output_meta_dir = os.path.join(output_dir, "meta")
    os.makedirs(output_meta_dir, exist_ok=True)
    
    output_tasks_file = os.path.join(output_meta_dir, "tasks.jsonl")
    task_offset = 0
    seen_tasks = {}  # task -> task_index mapping
    
    # 如果文件已存在，先读取已有数据
    existing_tasks = []
    if os.path.exists(output_tasks_file):
        with open(output_tasks_file, 'r') as f:
            for line in f:
                if line.strip():
                    task_data = json.loads(line)
                    existing_tasks.append(task_data)
                    task_name = task_data.get("task", "")
                    task_index = task_data.get("task_index", task_offset)
                    seen_tasks[task_name] = task_index
                    task_offset = max(task_offset, task_index + 1)
    
    with open(output_tasks_file, 'w') as out_f:
        # 先写入已有数据
        for task_data in existing_tasks:
            out_f.write(json.dumps(task_data) + '\n')
        
        # 然后写入新数据
        for input_dir in input_dirs:
            tasks_file = os.path.join(input_dir, "meta", "tasks.jsonl")
            if not os.path.exists(tasks_file):
                print(f"Warning: {tasks_file} does not exist, skipping...")
                continue
            
            with open(tasks_file, 'r') as in_f:
                for line in in_f:
                    if line.strip():
                        task_data = json.loads(line)
                        task_name = task_data.get("task", "")
                        
                        # 如果任务已经存在，使用相同的task_index
                        if task_name in seen_tasks:
                            new_task_index = seen_tasks[task_name]
                        else:
                            new_task_index = task_offset
                            seen_tasks[task_name] = new_task_index
                            task_offset += 1
                        
                        task_data["task_index"] = new_task_index
                        out_f.write(json.dumps(task_data) + '\n')
    
    return len(seen_tasks)


def main():
    parser = argparse.ArgumentParser(description="合并多个数据文件夹")
    parser.add_argument("output_dir", type=str, help="合并后的输出目录")
    parser.add_argument("input_dirs", nargs="+", help="需要合并的各个文件夹路径")
    
    args = parser.parse_args()
    
    output_dir = args.output_dir
    input_dirs = args.input_dirs
    
    print(f"开始合并数据到: {output_dir}")
    print(f"输入目录: {input_dirs}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 合并各个部分
    print("\n1. 合并data/chunk文件...")
    data_episodes = merge_data_chunks(input_dirs, output_dir)
    print(f"   合并了 {data_episodes} 个episode数据文件")
    
    print("\n2. 合并videos文件...")
    video_episodes = merge_videos(input_dirs, output_dir)
    print(f"   合并了 {video_episodes} 个episode视频文件")
    
    print("\n3. 合并meta/info.json...")
    merge_meta_info(input_dirs, output_dir)
    print("   完成")
    
    print("\n4. 合并meta/episodes.jsonl...")
    episodes_count = merge_episodes(input_dirs, output_dir)
    print(f"   合并了 {episodes_count} 个episodes")
    
    print("\n5. 合并meta/episodes_stats.jsonl...")
    stats_count = merge_episodes_stats(input_dirs, output_dir)
    print(f"   合并了 {stats_count} 个episode统计信息")
    
    print("\n6. 合并meta/tasks.jsonl...")
    tasks_count = merge_tasks(input_dirs, output_dir)
    print(f"   合并了 {tasks_count} 个任务")
    
    
    print(f"\n合并完成！输出目录: {output_dir}")


if __name__ == "__main__":
    main()

