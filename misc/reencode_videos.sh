#!/bin/bash

# 重新编码视频脚本
# 用法: ./reencode_videos.sh

# 配置
DATA_DIR="/home/tengbo/openpi/data/chicken_package_old"
FPS=15
NUM_WORKERS=4

# 检查是否安装了必要的工具
# if ! command -v ffmpeg &> /dev/null; then
#     echo "错误: 未找到 ffmpeg，请先安装"
#     exit 1
# fi

# if ! command -v python3 &> /dev/null; then
#     echo "错误: 未找到 python3"
#     exit 1
# fi

# # 检查是否安装了 tqdm
# python3 -c "import tqdm" 2>/dev/null
# if [ $? -ne 0 ]; then
#     echo "警告: 未安装 tqdm，正在安装..."
#     pip install tqdm
# fi

# 运行 Python 脚本
python3 reencode_videos.py \
    --input_dir "$DATA_DIR" \
    --fps $FPS \
    --num_workers $NUM_WORKERS

echo "重新编码完成！"

