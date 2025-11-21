#!/bin/bash

# 定义要执行的配置文件列表
CONFIG_FILES=(
    "xception.yaml"
    "srm.yaml"
    "f3net.yaml"
    "efficientnetb4.yaml"
    "core.yaml"
    "capsule_net.yaml"
)

# 训练数据集名称
TRAIN_DATASET="FaceForensics++"

# 遍历所有配置文件并执行训练命令
for config in "${CONFIG_FILES[@]}"; do
    # 提取文件名（不含扩展名）作为日志文件的一部分
    filename=$(basename "$config" .yaml)
    echo "开始执行 $config 的训练任务..."
    
    # 执行训练命令，输出日志到对应的文件
    nohup python train.py \
        --detector_path "./config/detector/$config" \
        --train_dataset "$TRAIN_DATASET" \
        > "nohup_${filename}.out" 2>&1 &
    
    # 记录进程ID，方便后续查看
    echo "任务 $config 已启动，进程ID: $!"
    echo "日志文件: nohup_${filename}.out"
    
    # 等待当前任务完成后再执行下一个（如果需要并行执行，可删除此句）
    wait $!
    echo "任务 $config 执行完毕"
    echo "----------------------------------------"
done

echo "所有训练任务已执行完毕"