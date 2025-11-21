import os
import json
import yaml
import random
from collections import defaultdict


def generate_faceforensics_no_balance(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 1. 读取配置
    rearrange_config = config['rearrange']
    dataset_name = rearrange_config['dataset_name']  # FaceForensics++
    dataset_root = rearrange_config['dataset_root_path']
    output_file_path = rearrange_config['output_file_path']
    comp_level = rearrange_config['comp']  # 压缩级别，如"c23"
    label_dict = config['label_dict']  # 从配置中获取label映射

    # 2. 路径处理
    ff_root = os.path.join(dataset_root, dataset_name)
    output_path = os.path.join(output_file_path, f"{dataset_name}.json")
    print(f"===== 配置信息 =====")
    print(f"数据集名称: {dataset_name}")
    print(f"输出文件: {output_path}")
    print(f"压缩级别: {comp_level}")
    print(f"使用的label列表: {[k for k in label_dict.keys() if k.startswith('FF-')]}")
    print(f"====================")

    # 3. 定义label与文件夹的映射（保留FF-SH，删除FF-FH，新增FF-DFD）
    ff_label_to_folder = {
        "FF-real": "original_sequences/youtube",
        "FF-DF": "manipulated_sequences/Deepfakes",
        "FF-F2F": "manipulated_sequences/Face2Face",
        "FF-FS": "manipulated_sequences/FaceSwap",
        "FF-NT": "manipulated_sequences/NeuralTextures",
        "FF-SH": "manipulated_sequences/FaceShifter",  # 保留FF-SH（FaceShifter技术）
        "FF-DFD": "manipulated_sequences/DeepFakeDetection"  # 新增FF-DFD类别
    }
    valid_labels = [label for label in ff_label_to_folder.keys() if label in label_dict]
    print(f"有效label: {valid_labels}")

    # 4. 数据集划分参数
    split_ratio = rearrange_config.get('split_ratio', [0.7, 0.2, 0.1])
    max_images = rearrange_config.get('max_images_per_class', 32000)
    val_samples = rearrange_config.get('val_samples_per_class', 200)
    random_seed = rearrange_config.get('random_seed', 42)
    random.seed(random_seed)

    # 5. 初始化JSON结构
    # 结构：dataset_name → label → mode → compression → video → 帧信息
    dataset_dict = {dataset_name: {}}
    for label in valid_labels:
        dataset_dict[dataset_name][label] = {
            'train': {comp_level: {}},
            'val': {comp_level: {}},
            'test': {comp_level: {}}
        }

    # 6. 处理单个label的视频帧
    def process_label_samples(label):
        folder_path = ff_label_to_folder[label]
        class_base_path = os.path.join(ff_root, folder_path, comp_level, 'frames')

        if not os.path.isdir(class_base_path):
            print(f"⚠️  警告: {label} 路径不存在 → {class_base_path}")
            return {}

        video_frames_dict = {}
        total_frames = 0
        for video_folder in os.listdir(class_base_path):
            video_path = os.path.join(class_base_path, video_folder)
            if not os.path.isdir(video_path):
                continue

            frame_paths = []
            for img_name in os.listdir(video_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    abs_img_path = os.path.abspath(os.path.join(video_path, img_name))
                    frame_paths.append(abs_img_path)
                    total_frames += 1

            if frame_paths:
                video_frames_dict[video_folder] = frame_paths

        print(f"📊 {label} 统计：视频数={len(video_frames_dict)}，总帧数={total_frames}")

        # 裁剪超过max_images的帧
        if total_frames > max_images:
            frames_kept = 0
            new_video_frames_dict = {}
            for video_name, frames in video_frames_dict.items():
                keep_ratio = max_images / total_frames
                keep_num = max(1, int(len(frames) * keep_ratio))
                new_frames = random.sample(frames, keep_num)
                new_video_frames_dict[video_name] = new_frames
                frames_kept += keep_num
            video_frames_dict = new_video_frames_dict
            print(f"✂️  {label} 裁剪后：视频数={len(video_frames_dict)}，总帧数={frames_kept}")

        return video_frames_dict

    # 7. 处理所有有效label
    label_video_dict = {label: process_label_samples(label) for label in valid_labels}

    # 8. 划分数据集
    def split_label_dataset(video_frames_dict, label_name):
        video_list = list(video_frames_dict.keys())
        total_videos = len(video_list)
        if total_videos == 0:
            return {}, {}, {}

        train_size = int(total_videos * split_ratio[0])
        val_size = int(total_videos * split_ratio[1])
        test_size = total_videos - train_size - val_size

        random.shuffle(video_list)
        train_videos = video_list[:train_size]
        val_videos = video_list[train_size:train_size + val_size]
        test_videos = video_list[train_size + val_size:]

        train_dict = {v: video_frames_dict[v] for v in train_videos}
        val_dict = {v: video_frames_dict[v] for v in val_videos}
        test_dict = {v: video_frames_dict[v] for v in test_videos}

        train_frames = sum(len(f) for f in train_dict.values())
        val_frames = sum(len(f) for f in val_dict.values())
        test_frames = sum(len(f) for f in test_dict.values())
        print(f"🔪 {label_name} 划分：训练({len(train_dict)}视频/{train_frames}帧) | "
              f"验证({len(val_dict)}视频/{val_frames}帧) | 测试({len(test_dict)}视频/{test_frames}帧)")

        return train_dict, val_dict, test_dict

    # 9. 划分所有label的数据集
    print("\n===== 数据集划分 =====")
    label_split_dict = {}
    for label in valid_labels:
        label_split_dict[label] = split_label_dataset(label_video_dict[label], label)

    # 10. 填充JSON数据
    def fill_json_data(label, train_dict, val_dict, test_dict):
        # 填充训练集
        for video_name, frame_paths in train_dict.items():
            dataset_dict[dataset_name][label]['train'][comp_level][video_name] = {
                'label': label,
                'class_id': label_dict[label],
                'frames': frame_paths
            }

        # 填充验证集
        val_frames_kept = 0
        for video_name, frame_paths in val_dict.items():
            if val_frames_kept >= val_samples:
                break
            remaining = val_samples - val_frames_kept
            keep_frames = frame_paths[:remaining] if len(frame_paths) > remaining else frame_paths
            dataset_dict[dataset_name][label]['val'][comp_level][video_name] = {
                'label': label,
                'class_id': label_dict[label],
                'frames': keep_frames
            }
            val_frames_kept += len(keep_frames)
        print(f"📌 {label} 验证集保留：{val_frames_kept}帧（上限{val_samples}）")

        # 填充测试集
        for video_name, frame_paths in test_dict.items():
            dataset_dict[dataset_name][label]['test'][comp_level][video_name] = {
                'label': label,
                'class_id': label_dict[label],
                'frames': frame_paths
            }

    # 11. 填充所有label数据
    print("\n===== 填充JSON =====")
    for label in valid_labels:
        fill_json_data(label, *label_split_dict[label])

    # 12. 保存JSON文件
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset_dict, f, indent=4, ensure_ascii=False)

    # 13. 验证结构
    print(f"\n===== 生成完成 =====")
    print(f"✅ 文件：{output_path}")
    print(f"JSON结构（测试代码访问路径）:")
    print(f"dataset_info['{dataset_name}']['FF-real']['train']['{comp_level}'] → 正确层级")
    print(f"dataset_info['{dataset_name}']['FF-SH']['train']['{comp_level}'] → 保留的FaceShifter类别")
    print(f"dataset_info['{dataset_name}']['FF-DFD']['train']['{comp_level}'] → 新增的DeepFakeDetection类别")

    # 统计总样本
    total_train = sum(sum(len(f) for f in split[0].values()) for split in label_split_dict.values())
    total_val = sum(min(sum(len(f) for f in split[1].values()), val_samples) for split in label_split_dict.values())
    total_test = sum(sum(len(f) for f in split[2].values()) for split in label_split_dict.values())
    print(f"\n总样本：训练{total_train} | 验证{total_val} | 测试{total_test} | 总计{total_train+total_val+total_test}")


if __name__ == "__main__":
    generate_faceforensics_no_balance("./config.yaml")
