import os
import numpy as np
import cv2
import random
import datetime
import time
import yaml
import pickle
from tqdm import tqdm
from copy import deepcopy
from PIL import Image as pil_image
from metrics.utils import get_test_metrics
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.utils.data
import torch.optim as optim

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from dataset.ff_blend import FFBlendDataset
from dataset.fwa_blend import FWABlendDataset
from dataset.pair_dataset import pairDataset

from trainer.trainer import Trainer
from detectors import DETECTOR
from metrics.base_metrics_class import Recorder
from collections import defaultdict
import pandas as pd
import argparse
from logger import create_logger

os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str,
                    default='/data/Btask/DeepfakeBench1/training/config/detector/capsule_net.yaml',
                    help='path to detector YAML file')
parser.add_argument("--test_dataset", nargs="+")
parser.add_argument('--weights_path', type=str,
                    default='/data/Btask/DeepfakeBench1/training/weights/capsule_best.pth')
parser.add_argument('--dataset_mode', type=str, default='val', choices=['train', 'val', 'test'],
                    help='Specify dataset mode: train, val, or test')  # 新增参数
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

on_2060 = "2060" in torch.cuda.get_device_name()


def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config['cuda']:
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_testing_data(config):
    def get_data_loader(config, dataset_name, mode):
        # 打印数据集名称，确认是否正确
        print(f"加载数据集: {dataset_name}，模式: {mode}")

        # 确保配置中的数据集名称正确
        config = config.copy()

        # 根据模式设置相应的数据集配置
        if mode == 'train':
            config['train_dataset'] = [dataset_name]  # 确保是列表格式
        elif mode == 'val':
            config['val_dataset'] = [dataset_name]
        elif mode == 'test':
            config['test_dataset'] = [dataset_name]

        # 检查数据集 JSON 文件是否存在
        json_path = os.path.join(config['dataset_json_folder'], f"{dataset_name}.json")
        if not os.path.exists(json_path):
            print(f"警告: 数据集 {dataset_name} 的配置文件 {json_path} 不存在，将跳过此数据集")
            return None

        dataset = DeepfakeAbstractBaseDataset(
            config=config,
            mode=mode,
        )

        # 使用适合该模式的batch_size
        batch_size = config['train_batchSize'] if mode == 'train' else config['val_batchSize']

        data_loader = \
            torch.utils.data.DataLoader(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=(mode == 'train'),  # 训练集需要打乱顺序
                num_workers=int(config['workers']),
                collate_fn=dataset.collate_fn,  # 调用数据集自带的collate_fn
                drop_last=False
            )
        return data_loader

    data_loaders = {}

    # 根据模式选择使用哪个配置项中的数据集列表
    if args.dataset_mode == 'train':
        dataset_list = config.get('train_dataset', [])
    elif args.dataset_mode == 'val':
        dataset_list = config.get('val_dataset', [])
    elif args.dataset_mode == 'test':
        dataset_list = config.get('test_dataset', [])

    # 如果命令行指定了数据集，则覆盖配置文件中的设置
    if args.test_dataset and args.dataset_mode in ['val', 'test']:
        dataset_list = args.test_dataset

    # 打印当前模式和数据集列表
    print(f"当前模式: {args.dataset_mode}")
    print(f"数据集列表: {dataset_list}")

    # 过滤掉不存在的数据集
    valid_datasets = []
    for dataset_name in dataset_list:
        json_path = os.path.join(config['dataset_json_folder'], f"{dataset_name}.json")
        if os.path.exists(json_path):
            valid_datasets.append(dataset_name)
        else:
            print(f"警告: 数据集 {dataset_name} 的配置文件 {json_path} 不存在，将跳过此数据集")

    if not valid_datasets:
        raise ValueError(f"没有找到有效的数据集配置文件，请检查 {config['dataset_json_folder']} 目录")

    for dataset_name in valid_datasets:
        data_loader = get_data_loader(config, dataset_name, args.dataset_mode)
        if data_loader is not None:
            data_loaders[dataset_name] = data_loader

    return data_loaders


def choose_metric(config):
    metric_scoring = config['metric_scoring']
    if metric_scoring not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError('metric {} is not implemented'.format(metric_scoring))
    return metric_scoring


def generate_batch_data(model, data_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()  # 确保模型处于评估模式

    for batch_idx, data_dict in enumerate(data_loader):
        # 初始化存储列表
        prediction_list = []
        feature_list = []
        label_list = []

        # 数据移动到 GPU
        data_dict['image'] = data_dict['image'].to(device)
        data_dict['label'] = data_dict['label'].to(device)
        if 'landmark' in data_dict and data_dict['landmark'] is not None:
            data_dict['landmark'] = data_dict['landmark'].to(device)
        if 'mask' in data_dict and data_dict['mask'] is not None:
            data_dict['mask'] = data_dict['mask'].to(device)

        # 模型推理（无梯度计算）
        with torch.no_grad():
            predictions = model(data_dict)

        # 收集结果
        label_list.extend(data_dict['label'].cpu().numpy())
        prediction_list.extend(predictions['prob'].cpu().numpy())
        feature_list.extend(predictions['feat'].cpu().numpy())

        yield np.array(prediction_list), np.array(label_list), np.array(feature_list)


def test_one_dataset(model, data_loader):
    for batch_data in generate_batch_data(model, data_loader):
        yield batch_data


def test_epoch(model, test_data_loaders):
    model.eval()
    metrics_all_datasets = {}

    # 根据模式生成保存目录
    base_dir = 'npy/capsule'
    save_dir = f"{base_dir}_{args.dataset_mode}"
    os.makedirs(save_dir, exist_ok=True)

    for key, data_loader in test_data_loaders.items():
        # 初始化列表：确保y_pred、y_true、img_names从同一批次数据收集，保证对应关系
        prediction_lists = []
        feature_lists = []
        label_lists = []
        img_names = []  # 实时收集当前批次实际处理的图像名称

        # 遍历批次数据（直接获取data_dict，使用数据集自带的collate_fn输出）
        for batch_idx, data_dict in enumerate(tqdm(data_loader, desc=f"Processing {key}")):
            # 1. 数据移动到GPU
            data_dict['image'] = data_dict['image'].to(device)
            data_dict['label'] = data_dict['label'].to(device)
            if 'landmark' in data_dict and data_dict['landmark'] is not None:
                data_dict['landmark'] = data_dict['landmark'].to(device)
            if 'mask' in data_dict and data_dict['mask'] is not None:
                data_dict['mask'] = data_dict['mask'].to(device)

            # 2. 收集当前批次的图像名称（匹配abstract_dataset的collate_fn输出键'image_path'）
            current_batch_names = data_dict.get(
                'image_path',  # 与abstract_dataset.py的collate_fn输出键完全一致
                [f"unknown_{key}_{batch_idx}_{i}" for i in range(len(data_dict['label']))]  # 兜底机制
            )
            # 确保当前批次名称列表长度与标签长度一致
            assert len(current_batch_names) == len(data_dict['label']), \
                f"当前批次图像名称数量({len(current_batch_names)})与标签数量({len(data_dict['label'])})不匹配！"
            img_names.extend(current_batch_names)

            # 3. 模型推理（无梯度计算）
            with torch.no_grad():
                predictions = model(data_dict)

            # 4. 收集当前批次的预测结果和标签
            batch_probs = predictions['prob'].cpu().numpy()
            if batch_probs.ndim == 2 and batch_probs.shape[1] == 1:
                batch_probs = batch_probs.squeeze(axis=1)  # 展平为[N,]
            prediction_lists.extend(batch_probs.tolist())

            # 收集标签
            batch_labels = data_dict['label'].cpu().numpy()
            if batch_labels.ndim > 1:
                batch_labels = batch_labels.squeeze()
            label_lists.extend(batch_labels.tolist())

            # 收集特征
            batch_feats = predictions['feat'].cpu().numpy()
            feature_lists.extend(batch_feats.tolist())

        # 验证三列数据长度一致
        assert len(prediction_lists) == len(label_lists) == len(img_names), \
            f"数据长度不匹配：y_pred({len(prediction_lists)})、y_true({len(label_lists)})、img_names({len(img_names)})"

        # 转换为numpy数组（用于指标计算）
        prediction_arrays = np.asarray(prediction_lists)
        label_arrays = np.asarray(label_lists)

        # 计算数据集指标
        metric_one_dataset = get_test_metrics(
            y_pred=prediction_arrays,
            y_true=label_arrays,
            img_names=img_names
        )

        # 保存CSV
        df = pd.DataFrame({
            'y_pred': prediction_lists,
            'y_true': label_lists,
            'img_names': img_names
        })
        csv_path = f"{save_dir}/{key}_metrics_capsule.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"已保存 {key} 的结果到: {csv_path}")

        metrics_all_datasets[key] = metric_one_dataset

        # 打印当前数据集的指标（修复格式化错误）
        tqdm.write(f"\nDataset: {key}")
        for metric_name, metric_value in metric_one_dataset.items():
            # 处理numpy类型
            if isinstance(metric_value, np.ndarray):
                # 如果是单元素数组，转换为标量
                if metric_value.size == 1:
                    metric_value = metric_value.item()
                else:
                    # 对于多元素数组，取平均值或其他合适的汇总方式
                    metric_value = metric_value.mean()
            elif isinstance(metric_value, np.generic):
                # 处理numpy标量类型
                metric_value = metric_value.item()

            # 尝试格式化打印
            try:
                tqdm.write(f"{metric_name}: {metric_value:.6f}")
            except:
                # 无法格式化时直接打印原始值
                tqdm.write(f"{metric_name}: {metric_value}")

    return metrics_all_datasets


@torch.no_grad()
def inference(model, data_dict):
    predictions = model(data_dict, inference=True)
    return predictions


def main():
    # 解析选项并加载配置
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)
    if on_2060:
        config['lmdb_dir'] = r'I:\transform_2_lmdb'
        config['train_batchSize'] = 10
        config['workers'] = 0
    else:
        config['workers'] = 8
        config['lmdb_dir'] = r'./data/LMDBs'
    weights_path = None
    # 如果提供了参数，覆盖yaml设置
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    if args.weights_path:
        config['weights_path'] = args.weights_path
        weights_path = args.weights_path

    # 初始化种子
    init_seed(config)

    # 设置cudnn基准
    if config['cudnn']:
        cudnn.benchmark = True

    # 准备数据加载器
    data_loaders = prepare_testing_data(config)

    # 初始化模型
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    epoch = 0
    if weights_path:
        try:
            epoch = int(weights_path.split('/')[-1].split('.')[0].split('_')[2])
        except:
            epoch = 0
        ckpt = torch.load(weights_path, map_location=device)
        model.load_state_dict(ckpt, strict=True)
        print(f'===> 成功加载权重: {weights_path} (epoch: {epoch})')
    else:
        raise ValueError('===> 加载预训练权重失败：未指定weights_path（请通过--weights_path参数传入）')

    # 执行测试/评估
    print(f"\n开始 {args.dataset_mode} 模式评估...")
    metrics = test_epoch(model, data_loaders)

    # 打印结果保存目录
    base_dir = 'npy/capsule'
    save_dir = f"{base_dir}_{args.dataset_mode}"
    print(f"\n所有结果已保存到: {save_dir}")

    # 打印评估完成提示
    if args.dataset_mode == 'train':
        print('===> 训练数据评估完成!')
    elif args.dataset_mode == 'val':
        print('===> 验证数据评估完成!')
    elif args.dataset_mode == 'test':
        print('===> 测试数据评估完成!')


if __name__ == '__main__':
    main()
