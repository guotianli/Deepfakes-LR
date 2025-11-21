import os
import datetime
import logging
import numpy as np
from sklearn import metrics
from typing import Union
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn import DataParallel
from torch.utils.tensorboard import SummaryWriter

from metrics.base_metrics_class import calculate_metrics_for_train

from .base_detector import AbstractDetector
from detectors import DETECTOR
from networks import BACKBONE
from loss import LOSSFUNC
import random
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)


@DETECTOR.register_module(module_name='efficientnetb4')
class EfficientDetector(AbstractDetector):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = self.build_backbone(config)
        self.loss_func = self.build_loss(config)
        self.prob, self.label = [], []
        self.correct, self.total = 0, 0

    def build_backbone(self, config):
        # prepare the backbone
        backbone_class = BACKBONE[config['backbone_name']]
        model_config = config['backbone_config']
        model_config['pretrained'] = self.config['pretrained']
        backbone = backbone_class(model_config)
        if config['pretrained'] != 'None':
            logger.info('Load pretrained model successfully!')
        else:
            logger.info('No pretrained model.')
        return backbone

    def build_loss(self, config):
        # prepare the loss function
        loss_class = LOSSFUNC[config['loss_func']]
        loss_func = loss_class()
        return loss_func

    def features(self, data_dict: dict) -> torch.tensor:
        x = self.backbone.features(data_dict['image'])
        return x

    def classifier(self, features: torch.tensor) -> torch.tensor:
        return self.backbone.classifier(features)

    def get_losses(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label']
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)
        loss_dict = {'overall': loss}
        return loss_dict

    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        """计算训练批次的评估指标（仅计算配置中的指标）"""
        label = data_dict['label']
        pred = pred_dict['cls']
        metric_scoring = self.config['metric_scoring']  # 从配置中获取当前指标
        n_classes = pred.shape[1]
        classes = list(range(n_classes))  # 定义所有可能的类别 [0, 1, ..., n_classes-1]

        # 转换为numpy数组并过滤非法标签
        y_true = label.detach().cpu().numpy()
        y_pred = pred.detach().cpu().numpy()
        mask = np.logical_and(y_true >= 0, y_true < n_classes)
        y_true = y_true[mask]
        y_pred = y_pred[mask]

        metric_batch_dict = {'acc': 0.0, 'auc': 0.0, 'eer': 0.0, 'ap': 0.0}  # 初始化指标字典

        if len(y_true) == 0:
            logger.warning("当前批次无有效样本！")
            return metric_batch_dict

        # 打印当前批次的标签分布
        unique_labels, label_counts = np.unique(y_true, return_counts=True)
        logger.info(f"当前批次有效类别及数量：{dict(zip(unique_labels, label_counts))}")

        if metric_scoring == 'acc':
            # 计算准确率
            acc = (y_true == np.argmax(y_pred, axis=1)).mean()
            metric_batch_dict['acc'] = acc
            logger.info(f"计算指标：Accuracy = {acc:.4f}")
        elif metric_scoring == 'auc':
            # 计算AUC（处理多类别逻辑）
            if n_classes == 2:
                fpr, tpr, _ = metrics.roc_curve(y_true, y_pred[:, 1])
                auc = metrics.auc(fpr, tpr)
            else:
                y_true_bin = label_binarize(y_true, classes=classes)
                # 检查有效类别（同时有正负例）
                valid_classes = []
                for i in classes:
                    if np.sum(y_true_bin[:, i]) > 0 and np.sum(1 - y_true_bin[:, i]) > 0:
                        valid_classes.append(i)
                if valid_classes:
                    y_true_valid = y_true_bin[:, valid_classes]
                    y_pred_valid = y_pred[:, valid_classes]
                    auc = metrics.roc_auc_score(y_true_valid, y_pred_valid, average='macro', multi_class='ovr')
                else:
                    auc = 0.0  # 无有效类别时返回0
            metric_batch_dict['auc'] = auc
            logger.info(f"计算指标：AUC = {auc:.4f}")
        elif metric_scoring == 'ap':
            # 计算AP（多类别平均精度）
            ap_scores = []
            y_true_bin = label_binarize(y_true, classes=classes)
            for i in classes:
                if np.sum(y_true_bin[:, i]) > 0:
                    ap = metrics.average_precision_score(y_true_bin[:, i], y_pred[:, i])
                    ap_scores.append(ap)
            mean_ap = np.mean(ap_scores) if ap_scores else 0.0
            metric_batch_dict['ap'] = mean_ap
            logger.info(f"计算指标：AP = {mean_ap:.4f}")
        # 其他指标（如EER）可类似添加，此处省略

        return {k: v for k, v in metric_batch_dict.items() if k == metric_scoring or v != 0.0}

    def forward(self, data_dict: dict, inference=False) -> dict:
        features = self.features(data_dict)
        pred = self.classifier(features)

        # 根据类别数处理概率输出
        if self.config['backbone_config']['num_classes'] == 2:
            # 二分类场景：提取正类概率（索引1）
            prob = torch.softmax(pred, dim=1)[:, 1]  # 形状：(batch_size,)
            pred_dict = {'cls': pred, 'prob': prob, 'feat': features}
        else:
            # 多分类场景：保留完整概率分布
            prob = torch.softmax(pred, dim=1)  # 形状：(batch_size, num_classes)
            pred_dict = {'cls': pred, 'prob': prob, 'feat': features}

        if inference:
            # 保存概率和标签用于后续评估
            self.prob.append(prob.detach().cpu().numpy())
            self.label.append(data_dict['label'].detach().cpu().numpy())

            # 计算准确率
            _, prediction_class = torch.max(pred, 1)
            correct = (prediction_class == data_dict['label']).sum().item()
            self.correct += correct
            self.total += data_dict['label'].size(0)

        return pred_dict