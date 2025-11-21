import datetime
from copy import deepcopy
from abc import ABC, abstractmethod
from typing import Dict, List


class BaseTrainer(ABC):
    """支持二分类与多分类任务的抽象训练器"""

    def __init__(
            self,
            config: Dict,
            model: nn.Module,
            optimizer: optim.Optimizer,
            scheduler: optim.lr_scheduler._LRScheduler,
            writer: object,
    ):
        super().__init__()
        # 校验必要组件
        if not all([config, model, optimizer, scheduler, writer]):
            raise ValueError("config、model、optimizer、scheduler、writer 均为必填项")

        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.writer = writer

        # 新增：从配置中获取任务类型（默认二分类）
        self.is_multiclass = config.get('is_multiclass', False)
        self.metric_scoring = config.get('metric_scoring', 'acc')  # 指标类型

        # 定义不同任务类型的有效指标（子类可重写）
        self.valid_binary_metrics: List[str] = ['acc', 'auc', 'eer', 'ap']
        self.valid_multiclass_metrics: List[str] = ['acc', 'macro_f1', 'micro_f1', 'weighted_f1']

    @abstractmethod
    def speed_up(self):
        """加速配置（如混合精度、CUDA优化）"""
        pass

    @abstractmethod
    def setTrain(self):
        """设置训练模式"""
        self.model.train()
        if self.is_multiclass:
            self._check_multiclass_metric()

    @abstractmethod
    def setEval(self):
        """设置评估模式"""
        self.model.eval()
        if self.is_multiclass:
            self._check_multiclass_metric()

    def _check_multiclass_metric(self):
        """校验多分类指标是否合法"""
        if self.metric_scoring not in self.valid_multiclass_metrics:
            raise ValueError(
                f"多分类场景支持的指标：{self.valid_multiclass_metrics}，当前指标：{self.metric_scoring}"
            )

    def _check_binary_metric(self):
        """校验二分类指标是否合法"""
        if self.metric_scoring not in self.valid_binary_metrics:
            raise ValueError(
                f"二分类场景支持的指标：{self.valid_binary_metrics}，当前指标：{self.metric_scoring}"
            )

    @abstractmethod
    def load_ckpt(self, model_path: str):
        """加载检查点"""
        pass

    @abstractmethod
    def save_ckpt(
            self,
            dataset: str,
            epoch: int,
            iters: int,
            best: bool = False,
            metric: float = None
    ):
        """保存检查点，新增 metric 参数用于多分类场景"""
        pass

    @abstractmethod
    def inference(self, data_dict: Dict) -> Dict:
        """推理接口，返回包含多分类概率的结果"""
        outputs = self.model(data_dict)
        if self.is_multiclass:
            return {"logits": outputs, "probs": torch.softmax(outputs, dim=1)}
        else:
            return {"logits": outputs, "probs": torch.sigmoid(outputs)}