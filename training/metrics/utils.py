from sklearn import metrics
import numpy as np
from sklearn.preprocessing import label_binarize


def parse_metric_for_print(metric_dict):
    if metric_dict is None:
        return "\n"

    _str = str
    output = "\n"
    output += "================================ Each dataset best metric ================================ \n"

    for key, value in metric_dict.items():
        if key != 'avg':
            output = output + f"| {key}: "
            for k, v in value.items():
                if isinstance(v, (int, float, np.number)):
                    v = f"{v:.4f}"
                else:
                    v = _str(v)
                output = output + f" {k}={v} "
            output = output + "| \n"
        else:
            output += "============================================================================================= \n"
            output += "================================== Average best metric ====================================== \n"
            avg_dict = value
            for avg_key, avg_value in avg_dict.items():
                if avg_key == 'dataset_dict':
                    for key, value in avg_value.items():
                        output = output + f"| {key}: {value} | \n"
                else:
                    if isinstance(avg_value, (int, float, np.number)):
                        avg_value = f"{avg_value:.4f}"
                    else:
                        avg_value = _str(avg_value)
                    output = output + f"| avg {avg_key}: {avg_value} | \n"
    output += "============================================================================================="
    return output


def get_test_metrics(y_pred, y_true, img_names, is_multiclass=True):
    """计算测试指标，支持二分类和多分类"""
    print(f"[DEBUG] 使用{'多分类' if is_multiclass else '二分类'}逻辑")

    y_pred = np.array(y_pred).squeeze()
    y_true = np.array(y_true).squeeze()
    results = {}

    unique_classes = np.unique(y_true)
    print(f"[DEBUG] 数据集中存在的类别: {unique_classes}")

    # 处理二分类概率值为多分类格式
    if y_pred.ndim == 1:
        if is_multiclass:
            y_pred = np.column_stack((1 - y_pred, y_pred))
            print(f"[DEBUG] 将二分类概率转换为多分类格式，形状: {y_pred.shape}")
    elif y_pred.shape[1] == 2 and not is_multiclass:
        y_pred = y_pred[:, 1]
        print(f"[DEBUG] 从多分类格式提取二分类正类概率，形状: {y_pred.shape}")

    prediction_class = np.argmax(y_pred, axis=1) if y_pred.ndim > 1 else (y_pred > 0.5).astype(int)

    # 基本指标
    acc = metrics.accuracy_score(y_true, prediction_class)
    macro_f1 = metrics.f1_score(y_true, prediction_class, average='macro')

    # AP计算
    if is_multiclass:
        if len(unique_classes) == 2 and 0 in unique_classes and 1 in unique_classes:
            print("[DEBUG] 二分类场景，手动构建标签二值化矩阵")
            y_true_bin = np.zeros((len(y_true), 2))
            y_true_bin[np.arange(len(y_true)), y_true] = 1
        else:
            print("[DEBUG] 多分类场景，使用label_binarize")
            y_true_bin = label_binarize(y_true, classes=unique_classes)

        print(f"[DEBUG] y_true_bin形状: {y_true_bin.shape}")

        ap_scores = []
        for c in range(y_true_bin.shape[1]):
            if np.sum(y_true_bin[:, c]) > 0:
                ap = metrics.average_precision_score(y_true_bin[:, c], y_pred[:, c])
                ap_scores.append(ap)
        ap = np.mean(ap_scores) if ap_scores else 0.0
    else:
        ap = metrics.average_precision_score(y_true, y_pred)

    results.update({'acc': acc, 'macro_f1': macro_f1, 'ap': ap})

    # AUC计算
    if is_multiclass:
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for c in range(y_true_bin.shape[1]):
            if np.sum(y_true_bin[:, c]) > 0:
                fpr[c], tpr[c], _ = metrics.roc_curve(y_true_bin[:, c], y_pred[:, c])
                roc_auc[c] = metrics.auc(fpr[c], tpr[c])
        auc = np.mean(list(roc_auc.values())) if roc_auc else 0.5
    else:
        fpr, tpr, _ = metrics.roc_curve(y_true, y_pred)
        auc = metrics.auc(fpr, tpr)

    results['auc'] = auc

    # 视频级别指标
    if img_names and isinstance(img_names[0], list):
        if is_multiclass:
            video_metrics = _get_video_metrics_multiclass(img_names, prediction_class, y_true)
        else:
            video_auc, video_eer = _get_video_metrics_binary_correct_path(img_names, y_pred, y_true)
            video_metrics = {'video_auc': video_auc, 'video_eer': video_eer}
        results.update(video_metrics)

    results.update({'pred': y_pred, 'label': y_true, 'is_multiclass': is_multiclass})
    return results


def _get_video_metrics_multiclass(image_paths, prediction_class, y_true):
    '''处理多分类视频级别指标'''
    video_to_preds = {}
    video_to_labels = {}

    for path, pred, label in zip(image_paths, prediction_class, y_true):
        parts = path.split('/') if '/' in path else path.split('\\')
        video_name = parts[-1]

        if video_name not in video_to_preds:
            video_to_preds[video_name] = []
            video_to_labels[video_name] = []

        video_to_preds[video_name].append(pred)
        video_to_labels[video_name].append(label)

    video_metrics = {}
    for video_name in video_to_preds:
        preds = np.array(video_to_preds[video_name])
        labels = np.array(video_to_labels[video_name])

        video_pred = np.bincount(preds).argmax()
        video_true = np.bincount(labels).argmax()

        video_acc = 1.0 if video_pred == video_true else 0.0
        video_macro_f1 = metrics.f1_score(labels, preds, average='macro') if len(np.unique(labels)) > 1 else 1.0

        video_metrics[video_name] = {
            'video_acc': video_acc,
            'video_macro_f1': video_macro_f1
        }

    avg_video_acc = np.mean([m['video_acc'] for m in video_metrics.values()]) if video_metrics else 0.5
    avg_video_macro_f1 = np.mean([m['video_macro_f1'] for m in video_metrics.values()]) if video_metrics else 0.5

    return {
        'video_acc': avg_video_acc,
        'video_macro_f1': avg_video_macro_f1
    }


def _get_video_metrics_binary_correct_path(image_paths, pred_scores, labels):
    '''处理二分类视频级别指标，增强对边缘情况的处理'''
    video_to_scores = {}
    video_to_labels = {}

    for path, score, label in zip(image_paths, pred_scores, labels):
        parts = path.split('/') if '/' in path else path.split('\\')
        video_name = parts[-1]

        if video_name not in video_to_scores:
            video_to_scores[video_name] = []
            video_to_labels[video_name] = []

        video_to_scores[video_name].append(score)
        video_to_labels[video_name].append(label)

    video_metrics = {}
    valid_videos = 0
    total_eer = 0.0
    total_auc = 0.0

    for video_name in video_to_scores:
        scores = np.array(video_to_scores[video_name])
        labels = np.array(video_to_labels[video_name])

        # 视频级别预测和真实标签
        video_score = np.mean(scores)
        video_label = labels[0] if len(labels) > 0 else 0  # 防御性编程

        # 计算视频级别AUC
        if len(np.unique(labels)) > 1:
            try:
                video_auc = metrics.roc_auc_score(labels, scores)
            except Exception as e:
                print(f"[警告] 计算视频 {video_name} 的AUC时出错: {e}")
                video_auc = 0.5
        else:
            video_auc = 0.5  # 只有一类样本时AUC为0.5

        # 计算视频级别EER
        if len(np.unique(labels)) > 1:
            try:
                # 尝试使用sklearn的eer函数
                if hasattr(metrics, 'eer'):
                    video_eer = metrics.eer(labels, scores)[0]
                else:
                    # 自定义EER计算，增加对全相同分数的处理
                    fpr, tpr, thresholds = metrics.roc_curve(labels, scores, pos_label=1)
                    fnr = 1 - tpr

                    # 处理全相同分数的情况
                    if np.all(fpr == 0) or np.all(fpr == 1):
                        video_eer = 0.5
                    else:
                        # 寻找最小绝对差的索引，处理NaN情况
                        mask = ~np.isnan(fnr - fpr)
                        if np.any(mask):
                            min_idx = np.nanargmin(np.abs(fnr[mask] - fpr[mask]))
                            video_eer = fpr[mask][min_idx]
                        else:
                            video_eer = 0.5
            except Exception as e:
                print(f"[警告] 计算视频 {video_name} 的EER时出错: {e}")
                video_eer = 0.5
        else:
            video_eer = 0.5  # 只有一类样本时EER为0.5

        video_metrics[video_name] = {
            'video_auc': video_auc,
            'video_eer': video_eer
        }
        valid_videos += 1
        total_eer += video_eer
        total_auc += video_auc

    # 计算平均指标，处理没有有效视频的情况
    avg_video_auc = total_auc / valid_videos if valid_videos > 0 else 0.5
    avg_video_eer = total_eer / valid_videos if valid_videos > 0 else 0.5

    return avg_video_auc, avg_video_eer