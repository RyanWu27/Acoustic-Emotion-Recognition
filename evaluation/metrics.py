"""项目所有实验共用的分类评估函数。

confusion matrix 的行是真实标签，列是预测标签。
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


LABEL_IDS = (0, 1, 2, 3, 4, 5)
LABEL_NAMES = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")


def evaluate_classification(y_true, y_pred):
    """根据真实标签和预测标签计算项目统一的分类指标。

    y_true 和 y_pred 都应是一维 class ID 序列，每个元素对应一个录音。
    返回值是可以保存为 JSON 的字典。
    """

    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)

    if true_array.ndim != 1 or pred_array.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if len(true_array) == 0:
        raise ValueError("y_true and y_pred must not be empty")
    if len(true_array) != len(pred_array):
        raise ValueError("y_true and y_pred must have the same length")

    allowed_labels = set(LABEL_IDS)
    observed_labels = set(true_array.tolist()) | set(pred_array.tolist())
    invalid_labels = observed_labels - allowed_labels
    if invalid_labels:
        raise ValueError(
            f"unknown class ID(s): {sorted(invalid_labels)}; "
            f"expected one of {list(LABEL_IDS)}"
        )

    precision, recall, f1, support = precision_recall_fscore_support(
        true_array,
        pred_array,
        labels=list(LABEL_IDS),
        zero_division=0,
    )
    matrix = confusion_matrix(true_array, pred_array, labels=list(LABEL_IDS))

    per_class = {}

    for index in range(len(LABEL_NAMES)):
        name = LABEL_NAMES[index]

        per_class[name] = {}

        per_class[name]["precision"] = float(precision[index])
        per_class[name]["recall"] = float(recall[index])
        per_class[name]["f1"] = float(f1[index])
        per_class[name]["support"] = int(support[index])

    return {
        "n_samples": int(len(true_array)), # 记录参与 evaluation 的样本数量。
        "accuracy": float(accuracy_score(true_array, pred_array)),
        "macro_f1": float(np.mean(f1)), # 计算 macro F1 score，等于各类 F1 score 的算术平均。
        "per_class": per_class, # 记录每个类别的 precision、recall、f1 和 support。
        "confusion_matrix": matrix.tolist(), # 保存普通 Python nested list，而不是 NumPy array。
        "labels": list(LABEL_IDS), # 记录所有类别 ID。
        "label_names": list(LABEL_NAMES), # 记录所有类别名称。
    }
