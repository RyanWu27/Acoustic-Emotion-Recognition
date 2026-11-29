"""使用 88 维 utterance-level features 训练和评估 SVM baseline。"""

import json
import os

from sklearn.svm import SVC

from evaluation.metrics import evaluate_classification
from svm.svm_input import load_svm_data


def get_candidate_configs():
    """返回本实验预先指定的 12 个 SVM configurations。"""

    # 分别生成 3 个 Linear 和 9 个 RBF configurations。
    configs = []
    for c_value in (0.1, 1, 10):
        configs.append({"kernel": "linear", "C": c_value})

    for c_value in (0.1, 1, 10):
        for gamma in ("scale", 0.01, 0.1):
            configs.append({"kernel": "rbf", "C": c_value, "gamma": gamma})

    return configs


def select_best_model(train_data, val_data):
    """只用 training data 训练，并根据 validation macro F1 选择模型。

    输入的 split data 都是 ``(X, y, filenames)``。返回最佳模型、配置、
    所有候选配置的 validation macro F1，以及最佳模型的完整 validation metrics。
    """

    # 取出 train/validation 的 features 和 labels；filenames 不作为模型输入。
    train_x, train_y, _ = train_data
    val_x, val_y, _ = val_data

    # 保存每个候选的分数，并保留当前 validation Macro F1 最好的模型。
    candidate_results = []
    best_model = None
    best_config = None
    best_val_metrics = None
    best_macro_f1 = -1.0

    # 只在 training set 上训练，用 validation Macro F1 选择最佳 configuration。
    for config in get_candidate_configs():
        # SVC 根据当前 configuration 训练，再在 validation set 上预测。
        model = SVC(**config)
        model.fit(train_x, train_y)
        val_predictions = model.predict(val_x)
        val_metrics = evaluate_classification(val_y, val_predictions)

        # 只记录 validation Macro F1，用于之后选择最佳 configuration。
        candidate_results.append(
            {
                "config": config,
                "validation_macro_f1": val_metrics["macro_f1"],
            }
        )

        # 按配置顺序保留平手中的第一个，保证结果可复现。
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_model = model
            best_config = config
            best_val_metrics = val_metrics

    return best_model, best_config, candidate_results, best_val_metrics


def _prediction_records(filenames, predictions):
    """保存 prediction 与 recording filename 的对应关系。"""

    if len(filenames) != len(predictions):
        raise ValueError("filenames and predictions must have the same length")

    return [
        {"filename": str(filename), "prediction": int(prediction)}
        for filename, prediction in zip(filenames, predictions)
    ]


def run_svm_experiment(
    data_dir="data",
    output_path="svm/outputs/svm_results.json",
    svm_data=None,
):
    """运行 SVM tuning，并将 validation/test 结果保存为 JSON。

    默认从 ``data_dir`` 读取真实数据。``svm_data`` 仅用于小型 smoke test，
    其格式与 ``load_svm_data()`` 的返回值相同；提供后不会读取真实数据。
    """

    # 默认读取真实数据；传入 svm_data 时仅用于 synthetic smoke test。
    data = load_svm_data(data_dir) if svm_data is None else svm_data
    best_model, best_config, candidate_results, val_metrics = select_best_model(
        data["train"], data["val"]
    )

    # 配置固定后直接评估 held-out test，不重新训练最佳模型。
    test_x, test_y, test_filenames = data["test"]
    test_predictions = best_model.predict(test_x)
    test_metrics = evaluate_classification(test_y, test_predictions)

    # 整理 configuration、metrics 和 predictions，保存为可复查的 JSON。
    result = {
        "experiment": "svm_baseline",
        "features": "eGeMAPSv02_functionals_88D",
        "selection_metric": "validation_macro_f1",
        "candidate_results": candidate_results,
        "best_config": best_config,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_predictions": _prediction_records(test_filenames, test_predictions),
    }

    # 创建结果目录并写入实验结果。
    output_directory = os.path.dirname(output_path)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    return result


if __name__ == "__main__":
    run_svm_experiment()
