"""读取三个模型的最终结果，生成 comparison CSV、柱状图和混淆矩阵图。"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

# 使用 pathlib 和当前脚本位置组成路径，避免依赖本地机器的绝对路径。
ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# 结果文件集中放在一个映射中，后面可以统一按模型名称读取。
RESULT_FILES = {
    "SVM": ROOT_DIR / "svm" / "outputs" / "svm_results.json",
    "Ordered LSTM": ROOT_DIR / "lstm" / "outputs" / "test" / "run2_test_results.json",
    "Shuffled LSTM": (
        ROOT_DIR
        / "lstm"
        / "outputs"
        / "temporal_shuffling"
        / "run2_config3_seed42_perm2026"
        / "test_results.json"
    ),
}

# MODEL_NAMES 保留固定顺序，确保 CSV 和所有图表的模型顺序一致。
MODEL_NAMES = list(RESULT_FILES)
# 两张 metric 图使用相同颜色，方便在不同图之间对应同一个模型。
BAR_COLORS = ["#4C78A8", "#F58518", "#54A24B"]
# confusion matrix 的行列都使用项目统一的六类顺序。
LABEL_NAMES = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]


def load_results():
    """读取结果 JSON，并处理 SVM 与 LSTM 的不同 metrics 层级。"""
    # rows 用于 CSV 和 Accuracy/Macro F1 图；matrices 保存已有的混淆矩阵。
    rows = []
    matrices = []

    # 同时遍历模型名称和对应路径，避免重复维护读取逻辑。
    for model_name, result_path in RESULT_FILES.items():
        with result_path.open("r", encoding="utf-8") as file:
            result = json.load(file)

        # SVM 的 metrics 在 test_metrics 内，LSTM 的 metrics 直接位于 JSON root。
        metrics = result["test_metrics"] if model_name == "SVM" else result
        rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"]
            }
        )
        # 直接复用 JSON 中已经计算好的矩阵，不重新进行 evaluation。
        matrices.append(metrics["confusion_matrix"])

    return rows, matrices


def write_csv(rows):
    """保存不四舍五入的原始 metric 数值。"""
    # CSV 保留原始 0–1 小数；只有图表显示时才转换为百分比。
    output_path = OUTPUT_DIR / "comparison_results.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "accuracy", "macro_f1"])
        writer.writeheader()
        writer.writerows(rows)


def create_bar_chart(rows, metric_name, title, output_name):
    """把 metric 转成百分比，并生成 0–100% 范围的简洁柱状图。"""
    models = [row["model"] for row in rows]
    # JSON 中的 metric 是 0–1 小数，绘图时乘以 100 显示为百分比。
    values = [row[metric_name] * 100 for row in rows]

    # 两张 bar chart 共用尺寸、颜色和 0–100% 坐标范围，保持风格一致。
    figure, axis = plt.subplots(figsize=(7, 5))
    bars = axis.bar(models, values, color=BAR_COLORS, width=0.62)
    axis.set_title(title)
    axis.set_xlabel("Model")
    axis.set_ylabel("Percentage (%)")
    axis.set_ylim(0, 100)
    axis.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    axis.set_axisbelow(True)

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center",
            va="bottom"
        )

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / output_name, dpi=300)
    plt.close(figure)


def create_confusion_matrix_chart(matrices):
    """横向绘制三个模型已有的 6×6 confusion matrix。"""
    # 使用所有矩阵的最大值作为共同色阶上限，保证模型之间可以直接比较颜色。
    max_value = max(max(max(row) for row in matrix) for matrix in matrices)
    # 三个矩阵横向排列，并给标题、label 和 colorbar 预留布局空间。
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

    for axis, model_name, matrix in zip(axes, MODEL_NAMES, matrices):
        # 统一使用 Blues 和相同的数值范围，颜色深浅才有可比性。
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max_value)
        axis.set_title(model_name)
        axis.set_xlabel("Predicted Label")
        axis.set_ylabel("True Label")
        axis.set_xticks(range(len(LABEL_NAMES)), LABEL_NAMES)
        axis.set_yticks(range(len(LABEL_NAMES)), LABEL_NAMES)

        # 在每个 cell 中标注原始样本数量，而不是百分比。
        for row_index in range(len(LABEL_NAMES)):
            for column_index in range(len(LABEL_NAMES)):
                axis.text(
                    column_index,
                    row_index,
                    str(matrix[row_index][column_index]),
                    ha="center",
                    va="center",
                    # 深色 cell 使用白字，浅色 cell 使用黑字，保证数字清楚可读。
                    color="white" if matrix[row_index][column_index] > max_value / 2 else "black"
                )

    # 三个矩阵共享一个 colorbar，避免每个模型使用不同的颜色解释。
    figure.colorbar(image, ax=axes, fraction=0.025, pad=0.04)
    figure.savefig(
        OUTPUT_DIR / "confusion_matrix_comparison.png",
        dpi=300,
    )
    plt.close(figure)


def main():
    """生成 Task 5 所需的 CSV 和三张 comparison 图。"""
    # 输出目录集中管理；这里只确保目录存在，不改变已有实验数据。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, matrices = load_results()
    write_csv(rows)
    create_bar_chart(rows, "accuracy", "Test Accuracy Comparison", "accuracy_comparison.png")
    create_bar_chart(rows, "macro_f1", "Test Macro F1 Comparison", "macro_f1_comparison.png")
    create_confusion_matrix_chart(matrices)


if __name__ == "__main__":
    main()
