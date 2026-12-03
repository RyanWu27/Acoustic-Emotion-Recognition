"""使用固定的 per-recording permutation 训练 Shuffled LSTM。"""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import evaluate_classification
from lstm.lstm_train_and_validate import (
    AER_DIR,
    EMOTIONS,
    EmotionDataset,
    EmotionLSTM,
    collate_fn,
    device,
    evaluate,
    set_seed,
    train_one_epoch,
)


# 这些 seed 分别控制 training 和每条 recording 的 frame permutation。
# training seed 控制模型初始化、DataLoader 的 training shuffle 和 dropout。
# permutation seed 只控制 frame 顺序；每条 recording 会据此生成自己的固定 seed。
PERMUTATION_SEED = 2026
TRAINING_SEED = 42
# 使用独立目录，避免覆盖 Ordered LSTM 或其他 tuning run 的 outputs。
RUN_NAME = "run2_config3_seed42_perm2026"
OUTPUT_DIR = os.path.join(
    AER_DIR, "lstm", "outputs", "temporal_shuffling", RUN_NAME
)


def get_recording_seed(filename, permutation_seed=PERMUTATION_SEED):
    """根据 filename 和 global seed 生成稳定的 recording seed。"""
    # filename 能区分 recording；SHA256 将它稳定地转换成跨运行一致的 seed。
    value = f"{permutation_seed}:{filename}".encode("utf-8")
    digest = hashlib.sha256(value).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def permute_frames(features, filename, permutation_seed=PERMUTATION_SEED):
    """在单条 recording 内打乱完整 frame，不改变 frame 或 feature 数量。"""
    # 一次移动完整的 25D frame，不能把同一 frame 内的 features 分开打乱。
    # local Generator 不使用 global NumPy RNG，因此不会影响 training randomness。
    recording_seed = get_recording_seed(filename, permutation_seed)
    rng = np.random.default_rng(recording_seed)
    permutation = rng.permutation(len(features))
    return features[permutation]


class ShuffledEmotionDataset(EmotionDataset):
    """复用 Ordered Dataset 的读取和标准化，只改变 valid frames 的顺序。"""

    # inheritance 让这里直接复用队友的 metadata、feature loading 和 normalization。

    def __init__(self, split, permutation_seed=PERMUTATION_SEED):
        super().__init__(split)
        self.permutation_seed = permutation_seed

    def __getitem__(self, i):
        # super() 先完成原有的 feature loading 和 training-only normalization。
        features, label = super().__getitem__(i)
        filename = self.filenames[i]
        # 在 collate_fn padding 前打乱 valid frames，padding 不会被当成真实 frame。
        features = permute_frames(features.numpy(), filename, self.permutation_seed)
        features = torch.tensor(features, dtype=torch.float32)
        return features, label


def train_shuffled_model(train_dataset, val_dataset, config, model_path):
    """使用固定 configuration 训练并保存最佳 validation checkpoint。"""
    set_seed()
    # DataLoader 的 shuffle=True 只改变 recording 的 batch 顺序，不改变 recording 内的 temporal order。
    train_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"],
        shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["batch_size"],
        shuffle=False, collate_fn=collate_fn
    )
    model = EmotionLSTM(
        config["hidden_size"], config["num_layers"], config["dropout"]
    ).to(device)
    # Adam 和 Ordered LSTM 使用相同设置，保证比较时只改变 frame order。
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    # Shuffled LSTM 复用 Ordered LSTM 的 architecture 和 hyperparameters，但重新初始化 weights。
    best_f1 = -1
    # 记录距离上次 validation Macro F1 改善经过了多少个 epoch。
    epochs_no_improve = 0

    for epoch in range(config["max_epochs"]):
        train_loss = train_one_epoch(model, train_loader, optimizer)
        val_loss, val_f1, _, _, _ = evaluate(model, val_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        print(
            f"  epoch {epoch + 1}: train loss {train_loss:.4f}, "
            f"val loss {val_loss:.4f}, val macro F1 {val_f1:.4f}"
        )

        # checkpoint 只由 validation Macro F1 选择，test set 不参与 early stopping。
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), model_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            # patience 表示连续多少个 epoch 没有改善后停止训练。
            if epochs_no_improve >= config["patience"]:
                break

    return best_f1, history


# 给 test set 的 evaluation 也使用固定的 per-recording permutation，保证与训练和 validation 一致。
def evaluate_test_checkpoint(model_path, config, test_dataset):
    """加载最佳 validation checkpoint，并在 test set 上进行一次评估。"""
    # test 必须加载最佳 validation checkpoint，而不是训练结束时的 model。
    test_loader = DataLoader(
        test_dataset, batch_size=64,
        shuffle=False, collate_fn=collate_fn
    )
    model = EmotionLSTM(
        config["hidden_size"], config["num_layers"], config["dropout"]
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    _, _, predictions, labels, _ = evaluate(model, test_loader)
    return labels, predictions


def run_experiment():
    """训练 Shuffled LSTM，并保存独立的 checkpoint 和 evaluation outputs。"""
    if os.path.exists(OUTPUT_DIR):
        raise FileExistsError(f"output directory already exists: {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR)

    config = {
        # configuration 与已确认的 Ordered LSTM run2/config_3 保持一致。
        "experiment": "temporal_shuffling",
        "reference": "run2/model_3.pt",
        "hidden_size": 64,
        "num_layers": 2,
        "lr": 0.001,
        "dropout": 0.5,
        "batch_size": 32,
        "training_seed": TRAINING_SEED,
        "permutation_seed": PERMUTATION_SEED,
        "max_epochs": 200,
        "patience": 20,
        "label_order": EMOTIONS,
        "frame_order": "fixed per-recording permutation",
    }

    train_dataset = ShuffledEmotionDataset("train", PERMUTATION_SEED)
    val_dataset = ShuffledEmotionDataset("val", PERMUTATION_SEED)
    test_dataset = ShuffledEmotionDataset("test", PERMUTATION_SEED)
    model_path = os.path.join(OUTPUT_DIR, "shuffled_model.pt")

    best_f1, history = train_shuffled_model(
        train_dataset, val_dataset, config, model_path
    )

    history_df = pd.DataFrame({
        "epoch": range(1, len(history["train_loss"]) + 1),
        "train_loss": history["train_loss"],
        "val_loss": history["val_loss"],
        "val_f1": history["val_f1"],
    })
    history_df.to_csv(os.path.join(OUTPUT_DIR, "epoch_history.csv"), index=False)

    labels, predictions = evaluate_test_checkpoint(model_path, config, test_dataset)
    test_results = evaluate_classification(labels, predictions)
    with open(os.path.join(OUTPUT_DIR, "test_results.json"), "w") as file:
        json.dump(test_results, file, indent=2)

    predictions_df = pd.DataFrame({
        "filename": test_dataset.filenames,
        "true_label": labels,
        "predicted_label": predictions,
    })
    # 保存 recording ID、true label 和 prediction，方便复核对齐关系及分析错误案例。
    predictions_df.to_csv(
        os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False
    )

    config["best_val_macro_f1"] = float(best_f1)
    with open(os.path.join(OUTPUT_DIR, "experiment_config.json"), "w") as file:
        json.dump(config, file, indent=2)


if __name__ == "__main__":
    run_experiment()
