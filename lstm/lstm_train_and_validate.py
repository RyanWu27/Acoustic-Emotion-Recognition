# ---------------------------------------------------------------------
# 第 0 步 · 准备
# ---------------------------------------------------------------------

import os
import sys
import json
import random
import subprocess

# 没装的包自动用 pip 装上（左边是 import 的名字，右边是 pip 的名字）
packages = {"torch": "torch", "numpy": "numpy", "pandas": "pandas",
            "sklearn": "scikit-learn", "matplotlib": "matplotlib"}
for import_name, pip_name in packages.items():
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.metrics import f1_score, confusion_matrix
import matplotlib.pyplot as plt

# 路径：从这个脚本所在的 lstm/ 往上一层就是 AER/
AER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(AER_DIR, "data")
FEAT_DIR = os.path.join(DATA_DIR, "features")
LLD_DIR = os.path.join(FEAT_DIR, "lld")
OUT_DIR = os.path.join(AER_DIR, "lstm", "outputs")   # 每次运行的结果存在这里的 run1、run2……
os.makedirs(OUT_DIR, exist_ok=True)

# 情绪编号 0–5，和预处理、SVM 用的同一套（预处理里是 ANG=0, DIS=1, FEA=2, HAP=3, NEU=4, SAD=5）
# 列表的位置就是编号：EMOTIONS[0] = "ANG"，用来把预测出来的数字换回情绪名字
EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]

# 有 NVIDIA 显卡就用 GPU（cuda），没有就用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 设置种子，确保结果可复现
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
set_seed()

# ---------------------------------------------------------------------
# 第 1 步 · 区分 Dataset
# ---------------------------------------------------------------------

# 总表里已经有 split 列（预处理第 4 步按演员分好的 train，validate 和 test）
df = pd.read_csv(os.path.join(DATA_DIR, "metadata.csv"), dtype={"actor": str})
lld_mean = np.load(os.path.join(FEAT_DIR, "lld_mean.npy"))
lld_std = np.load(os.path.join(FEAT_DIR, "lld_std.npy"))

class EmotionDataset(Dataset):
    def __init__(self, split):
        part = df[df["split"] == split]
        self.filenames = list(part["filename"])
        self.labels = list(part["label"])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, i):
        x = np.load(os.path.join(LLD_DIR, self.filenames[i] + ".npy"))
        x = (x - lld_mean) / lld_std
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(self.labels[i], dtype=torch.long)
        return x, y

train_ds = EmotionDataset("train")
val_ds = EmotionDataset("val")
test_ds = EmotionDataset("test")

# ---------------------------------------------------------------------
# 第 2 步 · 长短不一：padding（补齐）+ 告诉 LSTM 真实长度
# ---------------------------------------------------------------------
# DataLoader 每次从 Dataset 里取 32 个样本，交给这个函数拼成一个 batch：
# - batch 是 32 个 (x, y) 组成的列表。
# - features：取出 32 个特征，长短不一。
# - labels：32 个标签，torch.stack 摞成形状 (32,)。
# - lengths：每段的真实帧数。
# - padded：补 0 以后的 (32, 最长帧数, 25)。

def collate_fn(batch):
    features = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])
    lengths = torch.tensor([len(f) for f in features])
    padded = pad_sequence(features, batch_first=True)
    return padded, lengths, labels

loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)

# ---------------------------------------------------------------------
# 第 3 步 · 模型
# ---------------------------------------------------------------------
class EmotionLSTM(nn.Module):
    def __init__(self, hidden_size=64, num_layers=1, dropout=0.0):
        super().__init__()
        # LSTM：每帧输入 25 个特征，记忆有 hidden_size 个数
        # batch_first=True 表示输入形状是 (batch, 帧数, 25)
        # dropout 只加在两层 LSTM 之间，所以只有 num_layers >= 2 时才起作用
        self.lstm = nn.LSTM(input_size=25, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout)
        # 线性层：把最后的记忆（hidden_size 个数）变成 6 个情绪的分数
        self.fc = nn.Linear(hidden_size, 6)

    def forward(self, x, lengths):
        # 把补 0 的数据和真实长度打包，LSTM 读到每段的真实结尾就停，不读补出来的 0
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        # h_n：每段录音最后一步的记忆，形状 (层数, batch, hidden_size)
        # output 和 c_n 用不到
        output, (h_n, c_n) = self.lstm(packed)
        # 取最后一层的记忆，形状 (batch, hidden_size)，相当于整段录音的总结
        last_hidden = h_n[-1]
        # 输出 6 个分数，不加 softmax（CrossEntropyLoss 里已经包含了）
        return self.fc(last_hidden)

model = EmotionLSTM()

# ---------------------------------------------------------------------
# 第 4 步 · 训练循环
# ---------------------------------------------------------------------
# 损失函数：比较 6 个分数和正确答案，正确那一类的分数越高，loss 越小
loss_fn = nn.CrossEntropyLoss()

# 训练一轮：把训练集一批一批过一遍，每一批都调整一次参数，返回这一轮的平均 loss
def train_one_epoch(model, loader, optimizer):
    model.train()                          # 训练模式（dropout 打开）
    total_loss = 0
    for x, lengths, y in loader:           # x: 补 0 后的特征，lengths: 真实帧数，y: 正确情绪
        x, y = x.to(device), y.to(device)  # 搬到 GPU；lengths 要留在 CPU
        scores = model(x, lengths)         # 前向计算，得到 (batch, 6) 的分数
        loss = loss_fn(scores, y)          # 这一批平均错了多少
        optimizer.zero_grad()              # 清掉上一批的梯度，不然会叠加
        loss.backward()                    # 算出每个参数该往哪个方向调
        optimizer.step()                   # 按学习率真的去改参数
        total_loss += loss.item() * len(y) # loss 是这批的平均值，乘以这批的个数变成总和
    return total_loss / len(loader.dataset)  # 除以总样本数，得到整轮的平均 loss

# 打分：只算结果，不调整参数。验证和测试都用这个函数
def evaluate(model, loader):
    model.eval()                           # 评估模式（dropout 关掉）
    total_loss = 0
    all_preds = []                         # 每段的预测（0–5）
    all_labels = []                        # 每段的正确答案（0–5）
    all_probs = []                         # 每段 6 个情绪的概率
    with torch.no_grad():                  # 不算梯度，更快、更省内存
        for x, lengths, y in loader:
            x, y = x.to(device), y.to(device)
            scores = model(x, lengths)
            total_loss += loss_fn(scores, y).item() * len(y)
            # 6 个分数里最大的那个位置就是预测；.cpu().tolist() 变成普通列表
            all_preds.extend(scores.argmax(dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
            # softmax 把 6 个分数变成加起来等于 1 的概率，测试时挑例子要用
            all_probs.extend(torch.softmax(scores, dim=1).cpu().tolist())
    loss = total_loss / len(loader.dataset)
    # macro F1：6 个情绪各算一个 F1，再取平均
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return loss, macro_f1, all_preds, all_labels, all_probs


# ---------------------------------------------------------------------
# 第 5 步 · 训练模型，然后只保留最好的模型（model training and early stopping）
# ---------------------------------------------------------------------

def train_model(hidden_size, num_layers, lr, dropout, batch_size, save_path,
                max_epochs=200, patience=20):
    set_seed()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    model = EmotionLSTM(hidden_size, num_layers, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1 = -1
    epochs_no_improve = 0
    for epoch in range(max_epochs):
        # training model
        train_loss = train_one_epoch(model, train_loader, optimizer)
        val_loss, val_f1, _, _, _ = evaluate(model, val_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        print(f"  epoch {epoch + 1}: train loss {train_loss:.4f}, "
              f"val loss {val_loss:.4f}, val macro F1 {val_f1:.4f}")

        # early stopping, 连续训练二十轮都没有提高，就结束训练。
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
    return best_f1, history


# 下面的调参、画图、存结果只在直接运行这个文件时执行；
# lstm_test.py import 这个文件时不会执行（不然每次测试都要重新训练 7 个模型）
if __name__ == "__main__":
    # 每次运行建一个新文件夹：已经有 run1 就建 run2，有 run2 就建 run3……
    run_num = 1
    while os.path.exists(os.path.join(OUT_DIR, f"run{run_num}")):
        run_num += 1
    RUN_DIR = os.path.join(OUT_DIR, f"run{run_num}")
    os.makedirs(RUN_DIR)
    print("saving results to", RUN_DIR)

    # ---------------------------------------------------------------------
    # 第 6 步 · 调参
    # ---------------------------------------------------------------------
    # 第一组是基准，后面每组只改一个地方
    configs = [
        {"hidden_size": 64,  "num_layers": 2, "lr": 0.001,  "dropout": 0.6, "batch_size": 32},
        {"hidden_size": 64,  "num_layers": 2, "lr": 0.001,  "dropout": 0.7, "batch_size": 32},
        {"hidden_size": 96,  "num_layers": 2, "lr": 0.001,  "dropout": 0.6, "batch_size": 32},
        {"hidden_size": 128, "num_layers": 2, "lr": 0.001,  "dropout": 0.7, "batch_size": 32},
        {"hidden_size": 64,  "num_layers": 2, "lr": 0.002,  "dropout": 0.5, "batch_size": 32},
    ]

    results = []
    histories = []
    epoch_rows = []    # 每一组、每一轮的 train loss / val loss / val F1
    for i, config in enumerate(configs):
        # 用不同参数训练模型
        print("config", i, config)
        best_f1, history = train_model(config["hidden_size"], config["num_layers"], config["lr"],
                                       config["dropout"], config["batch_size"],
                                       save_path=os.path.join(RUN_DIR, f"model_{i}.pt"))

        # row 长这样：{"hidden_size": 64, "num_layers": 1, "lr": 0.001, "dropout": 0.0, "batch_size": 32, "epochs": 15, "best_val_macro_f1": 0.43}
        row = dict(config)
        row["epochs"] = len(history["train_loss"])
        row["best_val_macro_f1"] = best_f1
        results.append(row)
        histories.append(history)

        # 这一组每一轮的记录加进 epoch_rows，每跑完一组就存一次（中途断了也不会全丢）
        for e in range(len(history["train_loss"])):
            epoch_rows.append({
                "config": i,
                "epoch": e + 1,
                "train_loss": history["train_loss"][e],
                "val_loss": history["val_loss"][e],
                "val_f1": history["val_f1"][e],
            })
        pd.DataFrame(epoch_rows).to_csv(os.path.join(RUN_DIR, "epoch_history.csv"), index=False)

    # 将结果做成表格并存下来
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(RUN_DIR, "tuning_results.csv"), index_label="config")

    # 挑出最好的参数
    best_i = results_df["best_val_macro_f1"].idxmax()
    best_config = configs[best_i]
    best_history = histories[best_i]
    print("best config:", best_i, best_config)

    # ---------------------------------------------------------------------
    # 第 7 步 · 画训练曲线
    # ---------------------------------------------------------------------
    plt.rcParams["font.size"] = 14
    epochs = range(1, len(best_history["train_loss"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, best_history["train_loss"], label="train")
    plt.plot(epochs, best_history["val_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RUN_DIR, "loss_curve.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, best_history["val_f1"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("macro F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RUN_DIR, "f1_curve.png"), dpi=200)
    plt.close()

    # 所有设置都记下来：每组的设置、模型文件、训练了几轮、最好的验证分数。lstm_test.py 读它
    all_configs = []
    for i, row in enumerate(results):
        info = {"config": i}
        info.update(row)
        info["model_file"] = f"model_{i}.pt"
        info["best_val_macro_f1"] = float(row["best_val_macro_f1"])
        all_configs.append(info)
    with open(os.path.join(RUN_DIR, "all_configs.json"), "w") as f:
        json.dump(all_configs, f, indent=2)

    # 最好的那组写进 note.txt，方便人看
    with open(os.path.join(RUN_DIR, "note.txt"), "w") as f:
        f.write(f"best config: {best_i}\n")
        for key, value in best_config.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"model file: model_{best_i}.pt\n")
        f.write(f"best val macro F1: {results_df['best_val_macro_f1'][best_i]:.4f}\n")
