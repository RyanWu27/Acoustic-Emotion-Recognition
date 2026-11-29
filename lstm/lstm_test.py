import os
import json
import pandas as pd
import torch
from torch.utils.data import DataLoader
from lstm.lstm_train_and_validate import (OUT_DIR, EMOTIONS, device, test_ds, collate_fn,
                                     EmotionLSTM, evaluate)
from evaluation.metrics import evaluate_classification

# 想测试哪一次运行就写它的文件夹名，比如 "run1"；None 表示自动用最新的一次
RUN_NAME = "run2"

if RUN_NAME is None:
    run_num = 1
    while os.path.exists(os.path.join(OUT_DIR, f"run{run_num + 1}")):
        run_num += 1
    RUN_NAME = f"run{run_num}"
RUN_DIR = os.path.join(OUT_DIR, RUN_NAME)

# 测试结果都存在 outputs/test/ 里，文件名前面带上 run 的名字，测不同的 run 不会互相覆盖
TEST_DIR = os.path.join(OUT_DIR, "test")
os.makedirs(TEST_DIR, exist_ok=True)

# 读这次运行的所有设置，选择最好的运行
with open(os.path.join(RUN_DIR, "all_configs.json")) as f:
    all_configs = json.load(f)
best_config = all_configs[0]
for c in all_configs:
    if c["best_val_macro_f1"] > best_config["best_val_macro_f1"]:
        best_config = c


# ---------------------------------------------------------------------
# 第 10 步 · 测试
# ---------------------------------------------------------------------

# 加载测试集
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate_fn)

# 加载模型
model = EmotionLSTM(best_config["hidden_size"], best_config["num_layers"], best_config["dropout"]).to(device)
model.load_state_dict(torch.load(os.path.join(RUN_DIR, best_config["model_file"]), map_location=device))

# 在测试集上跑一遍，拿到每段的预测、正确答案和 6 个情绪的概率
test_loss, _, preds, labels, probs = evaluate(model, test_loader)

# 全组共用的评分函数：accuracy、macro F1、每个情绪的 precision / recall / F1、混淆矩阵
test_results = evaluate_classification(labels, preds)
test_f1 = test_results["macro_f1"]

# evaluate_classification 返回的字典可以直接存成 json
with open(os.path.join(TEST_DIR, f"{RUN_NAME}_test_results.json"), "w") as f:
    json.dump(test_results, f, indent=2)

# 挑两个例子：第一个预测对的、第一个预测错的
# test_loader 没有打乱，所以第 i 个预测就是 test_ds 里第 i 个文件
correct_i = None
wrong_i = None
for i in range(len(labels)):
    if preds[i] == labels[i] and correct_i is None:
        correct_i = i
    if preds[i] != labels[i] and wrong_i is None:
        wrong_i = i

# 所有测试结果写进一个 txt，方便直接打开看、抄进论文和 README
label_names = test_results["label_names"]
with open(os.path.join(TEST_DIR, f"{RUN_NAME}_test_summary.txt"), "w") as f:
    f.write(f"run: {RUN_NAME}\n")
    f.write(f"model file: {best_config['model_file']}\n")
    f.write(f"config: {best_config}\n")
    f.write(f"best val macro F1: {best_config['best_val_macro_f1']:.4f}\n")
    f.write(f"test accuracy: {test_results['accuracy']:.4f}\n")
    f.write(f"test macro F1: {test_f1:.4f}\n\n")

    # 每个情绪的 precision（说是这个情绪的里面有几成对）、recall（这个情绪找出了几成）、F1
    f.write("per-class precision / recall / F1:\n")
    for name in label_names:
        r = test_results["per_class"][name]
        f.write(f"  {name}: {r['precision']:.4f} / {r['recall']:.4f} / {r['f1']:.4f}\n")

    f.write("\nconfusion matrix (row = true, column = predicted):\n")
    cm = pd.DataFrame(test_results["confusion_matrix"], index=label_names, columns=label_names)
    f.write(cm.to_string() + "\n")

    for name, i in [("correct", correct_i), ("wrong", wrong_i)]:
        f.write(f"\n{name} example: {test_ds.filenames[i]}\n")
        f.write(f"  true: {EMOTIONS[labels[i]]}   predicted: {EMOTIONS[preds[i]]}\n")
        for k in range(6):
            f.write(f"  {EMOTIONS[k]}: {probs[i][k]:.2f}\n")
