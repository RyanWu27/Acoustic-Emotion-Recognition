"""读取和验证 SVM 使用的 88 维 utterance-level features。"""

import os

import numpy as np
import pandas as pd


LABEL_IDS = (0, 1, 2, 3, 4, 5)
SPLITS = ("train", "val", "test")


def load_svm_data(data_dir="data"):
    """读取 metadata、functionals 和 train-only normalization statistics。

    返回值是一个字典。每个 split 对应
    ``(X, y, filenames)``，其中 X 的 shape 是 ``[n_samples, 88]``。
    normalization 只使用 preprocessing 生成的 training statistics。
    """

    # 组成 metadata、functionals 和 normalization statistics 的文件路径。
    metadata_path = os.path.join(data_dir, "metadata.csv")
    features_path = os.path.join(
        data_dir, "features", "functionals", "functionals.csv"
    )
    norm_path = os.path.join(
        data_dir, "features", "functionals", "functionals_norm.csv"
    )

    # 读取 metadata 和已生成的 88D features，不在 loader 中重新提取 features。
    metadata = pd.read_csv(metadata_path, dtype={"actor": str})
    features = pd.read_csv(features_path)
    norm = pd.read_csv(norm_path)

    # 先检查 join key 是否唯一，确保后续一对一匹配不会重复样本。
    if metadata["filename"].duplicated().any():
        raise ValueError("metadata contains duplicate filenames")
    if features["filename"].duplicated().any():
        raise ValueError("functionals contains duplicate filenames")

    # 排除 recording ID，只保留 SVM 使用的 88 个 numeric feature columns。
    feature_columns = [column for column in features.columns if column != "filename"]
    if len(feature_columns) != 88:
        raise ValueError(f"expected 88 feature columns, found {len(feature_columns)}")

    non_numeric = features[feature_columns].select_dtypes(exclude=[np.number])
    if not non_numeric.empty:
        raise ValueError("functionals contains non-numeric feature values")

    # 按 filename 对齐 metadata 与 functionals，避免 labels 和 features 错配。
    merged = metadata[["filename", "actor", "label", "split"]].merge(
        features[["filename"] + feature_columns],
        on="filename",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError("metadata and functionals filenames do not match")
    merged = merged.drop(columns="_merge")

    # 验证 labels 和 split names，避免错误 metadata 进入模型训练。
    if not merged["label"].isin(LABEL_IDS).all():
        raise ValueError("metadata contains an unknown label")
    if not merged["split"].isin(SPLITS).all():
        raise ValueError("metadata contains an unknown split")

    # 转为 NumPy 数组并检查所有 feature values 都是 finite。
    values = merged[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("functionals contains NaN or infinite values")

    # normalization statistics 只来自 training set，避免 validation/test leakage。
    norm_feature_column = norm.columns[0]
    if len(norm) != 88 or set(norm[norm_feature_column]) != set(feature_columns):
        raise ValueError("normalization statistics do not match the 88 features")
    # 按 feature columns 顺序对齐 normalization statistics。
    norm = norm.set_index(norm_feature_column).loc[feature_columns]
    mean = norm["mean"].to_numpy(dtype=float)
    std = norm["std"].to_numpy(dtype=float)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("normalization statistics contain NaN or infinite values")
    if (std <= 0).any():
        raise ValueError("normalization statistics contain a non-positive std")

    # 对所有 split 应用同一组 training-only statistics。
    normalized = (values - mean) / std
    result = {"feature_names": feature_columns}
    # 分别整理 train、validation 和 test 的 features、labels 与 filenames。
    for split in SPLITS:
        part = merged[merged["split"] == split]
        indices = part.index.to_numpy()
        result[split] = (
            normalized[indices],
            part["label"].to_numpy(dtype=np.int64),
            part["filename"].to_numpy(),
        )

    return result
