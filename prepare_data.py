"""
Loads the real ELPV (electroluminescence) solar cell dataset, builds a clean
binary classification target (functional vs. defective), and creates a
stratified train/val/test split.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW_DIR = Path("/home/claude/solar_defect_detection/data/elpv_raw")
OUT_DIR = Path("/home/claude/solar_defect_detection/data")


def load_labels():
    df = pd.read_csv(RAW_DIR / "labels.csv", sep=r"\s+", names=["path", "proba", "type"], engine="python")
    df["image_path"] = df["path"].apply(lambda p: str(RAW_DIR / p))
    # Binary target: defective if defect probability >= 0.5 (i.e. more likely defective than not)
    df["label"] = (df["proba"] >= 0.5).astype(int)  # 1 = defective, 0 = functional
    return df


def build_splits(test_size=0.15, val_size=0.15, seed=42):
    df = load_labels()

    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df[["label", "type"]], random_state=seed
    )
    train, val = train_test_split(
        train_val, test_size=val_size / (1 - test_size),
        stratify=train_val[["label", "type"]], random_state=seed
    )

    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "val.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    print(f"Train: {len(train)}  (defective: {train['label'].sum()}, functional: {(train['label']==0).sum()})")
    print(f"Val:   {len(val)}  (defective: {val['label'].sum()}, functional: {(val['label']==0).sum()})")
    print(f"Test:  {len(test)}  (defective: {test['label'].sum()}, functional: {(test['label']==0).sum()})")

    return train, val, test


if __name__ == "__main__":
    build_splits()
