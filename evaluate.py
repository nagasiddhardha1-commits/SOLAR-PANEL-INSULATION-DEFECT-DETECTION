"""
Evaluates the trained solar cell defect classifier on the held-out test set.

Important: with class imbalance (functional >> defective), the default 0.5
decision threshold under-predicts the minority (defective) class even when
the model's ranking ability (AUC) is good. This script calibrates the
decision threshold on the validation set (maximizing F1) before scoring
the test set -- standard practice for imbalanced classification, and a
good discussion point for a capstone report.
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report, f1_score
)

DATA_DIR = "/home/claude/solar_defect_detection/data"
MODEL_DIR = "/home/claude/solar_defect_detection/models"
IMG_SIZE = 96
BATCH_SIZE = 64


def load_df(split):
    return pd.read_csv(f"{DATA_DIR}/{split}.csv")


def make_dataset(df, batch_size=BATCH_SIZE):
    paths = df["image_path"].values
    labels = df["label"].values.astype(np.float32)

    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=1)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = img / 255.0
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def find_best_threshold(y_true, y_prob):
    """Find the probability threshold that maximizes F1 on a validation set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = np.nanargmax(f1s[:-1])  # last point has no corresponding threshold
    return thresholds[best_idx], f1s[best_idx]


def evaluate():
    model = tf.keras.models.load_model(f"{MODEL_DIR}/solar_defect_model.keras")

    val_df, test_df = load_df("val"), load_df("test")
    val_ds = make_dataset(val_df, batch_size=1)
    test_ds = make_dataset(test_df, batch_size=1)

    print("Running inference on validation set (for threshold calibration)...")
    val_probs = model.predict(val_ds, verbose=0).flatten()
    val_labels = val_df["label"].values

    best_thresh, best_f1 = find_best_threshold(val_labels, val_probs)
    print(f"Calibrated decision threshold (max F1 on val): {best_thresh:.3f} (val F1={best_f1:.3f})")

    print("\nRunning inference on test set...")
    test_probs = model.predict(test_ds, verbose=0).flatten()
    test_labels = test_df["label"].values
    test_preds = (test_probs >= best_thresh).astype(int)

    test_auc = roc_auc_score(test_labels, test_probs)
    cm = confusion_matrix(test_labels, test_preds)
    report = classification_report(test_labels, test_preds,
                                    target_names=["functional", "defective"], digits=3)

    print(f"\nTest ROC-AUC: {test_auc:.3f}")
    print("\nConfusion Matrix (rows=true, cols=predicted):")
    print("                 pred_functional  pred_defective")
    print(f"true_functional  {cm[0][0]:>15}  {cm[0][1]:>14}")
    print(f"true_defective   {cm[1][0]:>15}  {cm[1][1]:>14}")
    print("\nClassification Report:")
    print(report)

    # also report default-threshold (0.5) results for direct comparison/discussion
    default_preds = (test_probs >= 0.5).astype(int)
    default_f1 = f1_score(test_labels, default_preds)
    calibrated_f1 = f1_score(test_labels, test_preds)
    print(f"F1 @ default threshold (0.5): {default_f1:.3f}")
    print(f"F1 @ calibrated threshold ({best_thresh:.3f}): {calibrated_f1:.3f}")

    results = {
        "test_auc": test_auc,
        "calibrated_threshold": float(best_thresh),
        "f1_default_threshold": float(default_f1),
        "f1_calibrated_threshold": float(calibrated_f1),
        "confusion_matrix": cm.tolist()
    }
    pd.Series(results).to_json(f"{MODEL_DIR}/test_results.json", indent=2)
    print(f"\nSaved results to {MODEL_DIR}/test_results.json")

    return results, best_thresh


if __name__ == "__main__":
    evaluate()
