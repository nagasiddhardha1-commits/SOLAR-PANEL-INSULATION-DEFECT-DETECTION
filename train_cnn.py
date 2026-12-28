"""
Trains a CNN defect classifier for solar cell EL images.

Note: ImageNet-pretrained weight downloads (MobileNetV2/ResNet) are not reachable
from this sandboxed environment's network allowlist, so this trains a custom
CNN from scratch on the real ELPV dataset instead of via transfer learning.
This is still a legitimate, literature-supported approach for this exact dataset
(the original ELPV benchmark paper, Deitsch et al. 2019, also used a custom CNN
rather than a pretrained backbone). If you have unrestricted internet access
(e.g. running this on your own machine or Colab), swap build_model() below for
a MobileNetV2/ResNet transfer-learning version -- the rest of the pipeline
(data loading, training loop, evaluation, Grad-CAM) is unaffected either way.
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

DATA_DIR = "/home/claude/solar_defect_detection/data"
MODEL_DIR = "/home/claude/solar_defect_detection/models"
IMG_SIZE = 96
BATCH_SIZE = 64
SEED = 42

tf.random.set_seed(SEED)


def load_df(split):
    return pd.read_csv(f"{DATA_DIR}/{split}.csv")


def make_dataset(df, training=False, batch_size=BATCH_SIZE):
    paths = df["image_path"].values
    labels = df["label"].values.astype(np.float32)

    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=1)  # keep native grayscale
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, 0.1)
        img = img / 255.0
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(df), seed=SEED)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model():
    """Custom CNN trained from scratch (see module docstring for why)."""
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv_block1")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="conv_block2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="conv_block3")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="last_conv")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    return model, None


def compute_class_weights(labels):
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    total = len(labels)
    return {0: total / (2 * n_neg), 1: total / (2 * n_pos)}


def train():
    train_df, val_df, test_df = load_df("train"), load_df("val"), load_df("test")

    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df, training=False)

    model, _ = build_model()
    class_weights = compute_class_weights(train_df["label"].values)
    print("Class weights:", class_weights)
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="auc")]
    )

    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                                   patience=5, restore_best_weights=True)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        f"{MODEL_DIR}/solar_defect_model.keras", monitor="val_auc", mode="max", save_best_only=True
    )

    print("\n--- Training custom CNN from scratch on real ELPV data ---")
    model.fit(train_ds, validation_data=val_ds, epochs=18,
              class_weight=class_weights, callbacks=[early_stop, reduce_lr, checkpoint], verbose=2)

    model.save(f"{MODEL_DIR}/solar_defect_model.keras")
    print(f"\nModel saved to {MODEL_DIR}/solar_defect_model.keras")

    return model, test_df


if __name__ == "__main__":
    train()
