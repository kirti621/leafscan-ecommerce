"""
Train a VGG-16 plant-disease classifier on the PlantVillage dataset (38 classes).

Designed for Google Colab (free GPU) but runs anywhere TensorFlow is installed.

Outputs (in --out):
    plant_disease_model.h5      -> copy next to app.py
    class_indices.json          -> copy next to app.py   ({"Apple___Apple_scab": 0, ...})
    classification_report.txt   -> precision / recall / F1 per class (for your project report)
    confusion_matrix.png        -> for your project report
    training_history.json / training_curves.png

IMPORTANT: images are scaled to 0-1 (pixel / 255) exactly like app.py does at prediction
time. Do not add a Rescaling layer to the model, or predictions will be wrong.

Usage (Colab):
    !python train_model.py --data_dir "/content/data/train" --val_dir "/content/data/valid"

Quick test run (a few minutes, only to check everything works):
    !python train_model.py --data_dir ... --val_dir ... --quick
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16

IMG_SIZE = (224, 224)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="folder with one sub-folder per class (train)")
    p.add_argument("--val_dir", required=True, help="same structure (validation)")
    p.add_argument("--out", default="model_output")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs_head", type=int, default=5, help="phase 1: train only the new top layers")
    p.add_argument("--epochs_finetune", type=int, default=5, help="phase 2: also train VGG block5")
    p.add_argument("--quick", action="store_true", help="tiny run for testing the pipeline")
    p.add_argument("--weights", default="imagenet", help="'imagenet' (normal) or 'none' (smoke test only)")
    return p.parse_args()


def make_ds(path, batch_size, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(
        path, labels="inferred", label_mode="categorical", image_size=IMG_SIZE,
        batch_size=batch_size, shuffle=shuffle, seed=42)
    class_names = ds.class_names                      # sorted alphabetically
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
                num_parallel_calls=tf.data.AUTOTUNE)  # same 0-1 scaling as app.py
    return ds.prefetch(tf.data.AUTOTUNE), class_names


def build_model(num_classes, weights):
    base = VGG16(include_top=False, weights=None if weights == "none" else weights,
                 input_shape=IMG_SIZE + (3,))
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(base.input, out), base


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

    train_ds, class_names = make_ds(a.data_dir, a.batch_size, True)
    val_ds, val_names = make_ds(a.val_dir, a.batch_size, False)
    assert class_names == val_names, "train and valid folders must have the same class folders"
    n = len(class_names)
    print(f"{n} classes found")
    if n != 38:
        print(f"  (note: PlantVillage normally has 38 classes, found {n})")

    if a.quick:
        train_ds, val_ds = train_ds.take(20), val_ds.take(5)
        a.epochs_head, a.epochs_finetune = 1, 1

    # class_indices.json in the format app.py expects: {class_name: index}
    class_indices = {name: i for i, name in enumerate(class_names)}
    with open(os.path.join(a.out, "class_indices.json"), "w", encoding="utf-8") as f:
        json.dump(class_indices, f, indent=2, ensure_ascii=False)

    model, base = build_model(n, a.weights)
    h5_path = os.path.join(a.out, "plant_disease_model.h5")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(h5_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, verbose=1),
    ]
    history = {}

    def run(name, epochs, lr):
        model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="categorical_crossentropy", metrics=["accuracy"])
        t0 = time.time()
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
        print(f"{name} finished in {(time.time() - t0) / 60:.1f} min")
        for k, v in h.history.items():
            history.setdefault(k, []).extend(float(x) for x in v)

    # Phase 1: only the new layers learn (fast, safe)
    print("\n=== Phase 1: training the new top layers ===")
    run("phase 1", a.epochs_head, 1e-3)

    # Phase 2: unfreeze the last VGG block and fine-tune with a tiny learning rate
    print("\n=== Phase 2: fine-tuning VGG block5 ===")
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith("block5")
    run("phase 2", a.epochs_finetune, 1e-5)

    # Make sure the saved file is the best one
    model.save(h5_path)
    print("Saved:", h5_path)
    with open(os.path.join(a.out, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Evaluation for the project report ──
    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"\nValidation accuracy: {acc * 100:.2f}%   loss: {loss:.4f}")
    y_true, y_pred = [], []
    for x, y in val_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
    try:
        from sklearn.metrics import classification_report, confusion_matrix
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        present = sorted(set(y_true) | set(y_pred))
        rep = classification_report(y_true, y_pred, labels=present,
                                    target_names=[class_names[i] for i in present], digits=4, zero_division=0)
        with open(os.path.join(a.out, "classification_report.txt"), "w", encoding="utf-8") as f:
            f.write(f"Validation accuracy: {acc * 100:.2f}%\n\n{rep}")
        print(rep)

        cm = confusion_matrix(y_true, y_pred, labels=present)
        fig, ax = plt.subplots(figsize=(14, 12))
        im = ax.imshow(cm, cmap="Greens")
        ax.set_xticks(range(len(present))); ax.set_yticks(range(len(present)))
        short = [class_names[i].replace("___", " - ").replace("_", " ")[:28] for i in present]
        ax.set_xticklabels(short, rotation=90, fontsize=7); ax.set_yticklabels(short, fontsize=7)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
        fig.colorbar(im); fig.tight_layout()
        fig.savefig(os.path.join(a.out, "confusion_matrix.png"), dpi=150); plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].plot(history["accuracy"], label="train"); axs[0].plot(history["val_accuracy"], label="val")
        axs[0].set_title("Accuracy"); axs[0].set_xlabel("epoch"); axs[0].legend()
        axs[1].plot(history["loss"], label="train"); axs[1].plot(history["val_loss"], label="val")
        axs[1].set_title("Loss"); axs[1].set_xlabel("epoch"); axs[1].legend()
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "training_curves.png"), dpi=150); plt.close(fig)
    except ImportError:
        print("scikit-learn / matplotlib missing: skipped report and plots (pip install scikit-learn matplotlib)")

    print(f"\nDone. Copy plant_disease_model.h5 and class_indices.json from '{a.out}' next to app.py.")


if __name__ == "__main__":
    main()
