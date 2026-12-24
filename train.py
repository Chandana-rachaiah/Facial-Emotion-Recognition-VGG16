
"""Train and evaluate a VGG16 facial emotion recognition model."""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight

from emotion_vgg16 import (
    build_model,
    create_datasets,
    enable_fine_tuning,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a VGG16 facial emotion recognition model."
    )

    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-from", default="block5_conv1")

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)

    return parser.parse_args()


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def calculate_class_weights(data_dir, class_names):
    """Calculate weights from the training folder to handle imbalance."""

    counts = []

    for class_name in class_names:
        folder = data_dir / "train" / class_name

        count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
        )

        counts.append(count)

    labels = np.concatenate([
        np.full(count, index, dtype=np.int32)
        for index, count in enumerate(counts)
    ])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(class_names)),
        y=labels,
    )

    class_weights = {
        index: float(weight)
        for index, weight in enumerate(weights)
    }

    print("\nTraining class distribution:")
    for name, count in zip(class_names, counts):
        print(f"{name:12s}: {count}")

    print("\nClass weights:")
    for index, name in enumerate(class_names):
        print(f"{name:12s}: {class_weights[index]:.3f}")

    return class_weights


class BestWeightsCheckpoint(tf.keras.callbacks.Callback):
    """Save only model weights when validation loss improves."""

    def __init__(self, filepath):
        super().__init__()
        self.filepath = Path(filepath)
        self.best = float("inf")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get("val_loss")

        if current is None:
            return

        if current < self.best:
            self.best = current
            self.model.save_weights(str(self.filepath))
            print(
                f"\nSaved improved weights: "
                f"val_loss={current:.4f}"
            )


def save_confusion_matrix(matrix, class_names, output_path):
    fig, axis = plt.subplots(figsize=(9, 8))

    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=axis)

    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Emotion",
        ylabel="Actual Emotion",
        title="Facial Emotion Recognition - Confusion Matrix",
    )

    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row, column] > threshold
                    else "black"
                ),
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_history(history, output_dir):
    for metric, title in [
        ("accuracy", "Accuracy"),
        ("loss", "Loss"),
    ]:
        if metric not in history:
            continue

        fig, axis = plt.subplots(figsize=(8, 5))

        axis.plot(
            history[metric],
            label=f"Training {title}",
        )

        if "val_" + metric in history:
            axis.plot(
                history["val_" + metric],
                label=f"Validation {title}",
            )

        axis.set(
            title=f"Training and Validation {title}",
            xlabel="Epoch",
            ylabel=title,
        )

        axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{metric}.png", dpi=150)
        plt.close(fig)


def evaluate_model(model, test_ds, class_names, output_dir):
    print("\nEvaluating model on the test dataset...")

    y_true = np.concatenate([
        labels.numpy()
        for _, labels in test_ds
    ])

    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        zero_division=0,
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "per_class": {
            name: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
            }
            for name, p, r, f in zip(
                class_names, precision, recall, f1
            )
        },
    }

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    (output_dir / "classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )

    save_confusion_matrix(
        matrix,
        class_names,
        output_dir / "confusion_matrix.png",
    )

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Test Accuracy : {accuracy * 100:.2f}%")
    print(f"Macro Precision: {np.mean(precision) * 100:.2f}%")
    print(f"Macro Recall   : {np.mean(recall) * 100:.2f}%")
    print(f"Macro F1-score : {np.mean(f1) * 100:.2f}%")

    print("\nClassification Report:")
    print(report)

    print(f"\nResults saved in: {output_dir.resolve()}")


def main():
    args = parse_args()

    if args.epochs < 1:
        raise ValueError("epochs must be at least 1.")

    if args.fine_tune_epochs < 0:
        raise ValueError("fine-tune-epochs cannot be negative.")

    if args.batch_size < 1 or args.image_size < 32:
        raise ValueError("Invalid batch size or image size.")

    set_seeds(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    image_size = (args.image_size, args.image_size)

    print("\nLoading datasets...")

    train_ds, validation_ds, test_ds, class_names = create_datasets(
        args.data_dir,
        image_size,
        args.batch_size,
        args.validation_split,
        args.seed,
    )

    (args.output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=4),
        encoding="utf-8",
    )

    class_weights = calculate_class_weights(
        args.data_dir,
        class_names,
    )

    print("\nBuilding VGG16 model...")

    model, base_model = build_model(
        len(class_names),
        image_size,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    best_weights = args.model_dir / "best_emotion.weights.h5"

    checkpoint = BestWeightsCheckpoint(best_weights)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )

    callbacks = [
        checkpoint,
        early_stopping,
    ]

    print("\n========== STAGE 1: TRAINING CLASSIFIER ==========")

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    combined_history = {
        key: list(values)
        for key, values in history.history.items()
    }

    # Restore the best weights before fine-tuning.
    if best_weights.exists():
        model.load_weights(str(best_weights))

    if args.fine_tune_epochs > 0:
        print("\n========== STAGE 2: FINE-TUNING VGG16 ==========")

        enable_fine_tuning(
            model,
            base_model,
            args.fine_tune_from,
        )

        fine_checkpoint = BestWeightsCheckpoint(best_weights)

        fine_callbacks = [
            fine_checkpoint,
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            ),
        ]

        fine_history = model.fit(
            train_ds,
            validation_data=validation_ds,
            initial_epoch=args.epochs,
            epochs=args.epochs + args.fine_tune_epochs,
            class_weight=class_weights,
            callbacks=fine_callbacks,
            verbose=1,
        )

        for key, values in fine_history.history.items():
            combined_history.setdefault(key, []).extend(
                list(values)
            )

        if best_weights.exists():
            model.load_weights(str(best_weights))

    # Save final model in HDF5 format.
    # The app and prediction script must load this same file.
    final_model_path = args.model_dir / "vgg16_emotion.h5"

    print("\nSaving final model...")

    model.save(str(final_model_path), include_optimizer=False)

    (args.output_dir / "history.json").write_text(
        json.dumps(combined_history, indent=4),
        encoding="utf-8",
    )

    save_history(
        combined_history,
        args.output_dir,
    )

    evaluate_model(
        model,
        test_ds,
        class_names,
        args.output_dir,
    )

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Final model: {final_model_path.resolve()}")


if __name__ == "__main__":
    main()
