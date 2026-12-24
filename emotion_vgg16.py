"""VGG16 model and FER-2013 dataset utilities."""
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input

EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def validate_data_layout(data_dir: Path) -> None:
    for split in ("train", "test"):
        if not (data_dir / split).is_dir():
            raise FileNotFoundError(f"Missing directory: {data_dir / split}")

    expected = set(EMOTION_NAMES)
    for split in ("train", "validation", "test"):
        folder = data_dir / split
        if not folder.is_dir():
            if split == "validation":
                continue
            raise FileNotFoundError(f"Missing directory: {folder}")
        found = {p.name.lower() for p in folder.iterdir() if p.is_dir()}
        if found != expected:
            raise ValueError(
                f"Invalid class folders in {folder}. "
                f"Missing={sorted(expected-found)}, extra={sorted(found-expected)}"
            )
        for name in EMOTION_NAMES:
            if not any(p.is_file() for p in (folder / name).iterdir()):
                raise ValueError(f"No images found in {folder / name}")


def create_datasets(data_dir: Path, image_size: tuple[int, int],
                    batch_size: int, validation_split: float, seed: int):
    validate_data_layout(data_dir)
    common = dict(
        labels="inferred", label_mode="int", class_names=EMOTION_NAMES,
        image_size=image_size, batch_size=batch_size, color_mode="rgb",
        interpolation="bilinear"
    )
    train_dir, validation_dir, test_dir = (
        data_dir / "train", data_dir / "validation", data_dir / "test"
    )

    if validation_dir.is_dir():
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, shuffle=True, seed=seed, **common
        )
        validation_ds = tf.keras.utils.image_dataset_from_directory(
            validation_dir, shuffle=False, **common
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=validation_split,
            subset="training", shuffle=True, seed=seed, **common
        )
        validation_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=validation_split,
            subset="validation", shuffle=False, seed=seed, **common
        )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common
    )

    # Mild augmentation: FER expressions are subtle, so avoid aggressive transforms.
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.025, fill_mode="reflect"),
        layers.RandomZoom(0.04, fill_mode="reflect"),
        layers.RandomContrast(0.08),
    ], name="fer_augmentation")

    def prepare(ds, augment=False):
        def transform(images, labels):
            images = tf.cast(images, tf.float32)
            if augment:
                images = augmentation(images, training=True)
            return preprocess_input(images), labels
        return ds.map(transform, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    return (
        prepare(train_ds, True),
        prepare(validation_ds),
        prepare(test_ds),
        list(EMOTION_NAMES),
    )


def build_model(num_classes: int, image_size: tuple[int, int]):
    base_model = VGG16(
        weights="imagenet", include_top=False,
        input_shape=(image_size[0], image_size[1], 3)
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(
        512, activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)
    x = layers.Dropout(0.45)(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax",
                           name="emotion_output")(x)
    model = tf.keras.Model(inputs, outputs, name="vgg16_emotion")
    return model, base_model


def enable_fine_tuning(model, base_model, fine_tune_from="block5_conv1",
                       learning_rate=2e-5):
    names = [layer.name for layer in base_model.layers]
    if fine_tune_from not in names:
        raise ValueError(f"Unknown layer {fine_tune_from}; use block5_conv1 or block5_conv2.")
    base_model.trainable = True
    start = names.index(fine_tune_from)
    for layer in base_model.layers[:start]:
        layer.trainable = False
    for layer in base_model.layers[start:]:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate, clipnorm=1.0
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(label_smoothing=0.03),
        metrics=["accuracy"],
    )
