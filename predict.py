"""Predict one facial-emotion image with a trained VGG16 model."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/vgg16_emotion.keras"))
    parser.add_argument("--class-names", type=Path, default=Path("output/class_names.json"))
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")
    if not args.model.is_file():
        raise FileNotFoundError(f"Model not found: {args.model}")
    if not args.class_names.is_file():
        raise FileNotFoundError(f"Class names not found: {args.class_names}")

    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(args.model)
    image = tf.keras.utils.load_img(
        args.image,
        target_size=(args.image_size, args.image_size),
        color_mode="rgb",
    )
    image_array = tf.keras.utils.img_to_array(image)
    image_array = preprocess_input(np.expand_dims(image_array, axis=0))
    probabilities = model.predict(image_array, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    print(
        json.dumps(
            {
                "emotion": class_names[predicted_index],
                "confidence": float(probabilities[predicted_index]),
                "probabilities": {
                    label: float(probability)
                    for label, probability in zip(class_names, probabilities)
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
