"""Convert the standard FER2013 CSV into validated RGB image folders."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from PIL import Image, ImageFile, UnidentifiedImageError

EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
ImageFile.LOAD_TRUNCATED_IMAGES = False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.csv.is_file():
        raise FileNotFoundError(f"FER2013 CSV not found: {args.csv}")
    if not 0 < args.validation_ratio < 1:
        raise ValueError("validation-ratio must be between 0 and 1")
    random.seed(args.seed)

    rows = []
    counts = Counter()
    with args.csv.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"emotion", "pixels", "Usage"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
        for row_number, row in enumerate(reader, start=2):
            try:
                emotion = int(row["emotion"])
                pixels = [int(value) for value in row["pixels"].split()]
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid data on CSV row {row_number}") from error
            if emotion not in range(7):
                raise ValueError(f"Invalid emotion index on CSV row {row_number}")
            if len(pixels) != 2304 or any(p < 0 or p > 255 for p in pixels):
                raise ValueError(f"Invalid 48x48 pixel data on CSV row {row_number}")
            usage = row["Usage"]
            if usage not in {"Training", "PublicTest", "PrivateTest"}:
                raise ValueError(f"Unknown Usage value on CSV row {row_number}: {usage}")
            rows.append((usage, emotion, pixels))

    for usage in ("Training", "PublicTest", "PrivateTest"):
        matching = [r for r in rows if r[0] == usage]
        if usage == "Training":
            random.shuffle(matching)
            validation_count = max(1, int(len(matching) * args.validation_ratio))
            split_rows = [("validation", *r[1:]) for r in matching[:validation_count]]
            split_rows += [("train", *r[1:]) for r in matching[validation_count:]]
        else:
            split_rows = [("test", *r[1:]) for r in matching]

        for split, emotion, pixels in split_rows:
            out_dir = args.output_dir / split / EMOTION_NAMES[emotion]
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{counts[(split, emotion)]:05d}.png"
            Image.frombytes("L", (48, 48), bytes(pixels)).convert("RGB").save(out_dir / filename)
            counts[(split, emotion)] += 1

    for split in ("train", "validation", "test"):
        missing = [name for name in EMOTION_NAMES if counts[(split, EMOTION_NAMES.index(name))] == 0]
        if missing:
            print(f"WARNING: {split} has no images for: {', '.join(missing)}")
    print("Prepared:")
    for split in ("train", "validation", "test"):
        print(f"  {split}: {sum(counts[(split, i)] for i in range(7))} images")

    for split in ("train", "validation", "test"):
        for emotion in EMOTION_NAMES:
            folder = args.output_dir / split / emotion
            if not folder.is_dir():
                continue
            for image_path in folder.glob("*"):
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except (UnidentifiedImageError, OSError):
                    print(f"WARNING: corrupted image: {image_path}")


if __name__ == "__main__":
    main()
