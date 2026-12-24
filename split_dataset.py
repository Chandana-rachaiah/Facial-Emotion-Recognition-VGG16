
from pathlib import Path
import random
import shutil

DATASET_DIR = Path("dataset")
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"

CLASSES = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

VALIDATION_RATIO = 0.20
SEED = 123

random.seed(SEED)

if not TRAIN_DIR.exists():
    raise FileNotFoundError("Training folder not found.")

if VAL_DIR.exists() and any(VAL_DIR.iterdir()):
    raise FileExistsError(
        "Validation folder already contains files. "
        "Stopping to avoid moving images twice."
    )

VAL_DIR.mkdir(parents=True, exist_ok=True)

for emotion in CLASSES:
    source = TRAIN_DIR / emotion
    destination = VAL_DIR / emotion

    if not source.is_dir():
        raise FileNotFoundError(f"Missing class: {source}")

    destination.mkdir(parents=True, exist_ok=True)

    images = [
        p for p in source.iterdir()
        if p.is_file() and p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    if len(images) < 2:
        raise ValueError(f"Not enough images in {emotion}")

    random.shuffle(images)

    count = max(1, int(len(images) * VALIDATION_RATIO))

    for image in images[:count]:
        shutil.move(str(image), str(destination / image.name))

    print(
        f"{emotion}: {len(images) - count} training, "
        f"{count} validation"
    )

print("\nValidation split completed successfully!")
print("Original test dataset was not changed.")
