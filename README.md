# Facial Emotion Recognition using VGG16

A seven-class FER-2013 facial-expression classifier using ImageNet-pretrained VGG16. Predictions describe visible expression patterns and should not be interpreted as a person's actual internal emotional state.

## 1. Dataset

The FER-2013 CSV is not included. Obtain `fer2013.csv` from a lawful source and follow its license/terms. Expected CSV columns: `emotion`, `pixels`, `Usage`.

Prepare the folder structure (the script creates the folders):

```cmd
python prepare_fer2013.py --csv "C:\path\to\fer2013.csv" --output-dir data --validation-ratio 0.2 --seed 123
```

The script uses the `Training` rows to create train/validation splits. The official `PublicTest` and `PrivateTest` rows are kept in the test split. Do not place augmented/synthetic copies of test images in training or validation data.

Expected structure after CSV preparation:

```text
data/
  train/<7 emotion folders>/
  validation/<7 emotion folders>/
  test/<7 emotion folders>/
```

If you already have the usual FER-2013 image-folder dataset with only `train/` and `test/` (each containing the seven emotion folders), you can use that directly. The training script will create a reproducible validation split from `train/`; keep `test/` untouched.

## 2. Windows setup

Use Python 3.11 (64-bit) in a virtual environment:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. Train

The default 96x96 input is intended to reduce memory and training time for 48x48 FER-2013 images, especially on CPU systems. It uses mild augmentation, class weights computed only from the training split, learning-rate reduction, early stopping, and separate best-checkpoint selection for the frozen and fine-tuning stages.

```cmd
python train.py --data-dir data --output-dir output --model-dir models --epochs 12 --fine-tune-epochs 8 --batch-size 16 --image-size 96 --seed 123
```

For a GPU environment, you can try a larger input size and batch size after confirming available memory:

```cmd
python train.py --data-dir data --output-dir output --model-dir models --epochs 15 --fine-tune-epochs 10 --batch-size 32 --image-size 128 --seed 123
```

The script compares the head-only and fine-tuned checkpoints using validation loss, then evaluates the selected model once on the untouched test split. It writes:

- `models/vgg16_emotion.keras`
- `output/class_names.json` and `output/class_weights.json`
- `output/metrics.json` and `output/classification_report.txt`
- `output/confusion_matrix.png`, `output/accuracy.png`, `output/loss.png`
- `output/history.json`

No accuracy is guaranteed; use the actual test results produced by your run.

## 4. Predict and launch the app

```cmd
python predict.py --image "C:\path\to\face.jpg" --model models\vgg16_emotion.keras --class-names output\class_names.json
streamlit run app.py
```

The Streamlit app reads the image dimensions from the trained model, so it works with the default 96x96 model or a model trained at another supported image size.

## 5. Report

Run `python generate_report.py` after training. Confirm that the report uses the new `output/metrics.json`; do not copy old accuracy values into the final report.

## Notes

- The seven output labels are ordered alphabetically: angry, disgust, fear, happy, neutral, sad, surprise.
- VGG16 ImageNet weights may need to download the first time.
- If memory is limited, keep batch size at 8 or 16. If training on CPU is too slow, run this same training script in a GPU-enabled Colab runtime.
