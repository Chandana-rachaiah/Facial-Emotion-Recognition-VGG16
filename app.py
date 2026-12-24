
"""Facial Emotion Recognition using VGG16 - Streamlit Dashboard."""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.applications.vgg16 import preprocess_input


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_CANDIDATES = [
    BASE_DIR / "models" / "vgg16_emotion.h5",
    BASE_DIR / "models" / "vgg16_emotion.keras",
    BASE_DIR / "models_v2" / "vgg16_emotion.keras",
    BASE_DIR / "models_v2" / "vgg16_emotion.h5",
]

CLASS_NAMES_CANDIDATES = [
    BASE_DIR / "output" / "class_names.json",
    BASE_DIR / "output_v2" / "class_names.json",
]

REPORT_DIRS = [
    BASE_DIR / "output",
    BASE_DIR / "output_v2",
]

DEFAULT_CLASSES = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

EMOTION_ICONS = {
    "angry": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "happy": "😄",
    "neutral": "😐",
    "sad": "😢",
    "surprise": "😲",
}


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Facial Emotion Recognition",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def find_existing_file(paths):
    for path in paths:
        if path.is_file():
            return path
    return None


def find_report_dir():
    for folder in REPORT_DIRS:
        if (folder / "metrics.json").is_file():
            return folder

    for folder in REPORT_DIRS:
        if folder.is_dir():
            return folder

    return REPORT_DIRS[0]


def load_json(path):
    if path.is_file():
        try:
            return json.loads(
                path.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


@st.cache_resource
def load_assets():
    model_path = find_existing_file(MODEL_CANDIDATES)

    class_path = find_existing_file(CLASS_NAMES_CANDIDATES)

    if model_path is None:
        raise FileNotFoundError(
            "Trained model not found. Check your models folder."
        )

    if class_path is not None:
        class_names = load_json(class_path)
    else:
        class_names = DEFAULT_CLASSES

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model, class_names, model_path


def load_metrics():
    return load_json(
        find_report_dir() / "metrics.json"
    )


def load_training_history():
    return load_json(
        find_report_dir() / "history.json"
    )


def find_report_file(filename):
    for folder in REPORT_DIRS:
        path = folder / filename
        if path.is_file():
            return path
    return None


def get_metric(metrics, *names):
    for name in names:
        value = metrics.get(name)

        if isinstance(value, (int, float)):
            return float(value)

    return None


def show_metric(label, value):
    if value is None:
        st.metric(label, "Not available")
    else:
        st.metric(label, f"{value:.2%}")


# ==================================================
# 4. LOAD EVALUATION RESULTS
# ==================================================

metrics = load_metrics()
history = load_training_history()

# Correct mapping for your actual metrics.json file.

accuracy = get_metric(
    metrics,
    "accuracy",
    "test_accuracy"
)

precision = get_metric(
    metrics,
    "precision_macro",
    "macro_precision",
    "precision"
)

recall = get_metric(
    metrics,
    "recall_macro",
    "macro_recall",
    "recall"
)

f1_score = get_metric(
    metrics,
    "f1_macro",
    "macro_f1",
    "f1_score"
)


# ==================================================
# 5. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.title("😊 FER System")

    st.caption(
        "Facial Emotion Recognition using VGG16"
    )

    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Emotion Detection",
            "Model Performance",
            "Model Evaluation",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### Project Information")

    st.write("**Architecture:** VGG16")

    st.write("**Dataset:** FER-2013 / prepared dataset")

    st.write("**Emotion Classes:** 7")

    st.divider()

    st.caption("Deep Learning Academic Project")


# ==================================================
# 6. DASHBOARD
# ==================================================

if selected_page == "Dashboard":

    st.title("Facial Emotion Recognition Dashboard")

    st.write(
        "An AI-based facial expression classification "
        "system developed using transfer learning "
        "with the VGG16 convolutional neural network."
    )

    st.divider()

    st.subheader("Model Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric("Test Accuracy", accuracy)

    with col2:
        show_metric("Macro Precision", precision)

    with col3:
        show_metric("Macro Recall", recall)

    with col4:
        show_metric("Macro F1-score", f1_score)

    st.divider()

    st.subheader("Seven Emotion Categories")

    columns = st.columns(4)

    for index, emotion in enumerate(DEFAULT_CLASSES):

        with columns[index % 4]:

            icon = EMOTION_ICONS[emotion]

            st.markdown(
                f"### {icon} {emotion.title()}"
            )

    st.divider()

    st.subheader("Training Summary")

    train_acc = history.get("accuracy", [])

    val_acc = history.get("val_accuracy", [])

    col1, col2 = st.columns(2)

    with col1:

        if train_acc:
            st.metric(
                "Final Training Accuracy",
                f"{train_acc[-1]:.2%}"
            )
        else:
            st.write("Training accuracy unavailable.")

    with col2:

        if val_acc:
            st.metric(
                "Final Validation Accuracy",
                f"{val_acc[-1]:.2%}"
            )
        else:
            st.write("Validation accuracy unavailable.")

    st.info(
        "The application identifies visible facial expression "
        "patterns and does not determine a person's actual "
        "internal emotional state."
    )


# ==================================================
# 7. EMOTION DETECTION
# ==================================================

elif selected_page == "Emotion Detection":

    st.title("Facial Emotion Detection")

    st.write(
        "Upload a facial image to predict its visible "
        "expression category."
    )

    uploaded_file = st.file_uploader(
        "Upload a facial image",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image,
                    caption="Uploaded Facial Image",
                    width="stretch"
                )

            with col2:

                st.subheader("Image Information")

                st.write(
                    f"Width: {image.width} pixels"
                )

                st.write(
                    f"Height: {image.height} pixels"
                )

                st.write("Color format: RGB")

            if st.button(
                "Predict Emotion",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Analyzing facial expression..."):

                    model, class_names, model_path = load_assets()

                    input_shape = model.input_shape

                    height = int(input_shape[1])
                    width = int(input_shape[2])

                    resized = image.resize((width, height))

                    image_array = np.asarray(
                        resized,
                        dtype=np.float32
                    )

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    image_array = preprocess_input(
                        image_array
                    )

                    probabilities = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    predicted_index = int(
                        np.argmax(probabilities)
                    )

                    predicted_emotion = class_names[
                        predicted_index
                    ]

                    confidence = float(
                        probabilities[predicted_index]
                    )

                st.divider()

                st.subheader("Prediction Result")

                col1, col2 = st.columns(2)

                with col1:

                    st.success(
                        f"Predicted Expression: "
                        f"**{predicted_emotion.title()}**"
                    )

                with col2:

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2%}"
                    )

                st.divider()

                st.subheader(
                    "Emotion Probability Distribution"
                )

                probability_data = {
                    name.title(): float(probability)
                    for name, probability in zip(
                        class_names,
                        probabilities
                    )
                }

                st.bar_chart(probability_data)

                st.caption(
                    "These are model output probabilities, "
                    "not guaranteed measures of certainty."
                )

        except (UnidentifiedImageError, OSError):

            st.error("Please upload a valid facial image.")

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

    else:

        st.info(
            "Upload an image to start emotion detection."
        )


# ==================================================
# 8. MODEL PERFORMANCE
# ==================================================

elif selected_page == "Model Performance":

    st.title("Model Performance Analysis")

    st.write(
        "Visual analysis of training and validation performance."
    )

    if not history:

        st.warning(
            "Training history not found. "
            "Expected output/history.json."
        )

    else:

        train_accuracy = history.get(
            "accuracy",
            []
        )

        val_accuracy = history.get(
            "val_accuracy",
            []
        )

        train_loss = history.get(
            "loss",
            []
        )

        val_loss = history.get(
            "val_loss",
            []
        )

        st.subheader("Accuracy Graph")

        if train_accuracy:

            data = {
                "Training Accuracy": train_accuracy
            }

            if val_accuracy:
                data["Validation Accuracy"] = val_accuracy

            st.line_chart(data)

        else:

            st.info("Accuracy history unavailable.")

        accuracy_image = find_report_file("accuracy.png")

        if accuracy_image:

            st.image(
                str(accuracy_image),
                caption="Training Accuracy",
                width="stretch"
            )

        st.divider()

        st.subheader("Loss Graph")

        if train_loss:

            data = {
                "Training Loss": train_loss
            }

            if val_loss:
                data["Validation Loss"] = val_loss

            st.line_chart(data)

        else:

            st.info("Loss history unavailable.")

        loss_image = find_report_file("loss.png")

        if loss_image:

            st.image(
                str(loss_image),
                caption="Training and Validation Loss",
                width="stretch"
            )

        st.divider()

        st.subheader("Training Statistics")

        col1, col2 = st.columns(2)

        with col1:

            if train_accuracy:

                st.metric(
                    "Best Training Accuracy",
                    f"{max(train_accuracy):.2%}"
                )

        with col2:

            if val_accuracy:

                st.metric(
                    "Best Validation Accuracy",
                    f"{max(val_accuracy):.2%}"
                )


# ==================================================
# 9. MODEL EVALUATION
# ==================================================

elif selected_page == "Model Evaluation":

    st.title("Model Evaluation")

    st.write(
        "Evaluation metrics and classification performance "
        "on the held-out test dataset."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric("Test Accuracy", accuracy)

    with col2:
        show_metric("Macro Precision", precision)

    with col3:
        show_metric("Macro Recall", recall)

    with col4:
        show_metric("Macro F1-score", f1_score)

    st.divider()

    st.subheader("Confusion Matrix")

    confusion_image = find_report_file(
        "confusion_matrix.png"
    )

    if confusion_image:

        st.image(
            str(confusion_image),
            caption="Confusion Matrix - Test Dataset",
            width="stretch"
        )

    else:

        st.warning(
            "Confusion matrix image not found."
        )

    st.divider()

    st.subheader("Classification Report")

    report_file = find_report_file(
        "classification_report.txt"
    )

    if report_file:

        report_text = report_file.read_text(
            encoding="utf-8"
        )

        st.code(
            report_text,
            language="text"
        )

    else:

        st.warning(
            "Classification report not found."
        )

    st.divider()

    st.subheader("Individual Emotion Performance")

    per_class = metrics.get(
        "per_class",
        {}
    )

    if per_class:

        rows = []

        for emotion, values in per_class.items():

            rows.append({
                "Emotion": emotion.title(),
                "Precision": values.get("precision", 0),
                "Recall": values.get("recall", 0),
                "F1-score": values.get("f1", 0)
            })

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Individual emotion metrics are unavailable."
        )


# ==================================================
# 10. ABOUT PROJECT
# ==================================================

elif selected_page == "About Project":

    st.title("About the Project")

    st.write(
        "Facial Emotion Recognition using VGG16 is a "
        "deep-learning application that classifies visible "
        "facial expression patterns into seven categories."
    )

    st.divider()

    st.subheader("Project Objective")

    st.write(
        "To develop an image classification system using "
        "transfer learning and a pretrained VGG16 architecture."
    )

    st.divider()

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "TensorFlow",
        "Keras",
        "VGG16",
        "Streamlit",
        "NumPy",
        "Pillow",
        "Scikit-learn",
        "Matplotlib"
    ]

    st.write(" | ".join(technologies))

    st.divider()

    st.subheader("VGG16 Architecture")

    st.write(
        "VGG16 is a convolutional neural network with "
        "13 convolutional layers and 3 fully connected layers "
        "in its original architecture."
    )

    st.write(
        "This project uses ImageNet pretrained weights "
        "and a custom seven-class classification head."
    )

    st.divider()

    st.subheader("Dataset Categories")

    for emotion in DEFAULT_CLASSES:

        st.write(
            f"- {emotion.title()}"
        )

    st.divider()

    st.subheader("Project Methodology")

    st.markdown("""
    1. Dataset collection and organization.
    2. Image preprocessing and resizing.
    3. VGG16 input preprocessing.
    4. Feature extraction using pretrained VGG16.
    5. Training a custom classification head.
    6. Fine-tuning selected convolutional layers.
    7. Evaluation using accuracy, precision, recall and F1-score.
    8. Deployment using Streamlit.
    """)

    st.divider()

    st.subheader("Limitations")

    st.write(
        "The system classifies visible facial expression patterns. "
        "It cannot reliably identify a person's internal feelings "
        "or emotional state."
    )


# ==================================================
# 11. FOOTER
# ==================================================

st.divider()

st.caption(
    "Facial Emotion Recognition using VGG16 | "
    "Deep Learning Project"
)