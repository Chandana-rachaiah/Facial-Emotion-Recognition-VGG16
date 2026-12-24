"""Generate an academic report template populated with actual metrics when available."""

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as PDFImage, SimpleDocTemplate, Paragraph, Spacer

OUTPUT = Path("output")


def metrics_text():
    path = OUTPUT / "metrics.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def add_sections(doc):
    doc.add_heading("FACIAL EMOTION RECOGNITION USING VGG16", 0)
    sections = [
        ("Abstract", "This project studies visible facial-expression classification with a VGG16-based transfer-learning model. It provides dataset preparation, training, evaluation, command-line prediction, and a Streamlit interface. The application is intended to classify visible expression patterns and must not be interpreted as identifying internal emotional state."),
        ("Introduction", "Facial-expression recognition is a computer vision classification task with applications in human-computer interaction, accessibility research, and affective computing. This project uses seven FER-2013 classes."),
        ("Problem Statement", "Develop a reproducible system that converts facial images into RGB tensors, extracts features with VGG16, and predicts one of seven expression categories."),
        ("Objectives", "Prepare and validate FER-2013; implement transfer learning; train and evaluate; save reproducible metrics and graphs; provide prediction interfaces."),
        ("Existing System", "[PLACEHOLDER: describe the existing/manual system used for the academic submission.]"),
        ("Proposed System", "Use pretrained VGG16 convolutional features, a custom dense classification head, augmentation, early stopping, checkpointing, independent test evaluation, and Streamlit upload inference."),
        ("Literature Review", "[PLACEHOLDER: add course-required reviewed papers. Foundational references include LeCun et al., Simonyan and Zisserman (VGG), and Goodfellow et al. on FER-2013.]"),
        ("Software and Hardware Requirements", "Windows 10/11, Python 3.11, TensorFlow 2.20, 224 x 224 RGB input, CPU or CUDA-capable GPU. Training is considerably faster with sufficient GPU memory."),
        ("Dataset Description", "FER-2013 contains 48 x 48 grayscale images and seven expression classes. The preparation script converts images to RGB. Obtain the dataset lawfully from Kaggle or its recognized dataset source and inspect its license/terms."),
        ("System Architecture", "Input image -> RGB 224 x 224 resize -> VGG16 preprocessing -> VGG16 feature extractor -> global pooling -> dense/dropout -> softmax."),
        ("Methodology", "Convert CSV rows to folders, create train/validation/test sets, augment training images, train the frozen feature extractor, optionally fine-tune selected VGG16 layers, evaluate independently, and save artifacts."),
        ("VGG16 Architecture", "VGG16 is used without its original classification head. ImageNet convolutional features feed a global pooling and custom dense head."),
        ("Data Preprocessing", "Images are converted to RGB, resized to 224 x 224, and transformed with VGG16 preprocess_input. Horizontal flip, rotation, and zoom augmentation are applied to training batches."),
        ("Model Training", "[ACTUAL/PLACEHOLDER: run train.py to populate actual epochs, callbacks, and metrics.]"),
        ("Implementation", "prepare_fer2013.py prepares data; emotion_vgg16.py creates datasets/model; train.py trains/evaluates; predict.py performs CLI inference; app.py provides Streamlit inference."),
        ("Results and Discussion", "[PLACEHOLDER until training is executed.]"),
        ("Advantages", "Reusable pretrained features, compact head, augmentation, checkpoints, early stopping, reproducible folder layout."),
        ("Limitations", "Dataset bias, low-resolution source images, possible demographic or context bias, limited internal-state validity, and dependency on data quality."),
        ("Applications", "Human-computer interaction research, accessibility prototypes, interface usability studies, and affective computing demonstrations."),
        ("Future Enhancements", "Larger diverse datasets, facial-region detection, uncertainty estimates, cross-dataset validation, and fairness evaluation."),
        ("Conclusion", "[PLACEHOLDER: summarize actual observed results after training.]"),
        ("References", "1. Simonyan, K. and Zisserman, A. \"Very Deep Convolutional Networks for Large-Scale Image Recognition,\" arXiv:1409.1556.\n2. Goodfellow, I. J. et al. \"Challenges in Representation Learning: A Report on Three Machine Learning Contests,\" 2013.\n3. TensorFlow Keras Applications documentation.\n4. [PLACEHOLDER: add dataset source and license URL; verify citation details.]"),
    ]
    metrics = metrics_text()
    if metrics:
        doc.add_heading("Actual Recorded Metrics", 1)
        doc.add_paragraph(json.dumps(metrics, indent=2))
    for title, text in sections:
        doc.add_heading(title, 1)
        doc.add_paragraph(text)
    for filename, title in (("accuracy.png", "Accuracy Graph"),
                            ("loss.png", "Loss Graph"),
                            ("confusion_matrix.png", "Confusion Matrix"),
                            ("app_screenshot.png", "Application Screenshot")):
        path = OUTPUT / filename
        doc.add_heading(title, 1)
        if path.is_file():
            doc.add_picture(str(path), width=Inches(6))
        else:
            doc.add_paragraph("[PLACEHOLDER: no generated artifact found.]")


def generate_docx(path):
    doc = Document()
    add_sections(doc)
    doc.save(path)


def generate_pdf(path):
    styles = getSampleStyleSheet()
    story = [Paragraph("FACIAL EMOTION RECOGNITION USING VGG16", styles["Title"]), Spacer(1, 12)]
    metrics = metrics_text()
    if metrics:
        story += [Paragraph("Actual Recorded Metrics", styles["Heading2"]),
                  Paragraph(json.dumps(metrics, indent=2).replace("\n", "<br/>"), styles["BodyText"]),
                  Spacer(1, 12)]
    story += [Paragraph("Report generated by generate_report.py. Detailed report sections are available in DOCX format.", styles["BodyText"])]
    for filename, title in (("accuracy.png", "Accuracy Graph"), ("loss.png", "Loss Graph"),
                            ("confusion_matrix.png", "Confusion Matrix")):
        story += [Paragraph(title, styles["Heading2"])]
        image_path = OUTPUT / filename
        if image_path.is_file():
            story.append(PDFImage(str(image_path), width=450, height=300))
        else:
            story.append(Paragraph("[PLACEHOLDER: no generated artifact found.]"))
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


if __name__ == "__main__":
    generate_docx(OUTPUT / "Facial_Emotion_Recognition_Report.docx")
    generate_pdf(OUTPUT / "Facial_Emotion_Recognition_Report.pdf")
    print("Generated report files in", OUTPUT)
