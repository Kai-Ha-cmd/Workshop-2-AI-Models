import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "urban_agri_care.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"

DATASET_PATHS = [
    BASE_DIR / "Datasets" / "Chilli_Cleaned",
    BASE_DIR / "Datasets" / "Rice_Cleaned_Complete",
    BASE_DIR / "Datasets" / "PlantVillage_Cleaned"
]

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# ==========================================
# 2. LOAD MODEL AND CLASS NAMES
# ==========================================

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

print(f"Model loaded. Total classes: {len(class_names)}")

# ==========================================
# 3. LOAD TEST DATASETS
# ==========================================

test_datasets = []

for dataset_path in DATASET_PATHS:

    test_path = dataset_path / "test"

    dataset = tf.keras.utils.image_dataset_from_directory(
        test_path,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        label_mode="int"
    )

    local_class_names = dataset.class_names

    # Map local labels to global class indices
    local_to_global = {
        index: class_names.index(name)
        for index, name in enumerate(local_class_names)
    }

    dataset = dataset.map(
        lambda images, labels, mapping=local_to_global: (
            tf.keras.applications.mobilenet_v2.preprocess_input(images),
            tf.gather(
                tf.constant(
                    [mapping[i] for i in range(len(mapping))],
                    dtype=tf.int32
                ),
                labels
            )
        )
    )

    test_datasets.append(dataset)


# ==========================================
# 3B. EVALUATE EACH DATASET SEPARATELY
# ==========================================

dataset_names = ["Chilli", "Rice", "PlantVillage"]

print("\nDATASET-SPECIFIC EVALUATION")
print("=" * 60)

for name, dataset in zip(dataset_names, test_datasets):

    print(f"\nEvaluating {name} dataset...")

    loss, accuracy = model.evaluate(dataset, verbose=0)

    print(f"{name} Test Loss: {loss:.4f}")
    print(f"{name} Test Accuracy: {accuracy * 100:.2f}%")


# Combine all test datasets
test_data = test_datasets[0]

for dataset in test_datasets[1:]:
    test_data = test_data.concatenate(dataset)

# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in test_data:

    predictions = model.predict(images, verbose=0)

    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_labels)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

print(f"Total test images evaluated: {len(y_true)}")

# ==========================================
# 5. CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
    digits=4
)

print(report)

# Save report
report_path = BASE_DIR / "models" / "classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)

print(f"\nClassification report saved to: {report_path}")

# ==========================================
# 6. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(20, 18))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    cmap="Blues",
    xticks_rotation=90,
    values_format="d",
    ax=plt.gca(),
    colorbar=False
)

plt.title("Disease Classification Confusion Matrix")
plt.tight_layout()

matrix_path = BASE_DIR / "models" / "confusion_matrix.png"

plt.savefig(matrix_path, dpi=300, bbox_inches="tight")

print(f"Confusion matrix saved to: {matrix_path}")

plt.show()

print("\nEvaluation completed successfully.")
