from pathlib import Path
from collections import Counter
import json
import numpy as np
import tensorflow as tf

project = Path(__file__).resolve().parent.parent
roots = [
    project / "Datasets" / "Chilli_Cleaned",
    project / "Datasets" / "Rice_Cleaned_Complete",
    project / "Datasets" / "PlantVillage_Cleaned",
]

def crop_for(root, class_name):
    if root.name == "Chilli_Cleaned":
        return "Chilli"
    if root.name == "Rice_Cleaned_Complete":
        return "Rice"
    if class_name.startswith("Pepper__"):
        return "Pepper"
    if class_name.startswith("Potato___"):
        return "Potato"
    if class_name.startswith("Tomato_"):
        return "Tomato"
    raise ValueError(f"Unknown class: {root.name}/{class_name}")

with (project / "models" / "crop_names.json").open(encoding="utf-8") as file:
    crop_names = json.load(file)
crop_to_index = {name: index for index, name in enumerate(crop_names)}
model = tf.keras.models.load_model(project / "models" / "crop_classifier.keras")

datasets = []
for root in roots:
    classes = sorted(p.name for p in (root / "test").iterdir() if p.is_dir())
    dataset = tf.keras.utils.image_dataset_from_directory(
        root / "test",
        class_names=classes,
        label_mode="int",
        image_size=(224, 224),
        batch_size=32,
        shuffle=False,
        verbose=False,
    )
    lookup = tf.constant(
        [crop_to_index[crop_for(root, name)] for name in classes],
        dtype=tf.int32,
    )

    def remap(images, labels, crop_lookup=lookup):
        images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
        return images, tf.gather(crop_lookup, labels)

    datasets.append(dataset.map(remap, num_parallel_calls=tf.data.AUTOTUNE))

test_data = datasets[0]
for dataset in datasets[1:]:
    test_data = test_data.concatenate(dataset)

actual, predicted = [], []
for images, labels in test_data.prefetch(1):
    actual.extend(labels.numpy())
    predicted.extend(tf.argmax(model(images, training=False), axis=1).numpy())

actual = np.array(actual)
predicted = np.array(predicted)
print(f"Overall accuracy: {np.mean(actual == predicted):.1%}")

recalls = []
for index, crop in enumerate(crop_names):
    mask = actual == index
    count = int(mask.sum())
    correct = int((predicted[mask] == index).sum())
    recall = correct / count
    recalls.append(recall)
    print(f"{crop:8} {correct}/{count} correct; recall {recall:.1%}")

print(f"Macro average recall: {np.mean(recalls):.1%}")
print("\nCrop confusions:")
for (true_crop, predicted_crop), count in Counter(
    (crop_names[int(a)], crop_names[int(p)])
    for a, p in zip(actual, predicted)
    if a != p
).most_common(10):
    print(f"{true_crop} -> {predicted_crop}: {count}")