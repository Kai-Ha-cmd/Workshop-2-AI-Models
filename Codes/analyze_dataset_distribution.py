from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS = {
    "Chilli": BASE_DIR / "Datasets" / "Chilli_Cleaned",
    "Rice": BASE_DIR / "Datasets" / "Rice_Cleaned_Complete",
    "PlantVillage": BASE_DIR / "Datasets" / "PlantVillage_Cleaned"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

for dataset_name, dataset_path in DATASETS.items():

    print(f"\n{'=' * 60}")
    print(f"{dataset_name.upper()} DATASET")
    print("=" * 60)

    train_path = dataset_path / "train"

    class_counts = {}

    for class_folder in sorted(train_path.iterdir()):

        if not class_folder.is_dir():
            continue

        count = sum(
            1 for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        class_counts[class_folder.name] = count

    for class_name, count in class_counts.items():
        print(f"{class_name:<45} {count:>6}")

    print("-" * 60)
    print(f"{'Total':<45} {sum(class_counts.values()):>6}")

    # Plot class distribution
    plt.figure(figsize=(12, 6))

    plt.bar(
        class_counts.keys(),
        class_counts.values()
    )

    plt.title(f"{dataset_name} Training Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=90)
    plt.tight_layout()

    output_path = (
        BASE_DIR / "models" /
        f"{dataset_name.lower()}_class_distribution.png"
    )

    plt.savefig(output_path, dpi=200)
    plt.show()

    print(f"Graph saved to: {output_path}")
