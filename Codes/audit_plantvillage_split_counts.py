
from pathlib import Path
from collections import Counter

project = Path(__file__).resolve().parent.parent
dataset = project / "Datasets" / "PlantVillage_Cleaned"

splits = ["train", "valid", "test"]
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

results = {}

for split in splits:
    split_dir = dataset / split

    if not split_dir.exists():
        raise FileNotFoundError(f"Missing folder: {split_dir}")

    counts = Counter()

    for class_dir in split_dir.iterdir():
        if not class_dir.is_dir():
            continue

        image_count = sum(
            1 for file in class_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() in extensions
        )

        counts[class_dir.name] = image_count

    results[split] = counts

classes = sorted(
    set().union(*(counts.keys() for counts in results.values()))
)

print("\nPLANTVILLAGE DATASET SPLIT DISTRIBUTION")
print("=" * 95)
print(f"{'Class':<45}{'Train':>10}{'Valid':>10}{'Test':>10}{'Total':>10}")
print("-" * 95)

for class_name in classes:
    train = results["train"].get(class_name, 0)
    valid = results["valid"].get(class_name, 0)
    test = results["test"].get(class_name, 0)
    total = train + valid + test

    print(f"{class_name:<45}{train:>10}{valid:>10}{test:>10}{total:>10}")

print("-" * 95)

for split in splits:
    print(f"Total {split.capitalize():<10}: {sum(results[split].values())}")

total_images = sum(
    sum(results[split].values()) for split in splits
)

print(f"Total images       : {total_images}")
