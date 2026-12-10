
from pathlib import Path
from collections import defaultdict
import random
import hashlib
import shutil

# Configuration
SEED = 42
TRAIN_RATIO = 0.80
VALID_RATIO = 0.10
EXPECTED_TOTAL = 6051

project = Path(__file__).resolve().parent.parent
dataset = project / "Datasets" / "Chilli_Cleaned"
temp_dataset = dataset.parent / "Chilli_Cleaned_TEMP"

splits = ["train", "valid", "test"]
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(SEED)


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


# 1. Collect images by class
class_images = defaultdict(list)

for split in splits:
    split_dir = dataset / split

    if not split_dir.exists():
        raise FileNotFoundError(f"Missing folder: {split_dir}")

    for class_dir in split_dir.iterdir():
        if not class_dir.is_dir():
            continue

        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in extensions:
                class_images[class_dir.name].append(image_path)

original_hashes = {}

for class_name, images in class_images.items():
    for image in images:
        original_hashes[(class_name, sha256(image))] = (
            original_hashes.get((class_name, sha256(image)), 0) + 1
        )

total_images = sum(len(images) for images in class_images.values())

print("Images collected:", total_images)
print("Classes found:", len(class_images))

if total_images != EXPECTED_TOTAL:
    raise ValueError(
        f"Expected {EXPECTED_TOTAL}, found {total_images}. "
        "Original dataset was not modified."
    )

if temp_dataset.exists():
    raise FileExistsError(
        f"{temp_dataset} already exists. Inspect it before continuing."
    )


# 2. Prepare stratified assignments
assignments = {}

for class_name, images in sorted(class_images.items()):
    images = sorted(images)
    random.shuffle(images)

    total = len(images)
    train_end = round(total * TRAIN_RATIO)
    valid_end = train_end + round(total * VALID_RATIO)

    assignments[class_name] = {
        "train": images[:train_end],
        "valid": images[train_end:valid_end],
        "test": images[valid_end:]
    }


# 3. Copy images with unique filenames
try:
    for split in splits:
        for class_name, split_data in assignments.items():
            destination = temp_dataset / split / class_name
            destination.mkdir(parents=True, exist_ok=True)

            for index, source in enumerate(split_data[split], start=1):
                new_name = f"{class_name}_{index:06d}{source.suffix.lower()}"
                shutil.copy2(source, destination / new_name)

    # 4. Verify copied image count
    copied_images = [
        p for p in temp_dataset.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    if len(copied_images) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} copied images, found {len(copied_images)}"
        )

    # 5. Verify every original image hash is preserved
    copied_hashes = defaultdict(int)

    for class_name in assignments:
        for image in (temp_dataset / "train" / class_name).glob("*"):
            if image.is_file():
                copied_hashes[(class_name, sha256(image))] += 1

        for split in ["valid", "test"]:
            for image in (temp_dataset / split / class_name).glob("*"):
                if image.is_file():
                    copied_hashes[(class_name, sha256(image))] += 1

    if dict(original_hashes) != dict(copied_hashes):
        raise RuntimeError("SHA256 verification failed. Original remains unchanged.")

    print("Image count verification: PASSED")
    print("SHA256 verification: PASSED")

except Exception:
    if temp_dataset.exists():
        shutil.rmtree(temp_dataset)
    raise


# 6. Replace original dataset
for split in splits:
    shutil.rmtree(dataset / split)

    shutil.move(
        str(temp_dataset / split),
        str(dataset / split)
    )

shutil.rmtree(temp_dataset)


# 7. Final distribution report
print("\nNEW CHILLI DATASET DISTRIBUTION")
print("=" * 75)
print(f"{'Class':<30}{'Train':>10}{'Valid':>10}{'Test':>10}")

final_total = 0

for class_name in sorted(assignments):
    counts = []

    for split in splits:
        folder = dataset / split / class_name

        count = sum(
            1 for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

        counts.append(count)

    final_total += sum(counts)

    print(
        f"{class_name:<30}"
        f"{counts[0]:>10}"
        f"{counts[1]:>10}"
        f"{counts[2]:>10}"
    )

print("=" * 75)
print("Final total:", final_total)
print("Dataset successfully re-split!")
