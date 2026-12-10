from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import random
import shutil

project = Path(__file__).resolve().parent.parent
source = project / "Datasets" / "PlantVillage"
destination = project / "Datasets" / "PlantVillage_Cleaned"
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not source.is_dir():
    raise SystemExit(f"Dataset folder not found: {source}")
if destination.exists():
    raise SystemExit(f"Output folder already exists: {destination}")

class_dirs = sorted(
    (p for p in source.iterdir() if p.is_dir() and p.name != "PlantVillage"),
    key=lambda p: p.name.casefold(),
)
groups = defaultdict(list)

for class_dir in class_dirs:
    for path in class_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        groups[digest].append({
            "path": path,
            "class": class_dir.name,
            "within_class": path.relative_to(class_dir),
        })

by_class = defaultdict(list)
duplicates_excluded = 0

for copies in groups.values():
    labels = {item["class"] for item in copies}
    if len(labels) > 1:
        raise SystemExit(
            "Duplicate image has conflicting class labels: "
            + ", ".join(sorted(labels))
        )

    copies.sort(key=lambda item: item["path"].as_posix().casefold())
    by_class[copies[0]["class"]].append(copies[0])
    duplicates_excluded += len(copies) - 1

rng = random.Random(42)
planned = []

for class_name in sorted(by_class):
    items = sorted(
        by_class[class_name],
        key=lambda item: item["path"].as_posix().casefold(),
    )
    rng.shuffle(items)

    test_count = int(len(items) * 0.10)
    valid_count = int(len(items) * 0.10)

    splits = {
        "test": items[:test_count],
        "valid": items[test_count:test_count + valid_count],
        "train": items[test_count + valid_count:],
    }
    for split, selected in splits.items():
        planned.extend((split, class_name, item) for item in selected)

for index, (split, class_name, item) in enumerate(planned, start=1):
    target = destination / split / class_name / item["within_class"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(item["path"], target)

    if index % 500 == 0 or index == len(planned):
        print(f"Copied {index}/{len(planned)} images...", flush=True)

counts = Counter((split, class_name) for split, class_name, _ in planned)

print(f"Primary-copy images: {sum(map(len, groups.values()))}")
print(f"Duplicate groups removed: {sum(len(copies) > 1 for copies in groups.values())}")
print(f"Repeated copies excluded: {duplicates_excluded}")
print(f"Cleaned images copied: {len(planned)}")
print(f"Cleaned dataset: {destination}")
print("\nImages retained per split and class:")
for split in ("train", "valid", "test"):
    for class_name in sorted(by_class):
        print(f"{split:5} {class_name:45} {counts[(split, class_name)]}")