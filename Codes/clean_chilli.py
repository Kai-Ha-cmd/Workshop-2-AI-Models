from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import shutil

project = Path(__file__).resolve().parent.parent
source = project / "Datasets" / "Chilli Plant Diseases Dataset"
destination = project / "Datasets" / "Chilli_Cleaned"
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
split_order = {"test": 0, "valid": 1, "train": 2}

if not source.is_dir():
    raise SystemExit(f"Dataset folder not found: {source}")

if destination.exists():
    raise SystemExit(
        f"Output folder already exists: {destination}\n"
        "Rename it or choose a new output name before running."
    )

groups = defaultdict(list)

for path in source.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in extensions:
        continue

    relative = path.relative_to(source)
    if len(relative.parts) < 3 or relative.parts[0] not in split_order:
        raise SystemExit(f"Unexpected image location: {relative}")

    groups[hashlib.sha256(path.read_bytes()).hexdigest()].append({
        "path": path,
        "relative": relative,
        "split": relative.parts[0],
        "class": relative.parts[1],
    })

kept = []
conflict_groups = 0
conflict_copies = 0
duplicate_groups = 0
duplicate_copies = 0
cross_split_groups = 0

for copies in groups.values():
    if len(copies) > 1:
        duplicate_groups += 1
        if len({item["split"] for item in copies}) > 1:
            cross_split_groups += 1

    if len({item["class"] for item in copies}) > 1:
        conflict_groups += 1
        conflict_copies += len(copies)
        continue

    chosen = min(
        copies,
        key=lambda item: (
            split_order[item["split"]],
            item["relative"].as_posix().casefold(),
        ),
    )
    kept.append(chosen)
    duplicate_copies += len(copies) - 1

for item in kept:
    target = destination / item["relative"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(item["path"], target)

counts = Counter((item["split"], item["class"]) for item in kept)

print(f"Original images: {sum(map(len, groups.values()))}")
print(f"Exact duplicate groups: {duplicate_groups}")
print(f"Duplicate groups across splits: {cross_split_groups}")
print(f"Conflicting-label groups excluded: {conflict_groups}")
print(f"Copies excluded for label conflicts: {conflict_copies}")
print(f"Repeated copies excluded: {duplicate_copies}")
print(f"Cleaned images copied: {len(kept)}")
print(f"Cleaned dataset: {destination}")

print("\nImages retained per split and class:")
for split in ("train", "valid", "test"):
    for class_name in sorted({item["class"] for item in kept}):
        count = counts[(split, class_name)]
        if count:
            print(f"{split:5} {class_name:30} {count}")