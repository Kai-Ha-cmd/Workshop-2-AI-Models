from pathlib import Path
from collections import defaultdict
import hashlib

project = Path(__file__).resolve().parent.parent
dataset = project / "Datasets" / "PlantVillage_Cleaned"

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
groups = defaultdict(list)

for split in ["train", "valid", "test"]:
    split_dir = dataset / split

    for path in split_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        groups[digest].append({
            "path": path,
            "split": split,
            "class": path.relative_to(split_dir).parts[0]
        })

duplicate_groups = 0
cross_split_groups = 0
conflicting_labels = 0

for copies in groups.values():
    if len(copies) > 1:
        duplicate_groups += 1

        if len({x["split"] for x in copies}) > 1:
            cross_split_groups += 1

        if len({x["class"] for x in copies}) > 1:
            conflicting_labels += 1

print("\nPLANTVILLAGE DATASET AUDIT")
print("--------------------------")
print("Unique image groups:", len(groups))
print("Duplicate groups:", duplicate_groups)
print("Duplicates across splits:", cross_split_groups)
print("Conflicting label groups:", conflicting_labels)
