
from pathlib import Path
from collections import defaultdict

project = Path(__file__).resolve().parent.parent
dataset = project / "Datasets" / "Chilli_Cleaned"

splits = ["train", "valid", "test"]
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for class_dir in sorted(
    p for split in splits
    for p in (dataset / split).iterdir()
    if p.is_dir()
):
    pass

for class_name in sorted(
    p.name for p in (dataset / "train").iterdir() if p.is_dir()
):
    filenames = defaultdict(list)

    for split in splits:
        folder = dataset / split / class_name

        if not folder.exists():
            continue

        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in extensions:
                filenames[path.name].append(str(path.relative_to(dataset)))

    collisions = {
        name: paths for name, paths in filenames.items()
        if len(paths) > 1
    }

    if collisions:
        print(f"\nClass: {class_name}")
        for name, paths in collisions.items():
            print(f"  Filename: {name}")
            for path in paths:
                print(f"    - {path}")

print("\nCollision check complete.")
