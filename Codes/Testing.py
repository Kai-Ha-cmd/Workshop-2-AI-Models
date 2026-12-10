from pathlib import Path

ROOT = Path(
    r"C:\Users\Khair\Documents\UTeM\Sem 5\Workshop 2\Datasets"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_DEPTH = 3

for dataset in sorted(ROOT.iterdir()):
    if not dataset.is_dir():
        continue

    print(f"\n{'=' * 70}")
    print(f"DATASET: {dataset.name}")
    print("=" * 70)

    for folder in sorted(dataset.rglob("*")):
        if not folder.is_dir():
            continue

        relative = folder.relative_to(dataset)
        depth = len(relative.parts)

        if depth > MAX_DEPTH:
            continue

        direct_images = sum(
            1 for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        child_folders = sum(
            1 for item in folder.iterdir()
            if item.is_dir()
        )

        indent = "  " * depth

        print(
            f"{indent}{folder.name}/ "
            f"[direct images: {direct_images}, "
            f"subfolders: {child_folders}]"
        )