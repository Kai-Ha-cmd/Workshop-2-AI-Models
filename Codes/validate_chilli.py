from pathlib import Path
from PIL import Image

root = Path(__file__).resolve().parent.parent / "Datasets" / "Chilli_Cleaned"
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions]
bad = []

for path in images:
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as error:
        bad.append((path, str(error)))

print(f"Images checked: {len(images)}")
print(f"Unreadable images: {len(bad)}")
for path, error in bad:
    print(path, "|", error)