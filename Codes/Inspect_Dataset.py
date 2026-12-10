import os
import json

print("===== TEST DATASETS =====")

for root, dirs, files in os.walk("Datasets"):
    if os.path.basename(root).lower() == "test":
        print(f"\n{root}")

        for folder in sorted(dirs):
            path = os.path.join(root, folder)
            images = [
                f for f in os.listdir(path)
                if f.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp")
                )
            ]
            print(f"{folder}: {len(images)} images")

print("\n===== CLASS MAPPINGS =====")

for filename in ["crop_names.json", "class_names.json"]:
    path = os.path.join("models", filename)

    print(f"\n{filename}")

    if os.path.exists(path):
        with open(path) as f:
            print(json.dumps(json.load(f), indent=4))
    else:
        print("File not found!")