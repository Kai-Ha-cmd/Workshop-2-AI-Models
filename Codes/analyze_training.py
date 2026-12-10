import json
import matplotlib.pyplot as plt
from pathlib import Path

history_path = Path("models/training_history.json")

with open(history_path, "r", encoding="utf-8") as file:
    history = json.load(file)

epochs = range(1, len(history["accuracy"]) + 1)

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(epochs, history["accuracy"], marker="o", label="Training Accuracy")
plt.plot(epochs, history["val_accuracy"], marker="o", label="Validation Accuracy")
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.xticks(list(epochs))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Loss graph
plt.figure(figsize=(8, 5))
plt.plot(epochs, history["loss"], marker="o", label="Training Loss")
plt.plot(epochs, history["val_loss"], marker="o", label="Validation Loss")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(list(epochs))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()