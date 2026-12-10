
import json
import matplotlib.pyplot as plt
from pathlib import Path

project = Path(__file__).resolve().parent.parent
history_path = project / "models" / "training_history.json"

with open(history_path, "r") as f:
    history = json.load(f)

epochs = range(1, len(history["accuracy"]) + 1)

# Accuracy graph
plt.figure(figsize=(9, 5))
plt.plot(epochs, history["accuracy"], marker="o",
         label="Training Accuracy")
plt.plot(epochs, history["val_accuracy"], marker="o",
         label="Validation Accuracy")

plt.title("Disease Classifier - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig("accuracy_graph.png", dpi=150)
plt.show()

# Loss graph
plt.figure(figsize=(9, 5))
plt.plot(epochs, history["loss"], marker="o",
         label="Training Loss")
plt.plot(epochs, history["val_loss"], marker="o",
         label="Validation Loss")

plt.title("Disease Classifier - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig("loss_graph.png", dpi=150)
plt.show()
