import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os


OUT_PREFIX = "results"
SAVE_PATH = f"{OUT_PREFIX}_confusion_matrix.png"

if os.path.exists(f"{OUT_PREFIX}_confusion_matrix.csv"):
    cm = pd.read_csv(f"{OUT_PREFIX}_confusion_matrix.csv").to_numpy()
    print("Loaded confusion matrix from CSV.")
else:
    print("CSV not found, computing from y_true/y_pred .npy files...")
    y_true = np.load(f"{OUT_PREFIX}_y_true.npy")
    y_pred = np.load(f"{OUT_PREFIX}_y_pred.npy")
    cm = confusion_matrix(y_true, y_pred)

classes = [chr(ord('A') + i) for i in range(26)]  # EMNIST Letters A–Z

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', cbar=True,
            xticklabels=classes, yticklabels=classes)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix - EMNIST HOG + SVM')

plt.tight_layout()
plt.savefig(SAVE_PATH, dpi=300)
print(f"✅ Confusion matrix saved to {SAVE_PATH}")
plt.show()
