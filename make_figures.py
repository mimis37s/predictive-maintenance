"""Create figures/results.png: feature scatter plot and confusion matrix on the held-out recordings."""
import os

import matplotlib.pyplot as plt
import pandas as pd
import scipy.io
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.preprocessing import StandardScaler

from features import extract_features

FS = 12000          # sampling frequency (Hz)
WINDOW = 0.1        # window length (s)
FILES = [
    "data/normal_0.mat",
    "data/Normal_1.mat",
    "data/IR007_0.mat",
    "data/IR014_1.mat",
    "data/B007_0.mat",
    "data/0R007@6_0.mat",
]
TEST_RECORDINGS = ["Normal_1", "IR014_1"]
FEATURES = ["RMS", "Peak", "Kurtosis"]


def windows_to_rows(file_path):
    data = scipy.io.loadmat(file_path)
    key = [k for k in data.keys() if k.endswith("_DE_time")][0]
    signal = data[key].ravel()
    n = int(WINDOW * FS)
    name = os.path.basename(file_path).replace(".mat", "")
    label = 0 if "normal" in name.lower() else 1
    rows = []
    for start in range(0, len(signal) - n + 1, n):
        rms, peak, kurt = extract_features(signal[start:start + n])
        rows.append({"RMS": rms, "Peak": peak, "Kurtosis": kurt,
                     "Label": label, "Recording": name})
    return rows


rows = []
for f in FILES:
    rows.extend(windows_to_rows(f))
df = pd.DataFrame(rows)

test = df[df["Recording"].isin(TEST_RECORDINGS)]
train = df[~df["Recording"].isin(TEST_RECORDINGS)]

scaler = StandardScaler().fit(train[FEATURES])
model = LogisticRegression().fit(scaler.transform(train[FEATURES]), train["Label"])
pred = model.predict(scaler.transform(test[FEATURES]))
acc = accuracy_score(test["Label"], pred)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

for label, name in [(0, "Healthy"), (1, "Faulty")]:
    part = df[df["Label"] == label]
    ax1.scatter(part["RMS"], part["Kurtosis"], s=8, alpha=0.6, label=name)
ax1.set_xlabel("RMS")
ax1.set_ylabel("Kurtosis")
ax1.set_title("Features of each 0.1 s window")
ax1.legend()

ConfusionMatrixDisplay.from_predictions(
    test["Label"], pred, display_labels=["Healthy", "Faulty"], ax=ax2, colorbar=False)
ax2.set_title(f"Held-out recordings: {acc:.1%} accuracy ({len(test)} windows)")

fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/results.png", dpi=150)
print("Saved figures/results.png")
