
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
EPOCHS = 300
BATCH_SIZE = 8
LEARNING_RATE = 0.001
PATIENCE = 30

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "outputs" / "feature_extraction" / "features.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "ann_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)


# ==========================================
# 2. LOAD SAVED FEATURES
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Features file not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)

TARGET = "final_label"
GROUP = "source_document_id"

if TARGET not in df.columns or GROUP not in df.columns:
    raise ValueError("Required target or group column is missing.")

feature_columns = [
    col for col in df.columns if col.startswith("agent")
]

if not feature_columns:
    raise ValueError("No ANN feature columns found.")

if df[feature_columns].isnull().any().any():
    raise ValueError("Feature dataset contains missing values.")

if df[TARGET].isnull().any():
    raise ValueError("Target labels contain missing values.")

X = df[feature_columns].astype(float).values
y_text = df[TARGET].astype(str).values
groups = df[GROUP].values

encoder = LabelEncoder()
y = encoder.fit_transform(y_text)

NUM_FEATURES = len(feature_columns)
NUM_CLASSES = len(encoder.classes_)

print("\nNumber of features:", NUM_FEATURES)
print("Number of classes:", NUM_CLASSES)
print("\nClass distribution:")
print(df[TARGET].value_counts())


# ==========================================
# 3. GROUP-BASED TRAIN / VALIDATION / TEST
# ==========================================

# Keep every source document entirely within
# one split to prevent data leakage.

def create_group_split(X, y, groups):

    all_classes = set(np.unique(y))

    for seed in range(1000):

        outer_split = GroupShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=seed
        )

        train_val_idx, test_idx = next(
            outer_split.split(X, y, groups)
        )

        inner_split = GroupShuffleSplit(
            n_splits=1,
            test_size=0.25,
            random_state=seed + 1000
        )

        train_relative, val_relative = next(
            inner_split.split(
                X[train_val_idx],
                y[train_val_idx],
                groups[train_val_idx]
            )
        )

        train_idx = train_val_idx[train_relative]
        val_idx = train_val_idx[val_relative]

        if (
            set(y[train_idx]) == all_classes
            and set(y[val_idx]) == all_classes
            and set(y[test_idx]) == all_classes
        ):
            return train_idx, val_idx, test_idx

    raise ValueError(
        "Could not find a group-based split containing "
        "all four classes in train, validation and test. "
        "Check the label distribution across source documents."
    )


train_idx, val_idx, test_idx = create_group_split(X, y, groups)

X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

print("\nSplit sizes:")
print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Testing:", len(test_idx))

print("\nUnique source documents:")
print("Training:", len(set(groups[train_idx])))
print("Validation:", len(set(groups[val_idx])))
print("Testing:", len(set(groups[test_idx])))


# ==========================================
# 4. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Save preprocessing objects for future reuse.
joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")
joblib.dump(encoder, OUTPUT_DIR / "label_encoder.joblib")


# ==========================================
# 5. CONVERT DATA TO PYTORCH TENSORS
# ==========================================

X_train_tensor = torch.tensor(
    X_train, dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test, dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train, dtype=torch.long
)

y_val_tensor = torch.tensor(
    y_val, dtype=torch.long
)

y_test_tensor = torch.tensor(
    y_test, dtype=torch.long
)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# ==========================================
# 6. BUILD ARTIFICIAL NEURAL NETWORK
# ==========================================

class HallucinationANN(nn.Module):

    def __init__(self, input_size, num_classes):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(16, num_classes)

        )

    def forward(self, x):
        return self.network(x)


model = HallucinationANN(
    NUM_FEATURES,
    NUM_CLASSES
).to(DEVICE)


# ==========================================
# 7. LOSS FUNCTION AND OPTIMIZER
# ==========================================

class_counts = np.bincount(
    y_train,
    minlength=NUM_CLASSES
)

class_weights = len(y_train) / (
    NUM_CLASSES * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)


# ==========================================
# 8. TRAINING WITH EARLY STOPPING
# ==========================================

best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0

history = {
    "train_loss": [],
    "val_loss": []
}

print("\nStarting ANN training...\n")

for epoch in range(EPOCHS):

    model.train()
    total_train_loss = 0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(batch_X)

        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * len(batch_X)

    train_loss = total_train_loss / len(train_dataset)

    model.eval()

    with torch.no_grad():

        val_outputs = model(
            X_val_tensor.to(DEVICE)
        )

        val_loss = criterion(
            val_outputs,
            y_val_tensor.to(DEVICE)
        ).item()

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            OUTPUT_DIR / "ann_model.pth"
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ==========================================
# 9. LOAD BEST MODEL
# ==========================================

model.load_state_dict(
    torch.load(
        OUTPUT_DIR / "ann_model.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print("\nBest epoch:", best_epoch)
print("Best validation loss:", round(best_val_loss, 4))


# ==========================================
# 10. TEST MODEL
# ==========================================

with torch.no_grad():

    test_outputs = model(
        X_test_tensor.to(DEVICE)
    )

    predictions = torch.argmax(
        test_outputs,
        dim=1
    ).cpu().numpy()

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("\n========== ANN TEST RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {f1:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=encoder.classes_,
        zero_division=0
    )
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(NUM_CLASSES)
)

cm_df = pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
)

cm_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)


# ==========================================
# 11. SAVE TRAINING RESULTS
# ==========================================

metrics = {
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "best_epoch": int(best_epoch),
    "best_validation_loss": float(best_val_loss),
    "training_samples": int(len(train_idx)),
    "validation_samples": int(len(val_idx)),
    "testing_samples": int(len(test_idx)),
    "feature_columns": feature_columns,
    "classes": encoder.classes_.tolist()
}

with open(
    OUTPUT_DIR / "test_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)


pd.DataFrame(history).to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)

metadata = {
    "input_size": NUM_FEATURES,
    "num_classes": NUM_CLASSES,
    "hidden_layers": [32, 16],
    "activation": "ReLU",
    "dropout": 0.2,
    "output_activation": "Softmax (applied during inference)",
    "feature_columns": feature_columns,
    "classes": encoder.classes_.tolist()
}

with open(
    OUTPUT_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)


print("\n====================================")
print("ANN TRAINING AND EVALUATION COMPLETE")
print("====================================")

print("\nSaved files in:", OUTPUT_DIR)

for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)
