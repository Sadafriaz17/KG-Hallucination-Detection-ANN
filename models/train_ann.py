import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
HIDDEN_SIZE = 8
DROPOUT = 0.0
EPOCHS = 250
BATCH_SIZE = 16
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-3
PATIENCE = 30

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "feature_extraction" / "features.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "ann_model"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==========================================
# 2. COMPACT ANN ARCHITECTURE
# ==========================================

class HallucinationANN(nn.Module):
    def __init__(self, input_size: int, num_classes: int, hidden_size: int = HIDDEN_SIZE, dropout: float = DROPOUT):
        super().__init__()
        layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_size, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def create_outer_test_split(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Preserve the exact 64 train+val / 16 test document-grouped split."""
    all_classes = set(np.unique(y))
    for seed in range(1000):
        outer_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        train_val_idx, test_idx = next(outer_split.split(X, y, groups))
        inner_split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1000)
        tr_rel, val_rel = next(inner_split.split(X[train_val_idx], y[train_val_idx], groups[train_val_idx]))
        tr_idx = train_val_idx[tr_rel]
        val_idx = train_val_idx[val_rel]
        if (
            set(y[tr_idx]) == all_classes
            and set(y[val_idx]) == all_classes
            and set(y[test_idx]) == all_classes
        ):
            return train_val_idx, test_idx
    raise ValueError("Could not recreate the document-grouped test split.")


def main() -> None:
    print("Device:", DEVICE)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Features file not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print("\nDataset loaded successfully.")
    print("Dataset shape:", df.shape)

    TARGET = "final_label"
    GROUP = "source_document_id"
    if TARGET not in df.columns or GROUP not in df.columns:
        raise ValueError("Required target or group column is missing.")

    all_feature_columns = [col for col in df.columns if col.startswith("agent")]
    if not all_feature_columns:
        raise ValueError("No ANN feature columns found.")
    if df[all_feature_columns].isnull().any().any() or df[TARGET].isnull().any():
        raise ValueError("Dataset contains missing values.")

    encoder = LabelEncoder()
    y = encoder.fit_transform(df[TARGET].astype(str).values)
    groups = df[GROUP].values
    num_classes = len(encoder.classes_)

    train_val_idx, test_idx = create_outer_test_split(
        np.zeros((len(df), 1)), y, groups
    )

    # Remove zero-variance features using train/val data only (never inspect test_idx).
    tv_df = df.iloc[train_val_idx]
    feature_columns = [
        col for col in all_feature_columns if tv_df[col].nunique() > 1
    ]
    num_features = len(feature_columns)

    X = df[feature_columns].astype(float).values
    X_tv, y_tv, groups_tv = X[train_val_idx], y[train_val_idx], groups[train_val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print(f"\nActive ANN features (zero-variance removed on train/val): {num_features}")
    print("Train+Val samples:", len(train_val_idx), "| Docs:", len(set(groups_tv)))
    print("Test samples:", len(test_idx), "| Docs:", len(set(groups[test_idx])))

    # ==========================================
    # 3. 8-FOLD DOCUMENT-GROUPED CV TRAINING
    # ==========================================
    logo = LeaveOneGroupOut()
    fold_models = []
    fold_scalers = []
    fold_metrics = []
    history_rows = []
    all_val_true = []
    all_val_pred = []

    for fold_idx, (tr_rel, va_rel) in enumerate(logo.split(X_tv, y_tv, groups_tv)):
        set_seed(SEED + fold_idx)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tv[tr_rel])
        X_va = scaler.transform(X_tv[va_rel])
        y_tr, y_va = y_tv[tr_rel], y_tv[va_rel]

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long)
        X_va_t = torch.tensor(X_va, dtype=torch.float32)
        y_va_t = torch.tensor(y_va, dtype=torch.long)

        train_loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t), batch_size=BATCH_SIZE, shuffle=True
        )
        model = HallucinationANN(num_features, num_classes).to(DEVICE)

        counts = np.bincount(y_tr, minlength=num_classes)
        class_weights = torch.tensor(
            len(y_tr) / (num_classes * np.maximum(counts, 1)), dtype=torch.float32
        ).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )

        best_val_loss = float("inf")
        best_train_loss = 0.0
        best_epoch = 0
        patience_counter = 0
        best_state = None

        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0.0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(batch_X), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_X)
            train_loss = total_loss / len(y_tr)

            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(X_va_t.to(DEVICE)), y_va_t.to(DEVICE)).item()

            history_rows.append({
                "fold": fold_idx + 1,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
            })

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_train_loss = train_loss
                best_epoch = epoch + 1
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            tr_pred = torch.argmax(model(X_tr_t.to(DEVICE)), dim=1).cpu().numpy()
            va_pred = torch.argmax(model(X_va_t.to(DEVICE)), dim=1).cpu().numpy()

        tr_acc = accuracy_score(y_tr, tr_pred)
        va_acc = accuracy_score(y_va, va_pred)
        va_f1 = f1_score(y_va, va_pred, average="macro", zero_division=0)
        val_doc = str(groups_tv[va_rel][0])
        fold_metrics.append({
            "fold": fold_idx + 1,
            "val_document": val_doc,
            "best_epoch": best_epoch,
            "best_train_loss": best_train_loss,
            "best_val_loss": best_val_loss,
            "train_acc": tr_acc,
            "val_acc": va_acc,
            "val_macro_f1": va_f1,
        })
        fold_models.append(best_state)
        fold_scalers.append(scaler)
        all_val_true.extend(y_va.tolist())
        all_val_pred.extend(va_pred.tolist())

    cv_df = pd.DataFrame(fold_metrics)
    cv_df.to_csv(OUTPUT_DIR / "cv_results.csv", index=False)
    pd.DataFrame(history_rows).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    print("\n========== 8-FOLD DOCUMENT-GROUPED CV RESULTS ==========")
    print(f"Train Acc: {cv_df['train_acc'].mean():.4f} +/- {cv_df['train_acc'].std(ddof=0):.4f}")
    print(f"Val Acc:   {cv_df['val_acc'].mean():.4f} +/- {cv_df['val_acc'].std(ddof=0):.4f}")
    print(f"Val F1:    {cv_df['val_macro_f1'].mean():.4f} +/- {cv_df['val_macro_f1'].std(ddof=0):.4f}")
    print(f"Pooled CV Acc: {accuracy_score(all_val_true, all_val_pred):.4f}")
    print(f"Pooled CV F1:  {f1_score(all_val_true, all_val_pred, average='macro', zero_division=0):.4f}")
    print(f"Train-Val Gap: {cv_df['train_acc'].mean() - cv_df['val_acc'].mean():.4f}")

    # Save representative scaler/model + full 8-fold ensemble artifact
    full_scaler = StandardScaler().fit(X_tv)
    joblib.dump(full_scaler, OUTPUT_DIR / "scaler.joblib")
    joblib.dump(encoder, OUTPUT_DIR / "label_encoder.joblib")
    torch.save(fold_models[0], OUTPUT_DIR / "ann_model.pth")
    torch.save(
        {"fold_states": fold_models, "fold_scalers": fold_scalers},
        OUTPUT_DIR / "ann_ensemble.pth",
    )

    # ==========================================
    # 4. SINGLE FINAL EVALUATION ON UNTOUCHED TEST SET
    # ==========================================
    prob_sum = np.zeros((len(X_test), num_classes), dtype=np.float64)
    for state, fold_scaler in zip(fold_models, fold_scalers):
        m = HallucinationANN(num_features, num_classes).to(DEVICE)
        m.load_state_dict(state)
        m.eval()
        X_test_s = torch.tensor(fold_scaler.transform(X_test), dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(m(X_test_s), dim=1).cpu().numpy()
        prob_sum += probs

    predictions = np.argmax(prob_sum / len(fold_models), dim=None) if False else np.argmax(prob_sum / len(fold_models), axis=1)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="macro", zero_division=0)
    recall = recall_score(y_test, predictions, average="macro", zero_division=0)
    f1 = f1_score(y_test, predictions, average="macro", zero_division=0)

    print("\n========== IMPROVED ANN TEST RESULTS (N=16) ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {f1:.4f}")
    print("\nClassification Report:\n")
    print(
        classification_report(
            y_test,
            predictions,
            labels=np.arange(num_classes),
            target_names=encoder.classes_,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_test, predictions, labels=np.arange(num_classes))
    pd.DataFrame(cm, index=encoder.classes_, columns=encoder.classes_).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "cv_val_accuracy_mean": float(cv_df["val_acc"].mean()),
        "cv_val_accuracy_std": float(cv_df["val_acc"].std(ddof=0)),
        "cv_val_f1_mean": float(cv_df["val_macro_f1"].mean()),
        "cv_val_f1_std": float(cv_df["val_macro_f1"].std(ddof=0)),
        "cv_train_val_gap": float(cv_df["train_acc"].mean() - cv_df["val_acc"].mean()),
        "mean_best_epoch": float(cv_df["best_epoch"].mean()),
        "best_validation_loss": float(cv_df["best_val_loss"].mean()),
        "training_samples": int(len(train_val_idx)),
        "validation_samples": int(len(train_val_idx) // 8),
        "testing_samples": int(len(test_idx)),
        "feature_columns": feature_columns,
        "classes": encoder.classes_.tolist(),
    }
    with open(OUTPUT_DIR / "test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    metadata = {
        "architecture": "8-Fold Document-Grouped Compact ANN Ensemble",
        "input_size": num_features,
        "num_classes": num_classes,
        "hidden_layers": [HIDDEN_SIZE],
        "activation": "ReLU",
        "dropout": DROPOUT,
        "weight_decay": WEIGHT_DECAY,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "n_folds": len(fold_models),
        "output_activation": "Softmax ensemble average",
        "feature_columns": feature_columns,
        "classes": encoder.classes_.tolist(),
    }
    with open(OUTPUT_DIR / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)


if __name__ == "__main__":
    main()
