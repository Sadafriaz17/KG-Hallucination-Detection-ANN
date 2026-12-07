import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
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

BASE_DIR = Path(__file__).resolve().parent

FEATURE_DIR = BASE_DIR / "outputs" / "feature_extraction"
ANN_DIR = BASE_DIR / "outputs" / "ann_model"
OUTPUT_DIR = BASE_DIR / "outputs" / "majority_voting"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "agent1": FEATURE_DIR / "source_verification.json",
    "agent2": FEATURE_DIR / "factual_verification.json",
    "agent3": FEATURE_DIR / "graph_consistency.json"
}

FEATURES_PATH = FEATURE_DIR / "features.csv"

TARGET = "final_label"
GROUP = "source_document_id"


# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(FEATURES_PATH)

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


agent1_data = load_json(FILES["agent1"])
agent2_data = load_json(FILES["agent2"])
agent3_data = load_json(FILES["agent3"])

agent1 = {
    item["triple_id"]: item for item in agent1_data
}

agent2 = {
    item["triple_id"]: item for item in agent2_data
}

agent3 = {
    item["triple_id"]: item for item in agent3_data
}

print("Loaded agent outputs successfully.")
print("Total triples:", len(df))


# ==========================================
# 3. RECREATE ANN TEST SPLIT
# ==========================================

# This is the same split procedure used in train_ann.py.

encoder = LabelEncoder()

y = encoder.fit_transform(
    df[TARGET].astype(str).values
)

groups = df[GROUP].values
X = np.zeros((len(df), 1))

all_classes = set(np.unique(y))

split_found = False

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
        split_found = True
        break

if not split_found:
    raise ValueError("Could not recreate the ANN data split.")

test_df = df.iloc[test_idx].copy()

print("\nRecreated ANN test split.")
print("Test samples:", len(test_df))
print("Test source documents:", test_df[GROUP].nunique())


# ==========================================
# 4. AGENT VOTING RULES
# ==========================================

def get_agent_votes(triple_id):

    a1 = agent1[triple_id]["verdict"]
    a2 = agent2[triple_id]["verdict"]
    a3 = agent3[triple_id]["verdict"]

    votes = []

    # Agent 1: Source verification
    if a1 == "SUPPORTED":

        votes.append("SOURCE_SUPPORTED")

    elif a1 == "CONTRADICTED":

        # Source contradiction alone does not prove
        # that the claim is factually incorrect.
        votes.append("INSUFFICIENT_EVIDENCE")

    # NOT_MENTIONED abstains.


    # Agent 2: Factual verification
    if a2 == "FACTUALLY_INCORRECT":

        votes.append("FACTUALLY_INCORRECT")

    elif a2 == "FACTUALLY_CORRECT":

        if a1 == "SUPPORTED":

            votes.append("SOURCE_SUPPORTED")

        else:

            votes.append("TRUE_BUT_SOURCE_UNSUPPORTED")

    # INSUFFICIENT_EVIDENCE abstains.


    # Agent 3: Graph consistency
    if a3 == "CONFLICT":

        # A graph conflict cannot identify which
        # individual claim is factually wrong.
        votes.append("INSUFFICIENT_EVIDENCE")

    # CONSISTENT and UNCERTAIN abstain.

    return votes


# ==========================================
# 5. MAJORITY VOTING
# ==========================================

def majority_vote(triple_id):

    votes = get_agent_votes(triple_id)

    if not votes:

        return "INSUFFICIENT_EVIDENCE", 0

    counts = Counter(votes)

    highest_count = max(counts.values())

    winners = [
        label for label, count in counts.items()
        if count == highest_count
    ]

    # Resolve ties conservatively.
    if len(winners) > 1:

        return "INSUFFICIENT_EVIDENCE", len(votes)

    return winners[0], len(votes)


predictions = []
vote_counts = []

for triple_id in test_df["triple_id"]:

    prediction, count = majority_vote(triple_id)

    predictions.append(prediction)
    vote_counts.append(count)


# ==========================================
# 6. EVALUATION
# ==========================================

y_true = test_df[TARGET].astype(str).values
y_pred = np.array(predictions)

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    labels=encoder.classes_,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    labels=encoder.classes_,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    labels=encoder.classes_,
    average="macro",
    zero_division=0
)

print("\n========== MAJORITY VOTING RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {f1:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=encoder.classes_,
        zero_division=0
    )
)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=encoder.classes_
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
# 8. SAVE PREDICTIONS
# ==========================================

results_df = test_df[
    ["triple_id", TARGET, GROUP]
].copy()

results_df["majority_voting_prediction"] = predictions
results_df["number_of_votes"] = vote_counts

results_df.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False
)


# ==========================================
# 9. SAVE METRICS
# ==========================================

metrics = {
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "test_samples": int(len(test_df)),
    "test_source_documents": int(test_df[GROUP].nunique()),
    "voting_rules": {
        "agent1_supported": "SOURCE_SUPPORTED",
        "agent1_contradicted": "INSUFFICIENT_EVIDENCE",
        "agent1_not_mentioned": "ABSTAIN",
        "agent2_factually_correct": (
            "SOURCE_SUPPORTED if Agent 1 supports it; "
            "otherwise TRUE_BUT_SOURCE_UNSUPPORTED"
        ),
        "agent2_factually_incorrect": "FACTUALLY_INCORRECT",
        "agent2_insufficient": "ABSTAIN",
        "agent3_conflict": "INSUFFICIENT_EVIDENCE",
        "agent3_consistent": "ABSTAIN",
        "agent3_uncertain": "ABSTAIN"
    }
}

with open(
    OUTPUT_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)


# ==========================================
# 10. COMPARE AGAINST ANN
# ==========================================

ann_metrics_path = ANN_DIR / "test_metrics.json"

if ann_metrics_path.exists():

    with open(
        ann_metrics_path,
        "r",
        encoding="utf-8"
    ) as file:

        ann_metrics = json.load(file)

    comparison = pd.DataFrame([
        {
            "Model": "ANN",
            "Accuracy": ann_metrics["accuracy"],
            "Precision": ann_metrics["precision_macro"],
            "Recall": ann_metrics["recall_macro"],
            "Macro F1": ann_metrics["f1_macro"]
        },
        {
            "Model": "Agent Voting Baseline",
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "Macro F1": f1
        }
    ])

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    print("\n========== ANN vs AGENT VOTING ==========")
    print(comparison.to_string(index=False))

else:

    print("\nANN metrics file not found. Comparison skipped.")


# ==========================================
# 11. FINISHED
# ==========================================

print("\n========================================")
print("AGENT VOTING EVALUATION COMPLETE")
print("========================================")

print("\nSaved files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)

print("\nOutput directory:", OUTPUT_DIR)
