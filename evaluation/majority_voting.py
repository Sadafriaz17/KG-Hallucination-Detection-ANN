import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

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
    confusion_matrix,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "outputs" / "feature_extraction"
ANN_DIR = BASE_DIR / "outputs" / "ann_model"
OUTPUT_DIR = BASE_DIR / "outputs" / "majority_voting"

FINAL_LABELS = (
    "SOURCE_SUPPORTED",
    "TRUE_BUT_SOURCE_UNSUPPORTED",
    "FACTUALLY_INCORRECT",
    "INSUFFICIENT_EVIDENCE",
)

USABLE_AGENT2_STATUSES = frozenset({"OK"})
ABSTAIN_AGENT2_STATUSES = frozenset({
    "API_ERROR",
    "RATE_LIMITED",
    "AMBIGUOUS_ENTITY",
    "UNSUPPORTED_RELATION",
    "INVALID_INPUT",
    "INSUFFICIENT_EVIDENCE",
})


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _safe_confidence(result: Optional[Mapping[str, Any]]) -> float:
    if not isinstance(result, Mapping):
        return 0.0
    try:
        val = float(result.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, val))


def _agent1_signal(result: Optional[Mapping[str, Any]]) -> Tuple[Optional[str], float]:
    if not isinstance(result, Mapping):
        return None, 0.0
    explanation = str(result.get("explanation", ""))
    if explanation.startswith("[AGENT ERROR]"):
        return None, 0.0
    verdict = result.get("verdict")
    if verdict not in ("SUPPORTED", "CONTRADICTED", "NOT_MENTIONED"):
        return None, 0.0
    return verdict, _safe_confidence(result)


def _agent2_signal(result: Optional[Mapping[str, Any]]) -> Tuple[Optional[str], float]:
    if not isinstance(result, Mapping):
        return None, 0.0
    verdict = result.get("verdict")
    status = result.get("evidence_status")
    if status in ABSTAIN_AGENT2_STATUSES:
        return None, 0.0
    if verdict not in ("FACTUALLY_CORRECT", "FACTUALLY_INCORRECT"):
        return None, 0.0
    if status is not None and status not in USABLE_AGENT2_STATUSES:
        return None, 0.0
    return verdict, _safe_confidence(result)


def _agent2_has_retrieved_mismatch(result: Optional[Mapping[str, Any]]) -> bool:
    """Return True only when Agent 2 retrieved Wikidata property statements and
    confirmed the queried object is absent (never on errors, ambiguity, or
    qualified matching statements).
    """
    if not isinstance(result, Mapping):
        return False
    if result.get("evidence_status") != "INSUFFICIENT_EVIDENCE":
        return False
    if result.get("verdict") != "INSUFFICIENT_EVIDENCE":
        return False
    evidence = str(result.get("evidence") or "").strip()
    evidence_source = str(result.get("evidence_source") or "").strip()
    explanation = str(result.get("explanation") or "").casefold()
    if not evidence or not evidence_source:
        return False
    if "statement target(s)" not in evidence or "queried object is" not in evidence:
        return False
    if "does not show the queried object" not in explanation:
        return False
    if any(bad in explanation for bad in ("qualified", "error", "failed", "ambiguous")):
        return False
    return True


def _agent3_signal(result: Optional[Mapping[str, Any]]) -> Tuple[Optional[str], float]:
    if not isinstance(result, Mapping):
        return None, 0.0
    verdict = result.get("verdict")
    if verdict not in ("CONSISTENT", "CONFLICT", "UNCERTAIN"):
        return None, 0.0
    return verdict, _safe_confidence(result)


def combine_evidence(
    a1_result: Optional[Mapping[str, Any]],
    a2_result: Optional[Mapping[str, Any]],
    a3_result: Optional[Mapping[str, Any]],
) -> Tuple[str, int, Dict[str, float]]:
    """Combine Agent 1, 2, and 3 outputs using evidence-aware, confidence-weighted rules.

    Returns (predicted_label, active_signal_count, label_scores).
    """
    a1_verdict, w1 = _agent1_signal(a1_result)
    a2_verdict, w2 = _agent2_signal(a2_result)
    a3_verdict, w3 = _agent3_signal(a3_result)

    scores: Dict[str, float] = {label: 0.0 for label in FINAL_LABELS}
    active_signals = 0

    # 1. Source support (Agent 1 SUPPORTED)
    if a1_verdict == "SUPPORTED":
        scores["SOURCE_SUPPORTED"] += w1
        active_signals += 1
        if a2_verdict == "FACTUALLY_CORRECT":
            scores["SOURCE_SUPPORTED"] += w2
            active_signals += 1
        elif a2_verdict == "FACTUALLY_INCORRECT":
            # Direct conflict between source support and Wikidata refutation:
            # Factual refutation outweighs source support only if stronger,
            # otherwise conservative abstention via conflicting scores.
            scores["FACTUALLY_INCORRECT"] += w2
            active_signals += 1

    # 2. Factually correct without source support (Agent 2 FACTUALLY_CORRECT + not SUPPORTED)
    elif a2_verdict == "FACTUALLY_CORRECT":
        active_signals += 1
        if a1_verdict == "CONTRADICTED":
            # Direct conflict: source contradicts what Wikidata supports.
            scores["INSUFFICIENT_EVIDENCE"] += max(w1, w2)
            active_signals += 1
        else:
            scores["TRUE_BUT_SOURCE_UNSUPPORTED"] += w2
            if a1_verdict == "NOT_MENTIONED":
                scores["TRUE_BUT_SOURCE_UNSUPPORTED"] += 0.25 * w1
                active_signals += 1

    # 3. Factual incorrectness:
    #    - Direct Agent 2 FACTUALLY_INCORRECT (with evidence_status OK)
    #    - OR corroborated Agent 1 CONTRADICTED + Agent 3 CONFLICT (never either alone)
    if a2_verdict == "FACTUALLY_INCORRECT" and a1_verdict != "SUPPORTED":
        scores["FACTUALLY_INCORRECT"] += 1.5 * w2
        active_signals += 1
        if a1_verdict == "CONTRADICTED":
            scores["FACTUALLY_INCORRECT"] += w1
            active_signals += 1
        if a3_verdict == "CONFLICT":
            scores["FACTUALLY_INCORRECT"] += 0.5 * w3
            active_signals += 1
    elif a1_verdict == "CONTRADICTED" and a2_verdict is None:
        active_signals += 1
        has_graph_conflict = a3_verdict == "CONFLICT"
        has_retrieved_mismatch = _agent2_has_retrieved_mismatch(a2_result)
        if has_graph_conflict or has_retrieved_mismatch:
            # Corroborated contradiction: source contradiction backed by
            # structural graph conflict and/or retrieved Wikidata mismatch.
            if has_graph_conflict:
                scores["FACTUALLY_INCORRECT"] += 0.5 * (w1 + w3)
                active_signals += 1
            if has_retrieved_mismatch:
                scores["FACTUALLY_INCORRECT"] += w1
                active_signals += 1
        else:
            # Agent 1 CONTRADICTED alone is insufficient for FACTUALLY_INCORRECT.
            scores["INSUFFICIENT_EVIDENCE"] += w1

    # 4. Structural uncertainty when both Agent 1 and Agent 2 abstain
    if a1_verdict == "NOT_MENTIONED" and a2_verdict is None and a3_verdict == "UNCERTAIN":
        scores["INSUFFICIENT_EVIDENCE"] += w3
        active_signals += 1

    # 5. Select highest-scoring label; abstain conservatively on zero or tied scores
    max_score = max(scores.values())
    if max_score <= 0.0:
        return "INSUFFICIENT_EVIDENCE", active_signals, scores

    winners = [
        label for label, score in scores.items()
        if np.isclose(score, max_score, atol=1e-9)
    ]
    if len(winners) > 1:
        return "INSUFFICIENT_EVIDENCE", active_signals, scores

    return winners[0], active_signals, scores


def recreate_ann_split(df: pd.DataFrame) -> pd.DataFrame:
    """Recreate the exact GroupShuffleSplit used by models/train_ann.py."""
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["final_label"].astype(str).values)
    groups = df["source_document_id"].values
    X = np.zeros((len(df), 1))
    all_classes = set(np.unique(y))

    for seed in range(1000):
        outer_split = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=seed
        )
        train_val_idx, test_idx = next(outer_split.split(X, y, groups))

        inner_split = GroupShuffleSplit(
            n_splits=1, test_size=0.25, random_state=seed + 1000
        )
        train_relative, val_relative = next(
            inner_split.split(
                X[train_val_idx], y[train_val_idx], groups[train_val_idx]
            )
        )
        train_idx = train_val_idx[train_relative]
        val_idx = train_val_idx[val_relative]

        if (
            set(y[train_idx]) == all_classes
            and set(y[val_idx]) == all_classes
            and set(y[test_idx]) == all_classes
        ):
            return df.iloc[test_idx].copy()

    raise ValueError("Could not recreate the ANN data split.")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURE_DIR / "features.csv")

    agent1 = {
        item["triple_id"]: item
        for item in load_json(FEATURE_DIR / "source_verification.json")
    }
    agent2 = {
        item["triple_id"]: item
        for item in load_json(FEATURE_DIR / "factual_verification.json")
    }
    agent3 = {
        item["triple_id"]: item
        for item in load_json(FEATURE_DIR / "graph_consistency.json")
    }

    print("Loaded agent outputs successfully.")
    print("Total triples:", len(df))

    test_df = recreate_ann_split(df)
    print("\nRecreated ANN test split.")
    print("Test samples:", len(test_df))
    print("Test source documents:", test_df["source_document_id"].nunique())

    predictions = []
    vote_counts = []
    for triple_id in test_df["triple_id"]:
        pred, count, _ = combine_evidence(
            agent1.get(triple_id),
            agent2.get(triple_id),
            agent3.get(triple_id),
        )
        predictions.append(pred)
        vote_counts.append(count)

    classes = sorted(df["final_label"].astype(str).unique())
    y_true = test_df["final_label"].astype(str).values
    y_pred = np.array(predictions)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )

    print("\n========== IMPROVED MAJORITY VOTING RESULTS ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {f1:.4f}")
    print("\nClassification Report:\n")
    print(
        classification_report(
            y_true, y_pred, labels=classes, zero_division=0
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    results_df = test_df[["triple_id", "final_label", "source_document_id"]].copy()
    results_df["majority_voting_prediction"] = predictions
    results_df["number_of_votes"] = vote_counts
    results_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    per_class = {}
    for cls in classes:
        p = precision_score(y_true, y_pred, labels=[cls], average="macro", zero_division=0)
        r = recall_score(y_true, y_pred, labels=[cls], average="macro", zero_division=0)
        f = f1_score(y_true, y_pred, labels=[cls], average="macro", zero_division=0)
        per_class[cls] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
        }

    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "per_class": per_class,
        "test_samples": int(len(test_df)),
        "test_source_documents": int(test_df["source_document_id"].nunique()),
        "voting_rules": {
            "source_supported": "Agent 1 SUPPORTED (corroborated by Agent 2 FACTUALLY_CORRECT); ignores Agent 3 CONFLICT alone",
            "true_but_source_unsupported": "Agent 2 FACTUALLY_CORRECT (status OK) when Agent 1 is NOT_MENTIONED or missing",
            "factually_incorrect": "Agent 2 FACTUALLY_INCORRECT (status OK), or corroborated Agent 1 CONTRADICTED + Agent 3 CONFLICT",
            "insufficient_evidence": "Agent 1 CONTRADICTED alone, Agent 3 CONFLICT alone, Agent 2 non-OK status, conflicting evidence, or ties",
        },
    }
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    ann_metrics_path = ANN_DIR / "test_metrics.json"
    if ann_metrics_path.exists():
        ann_metrics = load_json(ann_metrics_path)
        comparison = pd.DataFrame([
            {
                "Model": "ANN",
                "Accuracy": ann_metrics["accuracy"],
                "Precision": ann_metrics["precision_macro"],
                "Recall": ann_metrics["recall_macro"],
                "Macro F1": ann_metrics["f1_macro"],
            },
            {
                "Model": "Agent Voting Baseline",
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "Macro F1": f1,
            },
        ])
        comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
        print("\n========== ANN vs AGENT VOTING ==========")
        print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
