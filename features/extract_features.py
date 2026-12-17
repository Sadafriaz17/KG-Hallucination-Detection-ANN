
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd

from agents.source_verification.source_agent import SourceVerificationAgent
from agents.factual_verification.factual_agent import (
    FactualVerificationAgent,
    WikidataClient,
)
from agents.graph_consistency.graph_consistency_agent import GraphConsistencyAgent


# =====================================================
# PATHS
# =====================================================

DATASET_DIR = BASE_DIR / "dataset"

OUTPUT_DIR = BASE_DIR / "outputs" / "feature_extraction"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRIPLES_FILE = DATASET_DIR / "triples.csv"
LABELS_FILE = DATASET_DIR / "ground_truth.csv"

FEATURES_FILE = OUTPUT_DIR / "features.csv"
COLUMNS_FILE = OUTPUT_DIR / "feature_columns.json"


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def convert_result(result):
    """Convert agent result objects into dictionaries."""

    if isinstance(result, dict):
        return result

    if hasattr(result, "to_dict"):
        return result.to_dict()

    raise TypeError(f"Unsupported agent result: {type(result)}")


def save_json(data, filename):
    """Save raw agent results as JSON."""

    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def one_hot(value, options):
    """One-hot encode a categorical verdict."""

    return {
        option: int(value == option)
        for option in options
    }


# =====================================================
# LOAD DATASET
# =====================================================

print("\nLoading dataset...")

triples_df = pd.read_csv(TRIPLES_FILE)
labels_df = pd.read_csv(LABELS_FILE)

if triples_df["triple_id"].duplicated().any():
    raise ValueError("Duplicate triple IDs found in triples.csv")

if labels_df["triple_id"].duplicated().any():
    raise ValueError("Duplicate triple IDs found in ground_truth.csv")

if set(triples_df["triple_id"]) != set(labels_df["triple_id"]):
    raise ValueError("Triple IDs do not match between dataset files.")

triples = triples_df.to_dict(orient="records")

print(f"Loaded triples: {len(triples)}")
print(f"Loaded ground-truth labels: {len(labels_df)}")


# =====================================================
# RUN AGENT 1
# =====================================================

print("\nRunning Agent 1: Source Verification...")

agent1 = SourceVerificationAgent()

agent1_results = agent1.run_batch(
    triples,
    save=False
)

agent1_results = [
    convert_result(result) for result in agent1_results
]

save_json(agent1_results, "source_verification.json")

print(f"Agent 1 completed: {len(agent1_results)} results")


# =====================================================
# RUN AGENT 2
# =====================================================

print("\nRunning Agent 2: Factual Verification...")

agent2_client = WikidataClient(
    timeout=15.0,
    min_request_interval=0.25,
    maxlag=None,
)
agent2 = FactualVerificationAgent(client=agent2_client)

existing_a2_path = OUTPUT_DIR / "factual_verification.json"
reused_a2 = {}
if existing_a2_path.exists():
    with open(existing_a2_path, "r", encoding="utf-8") as file:
        for item in json.load(file):
            tid = item.get("triple_id")
            status = item.get("evidence_status")
            if tid and status not in ("API_ERROR", "RATE_LIMITED"):
                reused_a2[tid] = item

agent2_results = []
reused_count = 0
reverified_count = 0
for triple in triples:
    tid = triple["triple_id"]
    if tid in reused_a2:
        agent2_results.append(reused_a2[tid])
        reused_count += 1
    else:
        agent2_results.append(convert_result(agent2.verify(triple)))
        reverified_count += 1

save_json(agent2_results, "factual_verification.json")

print(
    f"Agent 2 completed: {len(agent2_results)} results "
    f"(reused={reused_count}, re-verified={reverified_count})"
)
print(f"Agent 2 API stats: {agent2_client.stats}")


# =====================================================
# RUN AGENT 3
# =====================================================

print("\nRunning Agent 3: Graph Consistency...")

agent3 = GraphConsistencyAgent()

agent3_results = agent3.run_batch(triples)

agent3_results = [
    convert_result(result) for result in agent3_results
]

save_json(agent3_results, "graph_consistency.json")

print(f"Agent 3 completed: {len(agent3_results)} results")


# =====================================================
# INDEX AGENT RESULTS BY TRIPLE ID
# =====================================================

def index_results(results, agent_name):

    indexed = {}

    for result in results:

        triple_id = result.get("triple_id")

        if not triple_id:
            raise ValueError(
                f"{agent_name} returned a result without triple_id"
            )

        if triple_id in indexed:
            raise ValueError(
                f"{agent_name} returned duplicate ID: {triple_id}"
            )

        indexed[triple_id] = result

    expected_ids = set(triples_df["triple_id"])
    actual_ids = set(indexed)

    if expected_ids != actual_ids:
        raise ValueError(
            f"{agent_name} result IDs do not match dataset IDs."
        )

    return indexed


agent1_map = index_results(agent1_results, "Agent 1")
agent2_map = index_results(agent2_results, "Agent 2")
agent3_map = index_results(agent3_results, "Agent 3")


# =====================================================
# FEATURE EXTRACTION
# =====================================================

print("\nExtracting numerical features...")

feature_rows = []

for triple in triples:

    triple_id = triple["triple_id"]

    a1 = agent1_map[triple_id]
    a2 = agent2_map[triple_id]
    a3 = agent3_map[triple_id]

    row = {
        "triple_id": triple_id,
        "source_document_id": triple["source_document_id"],
    }

    # -----------------------------
    # AGENT 1: SOURCE VERIFICATION
    # -----------------------------

    a1_verdict = a1.get("verdict", "NOT_MENTIONED")

    row.update({
        f"agent1_{key.lower()}": value
        for key, value in one_hot(
            a1_verdict,
            ["SUPPORTED", "CONTRADICTED", "NOT_MENTIONED"]
        ).items()
    })

    row["agent1_confidence"] = float(a1.get("confidence", 0.0) or 0.0)
    row["agent1_evidence_present"] = int(bool(a1.get("evidence")))
    row["agent1_error"] = int(
        str(a1.get("explanation", "")).startswith("[AGENT ERROR]")
    )

    # -----------------------------
    # AGENT 2: FACTUAL VERIFICATION
    # -----------------------------

    a2_verdict = a2.get("verdict", "INSUFFICIENT_EVIDENCE")

    row.update({
        f"agent2_{key.lower()}": value
        for key, value in one_hot(
            a2_verdict,
            [
                "FACTUALLY_CORRECT",
                "FACTUALLY_INCORRECT",
                "INSUFFICIENT_EVIDENCE",
            ]
        ).items()
    })

    row["agent2_confidence"] = float(a2.get("confidence", 0.0) or 0.0)
    row["agent2_evidence_present"] = int(bool(a2.get("evidence")))
    row["agent2_error"] = int(
        "failed" in str(a2.get("explanation", "")).lower()
        or "error" in str(a2.get("explanation", "")).lower()
    )

    # -----------------------------
    # AGENT 3: GRAPH CONSISTENCY
    # -----------------------------

    a3_verdict = a3.get("verdict", "UNCERTAIN")

    row.update({
        f"agent3_{key.lower()}": value
        for key, value in one_hot(
            a3_verdict,
            ["CONSISTENT", "CONFLICT", "UNCERTAIN"]
        ).items()
    })

    row["agent3_confidence"] = float(a3.get("confidence", 0.0) or 0.0)
    row["agent3_conflict_score"] = float(
        a3.get("conflict_score", 0.0) or 0.0
    )

    feature_rows.append(row)


features_df = pd.DataFrame(feature_rows)


# =====================================================
# ADD GROUND-TRUTH LABELS
# =====================================================

features_df = features_df.merge(
    labels_df[["triple_id", "final_label"]],
    on="triple_id",
    how="left",
    validate="one_to_one"
)


# =====================================================
# VALIDATE FEATURES
# =====================================================

metadata_columns = [
    "triple_id",
    "source_document_id",
    "final_label",
]

feature_columns = [
    column
    for column in features_df.columns
    if column not in metadata_columns
]

if features_df["final_label"].isna().any():
    raise ValueError("Missing ground-truth labels detected.")

if features_df[feature_columns].isna().any().any():
    raise ValueError("Missing numerical feature values detected.")

if features_df["triple_id"].duplicated().any():
    raise ValueError("Duplicate IDs detected after feature extraction.")

if not all(
    pd.api.types.is_numeric_dtype(features_df[column])
    for column in feature_columns
):
    raise TypeError("Some ANN features are not numerical.")

if len(features_df) != len(triples_df):
    raise ValueError("Feature row count does not match dataset.")


# =====================================================
# SAVE PERMANENT FEATURE FILES
# =====================================================

features_df.to_csv(FEATURES_FILE, index=False)

with open(COLUMNS_FILE, "w", encoding="utf-8") as file:
    json.dump(feature_columns, file, indent=4)


# =====================================================
# FINAL REPORT
# =====================================================

print("\n" + "=" * 50)
print("FEATURE EXTRACTION COMPLETED SUCCESSFULLY")
print("=" * 50)

print(f"Total triples: {len(features_df)}")
print(f"Numerical features: {len(feature_columns)}")

print("\nGround Truth Distribution:")
print(features_df["final_label"].value_counts())

print("\nAgent 1 Verdicts:")
print(pd.Series([
    result["verdict"] for result in agent1_results
]).value_counts())

print("\nAgent 2 Verdicts:")
print(pd.Series([
    result["verdict"] for result in agent2_results
]).value_counts())

print("\nAgent 3 Verdicts:")
print(pd.Series([
    result["verdict"] for result in agent3_results
]).value_counts())

print("\nSaved files:")

print(FEATURES_FILE)
print(COLUMNS_FILE)
print(OUTPUT_DIR / "source_verification.json")
print(OUTPUT_DIR / "factual_verification.json")
print(OUTPUT_DIR / "graph_consistency.json")

print("\nFeature extraction and validation finished.")
