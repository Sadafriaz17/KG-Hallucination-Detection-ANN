"""Unit tests for the evidence-aware Majority Voting baseline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.majority_voting import (
    ABSTAIN_AGENT2_STATUSES,
    combine_evidence,
    recreate_ann_split,
)
import pandas as pd


def _a1(verdict: str = "NOT_MENTIONED", confidence: float = 0.8, explanation: str = "") -> dict:
    return {"verdict": verdict, "confidence": confidence, "explanation": explanation}


def _a2(
    verdict: str = "INSUFFICIENT_EVIDENCE",
    confidence: float = 0.0,
    evidence_status: str = "INSUFFICIENT_EVIDENCE",
) -> dict:
    return {
        "verdict": verdict,
        "confidence": confidence,
        "evidence_status": evidence_status,
    }


def _a3(verdict: str = "CONSISTENT", confidence: float = 0.9) -> dict:
    return {"verdict": verdict, "confidence": confidence}


def test_source_supported_with_graph_conflict_alone():
    label, count, _ = combine_evidence(
        _a1("SUPPORTED", 0.95),
        _a2("INSUFFICIENT_EVIDENCE", 0.0, "AMBIGUOUS_ENTITY"),
        _a3("CONFLICT", 0.95),
    )
    assert label == "SOURCE_SUPPORTED"
    assert count == 1


def test_source_supported_corroborated_by_factual_agent():
    label, count, _ = combine_evidence(
        _a1("SUPPORTED", 0.95),
        _a2("FACTUALLY_CORRECT", 0.9, "OK"),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "SOURCE_SUPPORTED"
    assert count == 2


def test_true_but_source_unsupported_when_not_mentioned():
    label, count, _ = combine_evidence(
        _a1("NOT_MENTIONED", 0.8),
        _a2("FACTUALLY_CORRECT", 0.9, "OK"),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "TRUE_BUT_SOURCE_UNSUPPORTED"
    assert count == 2


def test_true_but_source_unsupported_when_agent1_missing():
    label, count, _ = combine_evidence(
        None,
        _a2("FACTUALLY_CORRECT", 0.9, "OK"),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "TRUE_BUT_SOURCE_UNSUPPORTED"
    assert count == 1


def test_factually_incorrect_from_agent2_ok():
    label, count, _ = combine_evidence(
        _a1("NOT_MENTIONED", 0.8),
        _a2("FACTUALLY_INCORRECT", 0.8, "OK"),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "FACTUALLY_INCORRECT"
    assert count == 1


def test_factually_incorrect_from_corroborated_source_and_graph_conflict():
    label, count, _ = combine_evidence(
        _a1("CONTRADICTED", 0.9),
        _a2("INSUFFICIENT_EVIDENCE", 0.0, "AMBIGUOUS_ENTITY"),
        _a3("CONFLICT", 0.95),
    )
    assert label == "FACTUALLY_INCORRECT"
    assert count == 2


def test_agent1_contradicted_alone_is_insufficient_evidence():
    label, count, _ = combine_evidence(
        _a1("CONTRADICTED", 0.9),
        _a2("INSUFFICIENT_EVIDENCE", 0.0, "INSUFFICIENT_EVIDENCE"),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "INSUFFICIENT_EVIDENCE"
    assert count == 1


def test_agent3_conflict_alone_is_insufficient_evidence():
    label, count, _ = combine_evidence(
        _a1("NOT_MENTIONED", 0.8),
        _a2("INSUFFICIENT_EVIDENCE", 0.0, "INSUFFICIENT_EVIDENCE"),
        _a3("CONFLICT", 0.95),
    )
    assert label == "INSUFFICIENT_EVIDENCE"
    assert count == 0


@pytest.mark.parametrize("status", sorted(ABSTAIN_AGENT2_STATUSES))
def test_agent2_non_ok_operational_statuses_abstain(status: str):
    label, _, _ = combine_evidence(
        _a1("NOT_MENTIONED", 0.8),
        _a2("FACTUALLY_INCORRECT", 0.8, status),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "INSUFFICIENT_EVIDENCE"


def test_conflicting_source_contradiction_and_factual_correct_abstains():
    label, _, _ = combine_evidence(
        _a1("CONTRADICTED", 0.9),
        _a2("FACTUALLY_CORRECT", 0.9, "OK"),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "INSUFFICIENT_EVIDENCE"


def test_tie_between_source_supported_and_factually_incorrect_abstains():
    label, _, _ = combine_evidence(
        _a1("SUPPORTED", 0.9),
        _a2("FACTUALLY_INCORRECT", 0.9, "OK"),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "INSUFFICIENT_EVIDENCE"


def test_missing_all_agent_outputs_abstains():
    label, count, _ = combine_evidence(None, None, None)
    assert label == "INSUFFICIENT_EVIDENCE"
    assert count == 0


def test_agent1_error_explanation_is_ignored():
    label, count, _ = combine_evidence(
        _a1("SUPPORTED", 0.95, explanation="[AGENT ERROR] failed"),
        None,
        None,
    )
    assert label == "INSUFFICIENT_EVIDENCE"
    assert count == 0


def test_uncertain_graph_with_not_mentioned_abstains():
    label, count, _ = combine_evidence(
        _a1("NOT_MENTIONED", 0.8),
        _a2("INSUFFICIENT_EVIDENCE", 0.0, "UNSUPPORTED_RELATION"),
        _a3("UNCERTAIN", 0.85),
    )
    assert label == "INSUFFICIENT_EVIDENCE"
    assert count == 1


def test_recreate_ann_split_matches_16_test_samples():
    features_path = _PROJECT_ROOT / "outputs" / "feature_extraction" / "features.csv"
    df = pd.read_csv(features_path)
    test_df = recreate_ann_split(df)
    assert len(test_df) == 16
    assert test_df["source_document_id"].nunique() == 2
    assert set(test_df["final_label"].unique()) == {
        "SOURCE_SUPPORTED",
        "TRUE_BUT_SOURCE_UNSUPPORTED",
        "FACTUALLY_INCORRECT",
        "INSUFFICIENT_EVIDENCE",
    }


def _retrieved_mismatch_a2(
    *,
    evidence_status: str = "INSUFFICIENT_EVIDENCE",
    evidence: str = (
        "Wikidata item Q843 has P38 (currency) statement target(s) Q188289; "
        "queried object is Q300. Retrieved statement context: rank=normal, no qualifiers"
    ),
    evidence_source: str = "https://www.wikidata.org/wiki/Q843",
    explanation: str = (
        "Wikidata does not show the queried object among its currency values, "
        "but the retrieved statements do not justify concluding that the claim is false."
    ),
) -> dict:
    return {
        "verdict": "INSUFFICIENT_EVIDENCE",
        "confidence": 0.0,
        "evidence": evidence,
        "evidence_source": evidence_source,
        "explanation": explanation,
        "evidence_status": evidence_status,
    }


def test_corroborated_source_contradiction_with_retrieved_wikidata_mismatch():
    label, count, _ = combine_evidence(
        _a1("CONTRADICTED", 0.9),
        _retrieved_mismatch_a2(),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "FACTUALLY_INCORRECT"
    assert count == 2


def test_retrieved_mismatch_without_source_contradiction_abstains():
    label, _, _ = combine_evidence(
        _a1("NOT_MENTIONED", 0.8),
        _retrieved_mismatch_a2(),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize(
    "bad_status",
    ["API_ERROR", "RATE_LIMITED", "AMBIGUOUS_ENTITY", "UNSUPPORTED_RELATION", "INVALID_INPUT"],
)
def test_retrieved_mismatch_rejects_non_insufficient_operational_statuses(bad_status: str):
    label, _, _ = combine_evidence(
        _a1("CONTRADICTED", 0.9),
        _retrieved_mismatch_a2(evidence_status=bad_status),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"evidence": ""},
        {"evidence_source": ""},
        {"evidence": "Unstructured text without target markers"},
        {"explanation": "The matching statement is qualified, but the triple does not specify context."},
        {"explanation": "External verification failed due to error."},
    ],
)
def test_retrieved_mismatch_rejects_empty_malformed_or_qualified_evidence(kwargs: dict):
    label, _, _ = combine_evidence(
        _a1("CONTRADICTED", 0.9),
        _retrieved_mismatch_a2(**kwargs),
        _a3("CONSISTENT", 0.9),
    )
    assert label == "INSUFFICIENT_EVIDENCE"
