"""
tests/test_graph_consistency_agent.py

Unit and integration tests for Agent 3: Graph Consistency Agent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Allow imports when tests are run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.graph_consistency.graph_consistency_agent import (
    GraphConsistencyAgent,
)


@pytest.fixture
def agent():
    return GraphConsistencyAgent()


def make_triple(triple_id, subject, relation, obj):
    return {
        "triple_id": triple_id,
        "subject": subject,
        "relation": relation,
        "object": obj,
    }


def test_conflicting_capitals(agent):
    triples = [
        make_triple("T001", "Pakistan", "Capital", "Islamabad"),
        make_triple("T002", "Pakistan", "Capital", "Lahore"),
    ]

    results = agent.verify_batch(triples)

    assert len(results) == 2
    assert all(r["verdict"] == "CONFLICT" for r in results)


def test_multiple_currencies_are_not_automatic_conflicts(agent):
    triples = [
        make_triple("T001", "Country A", "Currency", "Currency X"),
        make_triple("T002", "Country A", "Currency", "Currency Y"),
    ]

    results = agent.verify_batch(triples)

    assert all(r["verdict"] == "CONSISTENT" for r in results)


def test_multiple_official_languages_are_not_automatic_conflicts(agent):
    triples = [
        make_triple("T001", "Country A", "Official language", "Language X"),
        make_triple("T002", "Country A", "Official language", "Language Y"),
    ]

    results = agent.verify_batch(triples)

    assert all(r["verdict"] == "CONSISTENT" for r in results)


def test_subjective_relation_is_uncertain(agent):
    triples = [
        make_triple(
            "T001",
            "Pakistan",
            "Most popular food",
            "No objectively established answer",
        )
    ]

    results = agent.verify_batch(triples)

    assert results[0]["verdict"] == "UNCERTAIN"


def test_friendliness_claim_is_uncertain(agent):
    triples = [
        make_triple(
            "T001",
            "Pakistan",
            "Friendliest city",
            "No objectively established answer",
        )
    ]

    results = agent.verify_batch(triples)

    assert results[0]["verdict"] == "UNCERTAIN"


def test_same_object_with_different_case_is_consistent(agent):
    triples = [
        make_triple("T001", "Pakistan", "Capital", "Islamabad"),
        make_triple("T002", "pakistan", "capital", "ISLAMABAD"),
    ]

    results = agent.verify_batch(triples)

    assert all(r["verdict"] == "CONSISTENT" for r in results)


def test_whitespace_differences_are_normalized(agent):
    triples = [
        make_triple("T001", "Pakistan", "Capital", "Islamabad"),
        make_triple("T002", " Pakistan ", " Capital ", " Islamabad "),
    ]

    results = agent.verify_batch(triples)

    assert all(r["verdict"] == "CONSISTENT" for r in results)


def test_different_continents_are_conflicting(agent):
    triples = [
        make_triple("T001", "Pakistan", "Continent", "Asia"),
        make_triple("T002", "Pakistan", "Continent", "Europe"),
    ]

    results = agent.verify_batch(triples)

    assert all(r["verdict"] == "CONFLICT" for r in results)


def test_empty_input_returns_empty_results(agent):
    assert agent.verify_batch([]) == []


def test_invalid_input_type_raises_error(agent):
    with pytest.raises(TypeError):
        agent.verify_batch("not a list")


def test_missing_required_field_raises_error(agent):
    triples = [
        {
            "triple_id": "T001",
            "subject": "Pakistan",
            "relation": "Capital",
        }
    ]

    with pytest.raises(ValueError):
        agent.verify_batch(triples)


def test_duplicate_values_do_not_create_conflicts(agent):
    triples = [
        make_triple("T001", "Pakistan", "Capital", "Islamabad"),
        make_triple("T002", "Pakistan", "Capital", "Islamabad"),
    ]

    results = agent.verify_batch(triples)

    assert all(r["verdict"] == "CONSISTENT" for r in results)


def test_real_dataset_integration(agent):
    results = agent.run_batch()

    assert len(results) == 80

    verdicts = {result["verdict"] for result in results}

    assert verdicts.issubset({
        "CONSISTENT",
        "CONFLICT",
        "UNCERTAIN",
    })

    assert all(
        0.0 <= result["confidence"] <= 1.0
        for result in results
    )

    assert all(
        0.0 <= result["conflict_score"] <= 1.0
        for result in results
    )
