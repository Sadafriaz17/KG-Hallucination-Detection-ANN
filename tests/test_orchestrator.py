"""
tests/test_orchestrator.py

Integration tests for the central multi-agent orchestrator.

Coverage:
  - All three agents processing the same triples independently.
  - Joining outputs by triple_id (never by row position).
  - Missing agent output handled safely.
  - Agent 2 API_ERROR and RATE_LIMITED operational statuses preserved.
  - Agent 2 UNSUPPORTED_RELATION preserved (not converted to incorrect).
  - Duplicate triple IDs handled.
  - Output serialization to JSON.
  - Backward compatibility with existing agent result objects.

All agent calls are mocked — no live Wikidata or network access is required.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Allow running from project root without installing the package.
# ---------------------------------------------------------------------------
import sys
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.factual_verification import (
    FactualVerificationAgent,
    FactualVerificationResult,
)
from agents.orchestrator import MultiAgentOrchestrator, OrchestratorResult
from agents.source_verification import (
    SourceVerificationAgent,
    SourceVerificationResult,
)
from agents.graph_consistency.graph_consistency_agent import GraphConsistencyAgent


# ===========================================================================
# Helpers
# ===========================================================================

def _make_triple(
    triple_id: str,
    subject: str = "Pakistan",
    relation: str = "Capital",
    obj: str = "Islamabad",
    source_document_id: str = "source_01",
    source_text: str = "",
) -> dict:
    return {
        "triple_id": triple_id,
        "subject": subject,
        "relation": relation,
        "object": obj,
        "source_document_id": source_document_id,
        "source_document_url": "",
        "source_text": source_text,
    }


def _source_result(
    triple_id: str,
    verdict: str = "SUPPORTED",
    confidence: float = 0.95,
    evidence: str = "evidence sentence",
    explanation: str = "source supports claim",
    source_document_id: str = "source_01",
) -> SourceVerificationResult:
    return SourceVerificationResult(
        triple_id=triple_id,
        verdict=verdict,
        confidence=confidence,
        evidence=evidence,
        explanation=explanation,
        source_document_id=source_document_id,
    )


def _factual_result(
    triple_id: str,
    verdict: str = "FACTUALLY_CORRECT",
    confidence: float = 0.9,
    evidence: str = "Wikidata evidence",
    explanation: str = "claim verified",
    evidence_source: str = "https://www.wikidata.org/wiki/Q843",
    evidence_status: str = "OK",
) -> FactualVerificationResult:
    return FactualVerificationResult(
        triple_id=triple_id,
        verdict=verdict,
        confidence=confidence,
        evidence=evidence,
        explanation=explanation,
        evidence_source=evidence_source,
        evidence_status=evidence_status,
    )


# ===========================================================================
# Mock agent factories
# ===========================================================================

def _mock_source_agent(results_by_id: dict) -> SourceVerificationAgent:
    agent = MagicMock(spec=SourceVerificationAgent)
    agent.run_batch.return_value = [
        _source_result(tid, **res) for tid, res in results_by_id.items()
    ]
    return agent


def _mock_factual_agent(results_by_id: dict) -> FactualVerificationAgent:
    agent = MagicMock(spec=FactualVerificationAgent)
    agent.run_batch.return_value = [
        _factual_result(tid, **res) for tid, res in results_by_id.items()
    ]
    return agent


def _mock_graph_agent(results_by_id: dict) -> GraphConsistencyAgent:
    agent = MagicMock(spec=GraphConsistencyAgent)
    agent.verify_batch.return_value = [
        {"triple_id": tid, **res} for tid, res in results_by_id.items()
    ]
    return agent


# ===========================================================================
# Tests
# ===========================================================================

class TestAllThreeAgentsProcessSameTriples:
    """Requirement: same input triples passed to Agent 1, 2, and 3."""

    def test_all_agents_receive_identical_input(self):
        source_triples, factual_triples, graph_triples = [], [], []

        def capture_source(triples, **kwargs):
            source_triples.extend(triples)
            return []

        def capture_factual(triples, **kwargs):
            factual_triples.extend(triples)
            return []

        def capture_graph(triples):
            graph_triples.extend(triples)
            return []

        src = _mock_source_agent({})
        src.run_batch.side_effect = capture_source
        fact = _mock_factual_agent({})
        fact.run_batch.side_effect = capture_factual
        graph = _mock_graph_agent({})
        graph.verify_batch.side_effect = capture_graph

        triples = [
            _make_triple("T0101"),
            _make_triple("T0102"),
        ]
        orch = MultiAgentOrchestrator(
            source_agent=src, factual_agent=fact, graph_agent=graph
        )
        orch.run(triples, save=False)

        assert source_triples == factual_triples == graph_triples == triples

    def test_results_matched_by_triple_id_not_position(self):
        """Requirement: outputs matched by triple_id, never row position."""
        source = _mock_source_agent({
            "T0101": {"verdict": "SUPPORTED"},
            "T0102": {"verdict": "NOT_MENTIONED"},
        })
        factual = _mock_factual_agent({
            "T0101": {"verdict": "FACTUALLY_CORRECT"},
            "T0102": {"verdict": "FACTUALLY_INCORRECT"},
        })
        graph = _mock_graph_agent({
            "T0101": {"verdict": "CONSISTENT", "confidence": 0.9},
            "T0102": {"verdict": "CONFLICT", "confidence": 0.95},
        })

        triples = [
            _make_triple("T0102"),
            _make_triple("T0101"),
        ]
        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        results = orch.run(triples, save=False)

        assert len(results) == 2
        assert results[0].triple_id == "T0102"
        assert results[0].source_verdict == "NOT_MENTIONED"
        assert results[0].factual_verdict == "FACTUALLY_INCORRECT"
        assert results[0].graph_verdict == "CONFLICT"

        assert results[1].triple_id == "T0101"
        assert results[1].source_verdict == "SUPPORTED"
        assert results[1].factual_verdict == "FACTUALLY_CORRECT"
        assert results[1].graph_verdict == "CONSISTENT"



class TestMissingAgentOutput:
    """Requirement: missing or failed agent outputs handled safely."""

    def test_factual_agent_missing(self):
        source = _mock_source_agent({"T0101": {"verdict": "SUPPORTED"}})
        factual = MagicMock(spec=FactualVerificationAgent)
        factual.run_batch.return_value = []  # no output at all
        graph = _mock_graph_agent({"T0101": {"verdict": "CONSISTENT"}})

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        results = orch.run([_make_triple("T0101")], save=False)

        r = results[0]
        assert r.factual_verdict is None
        assert r.factual_evidence_status is None
        assert "Agent 2 produced no output" in r.factual_error
        assert r.source_verdict == "SUPPORTED"
        assert r.graph_verdict == "CONSISTENT"
        assert r.agents_responded == 2
        assert r.all_agents_success is False

    def test_source_agent_missing(self):
        source = MagicMock(spec=SourceVerificationAgent)
        source.run_batch.return_value = []
        factual = _mock_factual_agent({"T0101": {"verdict": "FACTUALLY_CORRECT"}})
        graph = _mock_graph_agent({"T0101": {"verdict": "CONSISTENT"}})

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        r = orch.run([_make_triple("T0101")], save=False)[0]
        assert r.source_verdict is None
        assert "Agent 1 produced no output" in r.source_error
        assert r.factual_verdict == "FACTUALLY_CORRECT"
        assert r.graph_verdict == "CONSISTENT"

    def test_graph_agent_missing(self):
        source = _mock_source_agent({"T0101": {"verdict": "SUPPORTED"}})
        factual = _mock_factual_agent({"T0101": {"verdict": "FACTUALLY_CORRECT"}})
        graph = MagicMock(spec=GraphConsistencyAgent)
        graph.verify_batch.return_value = []

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        r = orch.run([_make_triple("T0101")], save=False)[0]
        assert r.graph_verdict is None
        assert "Agent 3 produced no output" in r.graph_error
        assert r.source_verdict == "SUPPORTED"
        assert r.factual_verdict == "FACTUALLY_CORRECT"



class TestAgent2OperationalStatus:
    """Requirement: preserve Agent 2 factual verdict vs operational status."""

    def test_api_error_status_preserved(self):
        """API_ERROR must not be converted to FACTUALLY_INCORRECT."""
        source = _mock_source_agent({"T0101": {"verdict": "SUPPORTED"}})
        factual = _mock_factual_agent({
            "T0101": {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "confidence": 0.0,
                "evidence": "",
                "explanation": "External factual verification failed",
                "evidence_source": "",
                "evidence_status": "API_ERROR",
            }
        })
        graph = _mock_graph_agent({"T0101": {"verdict": "CONSISTENT"}})

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        r = orch.run([_make_triple("T0101")], save=False)[0]

        assert r.factual_verdict == "INSUFFICIENT_EVIDENCE"
        assert r.factual_evidence_status == "API_ERROR"
        assert r.factual_confidence == 0.0
        assert r.factual_verdict != "FACTUALLY_INCORRECT"

    def test_rate_limited_status_preserved(self):
        """RATE_LIMITED must not be converted to FACTUALLY_INCORRECT."""
        source = _mock_source_agent({"T0101": {"verdict": "SUPPORTED"}})
        factual = _mock_factual_agent({
            "T0101": {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "confidence": 0.0,
                "evidence": "",
                "explanation": "Rate limited by Wikidata",
                "evidence_source": "",
                "evidence_status": "RATE_LIMITED",
            }
        })
        graph = _mock_graph_agent({"T0101": {"verdict": "CONSISTENT"}})

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        r = orch.run([_make_triple("T0101")], save=False)[0]

        assert r.factual_verdict == "INSUFFICIENT_EVIDENCE"
        assert r.factual_evidence_status == "RATE_LIMITED"

    def test_unsupported_relation_not_incorrect(self):
        """UNSUPPORTED_RELATION must not be converted to FACTUALLY_INCORRECT."""
        source = _mock_source_agent({"T0101": {"verdict": "NOT_MENTIONED"}})
        factual = _mock_factual_agent({
            "T0101": {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "confidence": 0.0,
                "evidence": "",
                "explanation": "The relation 'Most popular food' has no configured Wikidata property mapping",
                "evidence_source": "",
                "evidence_status": "UNSUPPORTED_RELATION",
            }
        })
        graph = _mock_graph_agent({"T0101": {"verdict": "UNCERTAIN"}})

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        r = orch.run([_make_triple("T0101", relation="Most popular food")], save=False)[0]

        assert r.factual_verdict == "INSUFFICIENT_EVIDENCE"
        assert r.factual_evidence_status == "UNSUPPORTED_RELATION"
        assert r.factual_verdict != "FACTUALLY_INCORRECT"



class TestDuplicateAndMissingTripleIDs:
    """Requirement: duplicate or missing triple IDs handled safely."""

    def test_duplicate_triple_id(self):
        source = _mock_source_agent({"T0101": {"verdict": "SUPPORTED"}})
        factual = _mock_factual_agent({"T0101": {"verdict": "FACTUALLY_CORRECT"}})
        graph = _mock_graph_agent({"T0101": {"verdict": "CONSISTENT"}})

        triples = [_make_triple("T0101"), _make_triple("T0101")]
        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        results = orch.run(triples, save=False)

        assert len(results) == 2
        assert results[0].triple_id == "T0101"
        assert results[1].triple_id == "T0101"

    def test_missing_triple_id(self):
        source = MagicMock(spec=SourceVerificationAgent)
        source.run_batch.return_value = []
        factual = MagicMock(spec=FactualVerificationAgent)
        factual.run_batch.return_value = []
        graph = MagicMock(spec=GraphConsistencyAgent)
        graph.verify_batch.return_value = []

        triple = {"subject": "Pakistan", "relation": "Capital", "object": "Islamabad"}
        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        results = orch.run([triple], save=False)

        assert results[0].triple_id == "UNKNOWN"
        assert results[0].source_verdict is None
        assert results[0].factual_verdict is None
        assert results[0].graph_verdict is None
        assert results[0].agents_responded == 0



class TestOutputSerialization:
    """Requirement: output serialization and backward compatibility."""

    def test_orchestrator_result_to_dict(self):
        source = _mock_source_agent({"T0101": {"verdict": "SUPPORTED"}})
        factual = _mock_factual_agent({"T0101": {"verdict": "FACTUALLY_CORRECT"}})
        graph = _mock_graph_agent({"T0101": {"verdict": "CONSISTENT"}})

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        results = orch.run([_make_triple("T0101")], save=False)

        d = results[0].to_dict()
        assert d["triple_id"] == "T0101"
        assert d["subject"] == "Pakistan"
        assert d["relation"] == "Capital"
        assert d["object"] == "Islamabad"
        assert d["source_verdict"] == "SUPPORTED"
        assert d["factual_verdict"] == "FACTUALLY_CORRECT"
        assert d["factual_evidence_status"] == "OK"
        assert d["graph_verdict"] == "CONSISTENT"

    def test_orchestrator_result_to_json(self):
        source = _mock_source_agent({"T0101": {"verdict": "SUPPORTED"}})
        factual = _mock_factual_agent({"T0101": {"verdict": "FACTUALLY_CORRECT"}})
        graph = _mock_graph_agent({"T0101": {"verdict": "CONSISTENT"}})

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        results = orch.run([_make_triple("T0101")], save=False)

        json_str = results[0].to_json()
        parsed = json.loads(json_str)
        assert parsed["triple_id"] == "T0101"
        assert parsed["factual_verdict"] == "FACTUALLY_CORRECT"
        assert parsed["factual_evidence_status"] == "OK"

    def test_batch_saves_json_file(self, tmp_path):
        source = _mock_source_agent({"T0101": {"verdict": "SUPPORTED"}})
        factual = _mock_factual_agent({"T0101": {"verdict": "FACTUALLY_CORRECT"}})
        graph = _mock_graph_agent({"T0101": {"verdict": "CONSISTENT"}})

        out_dir = tmp_path / "outputs" / "orchestrator"
        orch = MultiAgentOrchestrator(
            source_agent=source,
            factual_agent=factual,
            graph_agent=graph,
            output_dir=out_dir,
        )
        results = orch.run([_make_triple("T0101")], save=True, filename="test.json")

        out_file = out_dir / "test.json"
        assert out_file.exists()
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["total_results"] == 1
        assert len(data["results"]) == 1
        assert data["results"][0]["triple_id"] == "T0101"

    def test_backward_compatible_agent_result_fields(self):
        """Agent result objects retain their established fields."""
        src = SourceVerificationResult(
            triple_id="T0101",
            verdict="SUPPORTED",
            confidence=0.95,
            evidence="evidence",
            explanation="explanation",
            source_document_id="source_01",
        )
        fact = FactualVerificationResult(
            triple_id="T0101",
            verdict="FACTUALLY_CORRECT",
            confidence=0.9,
            evidence="evidence",
            explanation="explanation",
            evidence_source="https://www.wikidata.org/wiki/Q843",
            evidence_status="OK",
        )
        assert src.to_dict()["triple_id"] == "T0101"
        assert fact.to_dict()["evidence_status"] == "OK"
        assert fact.to_dict()["verdict"] == "FACTUALLY_CORRECT"



class TestRealDatasetIntegration:
    """Integration smoke test against real dataset triples with mocked agents."""

    def test_orchestrator_processes_all_80_triples(self):
        from utils.data_loader import DataLoader
        loader = DataLoader()
        triples = loader.load_triples()
        assert len(triples) == 80

        # Build a subject lookup keyed by triple_id.
        t_subject_map = {t["triple_id"]: t["subject"] for t in triples}

        # Mock each agent to return a deterministic result per triple_id.
        source_results = {
            t["triple_id"]: {"verdict": "SUPPORTED"} for t in triples
        }
        factual_results = {}
        for t in triples:
            rel = t["relation"]
            if rel in ("Most popular food", "Friendliest city"):
                factual_results[t["triple_id"]] = {
                    "verdict": "INSUFFICIENT_EVIDENCE",
                    "confidence": 0.0,
                    "evidence": "",
                    "explanation": "Unsupported relation",
                    "evidence_source": "",
                    "evidence_status": "UNSUPPORTED_RELATION",
                }
            else:
                factual_results[t["triple_id"]] = {
                    "verdict": "FACTUALLY_CORRECT",
                    "confidence": 0.9,
                    "evidence": "wikidata evidence",
                    "explanation": "verified",
                    "evidence_source": "https://www.wikidata.org/wiki/Q843",
                    "evidence_status": "OK",
                }
        graph_results = {
            t["triple_id"]: {"verdict": "CONSISTENT", "confidence": 0.9} for t in triples
        }

        source = _mock_source_agent(source_results)
        factual = _mock_factual_agent(factual_results)
        graph = _mock_graph_agent(graph_results)

        orch = MultiAgentOrchestrator(
            source_agent=source, factual_agent=factual, graph_agent=graph
        )
        results = orch.run(triples, save=False)

        assert len(results) == 80
        all_three = sum(1 for r in results if r.all_agents_success)
        assert all_three == 80

        # Unsupported relations must carry UNSUPPORTED_RELATION status, not incorrect.
        unsupported = [
            r for r in results if r.factual_evidence_status == "UNSUPPORTED_RELATION"
        ]
        assert len(unsupported) == 20  # 10 most popular food + 10 friendliest city
        for r in unsupported:
            assert r.factual_verdict != "FACTUALLY_INCORRECT"

        # All three agents processed every triple by triple_id.
        for r in results:
            assert r.subject == t_subject_map[r.triple_id]
