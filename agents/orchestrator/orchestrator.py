"""
agents/orchestrator/orchestrator.py

Central multi-agent orchestrator for the KG Hallucination Detection pipeline.

Runs the Source Verification Agent (Agent 1), Factual Verification Agent
(Agent 2), and Graph Consistency Agent (Agent 3) independently on the same
set of triples, then joins their outputs by ``triple_id``.

Design constraints honoured:
- Each agent receives the same input triples and runs independently.
- No agent's result influences another agent's prediction.
- Outputs are matched by ``triple_id``, never by row position.
- Agent 2's factual verdict and operational status (``evidence_status``)
  are preserved as separate fields.
- API failures, rate limits, and unsupported relations are never converted
  into ``FACTUALLY_INCORRECT``.
- Missing or failed agent outputs are handled safely; the orchestrator does
  not crash when one agent cannot produce a result for a triple.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from agents.factual_verification import (
    FactualVerificationAgent,
    FactualVerificationResult,
)
from agents.source_verification import (
    SourceVerificationAgent,
    SourceVerificationResult,
)
from agents.graph_consistency.graph_consistency_agent import GraphConsistencyAgent

from config.config import Config


@dataclass
class OrchestratorResult:
    """Combined, per-triple output from all three agents.

    Each agent's contribution is stored under its own prefix so that verdicts
    and confidences remain separate features.  Agent 2's factual verdict and
    operational status are kept in distinct fields (``factual_verdict`` and
    ``factual_evidence_status``).
    """

    triple_id: str
    subject: str
    relation: str
    object: str

    source_verdict: Optional[str] = None
    source_confidence: Optional[float] = None
    source_evidence: Optional[str] = None
    source_explanation: Optional[str] = None
    source_document_id: Optional[str] = None
    source_error: Optional[str] = None

    factual_verdict: Optional[str] = None
    factual_confidence: Optional[float] = None
    factual_evidence: Optional[str] = None
    factual_explanation: Optional[str] = None
    factual_evidence_source: Optional[str] = None
    factual_evidence_status: Optional[str] = None
    factual_error: Optional[str] = None

    graph_verdict: Optional[str] = None
    graph_confidence: Optional[float] = None
    graph_conflict_score: Optional[float] = None
    graph_evidence: Optional[Any] = None
    graph_explanation: Optional[str] = None
    graph_error: Optional[str] = None

    agents_responded: int = 0
    all_agents_success: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class MultiAgentOrchestrator:
    """Orchestrate Agents 1, 2, and 3 over a common set of triples.

    Agents are injected (or constructed by default) so the orchestrator is
    testable with mock providers and does not depend on live network calls.
    """

    def __init__(
        self,
        source_agent: Optional[SourceVerificationAgent] = None,
        factual_agent: Optional[FactualVerificationAgent] = None,
        graph_agent: Optional[GraphConsistencyAgent] = None,
        output_dir: Optional[Path] = None,
    ) -> None:
        self.cfg = Config()
        self.source_agent = source_agent or SourceVerificationAgent()
        self.factual_agent = factual_agent or FactualVerificationAgent()
        self.graph_agent = graph_agent or GraphConsistencyAgent()

        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else self.cfg.OUTPUTS_DIR / "orchestrator"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        triples: Sequence[dict],
        *,
        save: bool = True,
        filename: Optional[str] = None,
    ) -> List[OrchestratorResult]:
        """Run all three agents independently and join results by triple_id."""
        triples = list(triples)

        source_results = self._run_source_agent(triples)
        factual_results = self._run_factual_agent(triples)
        graph_results = self._run_graph_agent(triples)

        source_by_id = {str(r["triple_id"]).strip(): r for r in source_results}
        factual_by_id = {str(r["triple_id"]).strip(): r for r in factual_results}
        graph_by_id = {str(r["triple_id"]).strip(): r for r in graph_results}

        combined: List[OrchestratorResult] = []
        for triple in triples:
            tid = str(triple.get("triple_id", "")).strip() or "UNKNOWN"
            combined.append(
                self._merge(triple, tid, source_by_id, factual_by_id, graph_by_id)
            )

        if save:
            self._save_batch(combined, filename=filename)

        return combined

    def _run_source_agent(
        self, triples: Sequence[dict]
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        try:
            for result in self.source_agent.run_batch(list(triples), save=False):
                results.append(self._source_result_to_dict(result))
        except Exception:
            results = []
        return results

    def _run_factual_agent(
        self, triples: Sequence[dict]
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        try:
            for result in self.factual_agent.run_batch(list(triples), save=False):
                results.append(self._factual_result_to_dict(result))
        except Exception:
            results = []
        return results

    def _run_graph_agent(
        self, triples: Sequence[dict]
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        try:
            for result in self.graph_agent.verify_batch(list(triples)):
                results.append(dict(result))
        except Exception:
            results = []
        return results

    @staticmethod
    def _source_result_to_dict(result: SourceVerificationResult) -> Dict[str, Any]:
        d = result.to_dict()
        return {
            "triple_id": d.get("triple_id"),
            "verdict": d.get("verdict"),
            "confidence": d.get("confidence"),
            "evidence": d.get("evidence"),
            "explanation": d.get("explanation"),
            "source_document_id": d.get("source_document_id"),
        }

    @staticmethod
    def _factual_result_to_dict(result: FactualVerificationResult) -> Dict[str, Any]:
        d = result.to_dict()
        return {
            "triple_id": d.get("triple_id"),
            "verdict": d.get("verdict"),
            "confidence": d.get("confidence"),
            "evidence": d.get("evidence"),
            "explanation": d.get("explanation"),
            "evidence_source": d.get("evidence_source"),
            "evidence_status": d.get("evidence_status"),
        }

    def _merge(
        self,
        triple: dict,
        triple_id: str,
        source_by_id: Dict[str, Dict[str, Any]],
        factual_by_id: Dict[str, Dict[str, Any]],
        graph_by_id: Dict[str, Dict[str, Any]],
    ) -> OrchestratorResult:
        s = source_by_id.get(triple_id)
        f = factual_by_id.get(triple_id)
        g = graph_by_id.get(triple_id)
        responded = sum(1 for r in (s, f, g) if r is not None)
        return OrchestratorResult(
            triple_id=triple_id,
            subject=str(triple.get("subject", "")),
            relation=str(triple.get("relation", "")),
            object=str(triple.get("object", "")),
            source_verdict=s.get("verdict") if s else None,
            source_confidence=s.get("confidence") if s else None,
            source_evidence=s.get("evidence") if s else None,
            source_explanation=s.get("explanation") if s else None,
            source_document_id=(s.get("source_document_id") if s else triple.get("source_document_id")),
            source_error=None if s else "Agent 1 produced no output for this triple_id.",
            factual_verdict=f.get("verdict") if f else None,
            factual_confidence=f.get("confidence") if f else None,
            factual_evidence=f.get("evidence") if f else None,
            factual_explanation=f.get("explanation") if f else None,
            factual_evidence_source=f.get("evidence_source") if f else None,
            factual_evidence_status=f.get("evidence_status") if f else None,
            factual_error=None if f else "Agent 2 produced no output for this triple_id.",
            graph_verdict=g.get("verdict") if g else None,
            graph_confidence=g.get("confidence") if g else None,
            graph_conflict_score=g.get("conflict_score") if g else None,
            graph_evidence=g.get("evidence") if g else None,
            graph_explanation=g.get("explanation") if g else None,
            graph_error=None if g else "Agent 3 produced no output for this triple_id.",
            agents_responded=responded,
            all_agents_success=responded == 3,
        )

    def _save_batch(
        self,
        results: Sequence[OrchestratorResult],
        *,
        filename: Optional[str] = None,
    ) -> Path:
        if filename is None:
            ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
            filename = f"orchestrator_batch_{ts}.json"

        payload = {
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "total_results": len(results),
            "agents_responded_counts": self._count_agents_responded(results),
            "results": [r.to_dict() for r in results],
        }
        out_path = self.output_dir / filename
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path

    @staticmethod
    def _count_agents_responded(
        results: Sequence[OrchestratorResult],
    ) -> Dict[str, int]:
        counts = {"source": 0, "factual": 0, "graph": 0, "all_three": 0}
        for r in results:
            if r.source_verdict is not None:
                counts["source"] += 1
            if r.factual_verdict is not None:
                counts["factual"] += 1
            if r.graph_verdict is not None:
                counts["graph"] += 1
            if r.all_agents_success:
                counts["all_three"] += 1
        return counts

