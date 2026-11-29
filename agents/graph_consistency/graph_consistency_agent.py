"""
agents/graph_consistency/graph_consistency_agent.py

Agent 3: Graph Consistency Verification

Checks Knowledge Graph triples for structural conflicts.
This agent does not use ground-truth labels or external factual sources.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional

from utils.data_loader import DataLoader


class GraphConsistencyAgent:
    """
    Detects structural inconsistencies across Knowledge Graph triples.

    Verdicts:
        CONSISTENT: No structural conflict detected.
        CONFLICT: Multiple objects found for a single-valued relation.
        UNCERTAIN: The triple is incomplete or its relation is subjective.
    """

    VERDICTS = ("CONSISTENT", "CONFLICT", "UNCERTAIN")

    # Relations expected to have one value per subject.
    # Currency is deliberately excluded because multiple currencies
    # can be associated with a country.
    SINGLE_VALUED_RELATIONS = {
        "capital",
        "continent",
        "largest city",
        "largest urban area",
        "head of government",
        "official language",
    }

    # These relations cannot be reliably judged without a defined
    # measurement, survey, or operational definition.
    SUBJECTIVE_RELATIONS = {
        "most popular food",
        "friendliest city",
        "most popular city",
        "best city",
    }

    PLACEHOLDER_OBJECTS = {
        "",
        "unknown",
        "not known",
        "no answer",
        "no objectively established answer",
        "insufficient information",
        "not available",
        "n/a",
        "none",
    }

    def __init__(self, data_loader: Optional[DataLoader] = None):
        self.data_loader = data_loader or DataLoader()

    @staticmethod
    def _normalize(value: str) -> str:
        """Normalize text for reliable comparisons."""
        return re.sub(r"\s+", " ", str(value).strip()).casefold()

    def _is_placeholder(self, value: str) -> bool:
        """Check whether an object is a placeholder rather than a value."""
        return self._normalize(value) in self.PLACEHOLDER_OBJECTS

    def _prepare_triples(
        self, triples: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """Validate and normalize the input records."""
        prepared = []

        for index, triple in enumerate(triples):
            if not isinstance(triple, dict):
                raise ValueError(
                    f"Triple at index {index} must be a dictionary."
                )

            required = ("triple_id", "subject", "relation", "object")
            missing = [
                field for field in required
                if not str(triple.get(field, "")).strip()
            ]

            if missing:
                raise ValueError(
                    f"Triple at index {index} is missing fields: {missing}"
                )

            prepared.append({
                **triple,
                "triple_id": str(triple["triple_id"]).strip(),
                "subject": str(triple["subject"]).strip(),
                "relation": str(triple["relation"]).strip(),
                "object": str(triple["object"]).strip(),
            })

        return prepared

    def verify_batch(
        self, triples: List[Dict[str, str]]
    ) -> List[Dict]:
        """
        Check all triples together to identify graph-level conflicts.

        Ground-truth labels are never accessed by this method.
        """
        if not isinstance(triples, list):
            raise TypeError("triples must be a list of dictionaries.")

        prepared = self._prepare_triples(triples)

        # Group triples by subject and relation.
        groups = defaultdict(list)

        for triple in prepared:
            subject_key = self._normalize(triple["subject"])
            relation_key = self._normalize(triple["relation"])

            groups[(subject_key, relation_key)].append(triple)

        results = []

        for triple in prepared:
            subject = triple["subject"]
            relation = triple["relation"]
            obj = triple["object"]

            subject_key = self._normalize(subject)
            relation_key = self._normalize(relation)

            group = groups[(subject_key, relation_key)]

            verdict = "CONSISTENT"
            confidence = 0.90
            conflict_score = 0.0
            evidence = []
            explanation = "No structural conflict was detected."

            # Rule 1: Subjective or underspecified relations.
            if (
                relation_key in self.SUBJECTIVE_RELATIONS
                or self._is_placeholder(obj)
            ):
                verdict = "UNCERTAIN"
                confidence = 0.85
                conflict_score = 0.0

                evidence.append(
                    f"Relation: {relation}. Object: {obj}."
                )

                explanation = (
                    "The triple contains a subjective or placeholder "
                    "value. Its consistency cannot be reliably "
                    "determined from graph structure alone."
                )

            # Rule 2: Check single-valued relations for conflicting objects.
            elif relation_key in self.SINGLE_VALUED_RELATIONS:

                unique_objects = {
                    self._normalize(item["object"])
                    for item in group
                    if not self._is_placeholder(item["object"])
                }

                if len(unique_objects) > 1:
                    verdict = "CONFLICT"
                    confidence = 0.95
                    conflict_score = 1.0

                    conflicting_values = sorted({
                        item["object"]
                        for item in group
                        if not self._is_placeholder(item["object"])
                    })

                    conflicting_ids = [
                        item["triple_id"] for item in group
                        if not self._is_placeholder(item["object"])
                    ]

                    evidence.append(
                        f"Conflicting objects: {conflicting_values}"
                    )
                    evidence.append(
                        f"Related triple IDs: {conflicting_ids}"
                    )

                    explanation = (
                        f"Multiple different objects are assigned to "
                        f"the single-valued relation '{relation}' for "
                        f"subject '{subject}'. The graph contains a "
                        f"structural conflict. This agent cannot "
                        f"determine which object is factually correct."
                    )

            # Rule 3: Multi-valued or otherwise unconfigured relations.
            else:
                explanation = (
                    f"No conflict was found under the configured "
                    f"graph rules for relation '{relation}'. "
                    f"This does not establish factual correctness."
                )

            results.append({
                "triple_id": triple["triple_id"],
                "verdict": verdict,
                "confidence": confidence,
                "conflict_score": conflict_score,
                "evidence": evidence,
                "explanation": explanation,
            })

        return results

    def run_batch(
        self, triples: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict]:
        """
        Run graph consistency verification.

        If triples are not supplied, load them using DataLoader.
        """
        if triples is None:
            triples = self.data_loader.load_triples()

        return self.verify_batch(triples)

    def verify(
        self,
        triple: Dict[str, str],
        graph: List[Dict[str, str]],
    ) -> Dict:
        """
        Return the result for one triple using the complete graph context.
        """
        results = self.verify_batch(graph)

        for result in results:
            if result["triple_id"] == str(triple.get("triple_id", "")):
                return result

        raise ValueError(
            "The requested triple was not found in the supplied graph."
        )


if __name__ == "__main__":
    agent = GraphConsistencyAgent()
    results = agent.run_batch()

    for result in results[:10]:
        print(
            result["triple_id"],
            result["verdict"],
            result["confidence"],
            result["explanation"],
        )

    print(f"\nTotal triples checked: {len(results)}")
