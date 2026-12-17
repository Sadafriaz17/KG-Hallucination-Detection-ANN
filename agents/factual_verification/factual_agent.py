"""
Factual Verification Agent.

Verifies supported relation types against Wikidata, independently of any
source document associated with a triple. Claims that cannot be resolved
unambiguously or supported by retrieved statements remain inconclusive.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import random
import re
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Optional, Protocol
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from config.config import Config
from dotenv import load_dotenv


@dataclass(frozen=True)
class EvidenceAssessment:
    """Evidence returned by a factual evidence provider."""

    verdict: str
    confidence: float
    evidence: str = ""
    evidence_source: str = ""
    explanation: str = ""
    evidence_status: Optional[str] = None


class FactualEvidenceProvider(Protocol):
    """Interface implemented by factual verification evidence providers."""

    def verify_claim(
        self, subject: str, relation: str, object_value: str
    ) -> EvidenceAssessment:
        """Return a verdict grounded in externally retrieved evidence."""


@dataclass
class FactualVerificationResult:
    """Structured factual-verification output for one triple."""

    triple_id: str
    verdict: str
    confidence: float
    evidence: str
    explanation: str
    evidence_source: str
    evidence_status: Optional[str] = None

    EVIDENCE_STATUSES = (
        "OK",
        "API_ERROR",
        "RATE_LIMITED",
        "UNSUPPORTED_RELATION",
        "AMBIGUOUS_ENTITY",
        "INSUFFICIENT_EVIDENCE",
        "INVALID_INPUT",
    )

    def __post_init__(self) -> None:
        valid_verdicts = set(Config.FACTUAL_VERDICTS)
        if self.verdict not in valid_verdicts:
            raise ValueError(
                f"Invalid verdict '{self.verdict}'. "
                f"Must be one of: {sorted(valid_verdicts)}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in [0.0, 1.0], got {self.confidence}"
            )
        if (
            self.evidence_status is not None
            and self.evidence_status not in self.EVIDENCE_STATUSES
        ):
            raise ValueError(
                f"Invalid evidence_status '{self.evidence_status}'. "
                f"Must be one of: {self.EVIDENCE_STATUSES}"
            )
        if self.verdict != "INSUFFICIENT_EVIDENCE" and (
            not self.evidence.strip() or not self.evidence_source.strip()
        ):
            raise ValueError(
                "A factual verdict requires retrieved evidence and its source."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary suitable for JSON serialisation."""
        result = asdict(self)
        if self.evidence_status is None:
            result.pop("evidence_status")
        return result

    def to_json(self, indent: int = 2) -> str:
        """Return this result as JSON."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class WikidataClient:
    """Small stdlib-only client for Wikidata's public MediaWiki API.

    Only relations with an explicit Wikidata property mapping are assessed.
    A mismatching value is called incorrect only for a single, unqualified
    value of a relation marked exclusive; all other mismatches are
    inconclusive rather than inferred to be false.
    """

    API_URL = "https://www.wikidata.org/w/api.php"
    ITEM_URL = "https://www.wikidata.org/wiki/"
    RELATION_PROPERTIES: dict[str, tuple[str, str, bool]] = {
        "capital": ("P36", "capital", True),
        "capital city": ("P36", "capital", True),
        "currency": ("P38", "currency", False),
        "continent": ("P30", "continent", False),
        "largest city": ("P13574", "most populous urban area", False),
        "official language": ("P37", "official language", False),
        "country": ("P17", "country", False),
        "head of government": ("P6", "head of government", False),
    }
    COUNTRY_TYPE_IDS = {
        "Q6256",       # country
        "Q3624078",    # sovereign state
        "Q3024240",    # historical country
        "Q15935217",   # dependent territory
    }
    CITY_TYPE_IDS = {
        "Q515",        # city
        "Q486972",     # human settlement
        "Q5119",       # capital
    }
    CORE_CITY_TYPE_IDS = frozenset({
        "Q515",        # city
        "Q5119",       # capital
    })
    CURRENCY_TYPE_IDS = {"Q8142"}     # currency
    CONTINENT_TYPE_IDS = {"Q5107"}    # continent
    LANGUAGE_TYPE_IDS = {"Q34770"}    # language
    PERSON_TYPE_IDS = {"Q5"}          # human
    NON_TARGET_TYPE_IDS = {
        "Q4167410",   # Wikimedia disambiguation page
        "Q101352",    # family name
        "Q202444",    # given name
        "Q12308941",  # male given name
        "Q11879590",  # female given name
        "Q3409032",   # unisex given name
        "Q386724",    # work
        "Q17537576",  # creative work
        "Q3305213",   # painting
        "Q482994",    # album
        "Q7366",      # song
        "Q105543609", # musical work/composition
        "Q11424",     # film
        "Q7725634",   # literary work
        "Q571",       # book
        "Q5633421",   # scientific journal
        "Q41298",     # magazine
        "Q732577",    # publication
        "Q7889",      # video game
        "Q5398426",   # television series
        "Q16521",     # taxon
        "Q11446",     # ship
        "Q43229",     # organization
        "Q4830453",   # business
        "Q215380",    # musical group
        "Q12973014",  # sports team
        "Q4438121",   # sports organization
    }

    DEFAULT_USER_AGENT = (
        "KG-Hallucination-Detection-ANN/1.0 "
        "(https://github.com/KG-Hallucination-Detection-ANN; "
        "research-contact@example.org)"
    )
    RESTRICTIVE_QUALIFIER_IDS = frozenset({"P582", "P585"})
    NON_RESTRICTIVE_REFUTATION_QUALIFIER_IDS = frozenset({
        "P580",   # start time (active claim when no P582/P585)
        "P7452",  # reason for preferred rank
        "P805",   # statement is subject of
        "P5102",  # nature of statement
    })
    TRANSIENT_API_ERROR_CODES = frozenset({
        "maxlag",
        "cirrussearch-too-busy-error",
    })
    SINGLE_VALUED_PROPERTY_IDS = frozenset({"P36", "P13574"})
    MAX_BATCH_ENTITY_IDS = 50

    def __init__(
        self,
        timeout: float = 10.0,
        *,
        max_retries: int = 2,
        max_retry_delay: float = 60.0,
        min_request_interval: float = 0.2,
        cache_ttl: Optional[float] = 3600.0,
        circuit_breaker_cooldown: float = 60.0,
        maxlag: Optional[int] = 5,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if max_retry_delay < 0:
            raise ValueError("max_retry_delay cannot be negative.")
        if min_request_interval < 0:
            raise ValueError("min_request_interval cannot be negative.")
        if cache_ttl is not None and cache_ttl < 0:
            raise ValueError("cache_ttl cannot be negative.")
        if circuit_breaker_cooldown < 0:
            raise ValueError("circuit_breaker_cooldown cannot be negative.")
        if maxlag is not None and maxlag < 0:
            raise ValueError("maxlag cannot be negative.")
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_retry_delay = max_retry_delay
        self.min_request_interval = min_request_interval
        self.cache_ttl = cache_ttl
        self.circuit_breaker_cooldown = circuit_breaker_cooldown
        self.maxlag = maxlag
        load_dotenv(Config.DATASET_DIR.parent / ".env")
        self.user_agent = os.getenv(
            Config.WIKIDATA_USER_AGENT_ENV,
            self.DEFAULT_USER_AGENT,
        )
        self._search_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._entity_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._rate_limit_error: Optional[HTTPError] = None
        self._circuit_open_until: Optional[float] = None
        self._last_request_at: Optional[float] = None
        self.stats: dict[str, int] = {
            "http_requests": 0,
            "http_200": 0,
            "http_429": 0,
            "http_503": 0,
            "http_other_errors": 0,
            "retries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    def verify_claim(
        self, subject: str, relation: str, object_value: str
    ) -> EvidenceAssessment:
        """Resolve the claim and compare it with Wikidata statements."""
        return self._verify_claim(subject, relation, object_value)

    def verify_claim_with_qids(
        self,
        subject: str,
        relation: str,
        object_value: str,
        *,
        subject_qid: Optional[str] = None,
        object_qid: Optional[str] = None,
    ) -> EvidenceAssessment:
        """Verify a claim while preferring supplied, label-checked QIDs."""
        return self._verify_claim(
            subject,
            relation,
            object_value,
            subject_qid=subject_qid,
            object_qid=object_qid,
        )

    def _verify_claim(
        self,
        subject: str,
        relation: str,
        object_value: str,
        *,
        subject_qid: Optional[str] = None,
        object_qid: Optional[str] = None,
    ) -> EvidenceAssessment:
        relation_key = " ".join(relation.casefold().replace("_", " ").split())
        property_spec = self.RELATION_PROPERTIES.get(relation_key)
        if property_spec is None:
            return EvidenceAssessment(
                verdict="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                explanation=(
                    f"The relation '{relation}' has no configured Wikidata "
                    "property mapping; no factual verdict was inferred."
                ),
                evidence_status="UNSUPPORTED_RELATION",
            )

        subject_match, subject_issue = self._resolve_entity(
            subject,
            relation=relation_key,
            role="subject",
            qid=subject_qid,
        )
        if subject_match is None:
            return self._inconclusive(
                subject_issue,
                evidence_status=self._resolution_status(subject_issue),
            )

        object_match, object_issue = self._resolve_entity(
            object_value,
            relation=relation_key,
            role="object",
            qid=object_qid,
            country_qid=subject_match["id"],
        )
        if object_match is None:
            return self._inconclusive(
                object_issue,
                evidence_status=self._resolution_status(object_issue),
            )

        property_id, property_label, exclusive = property_spec
        subject_id = subject_match["id"]
        object_id = object_match["id"]
        entity = self._get_entity(subject_id)
        raw_statements = entity.get("claims", {}).get(property_id, [])
        if not isinstance(raw_statements, list):
            raise ValueError(f"Wikidata returned malformed {property_id} claims.")

        statements: list[dict[str, Any]] = []
        targets: list[str] = []
        target_statements: list[tuple[dict[str, Any], str]] = []
        complete_values = True
        for raw_statement in raw_statements:
            if not isinstance(raw_statement, dict):
                complete_values = False
                continue
            rank = raw_statement.get("rank", "normal")
            if rank == "deprecated":
                continue
            if rank not in ("normal", "preferred"):
                complete_values = False
                continue
            statements.append(raw_statement)

        preferred_statements = [
            statement
            for statement in statements
            if statement.get("rank") == "preferred"
        ]
        if preferred_statements:
            statements = preferred_statements

        for statement in statements:
            snak = statement.get("mainsnak", {})
            value = snak.get("datavalue", {}).get("value", {})
            target_id = value.get("id") if isinstance(value, dict) else None
            if (
                snak.get("snaktype") != "value"
                or not isinstance(value, dict)
                or value.get("entity-type") != "item"
                or not isinstance(target_id, str)
            ):
                complete_values = False
                continue
            targets.append(target_id)
            target_statements.append((statement, target_id))

        source = f"{self.ITEM_URL}{subject_id}"
        active_target_statements = [
            (statement, target)
            for statement, target in target_statements
            if not self._has_restrictive_qualifiers(statement)
        ]
        active_targets = {target for _, target in active_target_statements}
        if (
            property_id in self.SINGLE_VALUED_PROPERTY_IDS
            and len(active_targets) > 1
        ):
            competing_evidence = (
                f"Wikidata item {subject_id} has multiple competing active "
                f"{property_id} ({property_label}) statement target(s) "
                f"{', '.join(dict.fromkeys(t for _, t in active_target_statements))}; "
                f"queried object is {object_id}. Retrieved statement context: "
                + "; ".join(
                    f"target {target}: {self._statement_context(statement)}"
                    for statement, target in active_target_statements
                )
            )
            return EvidenceAssessment(
                verdict="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                evidence=competing_evidence,
                evidence_source=source,
                explanation=(
                    f"Wikidata records multiple competing active {property_label} "
                    f"values ({property_id}) without a single preferred consensus; "
                    "no factual verdict was inferred."
                ),
                evidence_status="INSUFFICIENT_EVIDENCE",
            )

        matching_statements = [
            statement
            for statement, target in target_statements
            if target == object_id
        ]
        if matching_statements and any(
            not self._has_restrictive_qualifiers(statement)
            for statement in matching_statements
        ):
            matched_context = "; ".join(
                self._statement_context(statement)
                for statement in matching_statements
            )
            return EvidenceAssessment(
                verdict="FACTUALLY_CORRECT",
                confidence=0.9,
                evidence=(
                    f"Wikidata item {subject_id} "
                    f"({self._entity_description(subject_match)}) has "
                    f"{property_id} ({property_label}) statement for item "
                    f"{object_id} ({self._entity_description(object_match)}); "
                    f"{matched_context}."
                ),
                evidence_source=source,
                explanation=(
                    f"Resolved '{subject}' to {subject_id} and "
                    f"'{object_value}' to {object_id} using "
                    f"{self._resolution_basis(subject_match)} and "
                    f"{self._resolution_basis(object_match)}. The retrieved "
                    "Wikidata statement directly matches the claim."
                ),
                evidence_status="OK",
            )

        if matching_statements:
            matched_context = "; ".join(
                self._statement_context(statement)
                for statement in matching_statements
            )
            return EvidenceAssessment(
                verdict="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                evidence=(
                    f"Wikidata item {subject_id} has qualified "
                    f"{property_id} ({property_label}) statement for item "
                    f"{object_id}; {matched_context}."
                ),
                evidence_source=source,
                explanation=(
                    "The matching statement is qualified, but the triple "
                    "does not specify the relevant qualifier context."
                ),
                evidence_status="INSUFFICIENT_EVIDENCE",
            )

        if not targets:
            return EvidenceAssessment(
                verdict="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                evidence="",
                evidence_source=source,
                explanation=(
                    f"The retrieved Wikidata item has no usable "
                    f"{property_label} statement ({property_id}); absence "
                    "of a statement is not evidence that the claim is false."
                ),
                evidence_status="INSUFFICIENT_EVIDENCE",
            )

        evidence = (
            f"Wikidata item {subject_id} has {property_id} ({property_label}) "
            f"statement target(s) {', '.join(targets)}; queried object is "
            f"{object_id}. Retrieved statement context: "
            + "; ".join(
                f"target {target}: {self._statement_context(statement)}"
                for statement, target in target_statements
            )
        )
        can_conclude_incorrect = (
            exclusive
            and complete_values
            and len(targets) >= 1
            and len(targets) == len(statements)
            and len(set(targets)) == 1
            and all(
                not self._has_restrictive_refutation_qualifiers(statement)
                for statement in statements
            )
        )
        if can_conclude_incorrect:
            return EvidenceAssessment(
                verdict="FACTUALLY_INCORRECT",
                confidence=0.8,
                evidence=evidence,
                evidence_source=source,
                explanation=(
                    f"Wikidata records a single active {property_label} "
                    "value that differs from the queried object."
                ),
                evidence_status="OK",
            )

        return EvidenceAssessment(
            verdict="INSUFFICIENT_EVIDENCE",
            confidence=0.0,
            evidence=evidence,
            evidence_source=source,
            explanation=(
                f"Wikidata does not show the queried object among its "
                f"{property_label} values, but the retrieved statements do "
                "not justify concluding that the claim is false."
            ),
            evidence_status="INSUFFICIENT_EVIDENCE",
        )

    def _resolve_entity(
        self,
        label: str,
        *,
        relation: Optional[str] = None,
        role: str = "subject",
        qid: Optional[str] = None,
        country_qid: Optional[str] = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        label_is_qid = self._is_qid(label)
        if qid is None and label_is_qid:
            qid = label
        if qid is not None:
            if label_is_qid and label.strip() != qid.strip():
                return None, (
                    f"Supplied {role} QID {qid} does not match the QID "
                    f"provided as the {role} value '{label}'."
                )
            return self._resolve_supplied_qid(
                label,
                qid,
                relation=relation,
                role=role,
                label_is_qid=label_is_qid,
            )

        search_results = self._search_entities(label)
        exact_matches = self._unique_candidates([
            {**item, "_resolution_basis": "exact English label"}
            for item in search_results
            if isinstance(item.get("label"), str)
            and item["label"].casefold() == label.casefold()
            and isinstance(item.get("id"), str)
        ])
        if exact_matches:
            resolved, issue = self._resolve_candidate_group(
                exact_matches,
                match_kind="exact English-label",
                label=label,
                relation=relation,
                role=role,
                country_qid=country_qid,
                allow_alias_fallback=True,
                search_results=search_results,
            )
            return resolved, issue

        alias_matches = self._unique_candidates([
            {**item, "_resolution_basis": "English alias"}
            for item in search_results
            if isinstance(item.get("id"), str)
            and self._is_alias_match(item, label)
        ])
        if not alias_matches:
            return None, (
                f"Wikidata returned no exact English-label or alias match "
                f"for '{label}'; the entity could not be resolved."
            )
        return self._resolve_candidate_group(
            alias_matches,
            match_kind="alias",
            label=label,
            relation=relation,
            role=role,
            country_qid=country_qid,
            allow_alias_fallback=False,
            search_results=search_results,
        )

    def _resolve_candidate_group(
        self,
        matches: list[dict[str, Any]],
        *,
        match_kind: str,
        label: str,
        relation: Optional[str],
        role: str,
        country_qid: Optional[str],
        allow_alias_fallback: bool,
        search_results: list[dict[str, Any]],
    ) -> tuple[Optional[dict[str, Any]], str]:
        if len(matches) == 1:
            candidate = matches[0]
            status = self._candidate_type_status(candidate["id"], relation, role)
            if status == "INCOMPATIBLE":
                if allow_alias_fallback:
                    alias_matches = self._unique_candidates([
                        {**item, "_resolution_basis": "English alias"}
                        for item in search_results
                        if isinstance(item.get("id"), str)
                        and self._is_alias_match(item, label)
                    ])
                    if alias_matches:
                        return self._resolve_candidate_group(
                            alias_matches,
                            match_kind="alias",
                            label=label,
                            relation=relation,
                            role=role,
                            country_qid=country_qid,
                            allow_alias_fallback=False,
                            search_results=search_results,
                        )
                return None, (
                    f"Wikidata's {match_kind} match for '{label}' is "
                    "incompatible with the expected entity type."
                )
            if status == "UNKNOWN":
                if match_kind == "alias":
                    return None, (
                        f"Wikidata found an alias-only match for '{label}', "
                        "but its entity type could not be established."
                    )
                return None, (
                    f"Wikidata found an exact match for '{label}', but its "
                    "entity type could not be established from P31/P279 "
                    "evidence."
                )
            return candidate, ""

        compatible: list[dict[str, Any]] = []
        unknown: list[dict[str, Any]] = []
        incompatible: list[dict[str, Any]] = []
        try:
            self._get_entities([candidate["id"] for candidate in matches])
        except (KeyError, TypeError, ValueError):
            pass
        for candidate in matches:
            status = self._candidate_type_status(
                candidate["id"], relation, role
            )
            if status == "COMPATIBLE":
                compatible.append(candidate)
            elif status == "UNKNOWN":
                unknown.append(candidate)
            else:
                incompatible.append(candidate)

        if len(compatible) == 1 and len(incompatible) == len(matches) - 1:
            return compatible[0], ""

        if (
            len(compatible) > 1
            and not unknown
            and country_qid
            and self._expected_type_ids(relation, role) == self.CITY_TYPE_IDS
        ):
            country_matches = [
                candidate
                for candidate in compatible
                if self._entity_has_country(candidate["id"], country_qid)
            ]
            if len(country_matches) == 1:
                selected = dict(country_matches[0])
                selected["_resolution_basis"] = (
                    f"{selected.get('_resolution_basis', match_kind)} "
                    f"with P17={country_qid} disambiguation"
                )
                return selected, ""
            if len(country_matches) > 1:
                core_city_matches = [
                    candidate
                    for candidate in country_matches
                    if self._entity_matches_type_ids(
                        candidate["id"], self.CORE_CITY_TYPE_IDS
                    )
                ]
                if len(core_city_matches) == 1:
                    selected = dict(core_city_matches[0])
                    selected["_resolution_basis"] = (
                        f"{selected.get('_resolution_basis', match_kind)} "
                        f"with P17={country_qid} and core-city disambiguation"
                    )
                    return selected, ""

        if len(compatible) > 1:
            issue = (
                f"Wikidata returned multiple {match_kind} matches "
                f"for '{label}', and {len(compatible)} are type-compatible; "
                "the entity is ambiguous."
            )
            return None, issue

        if unknown:
            return None, (
                f"Wikidata returned multiple {match_kind} matches "
                f"for '{label}', but at least one competing candidate's "
                "type could not be established from P31/P279 evidence; "
                "the entity remains ambiguous."
            )

        if allow_alias_fallback:
            alias_matches = self._unique_candidates([
                {**item, "_resolution_basis": "English alias"}
                for item in search_results
                if isinstance(item.get("id"), str)
                and self._is_alias_match(item, label)
            ])
            if alias_matches:
                return self._resolve_candidate_group(
                    alias_matches,
                    match_kind="alias",
                    label=label,
                    relation=relation,
                    role=role,
                    country_qid=country_qid,
                    allow_alias_fallback=False,
                    search_results=search_results,
                )

        return None, (
            f"Wikidata returned matches for '{label}', but every candidate "
            "was incompatible with the expected entity type."
        )

    def _resolve_supplied_qid(
        self,
        label: str,
        qid: str,
        *,
        relation: Optional[str],
        role: str,
        label_is_qid: bool,
    ) -> tuple[Optional[dict[str, Any]], str]:
        qid = qid.strip()
        if not self._is_qid(qid):
            return None, f"Supplied {role} QID '{qid}' is invalid."

        entity = self._get_entity(qid)
        candidate = self._candidate_from_entity(qid, entity)
        if candidate is None:
            return None, f"Wikidata returned no English label for QID {qid}."
        if not label_is_qid and label and not (
            candidate["label"].casefold() == label.casefold()
            or self._is_alias_match(candidate, label)
        ):
            return None, (
                f"Supplied {role} QID {qid} does not match the intended "
                f"label '{label}'."
            )

        status = self._candidate_type_status(qid, relation, role)
        if status != "COMPATIBLE":
            detail = (
                "incompatible with the expected entity type"
                if status == "INCOMPATIBLE"
                else "has insufficient entity-type evidence"
            )
            return None, f"Supplied {role} QID {qid} {detail}."
        candidate["_resolution_basis"] = (
            "supplied QID" if label_is_qid else "supplied QID and label check"
        )
        return candidate, ""

    @staticmethod
    def _is_qid(value: str) -> bool:
        return re.fullmatch(r"Q[1-9][0-9]*", value) is not None

    @staticmethod
    def _candidate_from_entity(
        entity_id: str, entity: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        labels = entity.get("labels")
        aliases = entity.get("aliases")
        descriptions = entity.get("descriptions")
        english_label = labels.get("en") if isinstance(labels, dict) else None
        label_value = (
            english_label.get("value")
            if isinstance(english_label, dict)
            else None
        )
        english_description = (
            descriptions.get("en") if isinstance(descriptions, dict) else None
        )
        description_value = (
            english_description.get("value")
            if isinstance(english_description, dict)
            else None
        )
        english_aliases = aliases.get("en", []) if isinstance(aliases, dict) else []
        return {
            "id": entity_id,
            "label": (
                label_value.strip()
                if isinstance(label_value, str) and label_value.strip()
                else entity_id
            ),
            "description": (
                description_value
                if isinstance(description_value, str)
                else ""
            ),
            "aliases": english_aliases,
        }

    @staticmethod
    def _is_alias_match(item: dict[str, Any], label: str) -> bool:
        aliases = item.get("aliases")
        if isinstance(aliases, dict):
            values = aliases.get("en", [])
        elif isinstance(aliases, list):
            values = aliases
        else:
            values = []
        if not isinstance(values, list):
            return False
        wanted = label.casefold()
        for value in values:
            text = value.get("value") if isinstance(value, dict) else value
            if isinstance(text, str) and text.casefold() == wanted:
                return True
        return False

    def _candidate_type_status(
        self,
        entity_id: str,
        relation: Optional[str],
        role: str,
    ) -> str:
        expected = self._expected_type_ids(relation, role)
        if not expected:
            return "COMPATIBLE"
        try:
            entity = self._get_entity(entity_id)
            claims = entity.get("claims")
            if not isinstance(claims, dict) or "P31" not in claims:
                return "UNKNOWN"
            direct_classes = {
                target
                for statement in claims.get("P31", [])
                if isinstance(statement, dict)
                for target in [self._statement_target_id(statement)]
                if isinstance(target, str)
            }
            if direct_classes.intersection(expected):
                return "COMPATIBLE"
            incompatible_ids = self._incompatible_type_ids(relation, role)
            if direct_classes.intersection(incompatible_ids):
                return "INCOMPATIBLE"
            classes, complete = self._collect_instance_and_subclass_ids(
                entity_id,
                expected_ids=expected,
                incompatible_ids=incompatible_ids,
            )
        except (KeyError, TypeError, ValueError):
            return "UNKNOWN"
        if classes.intersection(expected):
            return "COMPATIBLE"
        if classes.intersection(incompatible_ids):
            return "INCOMPATIBLE"
        if complete:
            return "INCOMPATIBLE"
        return "UNKNOWN"

    def _incompatible_type_ids(
        self, relation: Optional[str], role: str
    ) -> set[str]:
        expected = self._expected_type_ids(relation, role)
        type_groups = (
            set(self.COUNTRY_TYPE_IDS),
            set(self.CITY_TYPE_IDS),
            set(self.CURRENCY_TYPE_IDS),
            set(self.CONTINENT_TYPE_IDS),
            set(self.LANGUAGE_TYPE_IDS),
            set(self.PERSON_TYPE_IDS),
            set(self.NON_TARGET_TYPE_IDS),
        )
        return set().union(*type_groups).difference(expected)

    def _expected_type_ids(
        self, relation: Optional[str], role: str
    ) -> set[str]:
        if role == "subject":
            if relation in (
                "capital", "capital city", "currency", "continent",
                "largest city", "official language", "head of government",
            ):
                return set(self.COUNTRY_TYPE_IDS)
            return set()
        if relation == "capital" or relation == "capital city":
            return set(self.CITY_TYPE_IDS)
        if relation == "currency":
            return set(self.CURRENCY_TYPE_IDS)
        if relation == "continent":
            return set(self.CONTINENT_TYPE_IDS)
        if relation == "largest city":
            return set(self.CITY_TYPE_IDS)
        if relation == "official language":
            return set(self.LANGUAGE_TYPE_IDS)
        if relation == "head of government":
            return set(self.PERSON_TYPE_IDS)
        if relation == "country":
            return set(self.COUNTRY_TYPE_IDS)
        return set()

    def _collect_instance_and_subclass_ids(
        self,
        entity_id: str,
        *,
        expected_ids: Optional[set[str]] = None,
        incompatible_ids: Optional[set[str]] = None,
    ) -> tuple[set[str], bool]:
        """Collect P31 classes and P279 ancestors with bounded batched traversal."""
        entity = self._get_entity(entity_id)
        claims = entity.get("claims")
        if not isinstance(claims, dict):
            raise ValueError("Wikidata entity response omitted P31/P279 claims.")

        direct_classes: set[str] = set()
        for statement in claims.get("P31", []):
            if not isinstance(statement, dict):
                continue
            target = self._statement_target_id(statement)
            if target:
                direct_classes.add(target)

        if "P31" not in claims:
            return set(), False
        if not direct_classes:
            return set(), False

        result = set(direct_classes)
        pending = list(direct_classes)
        visited: set[str] = set()
        complete = True
        while pending:
            if expected_ids and result.intersection(expected_ids):
                return result, complete
            if incompatible_ids and result.intersection(incompatible_ids):
                return result, complete

            batch: list[str] = []
            while pending and len(visited) + len(batch) < 25:
                class_id = pending.pop(0)
                if class_id not in visited and class_id not in batch:
                    batch.append(class_id)

            if not batch:
                if pending and len(visited) >= 25:
                    complete = False
                break

            fetched = self._get_entities(batch)
            for class_id in batch:
                visited.add(class_id)
                class_entity = fetched[class_id]
                class_claims = class_entity.get("claims")
                if not isinstance(class_claims, dict):
                    complete = False
                    continue
                for statement in class_claims.get("P279", []):
                    if not isinstance(statement, dict):
                        complete = False
                        continue
                    target = self._statement_target_id(statement)
                    if target and target not in result:
                        result.add(target)
                        pending.append(target)

            if len(visited) >= 25:
                break
        return result, complete

    @staticmethod
    def _statement_target_id(statement: dict[str, Any]) -> Optional[str]:
        if statement.get("rank") == "deprecated":
            return None
        snak = statement.get("mainsnak")
        if not isinstance(snak, dict):
            return None
        if snak.get("snaktype", "value") != "value":
            return None
        datavalue = snak.get("datavalue")
        if not isinstance(datavalue, dict):
            return None
        value = datavalue.get("value")
        if not isinstance(value, dict):
            return None
        target_id = value.get("id")
        return target_id if isinstance(target_id, str) else None

    def _get_cached(
        self, cache: dict[str, tuple[float, Any]], key: str
    ) -> Optional[Any]:
        entry = cache.get(key)
        if entry is None:
            return None
        ts, value = entry
        if self.cache_ttl is not None and (time.monotonic() - ts) >= self.cache_ttl:
            cache.pop(key, None)
            return None
        self.stats["cache_hits"] += 1
        return value

    def _set_cached(
        self, cache: dict[str, tuple[float, Any]], key: str, value: Any
    ) -> None:
        cache[key] = (time.monotonic(), value)

    def _search_entities(self, label: str) -> list[dict[str, Any]]:
        cache_key = label.casefold()
        cached = self._get_cached(self._search_cache, cache_key)
        if cached is not None:
            return cached
        self.stats["cache_misses"] += 1
        payload = self._request_json(
            {
                "action": "wbsearchentities",
                "search": label,
                "language": "en",
                "uselang": "en",
                "type": "item",
                "limit": "50",
                "format": "json",
            }
        )
        results = payload.get("search", [])
        if not isinstance(results, list):
            raise ValueError("Wikidata returned malformed search results.")
        cleaned = [item for item in results if isinstance(item, dict)]
        self._set_cached(self._search_cache, cache_key, cleaned)
        return cleaned

    def _get_entity(self, entity_id: str) -> dict[str, Any]:
        return self._get_entities([entity_id])[entity_id]

    def _get_entities(
        self, entity_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        seen: set[str] = set()
        for entity_id in entity_ids:
            if entity_id in seen:
                continue
            seen.add(entity_id)
            cached = self._get_cached(self._entity_cache, entity_id)
            if cached is not None:
                result[entity_id] = cached
            else:
                missing.append(entity_id)

        for idx in range(0, len(missing), self.MAX_BATCH_ENTITY_IDS):
            chunk = missing[idx : idx + self.MAX_BATCH_ENTITY_IDS]
            self.stats["cache_misses"] += len(chunk)
            payload = self._request_json(
                {
                    "action": "wbgetentities",
                    "ids": "|".join(chunk),
                    "props": "claims|labels|aliases|descriptions",
                    "languages": "en",
                    "format": "json",
                }
            )
            entities = payload.get("entities", {})
            if not isinstance(entities, dict):
                raise ValueError("Wikidata returned malformed entities payload.")
            for entity_id in chunk:
                entity = entities.get(entity_id)
                if not isinstance(entity, dict):
                    raise ValueError(
                        f"Wikidata returned no entity data for {entity_id}."
                    )
                claims = entity.get("claims", {})
                if not isinstance(claims, dict):
                    raise ValueError(
                        f"Wikidata returned malformed claims for {entity_id}."
                    )
                self._set_cached(self._entity_cache, entity_id, entity)
                result[entity_id] = entity
        return result

    def _request_json(self, params: Mapping[str, str]) -> dict[str, Any]:
        """Perform one API request and decode its JSON response."""
        if self._rate_limit_error is not None:
            if (
                self._circuit_open_until is None
                or time.monotonic() < self._circuit_open_until
            ):
                raise self._rate_limit_error
            self._rate_limit_error = None
            self._circuit_open_until = None

        request_params = dict(params)
        if (
            self.maxlag is not None
            and "maxlag" not in request_params
            and request_params.get("action") in ("wbsearchentities", "wbgetentities")
        ):
            request_params["maxlag"] = str(self.maxlag)

        url = f"{self.API_URL}?{urlencode(request_params)}"
        request = Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
        )
        last_error: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            if (
                attempt == 0
                and self.min_request_interval > 0
                and self._last_request_at is not None
            ):
                elapsed = time.monotonic() - self._last_request_at
                if elapsed < self.min_request_interval:
                    time.sleep(self.min_request_interval - elapsed)
            self._last_request_at = time.monotonic()
            self.stats["http_requests"] += 1
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    raw_bytes = response.read()
                    headers = getattr(response, "headers", None)
                    encoding = (
                        headers.get("Content-Encoding", "") if headers else ""
                    ).lower()
                    if "gzip" in encoding:
                        raw_bytes = gzip.decompress(raw_bytes)
                    elif "deflate" in encoding:
                        raw_bytes = zlib.decompress(raw_bytes)
                    payload = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError(
                        "Wikidata returned a non-object JSON response."
                    )
                if "error" in payload and isinstance(payload["error"], dict):
                    err = payload["error"]
                    code = str(err.get("code", "unknown"))
                    info = str(err.get("info", "Wikidata API error"))
                    if code in self.TRANSIENT_API_ERROR_CODES and attempt < self.max_retries:
                        self.stats["retries"] += 1
                        delay = min(
                            5.0 * (2 ** attempt) + random.uniform(0.0, 1.0),
                            self.max_retry_delay,
                        )
                        time.sleep(delay)
                        continue
                    self.stats["http_other_errors"] += 1
                    raise RuntimeError(f"Wikidata API error ({code}): {info}")
                self.stats["http_200"] += 1
                return payload
            except HTTPError as exc:
                last_error = exc
                if exc.code == 429:
                    self.stats["http_429"] += 1
                    delay = self._retry_delay(exc, attempt, default_min=5.0)
                    if delay is None:
                        self._rate_limit_error = HTTPError(
                            exc.url,
                            exc.code,
                            (
                                "The required retry delay exceeds the "
                                "configured maximum acceptable wait of "
                                f"{self.max_retry_delay} seconds"
                            ),
                            exc.headers,
                            exc.fp,
                        )
                        self._circuit_open_until = (
                            time.monotonic() + self.circuit_breaker_cooldown
                        )
                        raise self._rate_limit_error from exc
                    if attempt == self.max_retries:
                        self._rate_limit_error = exc
                        self._circuit_open_until = (
                            time.monotonic() + self.circuit_breaker_cooldown
                        )
                        raise
                    self.stats["retries"] += 1
                    time.sleep(delay)
                    continue
                if exc.code == 503:
                    self.stats["http_503"] += 1
                    delay = self._retry_delay(exc, attempt, default_min=5.0)
                    if delay is None or attempt == self.max_retries:
                        raise
                    self.stats["retries"] += 1
                    time.sleep(delay)
                    continue
                self.stats["http_other_errors"] += 1
                if exc.code not in (500, 502, 504) or (
                    attempt == self.max_retries
                ):
                    raise
                self.stats["retries"] += 1
                time.sleep(
                    min(0.5 * (2 ** attempt), self.max_retry_delay)
                )
            except (TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                self.stats["http_other_errors"] += 1
                if attempt == self.max_retries:
                    raise
                self.stats["retries"] += 1
                time.sleep(
                    min(
                        0.5 * (2 ** attempt) + random.uniform(0.0, 0.25),
                        self.max_retry_delay,
                    )
                )
        raise RuntimeError(
            f"Wikidata request failed after retries: {last_error}"
        )

    def _retry_delay(
        self,
        error: HTTPError,
        attempt: int,
        *,
        default_min: float = 0.5,
    ) -> Optional[float]:
        retry_after = (
            error.headers.get("Retry-After") if error.headers else None
        )
        delay: float
        if retry_after is not None:
            try:
                delay = float(retry_after)
                if not math.isfinite(delay):
                    raise ValueError("Retry-After must be finite.")
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    delay = (
                        retry_at - datetime.now(tz=timezone.utc)
                    ).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    delay = default_min * (2 ** attempt) + random.uniform(
                        0.0, 1.0
                    )
        else:
            jitter = random.uniform(0.0, 1.0) if default_min >= 5.0 else 0.0
            delay = default_min * (2 ** attempt) + jitter
        delay = max(delay, 0.0)
        if delay > self.max_retry_delay:
            return None
        return delay

    @staticmethod
    def _unique_candidates(
        candidates: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        unique: dict[str, dict[str, Any]] = {}
        for candidate in candidates:
            entity_id = candidate.get("id")
            if isinstance(entity_id, str):
                unique.setdefault(entity_id, candidate)
        return list(unique.values())

    @staticmethod
    def _resolution_basis(candidate: dict[str, Any]) -> str:
        label = candidate.get("label", "unknown label")
        basis = candidate.get("_resolution_basis", "entity search result")
        return f"{basis} '{label}'"

    @staticmethod
    def _entity_description(candidate: dict[str, Any]) -> str:
        label = candidate.get("label")
        description = candidate.get("description")
        if isinstance(label, str) and isinstance(description, str) and description:
            return f"{label}; description: {description}"
        if isinstance(label, str):
            return label
        return "label unavailable"

    def _entity_matches_type_ids(
        self, entity_id: str, type_ids: set[str] | frozenset[str]
    ) -> bool:
        """Return True if entity_id is an instance/subclass of any class in type_ids."""
        try:
            entity = self._get_entity(entity_id)
            claims = entity.get("claims")
            if not isinstance(claims, dict) or "P31" not in claims:
                return False
            direct_classes = {
                target
                for statement in claims.get("P31", [])
                if isinstance(statement, dict)
                for target in [self._statement_target_id(statement)]
                if isinstance(target, str)
            }
            if direct_classes.intersection(type_ids):
                return True
            classes, _ = self._collect_instance_and_subclass_ids(
                entity_id, expected_ids=set(type_ids)
            )
            return bool(classes.intersection(type_ids))
        except (KeyError, TypeError, ValueError):
            return False

    def _entity_has_country(self, entity_id: str, country_qid: str) -> bool:
        """Return True if entity_id has an active P17 (country) claim for country_qid."""
        try:
            entity = self._get_entity(entity_id)
        except (KeyError, TypeError, ValueError):
            return False
        claims = entity.get("claims")
        if not isinstance(claims, dict):
            return False
        for statement in claims.get("P17", []):
            if not isinstance(statement, dict):
                continue
            if self._has_restrictive_qualifiers(statement):
                continue
            if self._statement_target_id(statement) == country_qid:
                return True
        return False

    @classmethod
    def _has_restrictive_qualifiers(cls, statement: dict[str, Any]) -> bool:
        """Return True if qualifiers bound the statement's validity in time."""
        qualifiers = statement.get("qualifiers")
        if not qualifiers:
            return False
        if not isinstance(qualifiers, dict):
            return True
        return any(pid in qualifiers for pid in cls.RESTRICTIVE_QUALIFIER_IDS)

    @classmethod
    def _has_restrictive_refutation_qualifiers(
        cls, statement: dict[str, Any]
    ) -> bool:
        """Return True if qualifiers prevent treating a mismatch as FACTUALLY_INCORRECT."""
        qualifiers = statement.get("qualifiers")
        if not qualifiers:
            return False
        if not isinstance(qualifiers, dict):
            return True
        if cls._has_restrictive_qualifiers(statement):
            return True
        return any(
            pid not in cls.NON_RESTRICTIVE_REFUTATION_QUALIFIER_IDS
            for pid in qualifiers
        )

    @staticmethod
    def _statement_context(statement: dict[str, Any]) -> str:
        rank = statement.get("rank", "normal")
        qualifiers = statement.get("qualifiers")
        if qualifiers:
            serialized = json.dumps(
                qualifiers, ensure_ascii=False, sort_keys=True
            )
            return f"rank={rank}, qualifiers={serialized}"
        return f"rank={rank}, no qualifiers"

    @staticmethod
    def _inconclusive(
        explanation: str,
        *,
        evidence_status: str = "INSUFFICIENT_EVIDENCE",
    ) -> EvidenceAssessment:
        return EvidenceAssessment(
            verdict="INSUFFICIENT_EVIDENCE",
            confidence=0.0,
            explanation=explanation,
            evidence_status=evidence_status,
        )

    @staticmethod
    def _resolution_status(explanation: str) -> str:
        if "ambiguous" in explanation.casefold():
            return "AMBIGUOUS_ENTITY"
        return "INSUFFICIENT_EVIDENCE"


class FactualVerificationAgent:
    """Verify triple facts against external evidence, not source documents."""

    _REQUIRED_FIELDS = ("triple_id", "subject", "relation", "object")

    def __init__(
        self,
        output_dir: Optional[Path | str] = None,
        client: Optional[FactualEvidenceProvider] = None,
    ) -> None:
        self.output_dir = Config.FACTUAL_VERIFICATION_OUTPUT_DIR
        if output_dir is not None:
            self.output_dir = Path(output_dir)
        self.client = client if client is not None else WikidataClient()

    def verify(self, triple: object) -> FactualVerificationResult:
        """Verify one triple; invalid input and provider failures are explicit."""
        triple_id = self._get_triple_id(triple)
        validation_error = self._validate_triple(triple)
        if validation_error:
            return self._insufficient(
                triple_id,
                f"Invalid triple: {validation_error}",
                evidence_status="INVALID_INPUT",
            )

        assert isinstance(triple, Mapping)
        subject_qid = self._optional_qid(triple, "subject_qid")
        object_qid = self._optional_qid(triple, "object_qid")
        try:
            claim = (
                triple["subject"].strip(),
                triple["relation"].strip(),
                triple["object"].strip(),
            )
            if subject_qid or object_qid:
                verify_with_qids = getattr(
                    self.client, "verify_claim_with_qids", None
                )
                if not callable(verify_with_qids):
                    return self._insufficient(
                        triple_id,
                        "The configured evidence provider does not support "
                        "the supplied QID fields.",
                        evidence_status="API_ERROR",
                    )
                assessment = verify_with_qids(
                    *claim,
                    subject_qid=subject_qid,
                    object_qid=object_qid,
                )
            else:
                assessment = self.client.verify_claim(*claim)
            return FactualVerificationResult(
                triple_id=triple_id,
                verdict=assessment.verdict,
                confidence=assessment.confidence,
                evidence=assessment.evidence,
                explanation=assessment.explanation,
                evidence_source=assessment.evidence_source,
                evidence_status=(
                    assessment.evidence_status
                    or (
                    "OK"
                        if assessment.verdict
                        in ("FACTUALLY_CORRECT", "FACTUALLY_INCORRECT")
                    else "INSUFFICIENT_EVIDENCE"
                    )
                ),
            )
        except Exception as exc:
            evidence_status = (
                "RATE_LIMITED"
                if isinstance(exc, HTTPError) and exc.code == 429
                else "API_ERROR"
            )
            return self._insufficient(
                triple_id,
                f"External factual verification failed "
                f"({type(exc).__name__}: {str(exc)[:200]}); "
                "no verified evidence was returned.",
                evidence_status=evidence_status,
            )

    def run_batch(
        self,
        triples: Sequence[object],
        *,
        save: bool = True,
        filename: Optional[str] = None,
    ) -> list[FactualVerificationResult]:
        """Verify triples in input order and optionally save a JSON batch."""
        results = [self.verify(triple) for triple in triples]
        if save:
            self._save_batch(results, filename)
        return results

    @classmethod
    def _validate_triple(cls, triple: object) -> str:
        if not isinstance(triple, Mapping):
            return f"expected a mapping, got {type(triple).__name__}."
        for field in cls._REQUIRED_FIELDS:
            value = triple.get(field)
            if not isinstance(value, str) or not value.strip():
                return f"'{field}' must be a non-empty string."
        for field in ("subject_qid", "object_qid"):
            value = triple.get(field)
            if value is not None and not isinstance(value, str):
                return f"'{field}' must be a string when provided."
        return ""

    @staticmethod
    def _optional_qid(triple: Mapping[str, Any], field: str) -> Optional[str]:
        value = triple.get(field)
        return value.strip() if isinstance(value, str) and value.strip() else None

    @staticmethod
    def _get_triple_id(triple: object) -> str:
        if isinstance(triple, Mapping):
            triple_id = triple.get("triple_id")
            if isinstance(triple_id, str) and triple_id.strip():
                return triple_id.strip()
        return "UNKNOWN"

    @staticmethod
    def _insufficient(
        triple_id: str,
        explanation: str,
        *,
        evidence_status: str = "INSUFFICIENT_EVIDENCE",
    ) -> FactualVerificationResult:
        return FactualVerificationResult(
            triple_id=triple_id,
            verdict="INSUFFICIENT_EVIDENCE",
            confidence=0.0,
            evidence="",
            explanation=explanation,
            evidence_source="",
            evidence_status=evidence_status,
        )

    def _save_batch(
        self,
        results: Sequence[FactualVerificationResult],
        filename: Optional[str] = None,
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if filename is None:
            timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
            filename = f"factual_verification_batch_{timestamp}.json"

        verdict_counts: dict[str, int] = {}
        for result in results:
            verdict_counts[result.verdict] = (
                verdict_counts.get(result.verdict, 0) + 1
            )
        payload = {
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "total_results": len(results),
            "verdict_counts": verdict_counts,
            "results": [result.to_dict() for result in results],
        }
        (self.output_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
