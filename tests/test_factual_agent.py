"""Reproducible tests for the factual verification agent and Wikidata client."""

from __future__ import annotations

import builtins
import json
from urllib.error import HTTPError

import pytest

from agents.factual_verification import (
    FactualVerificationAgent,
    FactualVerificationResult,
)
from agents.factual_verification.factual_agent import (
    EvidenceAssessment,
    WikidataClient,
)
from agents.source_verification.source_agent import SourceVerificationResult


class FixedProvider:
    def __init__(self, assessment: EvidenceAssessment | Exception) -> None:
        self.assessment = assessment
        self.calls: list[tuple[str, str, str]] = []

    def verify_claim(
        self, subject: str, relation: str, object_value: str
    ) -> EvidenceAssessment:
        self.calls.append((subject, relation, object_value))
        if isinstance(self.assessment, Exception):
            raise self.assessment
        return self.assessment


def _triple(**overrides: object) -> dict[str, object]:
    triple: dict[str, object] = {
        "triple_id": "T0101",
        "subject": "Pakistan",
        "relation": "Capital",
        "object": "Islamabad",
        "source_document_id": "missing_source_document",
        "source_text": "",
    }
    triple.update(overrides)
    return triple


def _assessment(verdict: str) -> EvidenceAssessment:
    has_evidence = verdict != "INSUFFICIENT_EVIDENCE"
    return EvidenceAssessment(
        verdict=verdict,
        confidence=0.85 if has_evidence else 0.0,
        evidence="Retrieved Wikidata statement evidence." if has_evidence else "",
        evidence_source=(
            "https://www.wikidata.org/wiki/Q123" if has_evidence else ""
        ),
        explanation="Assessment from the injected test provider.",
    )


def _wikidata_client(
    monkeypatch: pytest.MonkeyPatch,
    claims: list[dict[str, object]],
    *,
    subject_results: list[dict[str, str]] | None = None,
    object_results: list[dict[str, str]] | None = None,
    entity_types: dict[str, str] | None = None,
) -> WikidataClient:
    client = WikidataClient()
    search_results = {
        "Pakistan": subject_results
        if subject_results is not None
        else [{"id": "Q843", "label": "Pakistan"}],
        "Islamabad": object_results
        if object_results is not None
        else [{"id": "Q1362", "label": "Islamabad"}],
        "Lahore": [{"id": "Q11739", "label": "Lahore"}],
        "Asia": [{"id": "Q48", "label": "Asia"}],
        "Europe": [{"id": "Q46", "label": "Europe"}],
        "Pakistani rupee": [{"id": "Q199", "label": "Pakistani rupee"}],
        "Indian rupee": [{"id": "Q300", "label": "Indian rupee"}],
        "Urdu": [{"id": "Q586", "label": "Urdu"}],
        "English": [{"id": "Q1860", "label": "English"}],
    }

    def mock_request(params: dict[str, str]) -> dict[str, object]:
        if params["action"] == "wbsearchentities":
            return {"search": search_results.get(params["search"], [])}
        entities = {
            "Q843": {
                "claims": {
                    "P31": [
                        {"mainsnak": {"datavalue": {"value": {"id": "Q6256"}}}}
                    ],
                    "P36": claims,
                    "P38": claims,
                    "P30": claims,
                    "P37": claims,
                    "P17": claims,
                    "P6": claims,
                    "P13574": claims,
                }
            }
        }
        types = {"Q1362": "Q515", "Q11739": "Q515"}
        types.update(entity_types or {})
        for entity_id, type_id in types.items():
            entities[entity_id] = {
                "claims": {
                    "P31": [
                        {"mainsnak": {"datavalue": {"value": {"id": type_id}}}}
                    ]
                }
            }
        return {"entities": entities}

    monkeypatch.setattr(client, "_request_json", mock_request)
    return client


def _qid_aware_client(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[WikidataClient, list[dict[str, str]]]:
    client = WikidataClient()
    requests: list[dict[str, str]] = []
    entities = {
        "Q843": {
            "labels": {"en": {"value": "Pakistan"}},
            "aliases": {"en": [{"value": "Islamic Republic of Pakistan"}]},
            "descriptions": {"en": {"value": "country in South Asia"}},
            "claims": {
                "P31": [_claim("Q6256")],
                "P36": [_claim("Q1362")],
            },
        },
        "Q1362": {
            "labels": {"en": {"value": "Islamabad"}},
            "aliases": {"en": []},
            "descriptions": {"en": {"value": "capital of Pakistan"}},
            "claims": {"P31": [_claim("Q515")]},
        },
    }

    def mock_request(params: dict[str, str]) -> dict[str, object]:
        requests.append(params.copy())
        if params["action"] != "wbgetentities":
            raise AssertionError("A supplied QID must avoid label search.")
        entity_id = params["ids"]
        return {"entities": {entity_id: entities[entity_id]}}

    monkeypatch.setattr(client, "_request_json", mock_request)
    return client, requests


def _claim(target_id: str, *, rank: str = "normal", qualifiers=None):
    statement = {
        "rank": rank,
        "mainsnak": {
            "snaktype": "value",
            "datavalue": {
                "type": "wikibase-entityid",
                "value": {"entity-type": "item", "id": target_id},
            },
        },
    }
    if qualifiers is not None:
        statement["qualifiers"] = qualifiers
    return statement


def test_correct_claim_includes_external_evidence(tmp_path):
    provider = FixedProvider(_assessment("FACTUALLY_CORRECT"))
    agent = FactualVerificationAgent(output_dir=str(tmp_path), client=provider)

    result = agent.verify(_triple())

    assert isinstance(result, FactualVerificationResult)
    assert result.verdict == "FACTUALLY_CORRECT"
    assert result.evidence_status == "OK"
    assert result.evidence
    assert result.evidence_source.startswith("https://www.wikidata.org/")
    assert provider.calls == [("Pakistan", "Capital", "Islamabad")]


def test_incorrect_claim_is_preserved_as_distinct_verdict(tmp_path):
    provider = FixedProvider(_assessment("FACTUALLY_INCORRECT"))
    result = FactualVerificationAgent(
        output_dir=str(tmp_path), client=provider
    ).verify(_triple(object="Lahore"))

    assert result.verdict == "FACTUALLY_INCORRECT"
    assert result.confidence > 0.0
    assert result.evidence_source


def test_unavailable_evidence_is_insufficient(tmp_path):
    provider = FixedProvider(_assessment("INSUFFICIENT_EVIDENCE"))
    result = FactualVerificationAgent(
        output_dir=str(tmp_path), client=provider
    ).verify(_triple())

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "INSUFFICIENT_EVIDENCE"
    assert result.confidence == 0.0
    assert result.evidence == ""


def test_missing_source_document_does_not_affect_fact_check(tmp_path):
    provider = FixedProvider(_assessment("FACTUALLY_CORRECT"))
    result = FactualVerificationAgent(
        output_dir=str(tmp_path), client=provider
    ).verify(_triple(source_document_id="definitely_missing"))

    assert result.verdict == "FACTUALLY_CORRECT"
    assert provider.calls == [("Pakistan", "Capital", "Islamabad")]


@pytest.mark.parametrize(
    "triple",
    [
        None,
        {},
        _triple(subject=""),
        _triple(relation=None),
        _triple(object=123),
    ],
)
def test_empty_or_malformed_triple_returns_structured_insufficient_result(
    tmp_path, triple
):
    provider = FixedProvider(_assessment("FACTUALLY_CORRECT"))
    result = FactualVerificationAgent(
        output_dir=str(tmp_path), client=provider
    ).verify(triple)

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "INVALID_INPUT"
    assert result.confidence == 0.0
    assert result.evidence == ""
    assert result.explanation.startswith("Invalid triple:")
    assert provider.calls == []


def test_api_failure_is_reported_without_claiming_verification(
    tmp_path, monkeypatch
):
    def fail_urlopen(request, timeout):
        assert request.full_url.startswith(WikidataClient.API_URL)
        assert timeout == 10.0
        raise TimeoutError("service unavailable")

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", fail_urlopen
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", lambda _: None
    )
    result = FactualVerificationAgent(
        output_dir=tmp_path, client=WikidataClient()
    ).verify(_triple())

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "API_ERROR"
    assert result.confidence == 0.0
    assert result.evidence == ""
    assert "TimeoutError" in result.explanation


def test_unknown_competing_candidate_prevents_entity_resolution(monkeypatch):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q1362")],
        subject_results=[
            {"id": "Q843", "label": "Pakistan"},
            {"id": "Q999", "label": "Pakistan"},
        ],
    )

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert "competing candidate" in result.explanation


def test_multiple_compatible_entity_candidates_remain_ambiguous(monkeypatch):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])
    client._request_json = lambda params: (
        {"search": [
            {"id": "Q843", "label": "Pakistan"},
            {"id": "Q844", "label": "Pakistan"},
        ]}
        if params["action"] == "wbsearchentities"
        else {
            "entities": {
                "Q843": {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q6256"}}}}], "P36": [_claim("Q1362")]}},
                "Q844": {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q6256"}}}}], "P36": [_claim("Q1362")]}},
                "Q1362": {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q515"}}}}]}},
            }
        }
    )

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert "ambiguous" in result.explanation
    assert result.evidence_status == "AMBIGUOUS_ENTITY"


def test_missing_p31_entity_type_remains_insufficient(monkeypatch):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])
    client._request_json = lambda params: (
        {"search": [{"id": "Q843", "label": "Pakistan"}]}
        if params["action"] == "wbsearchentities"
        else {
            "entities": {
                "Q843": {"claims": {"P36": [_claim("Q1362")]}},
                "Q1362": {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q515"}}}}]}},
            }
        }
    )

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert "P31/P279" in result.explanation


def test_alias_only_match_resolves_when_type_is_verified(monkeypatch):
    client = WikidataClient()

    def mock_request(params):
        if params["action"] == "wbsearchentities":
            if params["search"] == "Pakistan":
                return {"search": [{
                    "id": "Q843",
                    "label": "Islamic Republic of Pakistan",
                    "aliases": [{"value": "Pakistan"}],
                }]}
            return {"search": [{"id": "Q1362", "label": "Islamabad"}]}
        return {
            "entities": {
                "Q843": {
                    "claims": {
                        "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q6256"}}}}],
                        "P36": [_claim("Q1362")],
                    }
                },
                "Q1362": {
                    "claims": {
                        "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q515"}}}}],
                    }
                },
            }
        }

    monkeypatch.setattr(client, "_request_json", mock_request)
    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "FACTUALLY_CORRECT"


@pytest.mark.parametrize(
    ("country", "entity_id"),
    [("Pakistan", "Q843"), ("India", "Q668"), ("France", "Q142")],
)
def test_country_label_candidates_resolve_only_with_type_evidence(
    monkeypatch, country, entity_id
):
    client = WikidataClient()

    def mock_request(params):
        if params["action"] == "wbsearchentities":
            if params["search"] == country:
                return {"search": [
                    {
                        "id": entity_id,
                        "label": country,
                        "description": "sovereign state in South Asia"
                        if country != "France"
                        else "country in Western Europe",
                    },
                    {
                        "id": "Q900",
                        "label": country,
                        "description": "city in the country",
                    },
                ]}
            return {"search": [{"id": "Q1362", "label": "Capital City"}]}
        return {
            "entities": {
                entity_id: {
                    "claims": {
                        "P31": [_claim("Q6256")],
                        "P36": [_claim("Q1362")],
                    }
                },
                "Q900": {"claims": {"P31": [_claim("Q515")]}},
                "Q6256": {"claims": {}},
                "Q515": {"claims": {}},
                "Q1362": {"claims": {"P31": [_claim("Q515")]}},
            }
        }

    monkeypatch.setattr(client, "_request_json", mock_request)
    result = client.verify_claim(country, "Capital", "Capital City")

    assert result.verdict == "FACTUALLY_CORRECT"
    assert result.evidence_source.endswith(f"/{entity_id}")
    assert "description:" in result.evidence


def test_country_type_can_be_verified_through_p279(monkeypatch):
    client = WikidataClient()

    def mock_request(params):
        if params["action"] == "wbsearchentities":
            if params["search"] == "Testland":
                return {"search": [{"id": "Q901", "label": "Testland"}]}
            return {"search": [{"id": "Q902", "label": "Test City"}]}
        return {
            "entities": {
                "Q901": {
                    "claims": {
                        "P31": [_claim("Q903")],
                        "P36": [_claim("Q902")],
                    }
                },
                "Q903": {"claims": {"P279": [_claim("Q6256")]}},
                "Q6256": {"claims": {}},
                "Q902": {"claims": {"P31": [_claim("Q515")]}},
                "Q515": {"claims": {}},
            }
        }

    monkeypatch.setattr(client, "_request_json", mock_request)
    result = client.verify_claim("Testland", "Capital", "Test City")

    assert result.verdict == "FACTUALLY_CORRECT"


def test_wrong_candidate_type_and_unresolvable_entity_abstain(monkeypatch):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q1362")],
        subject_results=[{"id": "Q843", "label": "Pakistan"}],
        entity_types={"Q843": "Q515"},
    )
    wrong_type = client.verify_claim("Pakistan", "Capital", "Islamabad")
    unresolved = client.verify_claim("No Such Place", "Capital", "Islamabad")

    assert wrong_type.verdict == "INSUFFICIENT_EVIDENCE"
    assert "incompatible" in wrong_type.explanation
    assert unresolved.verdict == "INSUFFICIENT_EVIDENCE"
    assert "could not be resolved" in unresolved.explanation


def test_http_429_retries_then_succeeds(monkeypatch):
    client = WikidataClient()
    attempts = {"count": 0}

    def mock_urlopen(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise HTTPError(request.full_url, 429, "rate limited", {}, None)
        return type("Response", (), {
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: b'{"ok": true}',
        })()

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", lambda _: None
    )

    payload = client._request_json({"action": "test", "format": "json"})

    assert attempts["count"] == 2
    assert payload == {"ok": True}


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_server_errors_retry_before_success(monkeypatch, status):
    client = WikidataClient()
    attempts = {"count": 0}

    def mock_urlopen(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise HTTPError(request.full_url, status, "server error", {}, None)
        return type("Response", (), {
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: b'{"ok": true}',
        })()

    sleeps = []
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", sleeps.append
    )

    assert client._request_json({"action": "test"}) == {"ok": True}
    assert attempts["count"] == 2
    if status == 503:
        assert len(sleeps) == 1 and sleeps[0] >= 5.0
    else:
        assert sleeps == [0.5]


def test_retry_after_is_honored_when_within_wait_budget(monkeypatch):
    client = WikidataClient(max_retry_delay=3.0)
    attempts = {"count": 0}
    sleeps = []

    def mock_urlopen(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise HTTPError(
                request.full_url, 429, "rate limited",
                {"Retry-After": "2"}, None,
            )
        return type("Response", (), {
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: b'{"ok": true}',
        })()

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", sleeps.append
    )

    client._request_json({"action": "test"})

    assert sleeps == [2.0]


def test_long_retry_after_aborts_without_retrying_early(monkeypatch):
    client = WikidataClient(max_retry_delay=3.0)
    attempts = {"count": 0}
    sleeps = []

    def too_late_to_retry(request, timeout):
        attempts["count"] += 1
        raise HTTPError(
            request.full_url, 429, "rate limited",
            {"Retry-After": "5"}, None,
        )

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen",
        too_late_to_retry,
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", sleeps.append
    )

    with pytest.raises(HTTPError, match="required retry delay exceeds"):
        client._request_json({"action": "test"})
    with pytest.raises(HTTPError):
        client._request_json({"action": "another request"})

    assert attempts["count"] == 1
    assert sleeps == []


def test_rate_limit_failure_has_structured_agent_status(monkeypatch, tmp_path):
    attempts = {"count": 0}

    def too_late_to_retry(request, timeout):
        attempts["count"] += 1
        raise HTTPError(
            request.full_url, 429, "rate limited",
            {"Retry-After": "5"}, None,
        )

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen",
        too_late_to_retry,
    )
    client = WikidataClient(max_retry_delay=3.0)
    result = FactualVerificationAgent(
        output_dir=tmp_path, client=client
    ).verify(_triple())

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "RATE_LIMITED"
    assert "429" in result.explanation
    assert attempts["count"] == 1


def test_exhausted_429_opens_client_circuit_to_avoid_repeated_requests(
    monkeypatch,
):
    client = WikidataClient(max_retries=1)
    attempts = {"count": 0}

    def rate_limited(request, timeout):
        attempts["count"] += 1
        raise HTTPError(request.full_url, 429, "rate limited", {}, None)

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", rate_limited
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", lambda _: None
    )

    with pytest.raises(HTTPError):
        client._request_json({"action": "first"})
    with pytest.raises(HTTPError):
        client._request_json({"action": "different"})

    assert attempts["count"] == 2


def test_repeated_claims_reuse_cached_search_and_entity_responses(monkeypatch):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])
    original_request = client._request_json
    requests = []

    def counting_request(params):
        requests.append(params.copy())
        return original_request(params)

    monkeypatch.setattr(client, "_request_json", counting_request)

    first = client.verify_claim("Pakistan", "Capital", "Islamabad")
    request_count = len(requests)
    second = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert first.verdict == second.verdict == "FACTUALLY_CORRECT"
    assert len(requests) == request_count


def test_malformed_json_is_reported_as_api_failure(monkeypatch, tmp_path):
    def malformed_response(request, timeout):
        return type("Response", (), {
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: b"{not json",
        })()

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen",
        malformed_response,
    )
    result = FactualVerificationAgent(
        output_dir=tmp_path, client=WikidataClient()
    ).verify(_triple())

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "API_ERROR"
    assert "JSONDecodeError" in result.explanation


def test_empty_search_response_is_unresolvable(monkeypatch):
    client = _wikidata_client(monkeypatch, [])
    monkeypatch.setattr(
        client,
        "_request_json",
        lambda params: {"search": []}
        if params["action"] == "wbsearchentities"
        else {"entities": {}},
    )

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "INSUFFICIENT_EVIDENCE"
    assert "no exact English-label or alias match" in result.explanation


def test_wikidata_single_capital_match_is_correct(monkeypatch):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "FACTUALLY_CORRECT"
    assert "P36" in result.evidence
    assert result.evidence_source.endswith("/Q843")


def test_supplied_qids_are_preferred_and_label_checked(monkeypatch, tmp_path):
    client, requests = _qid_aware_client(monkeypatch)
    agent = FactualVerificationAgent(output_dir=tmp_path, client=client)

    verified = agent.verify(
        _triple(subject_qid="Q843", object_qid="Q1362")
    )
    mismatched_label = agent.verify(
        _triple(object="Karachi", subject_qid="Q843", object_qid="Q1362")
    )

    assert verified.verdict == "FACTUALLY_CORRECT"
    assert verified.evidence_status == "OK"
    assert mismatched_label.verdict == "INSUFFICIENT_EVIDENCE"
    assert "does not match the intended label 'Karachi'" in (
        mismatched_label.explanation
    )
    assert [request["ids"] for request in requests] == ["Q843", "Q1362"]
    assert all(request["props"] == "claims|labels|aliases|descriptions" for request in requests)
    assert all(request["languages"] == "en" for request in requests)


def test_qid_values_in_subject_and_object_fields_skip_label_search(
    monkeypatch,
):
    client, requests = _qid_aware_client(monkeypatch)

    result = client.verify_claim("Q843", "Capital", "Q1362")

    assert result.verdict == "FACTUALLY_CORRECT"
    assert [request["ids"] for request in requests] == ["Q843", "Q1362"]


def test_invalid_supplied_qid_is_rejected_without_api_request(monkeypatch):
    client, requests = _qid_aware_client(monkeypatch)

    result = client.verify_claim_with_qids(
        "Pakistan",
        "Capital",
        "Islamabad",
        subject_qid="Q0",
    )

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert "QID 'Q0' is invalid" in result.explanation
    assert requests == []


def test_currency_and_continent_values_are_verified_by_their_properties(
    monkeypatch,
):
    currency_client = _wikidata_client(
        monkeypatch,
        [_claim("Q199")],
        object_results=[{"id": "Q199", "label": "Pakistani rupee"}],
        entity_types={"Q199": "Q8142"},
    )
    currency = currency_client.verify_claim(
        "Pakistan", "Currency", "Pakistani rupee"
    )

    continent_client = _wikidata_client(
        monkeypatch,
        [_claim("Q48")],
        object_results=[{"id": "Q48", "label": "Asia"}],
        entity_types={"Q48": "Q5107"},
    )
    continent = continent_client.verify_claim(
        "Pakistan", "Continent", "Asia"
    )

    assert currency.verdict == "FACTUALLY_CORRECT"
    assert "P38" in currency.evidence
    assert continent.verdict == "FACTUALLY_CORRECT"
    assert "P30" in continent.evidence


def test_currency_mismatch_is_not_treated_as_false(monkeypatch):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q199")],
        object_results=[{"id": "Q300", "label": "Indian rupee"}],
        entity_types={"Q300": "Q8142"},
    )

    result = client.verify_claim("Pakistan", "Currency", "Indian rupee")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert "P38" in result.evidence


def test_official_language_supports_multiple_values(monkeypatch):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q586"), _claim("Q1860")],
        object_results=[{"id": "Q586", "label": "Urdu"}],
        entity_types={"Q586": "Q34770", "Q1860": "Q34770"},
    )

    result = client.verify_claim("Pakistan", "Official language", "Urdu")

    assert result.verdict == "FACTUALLY_CORRECT"
    assert "P37" in result.evidence


def test_missing_property_statement_does_not_prove_false(monkeypatch):
    client = _wikidata_client(monkeypatch, [])

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert "absence of a statement is not evidence" in result.explanation

def test_wikidata_single_unqualified_capital_mismatch_is_incorrect(
    monkeypatch,
):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])

    result = client.verify_claim("Pakistan", "Capital", "Lahore")

    assert result.verdict == "FACTUALLY_INCORRECT"
    assert "Q1362" in result.evidence
    assert "Q11739" in result.evidence


def test_wikidata_qualified_capital_mismatch_is_not_overstated(monkeypatch):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q1362", qualifiers={"P580": [{"somevalue": {}}]})],
    )

    result = client.verify_claim("Pakistan", "Capital", "Lahore")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence
    assert "P580" in result.evidence


def test_preferred_rank_takes_precedence_over_normal_capital_statement(
    monkeypatch,
):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q1362"), _claim("Q11739", rank="preferred")],
    )

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "FACTUALLY_INCORRECT"
    assert "Q11739" in result.evidence


def test_deprecated_property_statement_is_not_factual_evidence(monkeypatch):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q1362", rank="deprecated")],
    )

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert "no usable" in result.explanation


def test_unsupported_relation_and_multi_value_mismatch_are_inconclusive(
    monkeypatch,
):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])
    unsupported = client.verify_claim(
        "Pakistan", "Most popular food", "Biryani"
    )
    multi_value = client.verify_claim("Pakistan", "Currency", "Lahore")

    assert unsupported.verdict == "INSUFFICIENT_EVIDENCE"
    assert unsupported.evidence_status == "UNSUPPORTED_RELATION"
    assert "no configured" in unsupported.explanation
    assert multi_value.verdict == "INSUFFICIENT_EVIDENCE"


def test_largest_city_uses_p13574_without_claiming_mismatch_is_false(
    monkeypatch,
):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q1362")],
        object_results=[{"id": "Q1362", "label": "Islamabad"}],
    )

    match = client.verify_claim("Pakistan", "Largest city", "Islamabad")
    mismatch = client.verify_claim("Pakistan", "Largest city", "Lahore")

    assert match.verdict == "FACTUALLY_CORRECT"
    assert "P13574" in match.evidence
    assert mismatch.verdict == "INSUFFICIENT_EVIDENCE"
    assert "P13574" in mismatch.evidence


@pytest.mark.parametrize(
    "relation", ["Most popular food", "Friendliest city"]
)
def test_underspecified_or_subjective_relations_do_not_claim_verdict(
    monkeypatch, relation
):
    client = WikidataClient()
    calls = []

    def unexpected_request(params):
        calls.append(params)
        raise AssertionError("Unsupported relation must not call Wikidata.")

    monkeypatch.setattr(client, "_request_json", unexpected_request)
    result = client.verify_claim("Pakistan", relation, "Karachi")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "UNSUPPORTED_RELATION"
    assert calls == []


def test_head_of_government_uses_p6_mapping(monkeypatch):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])
    original_request = client._request_json

    def person_response(params):
        payload = original_request(params)
        entities = payload.get("entities")
        if isinstance(entities, dict) and "Q1362" in entities:
            entities["Q1362"]["claims"]["P31"] = [
                {"mainsnak": {"datavalue": {"value": {"id": "Q5"}}}}
            ]
        return payload

    monkeypatch.setattr(client, "_request_json", person_response)

    result = client.verify_claim(
        "Pakistan", "Head of Government", "Islamabad"
    )

    assert result.verdict == "FACTUALLY_CORRECT"
    assert "P6" in result.evidence
    assert "head of government" in result.evidence


def test_generic_leader_relation_is_unsupported_without_api_lookup(
    monkeypatch,
):
    client = WikidataClient()
    calls = []

    def unexpected_request(params):
        calls.append(params)
        raise AssertionError("Unsupported relation must not call Wikidata.")

    monkeypatch.setattr(client, "_request_json", unexpected_request)

    result = client.verify_claim("Pakistan", "Leader", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert "no configured" in result.explanation
    assert calls == []


def test_country_mismatch_is_not_treated_as_exclusive(monkeypatch):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])

    result = client.verify_claim("Pakistan", "Country", "Lahore")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"


def test_result_serialization_has_shared_agent_fields(tmp_path):
    provider = FixedProvider(_assessment("FACTUALLY_CORRECT"))
    result = FactualVerificationAgent(
        output_dir=str(tmp_path), client=provider
    ).verify(_triple())
    parsed = json.loads(result.to_json())
    shared_fields = {
        "triple_id",
        "verdict",
        "confidence",
        "evidence",
        "explanation",
    }

    assert shared_fields.issubset(parsed)
    assert "evidence_source" in parsed
    assert parsed["evidence_status"] == "OK"
    assert parsed["triple_id"] == "T0101"
    legacy_result = FactualVerificationResult(
        triple_id="T0102",
        verdict="INSUFFICIENT_EVIDENCE",
        confidence=0.0,
        evidence="",
        explanation="Legacy construction.",
        evidence_source="",
    )
    assert "evidence_status" not in legacy_result.to_dict()
    source_result = SourceVerificationResult(
        triple_id="T0101",
        verdict="SUPPORTED",
        confidence=0.95,
        evidence="Source sentence.",
        explanation="The source supports the claim.",
        source_document_id="source_01",
    )
    assert shared_fields.issubset(source_result.to_dict())


def test_batch_processing_saves_structured_results(tmp_path):
    provider = FixedProvider(_assessment("FACTUALLY_CORRECT"))
    agent = FactualVerificationAgent(output_dir=str(tmp_path), client=provider)

    results = agent.run_batch([_triple()], filename="batch.json")
    saved = json.loads((tmp_path / "batch.json").read_text(encoding="utf-8"))

    assert len(results) == 1
    assert saved["total_results"] == 1
    assert saved["verdict_counts"] == {"FACTUALLY_CORRECT": 1}
    assert saved["results"][0]["evidence_source"]
    assert saved["results"][0]["evidence_status"] == "OK"


def test_ambiguous_object_city_candidates_prevent_verdict(monkeypatch):
    """Two type-compatible Wikidata items for the object label must abstain."""
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])

    def mock_request(params):
        if params["action"] == "wbsearchentities":
            if params["search"] == "Islamabad":
                return {"search": [
                    {"id": "Q1362", "label": "Islamabad"},
                    {"id": "Q1363", "label": "Islamabad"},
                ]}
            return {"search": [{"id": "Q843", "label": "Pakistan"}]}
        return {
            "entities": {
                "Q843": {"claims": {"P31": [_claim("Q6256")], "P36": [_claim("Q1362")]}},
                "Q1362": {"claims": {"P31": [_claim("Q515")]}},
                "Q1363": {"claims": {"P31": [_claim("Q515")]}},
            }
        }

    monkeypatch.setattr(client, "_request_json", mock_request)
    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "AMBIGUOUS_ENTITY"
    assert "ambiguous" in result.explanation.casefold()


def test_connection_error_is_reported_as_api_failure(monkeypatch, tmp_path):
    """Connection failures are operational errors, never factual verdicts."""

    def boom(request, timeout):
        raise ConnectionError("network unreachable")

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", boom
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", lambda _: None
    )

    result = FactualVerificationAgent(
        output_dir=tmp_path, client=WikidataClient()
    ).verify(_triple())

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "API_ERROR"
    assert result.confidence == 0.0
    assert result.evidence == ""
    assert "ConnectionError" in result.explanation


def test_qualified_historical_statement_is_not_taken_as_contradiction(monkeypatch):
    """A statement bounded by an end-time qualifier cannot confirm a claim."""
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q1362", qualifiers={"P582": [{"time": "+1947-08-14T00:00:00Z"}]})],
    )

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "INSUFFICIENT_EVIDENCE"
    assert result.confidence == 0.0
    assert "P582" in result.evidence
    assert "qualified" in result.explanation


def test_agent_verification_never_reads_ground_truth(monkeypatch, tmp_path):
    provider = FixedProvider(_assessment("FACTUALLY_CORRECT"))
    agent = FactualVerificationAgent(output_dir=tmp_path, client=provider)
    original_open = builtins.open

    def guarding_open(file, *args, **kwargs):
        if "ground_truth.csv" in str(file):
            raise AssertionError("Factual agent must not read ground_truth.csv")
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarding_open)

    result = agent.verify(_triple())

    assert result.verdict == "FACTUALLY_CORRECT"
    assert provider.calls == [("Pakistan", "Capital", "Islamabad")]


def test_configured_mappings_cover_dataset_relations_and_reject_subjective_ones():
    client = WikidataClient()
    mapped = {" ".join(key.split()) for key in client.RELATION_PROPERTIES}
    for relation in (
        "capital",
        "currency",
        "continent",
        "largest city",
        "official language",
        "country",
        "head of government",
    ):
        assert relation in mapped, f"missing Wikidata mapping for {relation}"
    for relation in ("most popular food", "friendliest city", "leader"):
        assert relation not in mapped, f"{relation} must remain unmapped"


def test_request_headers_include_contact_user_agent_and_gzip(monkeypatch):
    import gzip as _gzip

    captured = {}

    def mock_urlopen(request, timeout):
        captured["ua"] = request.headers.get("User-agent")
        captured["ae"] = request.headers.get("Accept-encoding")
        captured["url"] = request.full_url
        compressed = _gzip.compress(b'{"search": []}')
        return type("Response", (), {
            "headers": {"Content-Encoding": "gzip"},
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: compressed,
        })()

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    client = WikidataClient()
    payload = client._request_json({"action": "wbsearchentities", "search": "x"})

    assert payload == {"search": []}
    assert "@" in captured["ua"] or "http" in captured["ua"]
    assert captured["ae"] == "gzip, deflate"
    assert "maxlag=5" in captured["url"]


def test_http_429_without_retry_after_waits_at_least_5_seconds(monkeypatch):
    client = WikidataClient(max_retries=1, max_retry_delay=60.0)
    attempts = {"count": 0}
    sleeps = []

    def mock_urlopen(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise HTTPError(request.full_url, 429, "rate limited", {}, None)
        return type("Response", (), {
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: b'{"ok": true}',
        })()

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", sleeps.append
    )

    assert client._request_json({"action": "test"}) == {"ok": True}
    assert attempts["count"] == 2
    assert len(sleeps) == 1 and sleeps[0] >= 5.0


def test_http_503_with_retry_after_honors_header(monkeypatch):
    client = WikidataClient(max_retries=1, max_retry_delay=60.0)
    attempts = {"count": 0}
    sleeps = []

    def mock_urlopen(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise HTTPError(
                request.full_url, 503, "unavailable", {"Retry-After": "6"}, None
            )
        return type("Response", (), {
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: b'{"ok": true}',
        })()

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", sleeps.append
    )

    assert client._request_json({"action": "test"}) == {"ok": True}
    assert sleeps == [6.0]


def test_maxlag_error_retries_then_reports_api_error(monkeypatch, tmp_path):
    attempts = {"count": 0}

    def mock_urlopen(request, timeout):
        attempts["count"] += 1
        return type("Response", (), {
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: b'{"error": {"code": "maxlag", "info": "lagged"}}',
        })()

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", lambda _: None
    )
    client = WikidataClient(max_retries=1)
    result = FactualVerificationAgent(output_dir=tmp_path, client=client).verify(
        _triple()
    )

    assert attempts["count"] == 2
    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "API_ERROR"
    assert "maxlag" in result.explanation


def test_timeout_retries_then_reports_api_error(monkeypatch, tmp_path):
    attempts = {"count": 0}

    def mock_urlopen(request, timeout):
        attempts["count"] += 1
        raise TimeoutError("timed out")

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", lambda _: None
    )
    client = WikidataClient(max_retries=1)
    result = FactualVerificationAgent(output_dir=tmp_path, client=client).verify(
        _triple()
    )

    assert attempts["count"] == 2
    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.evidence_status == "API_ERROR"
    assert "TimeoutError" in result.explanation


def test_circuit_breaker_recovers_after_cooldown(monkeypatch):
    now = {"t": 100.0}
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.monotonic",
        lambda: now["t"],
    )
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.sleep", lambda _: None
    )
    attempts = {"count": 0}

    def mock_urlopen(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise HTTPError(
                request.full_url, 429, "rate limited", {"Retry-After": "90"}, None
            )
        return type("Response", (), {
            "__enter__": lambda self: self,
            "__exit__": lambda self, *args: None,
            "read": lambda self: b'{"ok": true}',
        })()

    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.urlopen", mock_urlopen
    )
    client = WikidataClient(max_retry_delay=10.0, circuit_breaker_cooldown=30.0)

    with pytest.raises(HTTPError):
        client._request_json({"action": "first"})
    with pytest.raises(HTTPError):
        client._request_json({"action": "while_open"})
    assert attempts["count"] == 1

    now["t"] += 31.0
    assert client._request_json({"action": "after_cooldown"}) == {"ok": True}
    assert attempts["count"] == 2


def test_cache_expiration_forces_refetch_and_failures_not_cached(monkeypatch):
    now = {"t": 10.0}
    monkeypatch.setattr(
        "agents.factual_verification.factual_agent.time.monotonic",
        lambda: now["t"],
    )
    client = WikidataClient(cache_ttl=5.0, min_request_interval=0.0)
    calls = {"count": 0}

    def mock_request(params):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("transient error")
        return {"search": [{"id": "Q843", "label": "Pakistan"}]}

    monkeypatch.setattr(client, "_request_json", mock_request)

    with pytest.raises(ValueError):
        client._search_entities("Pakistan")
    assert len(client._search_cache) == 0

    assert len(client._search_entities("Pakistan")) == 1
    assert calls["count"] == 2
    assert len(client._search_entities("Pakistan")) == 1
    assert calls["count"] == 2

    now["t"] += 6.0
    assert len(client._search_entities("Pakistan")) == 1
    assert calls["count"] == 3


def test_start_time_qualifier_without_end_time_confirms_correct_claim(monkeypatch):
    client = _wikidata_client(
        monkeypatch,
        [_claim("Q1362", qualifiers={"P580": [{"time": "+1967-08-14T00:00:00Z"}]})],
    )

    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "FACTUALLY_CORRECT"
    assert result.evidence_status == "OK"


def test_novalue_p279_on_competing_candidate_resolves_as_incompatible(monkeypatch):
    client = _wikidata_client(monkeypatch, [_claim("Q1362")])

    def mock_request(params):
        if params["action"] == "wbsearchentities":
            if params["search"] == "Pakistan":
                return {"search": [
                    {"id": "Q843", "label": "Pakistan"},
                    {"id": "Q900", "label": "Pakistan"},
                ]}
            return {"search": [{"id": "Q1362", "label": "Islamabad"}]}
        return {
            "entities": {
                "Q843": {"claims": {"P31": [_claim("Q6256")], "P36": [_claim("Q1362")]}},
                "Q900": {"claims": {"P31": [_claim("Q901")]}},
                "Q901": {"claims": {"P279": [{"rank": "normal", "mainsnak": {"snaktype": "novalue"}}]}},
                "Q1362": {"claims": {"P31": [_claim("Q515")]}},
            }
        }

    monkeypatch.setattr(client, "_request_json", mock_request)
    result = client.verify_claim("Pakistan", "Capital", "Islamabad")

    assert result.verdict == "FACTUALLY_CORRECT"
    assert result.evidence_status == "OK"
