# Factual Verification Agent

**Module:** `agents/factual_verification/factual_agent.py`

## Purpose and separation

`FactualVerificationAgent` checks whether a triple is supported by external
factual evidence. It does not read `source_document_id`, `source_text`, source
documents, or ground-truth labels. Its result is independent of the
Source Verification Agent's verdict: a fact can be true even when its cited
source does not mention it.

The agent returns one of:

| Verdict | Meaning |
|---|---|
| `FACTUALLY_CORRECT` | A retrieved Wikidata statement directly matches the triple. |
| `FACTUALLY_INCORRECT` | A single, unqualified value for a configured exclusive relation conflicts with the triple. |
| `INSUFFICIENT_EVIDENCE` | The claim is unsupported by retrieved data, ambiguous, unavailable, or outside the supported relation mappings. |

The verdict vocabulary and existing result fields are unchanged. Results may
also include the optional `evidence_status` field, which separates the reason
for an inconclusive verdict from the verdict itself:

| Status | Meaning |
|---|---|
| `OK` | Wikidata evidence supports a factual verdict. |
| `INSUFFICIENT_EVIDENCE` | The lookup succeeded, but the available statements do not justify a factual conclusion. |
| `UNSUPPORTED_RELATION` | No property mapping is configured for the relation. |
| `AMBIGUOUS_ENTITY` | Multiple plausible entities could not be safely distinguished. |
| `API_ERROR` | A network, response, or provider error prevented verification. |
| `RATE_LIMITED` | Wikidata returned HTTP 429 and the bounded retry policy stopped. |
| `INVALID_INPUT` | The triple or an optional QID field is malformed. |

Statuses other than `OK` accompany `INSUFFICIENT_EVIDENCE`; API failures are
never converted to `FACTUALLY_INCORRECT`. Legacy result instances without a
status continue to omit `evidence_status` when serialized.

## Evidence provider

The default provider queries the free, public Wikidata MediaWiki API using
Python's standard library. No API key, paid service, or added package is
required. The default HTTP timeout is 10 seconds. An optional
`WIKIDATA_USER_AGENT` environment variable can override the default user-agent.

Configured relation mappings are:

| Relation | Wikidata property | Mapping behavior |
|---|---|---|
| `Capital`, `Capital city` | P36 — capital | Single unqualified mismatch may be incorrect |
| `Currency` | P38 — currency | Non-exclusive; mismatches are inconclusive |
| `Continent` | P30 — continent | Non-exclusive; mismatches are inconclusive |
| `Largest city` | P13574 — most populous urban area | Positive statement matches can be verified; mismatches remain inconclusive |
| `Official language` | P37 — official language | Non-exclusive; mismatches are inconclusive |
| `Country` | P17 — country | Non-exclusive; mismatches are inconclusive |
| `Head of government` | P6 — head of government | Non-exclusive; mismatches are inconclusive |

These mappings correspond to the [Wikidata definitions for P36](https://www.wikidata.org/wiki/Property:P36),
[P38](https://www.wikidata.org/wiki/Property:P38),
[P30](https://www.wikidata.org/wiki/Property:P30), and
[P13574](https://www.wikidata.org/wiki/Property:P13574). P13574 describes the
city or town with the largest population in an area and lists “largest city”
as an alias. The selected city can depend on the area's population definition
and data coverage, so a mismatch is not treated as false. `Most popular food`
and `Friendliest city` have no configured objective property and are not
guessed. P6 does **not** mean every kind of leader or head of state; the
generic relation `Leader` is deliberately unsupported. Other unmapped
relations also return `INSUFFICIENT_EVIDENCE` without an API lookup.

Entity resolution prefers optional `subject_qid` and `object_qid` fields when
provided. The QIDs must be valid Wikidata item IDs; each supplied item is
checked against the corresponding English label or alias and the expected
entity type before its statements are used. A QID/label mismatch is
inconclusive, not a factual contradiction. If no QID is supplied, exact
English labels take precedence over alias-only matches; multiple or missing
matches are inconclusive.

Entity resolution also checks Wikidata P31 (instance of) statements and
traverses P279 (subclass of) statements to validate candidate types. Exact
English labels take precedence over alias-only matches. A unique
type-compatible candidate can be selected when other exact matches are
incompatible or have incomplete P31/P279 evidence. If multiple candidates
remain type-compatible, or if a sole candidate has missing type evidence,
the claim remains insufficient rather than guessing.

The client is injectable so tests and later providers can supply reproducible
evidence without network access.

## Result schema

```json
{
  "triple_id": "T0101",
  "verdict": "FACTUALLY_CORRECT",
  "confidence": 0.9,
  "evidence": "Wikidata item Q... lists item Q... for the capital property (P36).",
  "explanation": "The retrieved Wikidata statement directly matches the claim.",
  "evidence_source": "https://www.wikidata.org/wiki/Q...",
  "evidence_status": "OK"
}
```

The factual and source agents share `triple_id`, `verdict`, `confidence`,
`evidence`, and `explanation`. `evidence_source` records external provenance;
the source agent instead records `source_document_id`. Keep the verdict
vocabularies separate when assembling orchestrator features.

## Usage

```python
from agents.factual_verification import FactualVerificationAgent
from utils.data_loader import DataLoader

triples = DataLoader().load_triples()
agent = FactualVerificationAgent()
results = agent.run_batch(triples)  # writes to outputs/factual_verification/
print(results[0].to_dict())
```

For a single triple, call `agent.verify(triple)`. The factual agent only uses
`triple_id`, `subject`, `relation`, and `object`; source-document fields are
not required. `subject_qid` and `object_qid` are optional additional fields.
The output remains a dictionary with the established fields, plus the
optional `evidence_status`.

## Testing

Run all tests with `python -m pytest -q`. The factual-agent tests use an
injected mock provider and mocked Wikidata responses; they do not call the
live API.

## Limitations

- Wikidata is a community-maintained knowledge base; the agent does not
  independently corroborate statements against multiple sources.
- Only the configured relation properties and resolved English entities are
  assessed. `Largest city` uses P13574, whose values may reflect different
  urban-area boundaries or population coverage.
- Wikidata omissions, ambiguous entity names, qualifiers, and multiple
  plausible values result in insufficient evidence rather than a false
  verdict.
- Confidence values are conservative implementation scores, not calibrated
  probabilities or measured accuracy.
- Live API availability, coverage, and freshness are outside the agent's
  control. Offline tests do not establish live API availability or
  research-quality accuracy.

## Orchestrator integration

Pass the same triple dictionaries independently to both agents. Preserve
each agent's verdict and confidence as separate features; do not infer
factual correctness from source support (or vice versa). The ANN/orchestrator
can later join results by `triple_id`, carry each agent's evidence provenance,
and map their independent outputs into its feature schema.
