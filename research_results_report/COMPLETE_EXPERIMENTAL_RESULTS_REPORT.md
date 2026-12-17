# Complete Experimental Results and Analysis Report
## Multi-Agent Knowledge Graph Hallucination Detection Using Artificial Neural Network (ANN)

**Repository:** `Sadafriaz17/KG-Hallucination-Detection-ANN`  
**Report Date:** December 16, 2026  
**Scope:** Complete Read-Only Audit, Experimental Evaluation, and Comparative Analysis  
**Dataset Status:** Frozen Dataset V1 (SHA-256 Verified Unchanged)

---

## 1. Title & Executive Summary

This report presents a complete, evidence-verified experimental analysis of the **Multi-Agent Knowledge Graph Hallucination Detection Using ANN** framework. The system evaluates candidate knowledge graph triples across three independent verification perspectives—**Agent 1 (Source Verification)**, **Agent 2 (Wikidata Factual Verification)**, and **Agent 3 (Graph Consistency)**—and fuses their structured signals using two distinct decision paradigms:

1. **Primary Proposed Model:** A compact **8-fold document-grouped Artificial Neural Network (ANN) ensemble** (`15 → 8 → 4`, 164 trainable parameters per fold).
2. **Baseline:** An **evidence-aware, confidence-weighted Majority Voting** system (Rule 1).

On the untouched **16-triple document-grouped test set** (`source_03` and `source_09`), the **ANN ensemble achieves 93.75% accuracy and 93.65% macro F1** (15/16 correct), outperforming the **Rule 1 Majority Voting baseline (68.75% accuracy, 59.13% macro F1)** by **+25.00 percentage points in accuracy** and **+34.52 percentage points in macro F1**. Crucially, because the test set comprises only 16 triples from two source documents, these results are **descriptive rather than statistically conclusive**, and all findings are interpreted with strict scientific caution.

---

## 2. Project Overview & Research Objectives

Knowledge graphs (KGs) extracted from unstructured text frequently suffer from factual hallucinations, unsupported claims, and structural contradictions. Single-signal verification methods fail when source documents omit true facts or when external knowledge bases are incomplete or ambiguous.

### Research Objectives
1. **Multi-Perspective Verification:** Combine local source-document entailment (Agent 1), external encyclopedic grounding via Wikidata (Agent 2), and internal graph consistency (Agent 3).
2. **Four-Class Hallucination Taxonomy:** Distinguish `SOURCE_SUPPORTED`, `TRUE_BUT_SOURCE_UNSUPPORTED`, `FACTUALLY_INCORRECT`, and `INSUFFICIENT_EVIDENCE` without conflating source absence or API abstention with factual falsity.
3. **Leakage-Free Neural Fusion:** Train a compact ANN suitable for small-sample tabular verification features (`n = 80`) using document-grouped cross-validation (`LeaveOneGroupOut`) and per-fold feature scaling.
4. **Transparent Baseline Benchmarking:** Compare neural fusion against an explicit, rule-based Majority Voting baseline on identical test triples and ground-truth labels.

---

## 3. Complete System Architecture

![Three-Agent Framework](charts/three_agent_framework.png)

The pipeline consists of five modular stages:
1. **Dataset Layer (`dataset/`):** Frozen Dataset V1 (`triples.csv`, `ground_truth.csv`, `source_documents/source_01.txt`–`source_10.txt`).
2. **Independent Verification Agents (`agents/`):**
   - **Agent 1 (`agents/source_verification/source_agent.py`):** Evaluates each triple against its attributed source document, returning `SUPPORTED`, `CONTRADICTED`, or `NOT_MENTIONED` with confidence and textual evidence.
   - **Agent 2 (`agents/factual_verification/factual_agent.py`):** Queries live Wikidata (`wbsearchentities`, `wbgetentities`) with controlled rate limiting, caching, country-aware entity disambiguation, and competing-target safeguards, separating `verdict` from operational `evidence_status`.
   - **Agent 3 (`agents/graph_consistency/graph_consistency_agent.py`):** Evaluates structural consistency across triples in the knowledge graph, returning `CONSISTENT`, `CONFLICT`, or `UNCERTAIN` with `conflict_score` and `confidence`.
3. **Feature Extraction (`features/extract_features.py`):** Indexes all three agent JSON outputs strictly by `triple_id` and builds an 80 × 20 feature matrix (`outputs/feature_extraction/features.csv`).
4. **Primary Classifier (`models/train_ann.py`):** Trains an 8-fold document-grouped `HallucinationANN` (`15 → 8 → 4`) ensemble (`outputs/ann_model/ann_ensemble.pth`).
5. **Baseline Classifier (`evaluation/majority_voting.py`):** Applies deterministic evidence-aware voting rules (`combine_evidence`) on the exact same 16 test triples (`outputs/majority_voting/`).

---

## 4. Dataset Description & Split Verification

### 4.1 Dataset Composition
- **Total Triples:** 80 (`dataset/triples.csv`)
- **Total Source Documents:** 10 (`source_01` through `source_10`)
- **Countries (Subjects):** 10 (`Australia`, `Brazil`, `Canada`, `China`, `France`, `Germany`, `India`, `Italy`, `Japan`, `Pakistan`)
- **Relations (6 total):**
  - `Capital`: 20 triples
  - `Currency`: 20 triples
  - `Largest city`: 10 triples
  - `Continent`: 10 triples
  - `Most popular food`: 10 triples (unsupported on Wikidata)
  - `Friendliest city`: 10 triples (unsupported on Wikidata)
- **Actual Ground-Truth Class Distribution (`dataset/ground_truth.csv`):**
  - `FACTUALLY_INCORRECT`: **22**
  - `SOURCE_SUPPORTED`: **20**
  - `INSUFFICIENT_EVIDENCE`: **20**
  - `TRUE_BUT_SOURCE_UNSUPPORTED`: **18**
  *(Note: Preliminary project notes assumed 20 samples per class; direct inspection of `dataset/ground_truth.csv` confirms the actual counts are 22 / 20 / 20 / 18.)*

### 4.2 Document-Grouped Split Verification
Both `models/train_ann.py` (`create_outer_test_split`) and `evaluation/majority_voting.py` (`recreate_ann_split`) partition the 80 triples by `source_document_id` using `GroupShuffleSplit` (`seed = 0` satisfies all-class presence across train, validation, and test):

| Split | Samples | Source Documents | `FACTUALLY_INCORRECT` | `INSUFFICIENT_EVIDENCE` | `SOURCE_SUPPORTED` | `TRUE_BUT_SOURCE_UNSUPPORTED` |
|---|---:|---|---:|---:|---:|---:|
| **Train (inner)** | 48 | `source_01, 02, 05, 06, 07, 10` | 13 | 12 | 12 | 11 |
| **Validation (inner)** | 16 | `source_04, 08` | 4 | 4 | 4 | 4 |
| **Train + Val (CV Pool)** | **64** | 8 docs (`01, 02, 04, 05, 06, 07, 08, 10`) | 17 | 16 | 16 | 15 |
| **Test (Untouched)** | **16** | 2 docs (`source_03, source_09`) | 5 | 4 | 4 | 3 |
| **Total** | **80** | **10 docs** | **22** | **20** | **20** | **18** |

**Stratification Verification:** Because splitting is grouped by `source_document_id`, the outer split is **document-grouped with all-class coverage**, not strictly stratified (test counts are 5/4/4/3 rather than exact 4/4/4/4).

### 4.3 Dataset Integrity (SHA-256)
- `dataset/triples.csv`: `0E90D7DCBF242D874858AFD47B28348398AD16CF112F57AE4221CD0C17618B60` (Verified unchanged)
- `dataset/ground_truth.csv`: `F1F8596BDE05AA8CA827D47AE1BAC325EF9A25312F18595BD87941FDD9983F84` (Verified unchanged)

---

## 5. Individual Agent Results

### 5.1 Agent 1 — Source Verification
Source: `outputs/feature_extraction/source_verification.json`

| Split | `SUPPORTED` | `CONTRADICTED` | `NOT_MENTIONED` | Total |
|---|---:|---:|---:|---:|
| **Train + Val (64)** | 16 | 16 | 32 | 64 |
| **Test (16)** | 4 | 4 | 8 | 16 |
| **Full Dataset (80)** | **20** | **20** | **40** | **80** |

**Agent 1 vs. Ground Truth (All 80 Triples):**
- All 20 `SOURCE_SUPPORTED` triples → `SUPPORTED` (20/20).
- All 20 `INSUFFICIENT_EVIDENCE` triples → `NOT_MENTIONED` (20/20).
- All 18 `TRUE_BUT_SOURCE_UNSUPPORTED` triples → `NOT_MENTIONED` (18/18).
- Of 22 `FACTUALLY_INCORRECT` triples → `CONTRADICTED` (20/22) and `NOT_MENTIONED` (2/22, where the source document did not mention the false claim).

**Observations & Limitations:** Agent 1 achieves 100% precision on `SUPPORTED` and `CONTRADICTED` relative to source alignment, but it cannot distinguish `TRUE_BUT_SOURCE_UNSUPPORTED` from `INSUFFICIENT_EVIDENCE` (both map to `NOT_MENTIONED`), nor can it detect `FACTUALLY_INCORRECT` triples omitted from the source text (2/22 cases).

---

### 5.2 Agent 2 — Factual Verification (Wikidata)
Source: `outputs/feature_extraction/factual_verification.json`

#### Overall Verdict & Operational Status Distribution
| Split | `FACTUALLY_CORRECT` | `FACTUALLY_INCORRECT` | `INSUFFICIENT_EVIDENCE` | `OK` | `INSUFFICIENT_EVIDENCE` (status) | `UNSUPPORTED_RELATION` | `AMBIGUOUS_ENTITY` | `API_ERROR` / `RATE_LIMITED` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train + Val (64)** | 27 | 5 | 32 | 32 | 12 | 16 | 4 | 0 |
| **Test (16)** | 2 | 1 | 13 | 3 | 8 | 4 | 1 | 0 |
| **Full Dataset (80)** | **29** | **6** | **45** | **35** | **20** | **20** | **5** | **0** |

#### Relation-Wise Breakdown (All 80 Triples)
| Relation | `FACTUALLY_CORRECT` | `FACTUALLY_INCORRECT` | `INSUFFICIENT_EVIDENCE` | Operational Statuses |
|---|---:|---:|---:|---|
| `Capital` (20) | 7 | 6 | 7 | `OK`: 13, `INSUFFICIENT_EVIDENCE`: 4, `AMBIGUOUS_ENTITY`: 3 |
| `Currency` (20) | 9 | 0 | 11 | `OK`: 9, `INSUFFICIENT_EVIDENCE`: 11 |
| `Largest city` (10) | 5 | 0 | 5 | `OK`: 5, `INSUFFICIENT_EVIDENCE`: 4, `AMBIGUOUS_ENTITY`: 1 |
| `Continent` (10) | 8 | 0 | 2 | `OK`: 8, `INSUFFICIENT_EVIDENCE`: 1, `AMBIGUOUS_ENTITY`: 1 |
| `Most popular food` (10) | 0 | 0 | 10 | `UNSUPPORTED_RELATION`: 10 |
| `Friendliest city` (10) | 0 | 0 | 10 | `UNSUPPORTED_RELATION`: 10 |

#### Agent 2 vs. Ground Truth (All 80 Triples)
- `SOURCE_SUPPORTED` (20): 16 `FACTUALLY_CORRECT`, 4 `INSUFFICIENT_EVIDENCE` (0 false refutations).
- `TRUE_BUT_SOURCE_UNSUPPORTED` (18): 13 `FACTUALLY_CORRECT`, 5 `INSUFFICIENT_EVIDENCE` (0 false refutations).
- `FACTUALLY_INCORRECT` (22): 6 `FACTUALLY_INCORRECT`, 16 `INSUFFICIENT_EVIDENCE` (0 false confirmations).
- `INSUFFICIENT_EVIDENCE` (20): 20 `INSUFFICIENT_EVIDENCE` (`UNSUPPORTED_RELATION`).

#### Implemented Agent 2 Improvements & Before/After Effect
Six key reliability and precision mechanisms were implemented in `agents/factual_verification/factual_agent.py`:
1. **Country-Aware City Disambiguation (`P17`):** Disambiguates city object candidates using the resolved country `subject_id` via Wikidata `P17` (country) claims.
2. **Core-City Specificity Tiering (`CORE_CITY_TYPE_IDS`):** Ranks canonical city/municipality entities ahead of sub-administrative districts/neighborhoods when multiple `P17`-matching candidates exist.
3. **Strict Alias Fallback (`_resolve_candidate_group`):** Falls back to alias matching only when all exact-label candidates are type-`INCOMPATIBLE` and no `COMPATIBLE` or `UNKNOWN` exact candidates exist.
4. **`UNKNOWN` Candidate Safeguards:** Preserves `AMBIGUOUS_ENTITY` / `INSUFFICIENT_EVIDENCE` whenever unverified `UNKNOWN`-type candidates remain alongside matches.
5. **Multiple Competing-Target Safeguard (`SINGLE_VALUED_PROPERTY_IDS = {"P36", "P13574"}`):** For single-valued properties (`Capital` `P36` and `Largest city` `P13574`), if >1 distinct active target QID remains after preferred-rank precedence and restrictive-qualifier filtering, Agent 2 abstains (`INSUFFICIENT_EVIDENCE`) and logs all competing targets.
6. **Preferred-Rank & Restrictive-Qualifier Handling:** Ignores deprecated statements, honors preferred rank precedence, and distinguishes active `P580` (start time) statements from historical `P582` (end time) / `P585` (point in time) qualifiers.

**Before-and-After Comparison (Saved Backups):**
- **Pre-FixAB (`factual_verification_backup_pre_fixab.json`):** `FACTUALLY_CORRECT: 29`, `FACTUALLY_INCORRECT: 6`, `INSUFFICIENT_EVIDENCE: 45` (`OK: 35`, `AMBIGUOUS_ENTITY: 6`, `INSUFFICIENT_EVIDENCE: 19`, `UNSUPPORTED_RELATION: 20`).
- **Post-FixAB / Pre-Competing-Safeguard (`factual_verification_backup_pre_competing_safeguard.json`):** `T0903` (`Australia, Largest city, Sydney`, GT = `FACTUALLY_INCORRECT`) shifted from `(INSUFFICIENT_EVIDENCE, AMBIGUOUS_ENTITY)` to `(FACTUALLY_CORRECT, OK)` because `Q408` (Australia) lists both Sydney (`Q3130`) and Melbourne (`Q3141`) as simultaneous `normal`-rank, unqualified `P13574` targets.
- **Final (FixAB + Competing-Target Safeguard):** `T0903` safely reverted to `(INSUFFICIENT_EVIDENCE, INSUFFICIENT_EVIDENCE)` with both `Q3130` and `Q3141` documented in `evidence`. Crucially, this represents a **reduction in false certainty** (preventing a false `FACTUALLY_CORRECT` verdict) rather than an increase in raw classification coverage. Live test-set API evaluation completed with **135/135 HTTP 200** responses (`0` HTTP 429/503, `0` retries, `1,340` cache hits, `381` cache misses).

---

### 5.3 Agent 3 — Graph Consistency
Source: `outputs/feature_extraction/graph_consistency.json`

| Split | `CONSISTENT` | `CONFLICT` | `UNCERTAIN` | Total |
|---|---:|---:|---:|---:|
| **Train + Val (64)** | 32 | 16 | 16 | 64 |
| **Test (16)** | 8 | 4 | 4 | 16 |
| **Full Dataset (80)** | **40** | **20** | **20** | **80** |

**Agent 3 vs. Ground Truth (All 80 Triples):**
- `INSUFFICIENT_EVIDENCE` (20): 20/20 `UNCERTAIN`.
- `TRUE_BUT_SOURCE_UNSUPPORTED` (18): 18/18 `CONSISTENT`.
- `SOURCE_SUPPORTED` (20): 10 `CONSISTENT`, 10 `CONFLICT`.
- `FACTUALLY_INCORRECT` (22): 12 `CONSISTENT`, 10 `CONFLICT`.

**Observations & Limitations:** Agent 3 cleanly separates `INSUFFICIENT_EVIDENCE` (`UNCERTAIN`) from verifiable claims, and detects structural conflicts on functional relations (e.g., two conflicting `Capital` claims for the same country). However, a `CONFLICT` flag indicates mutual incompatibility between two triples in the graph—not which triple is false—causing it to flag both true (`SOURCE_SUPPORTED`: 10/20) and false (`FACTUALLY_INCORRECT`: 10/22) capitals alike.

---

## 6. Feature Extraction Results

![Feature Extraction Pipeline](charts/feature_extraction_pipeline.png)

Source: `features/extract_features.py`, `outputs/feature_extraction/features.csv`, `outputs/feature_extraction/feature_columns.json`

- **Dimensions:** `80 rows × 20 columns`
- **Metadata / Target Columns (3):** `triple_id`, `source_document_id`, `final_label`
- **Raw Numerical Features (17):**
  - **Agent 1 (6):** `agent1_supported`, `agent1_contradicted`, `agent1_not_mentioned` (one-hot verdicts), `agent1_confidence` (float `[0, 1]`), `agent1_evidence_present` (binary `bool(evidence)`), `agent1_error` (binary `[AGENT ERROR]` prefix check).
  - **Agent 2 (6):** `agent2_factually_correct`, `agent2_factually_incorrect`, `agent2_insufficient_evidence` (one-hot verdicts), `agent2_confidence` (float `[0, 1]`), `agent2_evidence_present` (binary `bool(evidence)`), `agent2_error` (binary `"failed"`/`"error"` substring check).
  - **Agent 3 (5):** `agent3_consistent`, `agent3_conflict`, `agent3_uncertain` (one-hot verdicts), `agent3_confidence` (float `[0, 1]`), `agent3_conflict_score` (float `[0, 1]`).
- **Missing-Value & ID-Join Handling:** All agent outputs are indexed strictly by `triple_id` (no positional row matching), with duplicate/missing ID validation raising `ValueError`. Zero nulls exist in `features.csv`.
- **Zero-Variance Removal (Train+Val 64 Only):** `agent1_error` and `agent2_error` are identically `0` across all 64 train/val rows and are dropped prior to ANN training, leaving **15 active numerical features**.
- **Scaling:** `StandardScaler` is fitted **separately inside each CV training fold** (56 samples / 7 documents) and applied to that fold's validation document (8 samples) and test predictions, preventing data leakage.

---

## 7. ANN Architecture, Training & Cross-Validation Results

![ANN Architecture](charts/ann_architecture.png)

Source: `models/train_ann.py`, `outputs/ann_model/model_metadata.json`, `outputs/ann_model/cv_results.csv`, `outputs/ann_model/test_metrics.json`

### 7.1 Model Specification & Training Configuration
- **Architecture:** `HallucinationANN`: `Linear(15, 8) → ReLU → Linear(8, 4)`
  - Layer 1 (`15 × 8 + 8`): 128 parameters
  - Layer 2 (`8 × 4 + 4`): 36 parameters
  - **Total Trainable Parameters:** **164 per fold** (8-fold ensemble)
- **Loss Function:** `nn.CrossEntropyLoss` with inverse-frequency class weights per fold: $w_c = \frac{N_{\text{train}}}{4 \cdot \max(\text{count}_c, 1)}$
- **Optimizer:** `Adam` (`lr = 0.01`, `weight_decay = 1e-3`, `dropout = 0.0`)
- **Batch Size / Epochs / Early Stopping:** `batch_size = 16`, max `250` epochs, early stopping patience `30` (min delta `1e-5` on fold validation loss)
- **Random Seed:** `SEED = 42` (`SEED + fold_idx` per fold)
- **Cross-Validation & Ensemble:** `LeaveOneGroupOut` across the 8 train+val source documents (each fold trains on 7 documents = 56 triples, validates on 1 document = 8 triples). Final test predictions average the `softmax` probabilities across all 8 fold models using each fold's own `StandardScaler`.

### 7.2 8-Fold Document-Grouped Cross-Validation Results (`n = 64`)
![8-Fold CV Performance](charts/ann_cv_fold_performance.png)

| Fold | Validation Document | Best Epoch | Best Train Loss | Best Val Loss | Train Acc | Val Acc | Val Macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `source_01` | 27 | 0.0163 | 0.0116 | 1.0000 | 1.0000 | 1.0000 |
| 2 | `source_02` | 10 | 0.1383 | 0.3430 | 0.9643 | 0.8750 | 0.8667 |
| 3 | `source_04` | 138 | 0.0023 | 0.0063 | 1.0000 | 1.0000 | 1.0000 |
| 4 | `source_05` | 249 | 0.0020 | 0.0009 | 1.0000 | 1.0000 | 1.0000 |
| 5 | `source_06` | 183 | 0.0022 | 0.0009 | 1.0000 | 1.0000 | 1.0000 |
| 6 | `source_07` | 214 | 0.0020 | 0.0010 | 1.0000 | 1.0000 | 1.0000 |
| 7 | `source_08` | 105 | 0.0027 | 0.0047 | 1.0000 | 1.0000 | 1.0000 |
| 8 | `source_10` | 182 | 0.0025 | 0.0019 | 1.0000 | 1.0000 | 1.0000 |
| **Mean ± Std** | — | **138.5** | **0.0210** | **0.0463** | **99.55%** | **98.44% ± 4.13%** | **98.33% ± 4.41%** |

- **Pooled CV Accuracy:** `98.44%` (63/64)
- **Pooled CV Macro F1:** `98.44%`
- **Train–Validation Accuracy Gap:** `0.0112` (1.12%)

### 7.3 ANN Final Test Results (`n = 16`, `source_03` & `source_09`)
- **Accuracy:** **93.75%** (15/16)
- **Macro Precision:** **93.75%**
- **Macro Recall:** **95.00%**
- **Macro F1-Score:** **93.65%**

| Class | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| `FACTUALLY_INCORRECT` | 5 | 1.0000 | 0.8000 | 0.8889 |
| `INSUFFICIENT_EVIDENCE` | 4 | 1.0000 | 1.0000 | 1.0000 |
| `SOURCE_SUPPORTED` | 4 | 1.0000 | 1.0000 | 1.0000 |
| `TRUE_BUT_SOURCE_UNSUPPORTED` | 3 | 0.7500 | 1.0000 | 0.8571 |

![ANN Confusion Matrix](charts/ann_confusion_matrix.png)

---

## 8. Majority Voting Methodology & Test Results

![Majority Voting Workflow](charts/majority_voting_workflow.png)

### 8.1 Exact Voting Mechanism (`evaluation/majority_voting.py`)
`combine_evidence()` gates each agent's signal before accumulating confidence-weighted class scores:
- **Agent 1 Gating (`_agent1_signal`):** Accepts `SUPPORTED`, `CONTRADICTED`, `NOT_MENTIONED` with clipped confidence $w_1 \in [0, 1]$ (rejects `[AGENT ERROR]`).
- **Agent 2 Gating (`_agent2_signal`):** Accepts `FACTUALLY_CORRECT` or `FACTUALLY_INCORRECT` **only when `evidence_status == "OK"`**; all other statuses (`API_ERROR`, `RATE_LIMITED`, `AMBIGUOUS_ENTITY`, `UNSUPPORTED_RELATION`, `INVALID_INPUT`, `INSUFFICIENT_EVIDENCE`) abstain (`None, 0.0`).
- **Agent 3 Gating (`_agent3_signal`):** Accepts `CONSISTENT`, `CONFLICT`, `UNCERTAIN` with confidence $w_3$.
- **Score Accumulation Rules:**
  1. *Source Support:* If `A1 == SUPPORTED`, `SOURCE_SUPPORTED += w1`; if `A2 == FACTUALLY_CORRECT`, `SOURCE_SUPPORTED += w2`; if `A2 == FACTUALLY_INCORRECT`, `FACTUALLY_INCORRECT += w2`.
  2. *True Without Source Support:* Else if `A2 == FACTUALLY_CORRECT`: if `A1 == CONTRADICTED`, `INSUFFICIENT_EVIDENCE += max(w1, w2)`; else `TRUE_BUT_SOURCE_UNSUPPORTED += w2` (plus `0.25 * w1` if `A1 == NOT_MENTIONED`).
  3. *Factual Incorrectness:* If `A2 == FACTUALLY_INCORRECT` and `A1 != SUPPORTED`, `FACTUALLY_INCORRECT += 1.5 * w2` (+ `w1` if `A1 == CONTRADICTED`, + `0.5 * w3` if `A3 == CONFLICT`). Else if `A1 == CONTRADICTED` and `A2` abstained: if `A3 == CONFLICT`, `FACTUALLY_INCORRECT += 0.5 * (w1 + w3)`; if **Rule 1** (`_agent2_has_retrieved_mismatch`: status/verdict `INSUFFICIENT_EVIDENCE`, non-empty `evidence` & `evidence_source`, `"statement target(s)"` & `"queried object is"` present, explanation confirms absence without ambiguity/error), `FACTUALLY_INCORRECT += w1`; otherwise `INSUFFICIENT_EVIDENCE += w1`.
  4. *Structural Uncertainty Guard:* If `A1 == NOT_MENTIONED`, `A2` abstained, and `A3 == UNCERTAIN`, `INSUFFICIENT_EVIDENCE += w3`.
  5. *Final Selection:* Argmax over `FINAL_LABELS`; abstains to `INSUFFICIENT_EVIDENCE` if `max_score <= 0` or on ties (`atol=1e-9`).

### 8.2 Majority Voting Test Results (`n = 16`)
- **Accuracy:** **68.75%** (11/16) — improved over Original MV (43.75%) and Pre-Rule 1 MV (62.50%).
- **Macro Precision:** **61.11%**
- **Macro Recall:** **65.00%**
- **Macro F1-Score:** **59.13%**

| Class | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| `FACTUALLY_INCORRECT` | 5 | 1.0000 | 0.6000 | 0.7500 |
| `INSUFFICIENT_EVIDENCE` | 4 | 0.4444 | 1.0000 | 0.6154 |
| `SOURCE_SUPPORTED` | 4 | 1.0000 | 1.0000 | 1.0000 |
| `TRUE_BUT_SOURCE_UNSUPPORTED` | 3 | 0.0000 | 0.0000 | 0.0000 |

![Majority Voting Confusion Matrix](charts/mv_confusion_matrix.png)

**Why Majority Voting Has 0% Recall on `TRUE_BUT_SOURCE_UNSUPPORTED`:** Under conservative evidence gating, `TRUE_BUT_SOURCE_UNSUPPORTED` can **only** be predicted when Agent 2 returns `FACTUALLY_CORRECT` (`status == OK`). On all 3 `TRUE_BUT_SOURCE_UNSUPPORTED` test triples (`T0303`, `T0304`, `T0904`), Agent 2 abstained (`INSUFFICIENT_EVIDENCE` or `AMBIGUOUS_ENTITY`), leaving `A1 = NOT_MENTIONED` and `A3 = CONSISTENT`—which yields `max_score = 0.0` and triggers conservative abstention (`INSUFFICIENT_EVIDENCE`).

---

## 9. ANN vs. Majority Voting Comparison & Prediction-Level Analysis

![ANN vs Majority Voting Comparison](charts/ann_vs_mv_comparison.png)
![Per-Class Comparison](charts/per_class_comparison.png)

| Metric | Compact ANN (8-Fold Ensemble) | Majority Voting (Rule 1) | Difference (ANN − MV) |
|---|---:|---:|---:|
| **Accuracy** | **93.75%** (15/16) | 68.75% (11/16) | +25.00 pp |
| **Macro Precision** | **93.75%** | 61.11% | +32.64 pp |
| **Macro Recall** | **95.00%** | 65.00% | +30.00 pp |
| **Macro F1-Score** | **93.65%** | 59.13% | +34.52 pp |

### 9.1 Complete 16-Triple Prediction-Level Disagreement Table

| Triple ID | Triple (`Subj / Rel / Obj`) | Ground Truth | ANN Pred | MV Pred | ANN | MV | Agent 1 | Agent 2 (`verdict / status`) | Agent 3 |
|---|---|---|---|---|---|---|---|---|---|
| `T0301` | China / Capital / Beijing | `SOURCE_SUPPORTED` | `SOURCE_SUPPORTED` | `SOURCE_SUPPORTED` | Correct | Correct | `SUPPORTED (0.95)` | `INSUFF_EV / INSUFF_EV (0.0)` | `CONFLICT (0.95)` |
| `T0302` | China / Currency / renminbi | `SOURCE_SUPPORTED` | `SOURCE_SUPPORTED` | `SOURCE_SUPPORTED` | Correct | Correct | `SUPPORTED (0.95)` | `INSUFF_EV / INSUFF_EV (0.0)` | `CONSISTENT (0.9)` |
| `T0305` | China / Capital / Tokyo | `FACTUALLY_INCORRECT` | `FACTUALLY_INCORRECT` | `FACTUALLY_INCORRECT` | Correct | Correct | `CONTRADICTED (0.9)` | `INSUFF_EV / INSUFF_EV (0.0)` | `CONFLICT (0.95)` |
| `T0307` | China / Most popular food / No obj. ans. | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | Correct | Correct | `NOT_MENTIONED (0.8)` | `INSUFF_EV / UNSUPP_REL (0.0)` | `UNCERTAIN (0.85)` |
| `T0308` | China / Friendliest city / No obj. ans. | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | Correct | Correct | `NOT_MENTIONED (0.8)` | `INSUFF_EV / UNSUPP_REL (0.0)` | `UNCERTAIN (0.85)` |
| `T0901` | Australia / Capital / Canberra | `SOURCE_SUPPORTED` | `SOURCE_SUPPORTED` | `SOURCE_SUPPORTED` | Correct | Correct | `SUPPORTED (0.95)` | `FACT_CORR / OK (0.9)` | `CONFLICT (0.95)` |
| `T0902` | Australia / Currency / Australian dollar | `SOURCE_SUPPORTED` | `SOURCE_SUPPORTED` | `SOURCE_SUPPORTED` | Correct | Correct | `SUPPORTED (0.95)` | `FACT_CORR / OK (0.9)` | `CONSISTENT (0.9)` |
| `T0905` | Australia / Capital / Melbourne | `FACTUALLY_INCORRECT` | `FACTUALLY_INCORRECT` | `FACTUALLY_INCORRECT` | Correct | Correct | `CONTRADICTED (0.9)` | `FACT_INCORR / OK (0.8)` | `CONFLICT (0.95)` |
| `T0906` | Australia / Currency / New Zealand dollar | `FACTUALLY_INCORRECT` | `FACTUALLY_INCORRECT` | `FACTUALLY_INCORRECT` | Correct | Correct | `CONTRADICTED (0.9)` | `INSUFF_EV / INSUFF_EV (0.0)` | `CONSISTENT (0.9)` |
| `T0907` | Australia / Most popular food / No obj. ans. | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | Correct | Correct | `NOT_MENTIONED (0.8)` | `INSUFF_EV / UNSUPP_REL (0.0)` | `UNCERTAIN (0.85)` |
| `T0908` | Australia / Friendliest city / No obj. ans. | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | Correct | Correct | `NOT_MENTIONED (0.8)` | `INSUFF_EV / UNSUPP_REL (0.0)` | `UNCERTAIN (0.85)` |
| **`T0303`** | China / Largest city / Shanghai | `TRUE_BUT_SOURCE_UNSUPPORTED` | `TRUE_BUT_SOURCE_UNSUPPORTED` | `INSUFFICIENT_EVIDENCE` | **Correct** | Wrong | `NOT_MENTIONED (0.8)` | `INSUFF_EV / INSUFF_EV (0.0)` | `CONSISTENT (0.9)` |
| **`T0304`** | China / Continent / Asia | `TRUE_BUT_SOURCE_UNSUPPORTED` | `TRUE_BUT_SOURCE_UNSUPPORTED` | `INSUFFICIENT_EVIDENCE` | **Correct** | Wrong | `NOT_MENTIONED (0.8)` | `INSUFF_EV / INSUFF_EV (0.0)` | `CONSISTENT (0.9)` |
| **`T0306`** | China / Currency / Japanese yen | `FACTUALLY_INCORRECT` | `FACTUALLY_INCORRECT` | `INSUFFICIENT_EVIDENCE` | **Correct** | Wrong | `CONTRADICTED (0.9)` | `INSUFF_EV / INSUFF_EV (0.0)` | `CONSISTENT (0.9)` |
| **`T0904`** | Australia / Continent / Oceania | `TRUE_BUT_SOURCE_UNSUPPORTED` | `TRUE_BUT_SOURCE_UNSUPPORTED` | `INSUFFICIENT_EVIDENCE` | **Correct** | Wrong | `NOT_MENTIONED (0.8)` | `INSUFF_EV / AMBIG_ENT (0.0)` | `CONSISTENT (0.9)` |
| **`T0903`** | Australia / Largest city / Sydney | `FACTUALLY_INCORRECT` | `TRUE_BUT_SOURCE_UNSUPPORTED` | `INSUFFICIENT_EVIDENCE` | **Wrong** | **Wrong** | `NOT_MENTIONED (0.8)` | `INSUFF_EV / INSUFF_EV (0.0)` | `CONSISTENT (0.9)` |

### 9.2 Grouping of Cases
1. **Both Correct (11/16):** `T0301, T0302, T0305, T0307, T0308, T0901, T0902, T0905, T0906, T0907, T0908`. Both methods handle `SOURCE_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, and corroborated `FACTUALLY_INCORRECT` cases well.
2. **Both Incorrect (1/16):** `T0903` (`Australia / Largest city / Sydney`, GT = `FACTUALLY_INCORRECT`). Agent 1 returned `NOT_MENTIONED`, Agent 2 safely abstained (`INSUFFICIENT_EVIDENCE` due to competing `P13574` targets Sydney `Q3130` & Melbourne `Q3141`), and Agent 3 returned `CONSISTENT`. Neither model receives any refutation signal; MV abstains (`INSUFFICIENT_EVIDENCE`), while the ANN maps `[A1=NOT_MENTIONED, A2=INSUFF_EV, A3=CONSISTENT]` to `TRUE_BUT_SOURCE_UNSUPPORTED` (the learned dataset pattern for `T0303`/`T0304`/`T0904`).
3. **ANN Correct, Majority Voting Incorrect (4/16):**
   - `T0303, T0304, T0904` (`TRUE_BUT_SOURCE_UNSUPPORTED`): ANN learns the joint signature `(A1=NOT_MENTIONED, A3=CONSISTENT)` vs `(A1=NOT_MENTIONED, A3=UNCERTAIN)` for `INSUFFICIENT_EVIDENCE`, whereas MV conservatively abstains whenever Agent 2 abstains.
   - `T0306` (`China / Currency / Japanese yen`, `FACTUALLY_INCORRECT`): Agent 2 returned `INSUFFICIENT_EVIDENCE` (without triggering Rule 1 retrieved-mismatch on `China` entity resolution), Agent 3 returned `CONSISTENT`, and Agent 1 returned `CONTRADICTED`. MV conservatively refused to predict `FACTUALLY_INCORRECT` from Agent 1 alone; ANN learned that `A1=CONTRADICTED` strongly predicts `FACTUALLY_INCORRECT` in Dataset V1.
4. **Majority Voting Correct, ANN Incorrect (0/16):** None.

---

## 10. Validation & Integrity Checks

All checks were re-verified in read-only mode on **December 16, 2026**:
- **Full Test Suite (`python -m pytest -q`):** **187 passed**, 0 failed, 0 skipped (1 pytest deprecation warning from `anyio`).
- **Compilation (`python -m compileall -q agents evaluation features models tests utils`):** Exit code `0`.
- **Dataset V1 SHA-256 Hashes:** Both `triples.csv` and `ground_truth.csv` match the frozen reference hashes identically.
- **Model & Scaler Loading + Reproducibility:** `outputs/ann_model/ann_ensemble.pth` (8 fold states + 8 fold `StandardScaler`s) and `label_encoder.joblib` loaded cleanly and reproduced `test_metrics.json` (`0.9375` accuracy, `0.9365079...` macro F1) and `confusion_matrix.csv` identically.
- **Feature–Agent Consistency:** `0` verdict mismatches between `features.csv` and `outputs/feature_extraction/factual_verification.json`.
- **Identical Test Split:** Verified identical 16 `triple_id`s (`source_03`, `source_09`) and `final_label`s across ANN and Majority Voting.

---

## 11. Research Interpretation, Limitations & Threats to Validity

### 11.1 What the Results Demonstrate
1. **Complementarity of Agents:** Agent 1 anchors source support/contradiction, Agent 2 provides external factual grounding and prevents false certainty on ambiguous entities/competing targets, and Agent 3 separates ungrounded/subjective relations (`UNCERTAIN`) from structured factual claims (`CONSISTENT`/`CONFLICT`).
2. **Value of Neural Fusion vs. Hard Rules:** On this dataset, the compact ANN (`164` parameters/fold) outperforms rigid voting rules by learning multi-agent interaction patterns (such as distinguishing `A1=NOT_MENTIONED + A3=CONSISTENT` from `A1=NOT_MENTIONED + A3=UNCERTAIN`) without overfitting (`Train–Val gap = 1.12%`).
3. **Value of Majority Voting as a Conservative Baseline:** Majority Voting guarantees zero false-positive `FACTUALLY_INCORRECT` or `TRUE_BUT_SOURCE_UNSUPPORTED` predictions when external evidence is absent, serving as an interpretable, calibration-safe benchmark.

### 11.2 Limitations & Threats to Validity
1. **Small Sample Size (`n = 80`, Test `n = 16`):** With only 16 test triples from 2 source documents (`source_03` and `source_09`), each triple represents `6.25%` accuracy. The observed 25.00% gap between ANN and Majority Voting is **descriptive, not statistically significant**, and must not be overstated as universal superiority.
2. **Dataset Structural Regularity:** In Dataset V1, `A1=NOT_MENTIONED + A3=CONSISTENT` correlates heavily with `TRUE_BUT_SOURCE_UNSUPPORTED` (18/30 cases, vs. 12 `FACTUALLY_INCORRECT` cases where `A1=CONTRADICTED` on 10/12). The ANN exploits this dataset regularity—which also caused its single test error on `T0903`.
3. **Wikidata Coverage & Ambiguity:** Even after P17 disambiguation and alias fallback, 45/80 triples still result in `INSUFFICIENT_EVIDENCE` (20 unsupported relations, 20 missing/qualified/competing claims, 5 ambiguous entities).

### 11.3 Future Work
- Expand the benchmark beyond 10 countries and 80 triples to reduce variance and eliminate structural correlations between `A3=CONSISTENT` and ground-truth labels.
- Add temporal/population-aware qualifiers for `Largest city` (`P13574`) and broaden Agent 2 entity-linking context (e.g., currency/continent type priors).
- Evaluate calibrated ensemble uncertainty and out-of-distribution generalization on unseen domains.

---

## 12. Source Files & Evidence Inventory

- **Dataset:** `dataset/triples.csv`, `dataset/ground_truth.csv`, `dataset/source_documents/source_01.txt`–`source_10.txt`
- **Agents:** `agents/source_verification/source_agent.py`, `agents/factual_verification/factual_agent.py`, `agents/graph_consistency/graph_consistency_agent.py`
- **Feature Extraction:** `features/extract_features.py`, `outputs/feature_extraction/features.csv`, `outputs/feature_extraction/feature_columns.json`, `outputs/feature_extraction/source_verification.json`, `outputs/feature_extraction/factual_verification.json`, `outputs/feature_extraction/graph_consistency.json`
- **Backups:** `outputs/feature_extraction/factual_verification_backup_pre_fixab.json`, `outputs/feature_extraction/factual_verification_backup_pre_competing_safeguard.json`, `outputs/majority_voting_backup_pre_rule1/`, `outputs/majority_voting_backup_pre_fixab_safeguard/`, `outputs/ann_model_backup_pre_retrain/`
- **ANN Model & Results:** `models/train_ann.py`, `outputs/ann_model/ann_ensemble.pth`, `outputs/ann_model/model_metadata.json`, `outputs/ann_model/cv_results.csv`, `outputs/ann_model/test_metrics.json`, `outputs/ann_model/confusion_matrix.csv`
- **Majority Voting & Results:** `evaluation/majority_voting.py`, `outputs/majority_voting/metrics.json`, `outputs/majority_voting/predictions.csv`, `outputs/majority_voting/confusion_matrix.csv`, `outputs/majority_voting/model_comparison.csv`
- **Tests:** `tests/test_factual_agent.py`, `tests/test_majority_voting.py`, `tests/test_source_agent.py`, `tests/test_graph_consistency_agent.py`, `tests/test_orchestrator.py`, `tests/test_visualization.py`

