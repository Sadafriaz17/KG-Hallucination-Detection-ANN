# Source Verification Agent — Implementation Report

> **Historical implementation report.** This report documents the initial
> source-agent implementation and its original 31-test baseline. The agent has
> since received focused batch/matching fixes, and the factual agent and
> dataset audit are now implemented. See
> [`dataset/MEMBER1_REAUDIT.md`](dataset/MEMBER1_REAUDIT.md) and the current
> [source-agent guide](agents/source_verification/AGENT_README.md).

**Project:** Multi-Agent Knowledge Graph Hallucination Detection Using an ANN  
**Component:** Source Verification Agent (Member 1)  
**Implementation date:** 2026-11-25  
**Status:** ✅ Complete — 31/31 tests passing

---

## 1. Files Created or Modified

| File | Action | Description |
|------|--------|-------------|
| `agents/source_verification/source_agent.py` | **Replaced** (was placeholder) | Full agent implementation |
| `agents/source_verification/__init__.py` | **Updated** | Exports `SourceVerificationAgent`, `SourceVerificationResult` |
| `agents/source_verification/AGENT_README.md` | **Created** | Usage guide |
| `utils/data_loader.py` | **Updated** (stubs → implementations) | `load_triples`, `load_ground_truth`, `load_source_document`, `list_source_document_ids` |
| `tests/test_source_agent.py` | **Created** | 31 tests across 7 test classes |
| `tests/conftest.py` | **Created** | Pytest path setup |
| `outputs/source_verification/.gitkeep` | **Created** | Tracks empty output directory in git |
| `outputs/source_verification/full_dataset_results.json` | **Created** | Sample output: all 80 triples processed |
| `requirements.txt` | **Updated** | Added clarification note (no new packages needed) |

**Files NOT modified:**
- `dataset/triples.csv` ✅ Unchanged
- `dataset/ground_truth.csv` ✅ Unchanged
- `config/config.py` ✅ Unchanged (all constants already correct)
- `agents/factual_verification/` ✅ Unchanged (not in scope)

---

## 2. Architecture

### 2.1 SourceVerificationResult (dataclass)

```
triple_id          str    — identifies the triple
verdict            str    — SUPPORTED | CONTRADICTED | NOT_MENTIONED
confidence         float  — [0.0, 1.0] reflects source evidence strength
evidence           str    — verbatim sentence from document, or ""
explanation        str    — natural-language justification
source_document_id str    — document that was read
```

Serialises to JSON via `.to_dict()` / `.to_json()`.

### 2.2 Algorithm

The agent uses **keyword-based sentence retrieval** (stdlib only, no external packages):

```
1.  Validate triple structure.
2.  Load full source document from disk.
3.  Filter out preamble/metadata lines.
4.  Split remaining text into sentences.
5.  Score each sentence:
      +2.0  subject appears in sentence
      +1.0  per relation-term that appears
6.  Keep sentences scoring ≥ 3.0 (requires BOTH subject AND relation match).
7.  Verdict:
      object found in relevant sentence  → SUPPORTED  (0.95 / 0.80)
      relevant sentences, object absent  → CONTRADICTED (0.90)
      no relevant sentences              → NOT_MENTIONED (0.80)
```

The minimum-score threshold of **3.0** is the key design decision: requiring both subject (score +2) and at least one relation term (score +1) prevents false positives where a sentence about Pakistan's *capital* is mistakenly used as evidence for a *largest-city* query.

### 2.3 Preamble filtering

Source documents contain header lines like:
```
CURATED SOURCE EXCERPT: Pakistan
Dataset document ID: source_01
```

These are stripped before scoring. Twelve known prefix patterns are listed in `_PREAMBLE_PREFIXES`. This ensures metadata lines cannot be returned as evidence sentences.

### 2.4 Batch processing

`run_batch()` processes triples sequentially. Any triple that raises an exception is caught and recorded with:
- `verdict = "NOT_MENTIONED"` (conservative fallback)
- `confidence = 0.0`
- `explanation` prefixed with `[AGENT ERROR]`

The batch never aborts early.

---

## 3. Test Results

```
======================== 31 passed, 1 warning in 0.27s ========================
```

| Test class | Cases | Result |
|------------|-------|--------|
| `TestSupported` | TC-01, TC-02, + 2 extra | ✅ 4/4 |
| `TestContradicted` | TC-03, TC-04, + 2 extra | ✅ 4/4 |
| `TestNotMentioned` | TC-05, + 3 extra | ✅ 4/4 |
| `TestEmptySourceText` | TC-06, + 1 extra | ✅ 2/2 |
| `TestMissingDocument` | TC-07, + batch variant | ✅ 2/2 |
| `TestMalformedTriple` | TC-08, + 4 edge cases | ✅ 5/5 |
| `TestBatchRun` | TC-09, + all-countries | ✅ 2/2 |
| `TestDataLoaderIntegration` | 5 integration tests | ✅ 5/5 |
| `TestOutputFormat` | 3 format checks | ✅ 3/3 |
| **Total** | | **31/31** |

---

## 4. Sample Output on Full Dataset

```
Processed : 80 triples
  CONTRADICTED   : 20
  NOT_MENTIONED  : 40
  SUPPORTED      : 20
```

This matches the dataset design exactly:
- 20 correct (Capital/Currency) → SUPPORTED
- 20 incorrect (Capital/Currency) → CONTRADICTED
- 40 not in source (Largest city, Continent, Most popular food, Friendliest city) → NOT_MENTIONED

Full results saved to: `outputs/source_verification/full_dataset_results.json`

---

## 5. Bugs Found and Fixed During Implementation

| # | Bug | Root cause | Fix |
|---|-----|-----------|-----|
| 1 | NOT_MENTIONED triples returned CONTRADICTED | Header line `"CURATED SOURCE EXCERPT: Pakistan"` matched subject "Pakistan" at score 2.0 | Added `_PREAMBLE_PREFIXES` filter to strip metadata lines before scoring |
| 2 | Sentences about one relation matching another | Score threshold of 2.0 allowed subject-only matches | Raised `min_score` to 3.0 — requires subject AND at least one relation term |
| 3 | Batch tests failing with `TypeError` | Test helper `_make_triple()` defined with keyword-only args (`*`) but called positionally | Changed tests to use keyword arguments in batch call sites |

---

## 6. Design Decisions

| Decision | Rationale |
|----------|-----------|
| Stdlib only (no `transformers`, `rank_bm25`) | Keeps dependencies minimal at this stage; sufficient for pilot dataset |
| `source_text` field not used for verdict | Preserves agent independence; `source_text` is a retrieval aid, not an answer |
| `ground_truth.csv` never read | Required by architecture; agent must be independent |
| Minimum score = 3.0 | Prevents cross-relation false positives proven by test failures |
| Score +2 for subject, +1 per relation term | Subject specificity is more important than relation keyword coverage |
| Confidence values fixed (not computed) | Appropriate for pilot; can be replaced with similarity scores later |
| `_PREAMBLE_PREFIXES` tuple | Allows easy extension as new document formats are added |

---

## 7. Known Limitations

| Limitation | Impact | Mitigation path |
|------------|--------|----------------|
| Keyword matching, no semantics | May miss paraphrased claims | Replace `_find_relevant_sentences` with BM25 or dense retrieval |
| No negation handling | "X is NOT the capital" would be treated as SUPPORTED | Add negation detection (e.g., `not`, `never`, `isn't`) |
| Fixed confidence values | Cannot distinguish weak vs. strong evidence at the same level | Compute sentence similarity scores (e.g., TF-IDF cosine) |
| Preamble patterns hard-coded | Will not catch all metadata formats | Make `_PREAMBLE_PREFIXES` configurable via `config.py` |
| Sequential batch processing | Slow on large datasets | Add multiprocessing via `concurrent.futures` |

---
---

## 8. ANN Feature Extraction and Model Training (Member 2)

**Implementation status:** Complete — initial training and evaluation completed.

### 8.1 Files Created

| File | Description |
|---|---|
| `features/extract_features.py` | Extracts numerical features from all three agents |
| `models/train_ann.py` | Trains and evaluates the ANN model |
| `evaluation/majority_voting.py` | Implements the agent voting baseline |
| `outputs/feature_extraction/features.csv` | Extracted dataset containing 80 triples |
| `outputs/feature_extraction/feature_columns.json` | ANN feature column definitions |
| `outputs/feature_extraction/source_verification.json` | Source agent results |
| `outputs/feature_extraction/factual_verification.json` | Factual agent results |
| `outputs/feature_extraction/graph_consistency.json` | Graph consistency results |
| `outputs/ann_model/` | Trained model and evaluation artifacts |
| `outputs/majority_voting/` | Voting predictions and evaluation results |

### 8.2 Feature Extraction

The feature extraction process combines the outputs of all three agents into numerical feature vectors.

**Dataset dimensions:**

- Total triples: 80
- Numerical ANN features: 17
- Metadata columns: 2
- Target column: `final_label`
- Total CSV columns: 20

**Extracted features:**

1. Agent 1: Source Verification
   - `agent1_supported`
   - `agent1_contradicted`
   - `agent1_not_mentioned`
   - `agent1_confidence`
   - `agent1_evidence_present`
   - `agent1_error`

2. Agent 2: Factual Verification
   - `agent2_factually_correct`
   - `agent2_factually_incorrect`
   - `agent2_insufficient_evidence`
   - `agent2_confidence`
   - `agent2_evidence_present`
   - `agent2_error`

3. Agent 3: Graph Consistency
   - `agent3_consistent`
   - `agent3_conflict`
   - `agent3_uncertain`
   - `agent3_confidence`
   - `agent3_conflict_score`

**Ground-truth distribution:**

| Class | Samples |
|---|---:|
| SOURCE_SUPPORTED | 20 |
| TRUE_BUT_SOURCE_UNSUPPORTED | 18 |
| FACTUALLY_INCORRECT | 22 |
| INSUFFICIENT_EVIDENCE | 20 |
| **Total** | **80** |

The extracted features and individual agent results are saved locally so that model training can be repeated without running the agents and feature extraction again.

### 8.3 ANN Architecture

The ANN was implemented using PyTorch.

**Network architecture:**

```text
Input Layer: 17 features
       |
Dense Layer: 32 neurons (ReLU)
       |
Dropout: 0.2
       |
Dense Layer: 16 neurons (ReLU)
       |
Dropout: 0.2
       |
Output Layer: 4 neurons (Softmax)
```

**Training configuration:**

- Optimizer: Adam
- Loss function: Weighted Cross Entropy Loss
- Feature scaling: StandardScaler
- Early stopping: Enabled
- Best epoch: 119
- Training stopped at epoch: 149
- Best validation loss: 0.0258
- Training device: CPU

### 8.4 Dataset Splitting

GroupShuffleSplit was used to prevent triples belonging to the same source document from appearing in different datasets.

| Split | Samples | Source Documents |
|---|---:|---:|
| Training | 48 | 6 |
| Validation | 16 | 2 |
| Testing | 16 | 2 |
| **Total** | **80** | **10** |

The scaler was fitted using training data only.

### 8.5 ANN Evaluation Results

**Test performance:**

| Metric | Score |
|---|---:|
| Accuracy | 93.75% |
| Macro Precision | 93.75% |
| Macro Recall | 95.00% |
| Macro F1-Score | 93.65% |

**Per-class performance:**

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| FACTUALLY_INCORRECT | 1.00 | 0.80 | 0.89 |
| INSUFFICIENT_EVIDENCE | 1.00 | 1.00 | 1.00 |
| SOURCE_SUPPORTED | 1.00 | 1.00 | 1.00 |
| TRUE_BUT_SOURCE_UNSUPPORTED | 0.75 | 1.00 | 0.86 |

The trained model and supporting artifacts are saved in `outputs/ann_model/`.

### 8.6 Saved Model Artifacts

| File | Purpose |
|---|---|
| `ann_model.pth` | Trained PyTorch model weights |
| `scaler.joblib` | Fitted feature scaler |
| `label_encoder.joblib` | Encoded class labels |
| `model_metadata.json` | Model configuration and metadata |
| `test_metrics.json` | Test evaluation metrics |
| `confusion_matrix.csv` | Test confusion matrix |
| `training_history.csv` | Training and validation history |

---

## 9. Majority Voting Baseline and Model Comparison

A majority voting baseline was implemented to compare the combined agent decisions against the ANN classifier.

The baseline uses the outputs of the three agents and applies conservative verdict-to-class mappings. It does not use ANN predictions or ground-truth labels to generate its votes.

### 9.1 Evaluation Results

| Metric | ANN | Agent Majority Voting |
|---|---:|---:|
| Accuracy | 93.75% | 37.50% |
| Macro Precision | 93.75% | 32.14% |
| Macro Recall | 95.00% | 37.50% |
| Macro F1-Score | 93.65% | 27.78% |

### 9.2 Comparison Findings

The ANN achieved higher evaluation scores than the implemented majority voting baseline on the selected test split.

However, the comparison has important limitations:

- The test set contains only 16 triples.
- The test set represents only two source documents.
- Agent 2 returned `INSUFFICIENT_EVIDENCE` for all test samples.
- Several voting cases had no available votes and defaulted to `INSUFFICIENT_EVIDENCE`.
- The voting baseline could not reliably distinguish all four target classes with the available agent outputs.

Therefore, these results represent an initial experimental comparison and should not be considered conclusive evidence of ANN generalization.

---

## 10. Issues and Errors Identified During Evaluation

### 10.1 Agent 2: Factual Verification

<u>**Confirmed issue:**</u>

After running feature extraction, the complete factual verification output was checked.

```text
Counter({'INSUFFICIENT_EVIDENCE': 80})
```

All 80 triples received the same verdict:

`INSUFFICIENT_EVIDENCE`

This means Agent 2 did not produce any `FACTUALLY_CORRECT` or `FACTUALLY_INCORRECT` classifications in the current extraction results.

**Potential causes identified during earlier investigation:**

- Ambiguous entity resolution in Wikidata.
- Relations without corresponding mapped Wikidata properties.
- Insufficient evidence returned during factual verification.

The exact root cause has not yet been confirmed.

**Impact:**

- Agent 2 does not currently provide useful class distinctions to the ANN.
- Its output contributes limited information to majority voting.
- The factual verification component requires further investigation and improvement.

**Status:** Pending investigation and correction.

### 10.2 Majority Voting Limitations

The majority voting baseline produced an accuracy of 37.50%.

The conservative mapping strategy creates some limitations:

- A source contradiction alone does not necessarily establish that a claim is factually incorrect.
- A graph conflict identifies a structural inconsistency but does not identify which claim is false.
- Missing or insufficient agent evidence can result in no votes.
- Agent 2's identical verdicts prevent it from contributing meaningful distinctions between classes.

These limitations should be considered when interpreting the baseline results.

### 10.3 Small Dataset Limitation

The dataset contains only 80 triples from 10 source documents.

Although the ANN achieved 93.75% test accuracy, its evaluation was performed on only 16 test samples from two source documents.

A larger dataset and additional group-based cross-validation are required to evaluate generalization more reliably.

---

## 11. Current Test Status

The complete project test suite was executed after implementation.

```text
73 passed in 3.52s
```

All 73 tests passed at the time of testing.

This confirms that the implemented components passed their available automated tests. However, passing tests does not establish that every agent produces correct results on all real-world inputs.

---

## 12. Future Improvements

1. Investigate and fix Agent 2's factual verification issue.
2. Improve entity resolution and relation-to-property mapping.
3. Rerun factual verification and feature extraction after Agent 2 is corrected.
4. Retrain the ANN using the updated agent outputs.
5. Perform group-based cross-validation using source documents as groups.
6. Evaluate the ANN on a larger and more diverse dataset.
7. Reassess the majority voting strategy after all three agents produce meaningful verdicts.
8. Compare updated ANN and voting performance using accuracy, macro precision, macro recall, macro F1-score, and confusion matrices.

---

**Latest implementation update: 2026-12-07**

**Current status:** Feature extraction, initial ANN training, evaluation, and majority voting baseline are implemented. Their scripts, outputs, and trained model artifacts have been committed and pushed to the `ujala-basit` branch. Agent 2's factual verification issue remains unresolved.
