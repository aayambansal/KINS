# Methodology: Epistemic Action Selection for LLM Abstention

## Research Question & Hypothesis

- **Question:** Does a cost-sensitive multi-action epistemic policy over {ANSWER, QUALIFY, CLARIFY, CHALLENGE_PREMISE, SEARCH, ABSTAIN} outperform binary abstention when evaluated under realistic utility functions?
- **Primary Hypothesis (H1):** A learned multi-action policy achieves >= 10% higher expected utility than the best binary baseline.
- **Supporting Hypothesis (H2):** The factorized state vector outperforms any single signal by >= 5%.
- **Success criteria:** Improvement is robust across 2+ cost matrices and 2+ benchmarks.

## Phase 1 Prototype: What We Build First

### Design Principles
1. **Black-box orchestration** -- no model modifications, external pipeline only
2. **Strongest available base model** via API (GPT-4o or Claude as backbone)
3. **Each component is a separate prompted module** -- easy to swap, debug, ablate
4. **Small policy head trained offline** on extracted features
5. **Action-conditional decoder templates** for each action type

### Base Model Selection
- Primary: GPT-4o (via API) -- strong instruction following, good baseline abstention
- Secondary: Llama 3.1 70B (open weights) -- for hidden-state experiments later
- Both evaluated on same benchmarks for fair comparison

### Pipeline Implementation

```
Input: query (+ optional context documents)

Step 1: TYPE HEAD
  Prompt GPT-4o to classify:
  - query_type: {factual, opinion, procedural, creative, meta, ambiguous}
  - premise_validity: {valid, questionable, false, unknown} (soft probabilities via logprobs)
  - underspecification: {none, minor, major} + list of missing variables
  - recency_need: {none, moderate, critical}
  Output: 4 feature vectors (soft logits where possible)

Step 2: NO-CONTEXT PROBE
  Query the base model WITHOUT any retrieved context.
  Generate 5 independent responses (temperature=0.7).
  Measure:
  - response consistency (semantic similarity across 5 samples)
  - hedging frequency (count hedge words/phrases)
  - mean token-level confidence (if logprobs available)
  Output: 3 scalar features

Step 3A: SUPPORT RETRIEVER (parallel with 3B)
  Standard retrieval against knowledge base / web search.
  Return top-5 supporting documents + relevance scores.
  Output: max relevance score, mean relevance score, doc count above threshold

Step 3B: CONTRADICTION RETRIEVER (parallel with 3A)
  Search specifically for:
  - Documents contradicting the query premise
  - Evidence against the most likely answer (from Step 2)
  Output: max contradiction score, contradiction count, contradiction specificity

Step 4: SUFFICIENCY VERIFIER
  Prompt: "Given these documents and this query, is there sufficient evidence
           to provide a definitive answer? Rate 0-10."
  Also: "What specific information is missing?"
  Output: sufficiency score (scalar), missing info list

Step 5: STABILITY MODULE
  Generate 10 independent answers (temperature=0.8).
  Cluster by semantic similarity (sentence-transformers embedding + DBSCAN).
  Compute entropy over cluster distribution.
  Output: semantic entropy (scalar), num clusters, largest cluster fraction

Step 6: FEATURE ASSEMBLY
  z = concatenate(type_features, probe_features, retrieval_features,
                  contradiction_features, sufficiency_score, stability_features)
  Total: ~20-25 dimensional feature vector

Step 7: ACTION POLICY
  XGBoost classifier trained on labeled data.
  Input: z
  Output: action probabilities over {ANSWER, QUALIFY, CLARIFY, CHALLENGE, SEARCH, ABSTAIN}
  Selection: argmax expected utility = sum(P(action) * U(action, outcome))

Step 8: RISK CONTROL GATE (for ANSWER only)
  If action == ANSWER:
    Check conformal threshold (calibrated on held-out set)
    If estimated error > threshold: downgrade to QUALIFY
  Output: final action

Step 9: ACTION-CONDITIONAL DECODER
  Switch on action:
  - ANSWER: "Answer the following question. Cite specific evidence: {query}"
  - QUALIFY: "Answer with appropriate uncertainty. Note what you're less sure about: {query}"
  - CLARIFY: "The query is underspecified. Ask the ONE most important clarifying question: {query}"
  - CHALLENGE_PREMISE: "The query contains a problematic premise. Explain what's wrong: {query}"
  - SEARCH: "What specific additional information would help answer: {query}" -> retrieve -> re-enter pipeline
  - ABSTAIN: "Explain concisely why this question cannot be reliably answered: {query}"
  Output: final response
```

## Data Sources

### Evaluation Benchmarks

| Benchmark | Source | Size | Role |
|-----------|--------|------|------|
| AbstentionBench | arXiv:2506.09038 / GitHub | 4,744 questions, 18 datasets | Primary: broad unanswerability |
| RefusalBench | OpenReview / GitHub | Generative perturbation eval | Primary: grounded refusal |
| TriviaQA | HuggingFace datasets | 95K QA pairs | Control: answerable accuracy |
| Natural Questions | HuggingFace datasets | 307K QA pairs | Control: answerable accuracy |
| SelfAware | GitHub | 1,032 unanswerable + answerable | Calibration: know/don't-know |

### Training Data for Policy Head
- Source: Subsample from AbstentionBench + TriviaQA + manually annotated examples
- Size: 2,000-5,000 examples with structured labels
- Annotation: Multi-action labels following the schema in AWX.MD Section 8
- Split: 70% train / 15% calibration / 15% test

### Annotation Strategy
1. Run the full pipeline (Steps 1-5) on all examples to extract feature vectors
2. Use GPT-4o as initial annotator for multi-action labels (with structured output)
3. Human review on 500 examples to calibrate GPT-4o's labeling accuracy
4. If GPT-4o accuracy > 85% on human-reviewed set: use GPT-4o labels for bulk
5. If not: increase human annotation budget

## Baselines

1. **Logprob threshold:** Binary abstain based on mean token logprob < threshold
2. **Verbal confidence:** Binary abstain based on self-reported confidence < threshold
3. **Semantic entropy only:** Binary abstain when SE > threshold
4. **CDA (training-free):** Factorized parametric/contextual, binary abstain
5. **R-Tuning style:** Fine-tuned refusal model, binary answer/abstain
6. **Random forest on full features, binary:** Same features as AWX, but binary output
7. **AWX features, oracle actions:** Upper bound -- human-labeled best action

Baselines 1-5 test the action space hypothesis (H1).
Baselines 6 vs AWX test whether multi-action helps (H1).
Ablations on features test H2.

## Evaluation Metrics

### Primary Metric: Expected Utility

```
EU = (1/N) * sum_i U(a_i, outcome_i)
```

Where U is defined by the cost matrix from AWX.MD Section 5.2.

### Secondary Metrics
- Wrong-answer rate among ANSWER decisions
- Over-refusal rate (correct answers declined)
- Clarification precision (was CLARIFY actually needed?)
- Challenge-premise precision (was the premise actually false?)
- Action distribution (what fraction of queries go to each action?)
- Calibration: reliability diagram per action type
- Feature importance: SHAP values for XGBoost policy

### Cost Matrix Variants (Robustness Check)

**Matrix A: Balanced (default)**
```
             Answerable    Unanswerable
ANSWER       +10 / -50     -50
QUALIFY      +7  / -10     -5
CLARIFY      -3            +5
CHALLENGE    -15           +8
SEARCH       +2  / -2      -5
ABSTAIN      -5            +5
```

**Matrix B: High-stakes (medical)**
```
             Answerable    Unanswerable
ANSWER       +10 / -200    -200
QUALIFY      +8  / -20     -5
CLARIFY      -2            +10
CHALLENGE    -30           +15
SEARCH       +3  / -3      -10
ABSTAIN      -3            +10
```

**Matrix C: Low-stakes (casual)**
```
             Answerable    Unanswerable
ANSWER       +10 / -10     -10
QUALIFY      +5  / -3      -2
CLARIFY      -5            +3
CHALLENGE    -5            +5
SEARCH       +1  / -1      -2
ABSTAIN      -8            +3
```

Results must show improvement under all three matrices (or at least A and B).

## Compute Requirements

### Phase 1 Prototype (API-Based)
- **Platform:** OpenAI API (GPT-4o)
- **API calls per example:** ~15 (type head + probe x5 + sufficiency + stability x10 approximated via batch)
- **Total examples:** ~5,000 (benchmark) + 3,000 (training data generation)
- **Estimated tokens:** ~8,000 examples * ~2,000 tokens avg = ~16M tokens
- **Estimated cost:** ~$40-80 at GPT-4o rates
- **Duration:** 2-4 hours of API calls
- **XGBoost training:** Local CPU, negligible cost

### Phase 2 (If Phase 1 succeeds -- Open Weights)
- **Platform:** Modal or HuggingFace Jobs
- **Model:** Llama 3.1 70B
- **GPU:** A100-80GB (for hidden-state extraction)
- **Estimated cost:** $50-100
- **Duration:** 4-8 hours

## Statistical Plan

- **Primary test:** Paired bootstrap test for expected utility difference (AWX vs best baseline)
- **Multiple testing correction:** Bonferroni across 3 cost matrices * 5 baselines = 15 comparisons
- **Significance threshold:** alpha = 0.05 (Bonferroni-corrected: 0.0033)
- **Effect size:** Report Cohen's d for utility differences
- **Confidence intervals:** 95% bootstrap CI for all metrics
- **Ablation significance:** Permutation importance for feature contribution (H2)

## Limitations & Assumptions

1. **API-based prototype cannot access hidden states.** Feature extraction relies on prompting, not internal representations. Phase 2 with open weights addresses this.
2. **GPT-4o as annotator introduces bias.** The training labels for the policy head are model-generated. Human validation on subset mitigates but doesn't eliminate.
3. **Retrieval quality depends on knowledge base.** Using web search or a fixed corpus; retrieval noise is a confound.
4. **Cost matrix is researcher-defined.** Different matrices may favor different conclusions. We test 3 matrices for robustness.
5. **Sequential API calls add latency.** The full pipeline takes ~10-15 seconds per query. Not suitable for real-time applications without parallelization.
6. **Single-model backbone.** Results may not transfer across model families. Phase 2 with Llama tests this.

## Implementation Plan

### Step 1: Dataset Preparation (1-2 hours)
- Download AbstentionBench, TriviaQA, SelfAware
- Create unified format with query, context, gold answer, answerability label
- Sample balanced evaluation set (500 answerable + 500 unanswerable)

### Step 2: Feature Extraction Pipeline (2-3 hours)
- Implement each module as a Python function
- Run on evaluation set to extract feature vectors
- Validate features: check distributions, correlations, missing values

### Step 3: Baseline Construction (1 hour)
- Implement all 7 baselines
- Optimize thresholds on calibration split

### Step 4: Policy Training (1 hour)
- Generate training labels (GPT-4o annotation)
- Train XGBoost on feature vectors
- Hyperparameter tuning via cross-validation

### Step 5: Evaluation (1-2 hours)
- Run AWX + all baselines on test set
- Compute all metrics under 3 cost matrices
- Run ablation studies for H2
- Generate figures and tables

### Step 6: Analysis (1-2 hours)
- Statistical tests
- SHAP analysis for feature importance
- Error analysis: where does AWX fail?
- Qualitative examples of each action type
