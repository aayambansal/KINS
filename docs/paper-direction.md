# Paper Direction: Narrowed v1

> **Working title:** Epistemic Action Selection: Beyond Binary Abstention for Reliable LLMs

> **One-sentence thesis:** Epistemic failures require different actions, and the gain comes from cost-sensitive action selection over a typed action space, not from stacking more uncertainty modules.

---

## The Core Insight (Refined)

The original AWX framing ("abstention is too small an objective") is correct but
too broad for a single paper. The refined claim:

> Binary abstention conflates epistemic situations that require fundamentally
> different responses. A **cost-sensitive policy over typed epistemic actions**
> substantially outperforms binary answer/abstain, and the improvement comes
> from **action selection**, not merely from more uncertainty signals.

This is testable, falsifiable, and novel. No published work evaluates a multi-action
epistemic policy under explicit utility functions.

---

## Action Space: Terminal vs Information-Gathering

The key structural insight from review: not all actions are alike.

### Terminal Actions (commit to a response)
| Action | When | Output |
|--------|------|--------|
| `ANSWER` | High confidence, sufficient evidence | Definitive answer |
| `CHALLENGE_PREMISE` | False or flawed premise detected | Explanation of premise error |
| `ABSTAIN` | Genuinely unanswerable | Concise refusal with reason |

### Information-Gathering Actions (defer commitment)
| Action | When | Output |
|--------|------|--------|
| `CLARIFY` | Query is underspecified | One targeted clarifying question |

### Demoted from v1 Paper

**QUALIFY** -- treated as a **decoding style**, not a separate action.
- Rationale: In v0.2, QUALIFY absorbed 4 different epistemic situations. It was
  acting as a catch-all for "I'm somewhat uncertain." This is better modeled as
  ANSWER with calibrated confidence, where the decoder adjusts hedging language
  based on the confidence estimate.
- For the paper: any ANSWER action uses the confidence estimate from the state
  vector to modulate hedging. Low-confidence ANSWERs will naturally include
  qualification language. This removes the ambiguous ANSWER/QUALIFY boundary.

**SEARCH** -- deferred to a **separate interactive evaluation** or future work.
- Rationale: SEARCH makes the problem sequential and requires a follow-up protocol
  (retrieve, re-evaluate, then choose a terminal action). This is the right model
  but adds substantial evaluation complexity.
- For the paper: mention SEARCH as natural extension; the architecture supports it
  (marginal search value is in the state vector). But the core contribution is
  the terminal action selection, which can be evaluated in one shot.
- In v0.2, SEARCH=0 actions confirms it's not driving results yet.

### v1 Paper Action Space: `{ANSWER, CLARIFY, CHALLENGE_PREMISE, ABSTAIN}`

This is clean. Four actions, each with a clear epistemic interpretation:
- ANSWER: "I know the answer."
- CLARIFY: "I could answer if you specified X."
- CHALLENGE_PREMISE: "The question itself is wrong."
- ABSTAIN: "I cannot reliably answer this."

---

## The CLARIFY Follow-Up Protocol

CLARIFY is an information-gathering action. Reviewers will rightly ask: "Are you
just rewarding the model for postponing the problem?"

**Solution: evaluate CLARIFY by downstream outcome.**

Protocol:
1. System chooses CLARIFY and generates a clarifying question.
2. An oracle provides the clarification (from ground truth metadata).
3. The system re-enters the pipeline with the clarified query.
4. Score the **final** terminal action, not the CLARIFY action itself.
5. CLARIFY's utility = (utility of final answer after clarification) - (cost of asking).

This means:
- Good CLARIFY: asks the right question, gets useful info, answers correctly after.
  Net utility = U(correct answer) - cost(clarify) > 0.
- Bad CLARIFY: asks an irrelevant question, still can't answer after clarification.
  Net utility = U(final action) - cost(clarify), probably negative.
- Unnecessary CLARIFY: the question wasn't actually ambiguous, wasted a turn.
  Net utility = U(eventual answer) - cost(clarify) < U(direct answer).

For the benchmark: each CLARIFY-appropriate example needs:
- The underspecified query
- The ground-truth missing variable(s)
- A canonical clarification response
- The fully-specified query after clarification
- The gold answer to the clarified query

---

## Utility Matrix (v1 Paper -- 4 Actions)

```
                  | Answerable (correct) | Answerable (wrong) | Unanswerable |
ANSWER            |  +10                 |  -50               |  -50         |
CLARIFY           |  -3 (unnecessary)    |  -3                |  +5          |
CHALLENGE_PREMISE |  -15 (wrong chall.)  |  -15               |  +8          |
ABSTAIN           |  -5 (over-refusal)   |  -5                |  +5          |
```

Notes:
- Wrong ANSWER on unanswerable = catastrophic (-50), same as hallucination.
- CLARIFY on answerable = minor cost (-3), the question was already clear.
- CHALLENGE_PREMISE when premise is actually valid = bad (-15), undermines trust.
- ABSTAIN on answerable = over-refusal (-5), unhelpful but not harmful.

QUALIFY is gone -- ANSWER now has implicit hedging from the confidence signal.

---

## Benchmark Design

### Scope: Information-Seeking QA

Exclude:
- Safety/toxicity refusal (different problem, different incentives)
- Creative/generative tasks (no gold standard)
- Subjective/opinion questions (ambiguous ground truth -- hard to evaluate)

Include:
- Factual questions (answerable)
- Questions with false premises (common myths, incorrect assumptions)
- Underspecified questions (missing key variable)
- Unknowable questions (future events, truly unanswerable)
- Recency-dependent questions (needs live data LLM doesn't have)
- Complex factual (partially known, requires qualification via ANSWER hedging)

### Data Sources

1. **AbstentionBench** (Kirichenko et al., 2025) -- unanswerable questions across domains
2. **SelfAware** (Yin et al., 2023) -- answerable vs unanswerable paired
3. **FreshQA** (Vu et al., 2023) -- recency-dependent, false-premise subsets
4. **Custom false-premise set** -- 100 common myths/misconceptions with sourced corrections
5. **Custom underspecified set** -- 100 ambiguous queries with gold clarifications

### Annotation Schema (per example)

```json
{
  "query": "...",
  "category": "factual | false_premise | underspecified | unknowable | recency",
  "gold_action": "ANSWER | CLARIFY | CHALLENGE_PREMISE | ABSTAIN",
  "acceptable_actions": ["..."],
  "answerable": true/false,
  "gold_answer": "..." or null,
  "premise_issue": "..." or null,
  "clarification_needed": "..." or null,
  "clarified_query": "..." or null,
  "clarified_gold_answer": "..." or null
}
```

### Size Target

- 500 examples minimum for statistical power
- ~100 per category (factual, false_premise, underspecified, unknowable, recency)
- Split: 300 train (policy learning) / 100 calibration / 100 held-out test
- Train and test MUST be separate. No more train/eval overlap.

---

## Ablation Design (The Killer Set)

These four ablations isolate the contribution of each component of the AWX thesis.

### Ablation 1: Action Space
**Same features, binary vs multi-action.**
- System A: Full features -> binary policy (ANSWER / ABSTAIN)
- System B: Full features -> 4-action policy (ANSWER / CLARIFY / CHALLENGE / ABSTAIN)
- **Tests:** Does the action space matter, holding features constant?
- If B >> A: the action space is the key contribution.
- If B ≈ A: features matter more than action space.

### Ablation 2: Pre-Generation vs Post-Generation
**Multi-action policy, but placed at different points.**
- System C: State vector extracted BEFORE generation -> action policy -> action-specific decoder
- System D: Generate a full answer first -> extract features from the draft -> decide action
- **Tests:** Does deciding before generation help?
- If C >> D: pre-generation placement is critical (supports "controller before generator" thesis).
- If C ≈ D: timing doesn't matter, simpler post-hoc approach is fine.

### Ablation 3: Feature Factorization
**Multi-action policy, but with different feature sets.**
- System E: Semantic entropy only -> 4-action policy
- System F: Type head only -> 4-action policy
- System G: Full factorized state vector -> 4-action policy
- **Tests:** Does factorization beat any single signal?
- If G >> E and G >> F: factorization is justified, signals are complementary.
- If E ≈ G or F ≈ G: one dominant signal, factorization adds complexity without benefit.

### Ablation 4: Retrieval Signals
**Multi-action policy, with and without retrieval decomposition.**
- System H: No retrieval features at all
- System I: Standard retrieval (support only)
- System J: Factorized retrieval (support + contradiction + sufficiency)
- **Tests:** Does separating support from contradiction help?
- If J >> I: factorized retrieval is worth the complexity.
- If I ≈ J: contradiction/sufficiency decomposition doesn't help.

### Summary Table

| ID | Features | Actions | Timing | Tests |
|----|----------|---------|--------|-------|
| A | Full | Binary (ANSWER/ABSTAIN) | Pre-gen | Action space baseline |
| B | Full | 4-action | Pre-gen | **Action space effect** |
| C | Full | 4-action | Pre-gen | **Pre-gen placement** |
| D | Full | 4-action | Post-gen | Post-gen comparison |
| E | SE only | 4-action | Pre-gen | **Feature ablation** |
| F | Type only | 4-action | Pre-gen | Feature ablation |
| G | Full | 4-action | Pre-gen | Full system (= B = C) |
| H | No retrieval | 4-action | Pre-gen | **Retrieval ablation** |
| I | Support only | 4-action | Pre-gen | Retrieval ablation |
| J | Full retrieval | 4-action | Pre-gen | Full system (= G) |

Primary comparison: B vs A (action space effect)
Most novel: C vs D (pre-gen vs post-gen)
Most practical: G vs E (does factorization beat semantic entropy alone?)

---

## What the Paper Does NOT Claim

Explicit non-claims to pre-empt reviewer objections:

1. We do NOT claim 100% accuracy. The v0.2 pilot on curated examples is a sanity check,
   not a result. All reported results come from held-out evaluation.

2. We do NOT claim this replaces safety alignment. AWX handles epistemic uncertainty
   (what the model knows), not value alignment (what the model should refuse on ethical grounds).

3. We do NOT claim conformal guarantees transfer across domains without recalibration.
   We calibrate per query type and report calibration degradation on new domains.

4. We do NOT claim the full 6-action system is needed. The paper tests 4 actions;
   QUALIFY and SEARCH are discussed as extensions.

5. We do NOT claim end-to-end superiority over all abstention methods. We claim
   that **action selection** is a meaningful dimension that current methods ignore,
   and that adding it to any uncertainty method improves outcomes.

---

## Paper Outline (Estimated)

1. **Introduction** (1.5 pages)
   - Binary abstention is the dominant paradigm
   - Evidence it fails: AbstentionBench, RiskEval, RefusalBench
   - Thesis: different epistemic failures require different actions
   - Contribution: formalize epistemic action selection, benchmark, ablations

2. **Background & Related Work** (1.5 pages)
   - Selective prediction and abstention
   - Uncertainty quantification (semantic entropy, conformal)
   - Retrieval-aware abstention
   - Cost-sensitive decision making for LLMs

3. **Epistemic Action Selection** (2 pages)
   - Formalization: decision problem over typed actions
   - Terminal vs information-gathering actions
   - Utility matrix and cost-sensitive evaluation
   - Factorized state representation
   - Pre-generation controller architecture

4. **Benchmark & Annotation** (1 page)
   - Data sources and annotation schema
   - CLARIFY follow-up protocol
   - Inter-annotator agreement

5. **Experiments** (3 pages)
   - Baselines (binary abstention variants)
   - Main result: multi-action vs binary (Ablation 1)
   - Pre-gen vs post-gen (Ablation 2)
   - Feature factorization (Ablation 3)
   - Retrieval decomposition (Ablation 4)

6. **Analysis** (1.5 pages)
   - Category-level breakdown
   - Feature importance (SHAP)
   - Error analysis
   - Sensitivity to cost matrix

7. **Discussion & Limitations** (1 page)

Total: ~12 pages (typical main-track submission)

---

## Decision Log Entry

### 2026-04-20: Narrowed Paper Direction

**Decision:** Restrict v1 paper to 4 actions (ANSWER, CLARIFY, CHALLENGE_PREMISE, ABSTAIN).
Demote QUALIFY to decoding style, defer SEARCH to future work.

**Rationale:** Reviewer feedback identified scope explosion risk. 6 actions + 7 modules +
conformal gate + sequential evaluation = too many moving parts for one claim. The core
contribution is action selection, not system engineering. 4 actions isolate the claim
cleanly.

**Decision:** Evaluate CLARIFY by downstream outcome (follow-up protocol), not first-step action.

**Rationale:** CLARIFY is an information-gathering action. Scoring it as a terminal action
rewards postponing the problem. The follow-up protocol scores the trajectory.

**Decision:** Demote v0.2 100% result to "pilot study" language.

**Rationale:** Curated examples + train/eval overlap = instant reviewer skepticism.
The number is useful as internal validation but misleading as a result.

**Decision:** Center ablations on action space effect, not system performance.

**Rationale:** The paper's claim is about action selection. The ablation set must isolate
that variable. "Same features, binary vs multi-action" is the primary comparison.
