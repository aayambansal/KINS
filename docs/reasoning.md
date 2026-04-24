# Research Deliberation: Cost-Sensitive Epistemic Action Selection

## Knowledge Consolidation

The literature review establishes several facts with high confidence:

**Established:**
- LLMs have non-trivial self-knowledge that improves with scale (Kadavath et al., 2022)
- Semantic entropy detects hallucinations at the meaning level better than token-level measures (Kuhn et al., 2024)
- Refusal is trainable and generalizes somewhat OOD (R-Tuning, Zhang et al., 2024)
- Multi-LLM collaboration improves abstention accuracy by up to 19.3% (Feng et al., 2024)
- Linear probes on hidden states can predict hallucination before generation (Slobodkin et al., 2024)
- Conformal prediction provides distribution-free coverage guarantees for abstention (Quach et al., 2024)
- Lightweight policy heads (RouteLLM, FrugalGPT) can route decisions cheaply and effectively
- Detection and categorization of refusal are separable skills (RefusalBench, 2025)

**Contested or Nuanced:**
- Whether reasoning fine-tuning helps or hurts abstention (AbstentionBench says hurts by ~24%, but this may depend on the type of unanswerability)
- Whether verbal confidence is meaningfully correlated with actual competence (RiskEval says no for strategic behavior; Kadavath says yes for self-prediction)
- Whether conformal guarantees hold under realistic deployment (exchangeability assumptions are strong)

**Unknown:**
- Whether a multi-action policy (beyond binary) actually improves outcomes vs binary abstention with post-hoc action selection
- Whether factorizing the state representation is better than end-to-end learned features
- Whether the SEARCH action can be reliably controlled without loops
- Whether cross-domain transfer works for a learned epistemic policy
- The right granularity for the action space (is 6 actions too many? too few?)

## Knowledge Gaps & Contradictions

- **Gap 1:** No system has been tested with a utility-weighted multi-action evaluation. All existing evaluations use accuracy/F1 on binary abstention. We don't know if expanding the action space actually helps.

- **Gap 2:** The interaction between factorized features is unstudied. Does combining semantic entropy + sufficiency verification + type classification actually produce better actions than any single signal?

- **Gap 3:** No one has tested whether making the decision before generation (vs after a draft) actually matters empirically. It's theoretically motivated but unverified.

- **Contradiction:** Kadavath et al. (2022) show models "mostly know what they know" -- suggesting self-knowledge is reasonable. But RiskEval (2026) shows models don't act on that knowledge even under extreme penalties. Resolution: self-knowledge exists but is not connected to the decision mechanism. This is exactly what AWX aims to fix.

- **Contradiction:** R-Tuning shows refusal generalizes OOD. But AbstentionBench shows reasoning models get worse at abstention. Resolution: basic refusal (saying "I don't know") generalizes, but more capable models develop competing pressure to always attempt an answer.

## Candidate Hypotheses

### Hypothesis 1: Multi-action epistemic policies outperform binary abstention under cost-sensitive evaluation

- **Statement:** A learned policy over {ANSWER, QUALIFY, CLARIFY, CHALLENGE_PREMISE, SEARCH, ABSTAIN} achieves higher expected utility than binary abstention (answer/refuse) when evaluated under a realistic cost matrix.
- **Null hypothesis (H0):** Binary abstention with optimal thresholding achieves equivalent or higher expected utility.
- **Required evidence:** Side-by-side evaluation on the same benchmark with the same base model, measuring expected utility under defined cost matrix.
- **Feasibility:** HIGH. We can build both systems (multi-action and binary baseline) on the same base model and evaluate on AbstentionBench + RefusalBench.
- **Novelty:** HIGH. No published system evaluates multi-action epistemic policies.
- **If confirmed:** Establishes that the action space, not just confidence calibration, is the bottleneck.
- **If refuted:** Suggests that the decision is really binary and post-hoc action selection (choose HOW to refuse after deciding TO refuse) is sufficient.

### Hypothesis 2: Factorized state representations outperform single-signal confidence for action selection

- **Statement:** A policy trained on the factorized state vector z = [type, premise_validity, parametric_knowledge, contextual_support, contradiction, evidence_sufficiency, answer_stability, ...] outperforms policies based on any single signal (semantic entropy alone, logprob threshold alone, etc.).
- **Null hypothesis (H0):** The best single signal (likely semantic entropy) is as good as the factorized vector.
- **Required evidence:** Ablation study comparing full vector vs individual features vs subsets.
- **Feasibility:** HIGH. This is a standard ML ablation.
- **Novelty:** MEDIUM. CDA factorizes 2 signals (parametric + contextual). We factorize 8-11 signals.
- **If confirmed:** Validates the modular architecture and shows these signals are complementary.
- **If refuted:** Suggests one dominant signal, simplifying the system greatly.

### Hypothesis 3: Pre-generation action selection reduces harmful commitments compared to post-generation review

- **Statement:** Making the epistemic action decision before full answer generation yields lower wrong-answer rates than deciding to abstain after generating a draft answer.
- **Null hypothesis (H0):** Post-generation review (generate, then decide) is equally effective.
- **Required evidence:** Controlled experiment where the same model uses pre-generation vs post-generation decision.
- **Feasibility:** MEDIUM. Harder to control for because post-generation review sees more information.
- **Novelty:** HIGH. No direct empirical comparison exists.
- **If confirmed:** Justifies the architectural choice and explains why current systems fail (they decide too late).
- **If refuted:** Suggests the timing doesn't matter and the simpler post-hoc approach is fine.

### Hypothesis 4: Explicit utility matrices improve abstention calibration across risk domains

- **Statement:** A policy trained with an explicit cost matrix adapts its abstention threshold to different risk levels (medical vs casual), while models trained without cost awareness (R-Tuning, standard abstention) do not adapt.
- **Null hypothesis (H0):** Standard abstention models adapt to risk context through prompt engineering alone.
- **Required evidence:** Test the same model under different cost matrices. Measure whether the policy changes its action distribution appropriately.
- **Feasibility:** HIGH. Just requires evaluation under different cost matrices.
- **Novelty:** MEDIUM. RiskEval shows models don't adapt, but no one has trained a policy TO adapt.
- **If confirmed:** Justifies cost-sensitive framing as essential.
- **If refuted:** Suggests prompt-engineering for risk sensitivity is sufficient.

## Structured Deliberation

| Hypothesis | Strengths | Weaknesses | Key Uncertainty | Information Gain |
|------------|-----------|------------|-----------------|-----------------|
| H1: Multi-action > binary | Directly tests core thesis; matches identified gaps | Requires annotation of multi-action labels; evaluation metric design is non-trivial | Is the utility improvement real or just taxonomic overhead? | VERY HIGH -- resolves the fundamental question |
| H2: Factorized > single | Clean ablation design; reuses existing components | Many features = many possible confounders; feature extraction has its own error | Do extraction errors wash out the factorization benefit? | HIGH -- validates or invalidates the architecture |
| H3: Pre-gen > post-gen | Theoretically well-motivated; novel comparison | Hard to isolate variable (pre-gen sees less info); may be model-dependent | Is the "sunk cost" effect real or theoretical? | MEDIUM -- informs architecture but less central to thesis |
| H4: Cost-sensitive > fixed | Direct test of RiskEval findings; easy to evaluate | Narrow scope; may be obvious once you train with costs | How much does cost sensitivity help in practice? | MEDIUM -- useful but secondary |

## Selected Direction

**Chosen hypothesis: H1 (Multi-action policies outperform binary abstention) as primary, with H2 (factorized features) as supporting ablation.**

**Rationale:** H1 directly tests the core thesis of the paper. If multi-action policies don't outperform binary abstention, the entire framing collapses. H2 validates the architecture that enables H1. Together, they answer: "Is the action space the problem?" (H1) and "Is the factorized state the right input to the policy?" (H2).

H3 and H4 are interesting but can be tested as extensions. The pre-generation vs post-generation comparison (H3) is architecturally important but empirically harder to isolate. Cost sensitivity (H4) follows naturally once H1 is established.

**Key risks:**
1. **Annotation quality:** Multi-action labels require careful annotation. Disagreement on QUALIFY vs ANSWER or CLARIFY vs ABSTAIN boundaries could inject noise.
2. **Feature extraction errors:** If the type head or sufficiency verifier is inaccurate, the factorized state vector is noisy, and the policy may not benefit from factorization.
3. **Evaluation metric sensitivity:** Expected utility depends on the cost matrix. If results are sensitive to matrix choice, the conclusion is weaker.

**Pre-specified success criteria:**
- H1: Multi-action policy achieves >= 10% higher expected utility than the best binary baseline, robust across at least 2 different reasonable cost matrices.
- H2: Full factorized vector outperforms best single feature by >= 5% expected utility. At least 3 features have positive marginal contribution.

**Fallback plan:**
- If H1 fails: The action space doesn't matter, and the paper becomes about factorized features for better binary abstention (still publishable, less novel).
- If H2 fails: Semantic entropy alone is sufficient, and the paper becomes about applying it to multi-action selection (simpler system, still novel action space).
- If both fail: The abstention problem is harder than decomposition can solve, and the paper becomes a negative result with strong baselines and analysis.

---

## Post-Prototype Deliberation (2026-04-20)

### What the Prototypes Showed

**v0.1 (20 examples, rule-based policy):**
- 80% acceptable action rate vs 45% for Always Answer
- EU(balanced)=+1.8 vs -23.0 for Always Answer
- Multi-action policy clearly differentiates: CLARIFY for underspecified (3/3), CHALLENGE for false premises (2/3)
- **Failure modes:** SEARCH over-selection on unknowable future (2 cases), recency detection failure (1 case)

**v0.2 (50 examples, improved rules + conformal gate):**
- 100% acceptable on curated set (but this is misleading -- train/eval overlap)
- All v0.1 failures fixed by adding explicit unknowable + realtime features
- SEARCH=0 actions: policy learned to never search (over-correction, or SEARCH not useful for this data)
- QUALIFY=17 of 50 actions: QUALIFY is absorbing too many different situations

### What This Tells Us About the Hypotheses

**H1 (multi-action > binary) -- directionally supported but not yet proven.**
- The prototype shows the policy CAN differentiate actions correctly.
- But curated examples with clear gold actions don't test the hard boundary cases.
- Need held-out evaluation on adversarial / ambiguous examples.

**H2 (factorized features > single signal) -- partially supported.**
- Different features visibly drive different actions (underspecification -> CLARIFY, premise_false -> CHALLENGE).
- But semantic entropy was near-zero for most queries (model too consistent), so that feature wasn't tested.
- Real test: ablation on harder data where multiple signals disagree.

### Critical Insight: Terminal vs Information-Gathering

The most important structural observation from review: CLARIFY and SEARCH are
fundamentally different from ANSWER/CHALLENGE/ABSTAIN. They are information-gathering
actions that defer commitment. This means:

1. The decision problem is not one-shot classification -- it is a sequential decision
   with value-of-information calculations.
2. CLARIFY must be evaluated by downstream outcome, not first-step action.
3. SEARCH needs a budget and a termination condition.

**Implication for the paper:** The core contribution should be framed as
epistemic action selection with typed actions (terminal vs info-gathering),
not as a system with many modules.

### Why QUALIFY Should Be Demoted

In v0.2, QUALIFY was selected for:
- Coffee health (subjective: benefits and risks both real)
- Roman Empire good/bad (complex historical judgment)
- String theory (unknown physics)
- Ocean exploration (imprecise measurement)
- Alzheimer's causes (partially understood biology)
- US President (stale but answerable with caveat)

These are 6 different epistemic situations. QUALIFY is not an action -- it's a
hedge that papers over the real classification. Better to:
- Model QUALIFY as ANSWER with low confidence (the decoder adds hedging based on confidence score)
- Or split further (but that adds complexity without clear benefit for v1)

### Revised Success Criteria

**H1 (narrowed):** On a held-out set of 100+ info-seeking QA examples, a 4-action
policy (ANSWER/CLARIFY/CHALLENGE/ABSTAIN) achieves >= 15% higher expected utility
than the best binary baseline (ANSWER/ABSTAIN with optimal threshold), robust across
2 cost matrices.

**H2 (narrowed):** Full factorized vector outperforms semantic entropy alone by >= 8%
expected utility. At least 2 features have > 5% marginal SHAP contribution.

**New H3:** Pre-generation action selection achieves >= 10% lower wrong-answer rate
than post-generation gating (generate first, then decide to retract/abstain).
