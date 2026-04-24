# Literature Review: Cost-Sensitive Epistemic Action Selection for LLM Abstention

## Overview

This review synthesizes findings from 5 parallel systematic searches covering 2023-2026 literature across: (1) LLM abstention and selective prediction, (2) uncertainty quantification methods, (3) RAG failures and retrieval-aware abstention, (4) cost-sensitive decision making, and (5) factorized uncertainty and modular architectures. Approximately 50+ papers were identified and verified across these facets.

---

## Synthesis Across All Facets

### The Core Problem is Now Well-Documented

Multiple independent research threads converge on a single observation: **LLMs are bad at knowing when to stop, and current approaches to fixing this are inadequate.**

1. **Scaling does not fix abstention.** AbstentionBench (Kirichenko et al., 2025) demonstrates that state-of-the-art reasoning LLMs fail systematically on unanswerable questions. Larger models and deeper reasoning chains do not improve abstention -- in fact, reasoning fine-tuning *degrades* abstention by ~24% on average.

2. **Uncertainty measurement is insufficient.** Even when models can accurately estimate their own uncertainty (semantic entropy, hidden-state probes), they fail to convert that uncertainty into appropriate behavior. RiskEval (Wang et al., 2026) shows frontier models almost never abstain even when extreme penalties make it mathematically optimal -- a "utility collapse" between measured confidence and strategic action.

3. **Retrieval makes things worse for unanswerable questions.** OverSearchQA (Xie et al., 2026) shows that search-augmented LLMs lose significant abstention accuracy when retrieval introduces irrelevant context. Zhou et al. (2025) show RALMs exhibit pronounced over-refusal when retrieved documents are irrelevant, even when parametric knowledge is sufficient.

4. **The action space is too narrow.** Binary answer/abstain collapses fundamentally different epistemic situations (underspecification, false premise, insufficient evidence, conflicting sources) into a single "refuse" response, leading to both over-refusal and under-refusal depending on the failure mode.

### What Works (Partially)

| Approach | Evidence | Limitation |
|----------|----------|------------|
| Semantic entropy | Kuhn et al. (Nature 2024): detects meaning-level instability | Measures uncertainty, doesn't choose actions |
| R-Tuning | Zhang et al. (NAACL 2024): refusal generalizes OOD | Binary abstain only; doesn't distinguish failure types |
| Multi-LLM collaboration | Feng et al. (ACL 2024): +19.3% abstain accuracy | Expensive; homogeneous committees inherit blind spots |
| Conformal prediction | Quach et al. (ICLR 2024): distribution-free guarantees | Assumes exchangeability; degrades under domain shift |
| CDA (factorized knowledge) | Kim et al. (2024): separates parametric/contextual | Training-free but limited action space |
| Hidden-state probes | Slobodkin et al. (ACL 2024): predict hallucination pre-generation | Requires open weights; single-signal approach |
| GRACE (structured RL) | Zhao et al. (2026): small annotation budgets | Still binary; doesn't expand action space |
| Clarification asking | Zhang et al. (ICLR 2025): teaches models to ask for missing info | Single action type; not integrated with broader decision |

### The Gap: No Unified Framework

No existing work combines these insights into a unified cost-sensitive epistemic action selection framework. The closest approaches are:

- **Selective prediction** (Wen et al. survey, 2024): comprehensive taxonomy but binary answer/abstain
- **CDA**: factorizes knowledge sources but doesn't expand actions
- **Multi-LLM collaboration**: improves accuracy but doesn't change the decision structure
- **Conformal abstention**: provides guarantees but only for binary threshold decisions

The specific gap AWX targets: **a factorized state representation feeding a small policy that selects from a rich action space {ANSWER, QUALIFY, CLARIFY, CHALLENGE_PREMISE, SEARCH, ABSTAIN} under an explicit utility function.**

---

## Key Findings by Facet

### Facet 1: LLM Abstention and Selective Prediction

**The reasoning-abstention tradeoff is real and severe.**
- AbstentionBench (Kirichenko et al., 2025): Reasoning fine-tuning degrades abstention by ~24%. Models that reason well about solvable problems become worse at recognizing unsolvable ones.
- Mei et al. (2025): Self-verbalized confidence in reasoning models frequently exceeds 85% even on incorrect answers. Deeper chains exacerbate miscalibration.
- This means the standard approach of "make the model smarter and it will know its limits" is wrong.

**Evaluation benchmarks are maturing.**
- AbstentionBench: 4,744 questions across 18 datasets, 8 categories of unanswerability
- RefusalBench (Muhamed et al., 2025): Generative evaluation showing detection and categorization are separable skills. Uses perturbations to reduce benchmark overfitting.
- These provide concrete evaluation targets for AWX.

**Refusal is trainable but binary.**
- R-Tuning (Zhang et al., NAACL 2024): Adds "unknown" label to training data, generalizes OOD. But only binary.
- Kadavath et al. (2022): Models have nontrivial self-knowledge that improves with scale.
- The trainability result supports AWX's approach of learning a richer policy.

**Over-refusal is a parallel pathology.**
- Rottger et al. (2024), Cui et al. (2024): Safety-trained models refuse legitimate requests at high rates.
- This suggests that a richer action space (QUALIFY instead of REFUSE) could reduce over-refusal.

### Facet 2: Uncertainty Quantification

**Semantic entropy is the strongest single uncertainty signal.**
- Kuhn, Gal, Farquhar (ICLR 2023 Oral, Nature 2024): Clusters sampled answers by meaning, measures entropy over semantic clusters. Avoids conflating paraphrase variation with genuine uncertainty.
- Significantly outperforms token-level entropy, p(True) probing, and verbalized confidence.

**Conformal prediction provides principled abstention guarantees.**
- Quach et al. (ICLR 2024): Conformal language modeling with distribution-free coverage.
- Cherian et al. (NeurIPS 2024): Conformal prediction for natural language generation.
- Limitations: exchangeability assumption weakens under sequential retrieval; per-domain calibration needed.

**The measurement-to-action gap is the central problem.**
- RiskEval (Wang et al., 2026): Frontier models show "utility collapse" -- verbal confidence is decorrelated from strategic action. Even when told extreme penalties for wrong answers, models rarely abstain.
- This is the strongest evidence that abstention is a control-policy problem, not a calibration problem.

**Hidden-state signals are informative but underused.**
- Slobodkin et al. (ACL 2024): Internal representations encode answerability before generation.
- Kumaran et al. (2026): Calibration signals and verbalized confidence are encoded in orthogonal directions.
- Miao & Ungar (2026): Chain-of-thought can actually mask calibration signals.
- Supports AWX's approach of extracting features from hidden states for the policy head.

### Facet 3: RAG Failures and Retrieval-Aware Abstention

**Over-searching is a real and measurable problem.**
- OverSearchQA (Xie et al., 2026): More retrieval helps answerable questions but hurts abstention on unanswerable ones. This is not an edge case -- it's systematic.
- Implication for AWX: The SEARCH action must have explicit budget and value estimation.

**Negative contexts cause calibration distortion.**
- Zhou et al. (2025): RALMs exhibit over-refusal when all retrieved docs are irrelevant, even with sufficient parametric knowledge. The model "forgets" what it knows when distracted by bad context.
- Implication: Must separate the contradiction signal from the sufficiency signal. AWX's dual retriever (support + contradiction) is directly motivated by this.

**Context sufficiency is a separable variable.**
- Joren et al. (2024): Autoraters for "sufficient context" achieve 93% accuracy. Larger models use sufficient context well but fail to abstain when context is insufficient.
- Implication: AWX's sufficiency verifier component is well-supported.

**Factorizing knowledge sources helps.**
- CDA (Kim et al., 2024): Training-free factorization of parametric vs contextual knowledge. Abstains when neither is relevant.
- This validates AWX's no-context probe + support retriever architecture.

### Facet 4: Cost-Sensitive Decision Making

**Selective prediction theory provides the theoretical backbone.**
- Chow (1970): Original reject option theory.
- El-Yaniv & Wiener (2010): Risk-coverage analysis formalization.
- Risk-coverage curves and AURC are standard metrics but assume binary decisions.

**The action space is expanding beyond binary.**
- Zhang et al. (ICLR 2025): Teaching LLMs to ask clarifying questions when queries are ambiguous.
- Gul et al. (2025/2026): Modeling abstention as selective help-seeking.
- Tayebati et al. (2025), Chen et al. (2025): Conformalized multi-action policies.
- These are independent steps toward AWX's full action space, but none combine all actions.

**Multi-LLM collaboration provides strong baselines.**
- Feng et al. (ACL 2024): Cooperative and competitive probing between LLMs improves abstain accuracy by up to 19.3% over strongest single-model baseline.
- Diverse model committees work better than homogeneous ones.
- AWX's committee/judge signal is well-motivated.

**RL-based abstention training is promising but still binary.**
- GRACE (Zhao et al., 2026): Structured RL with small annotation budgets.
- FISCORE (An & Xu, 2025): Risk-coverage embedded in training objective.
- TruthRL (Wei et al., 2025): RL for truthfulness.
- SelectLLM (Mao et al., 2025): Selective prediction optimization.
- All still binary answer/abstain -- AWX extends to multi-action.

### Facet 5: Factorized Uncertainty and Modular Architectures

**Epistemic vs aleatoric decomposition is feasible.**
- Spectral methods, ensembling, and semantic clustering can separate knowledge-gap uncertainty from input-ambiguity uncertainty.
- AWX's state vector captures this via separate signals for parametric knowledge, contextual support, and query underspecification.

**Pre-generation decision-making is both feasible and advantageous.**
- Linear probes on intermediate activations predict hallucination, tool-use need, and abstention appropriateness before token generation.
- This strongly supports AWX's design of placing the controller before the decoder.

**Lightweight policy heads are proven technology.**
- RouteLLM, AutoMix, FrugalGPT, Self-REF: Small classifiers on frozen LLM representations make routing and abstention decisions at negligible cost, reducing overall cost by 50-85%.
- AWX's XGBoost/MLP policy head on a factorized feature vector follows this pattern.

**Self-consistency methods provide robust uncertainty estimation.**
- Semantic entropy framework: Multiple samples, semantic clustering, entropy measurement.
- Wang et al. (2023): Self-consistency improves over greedy decoding.
- AWX's stability module implements this approach.

---

## Identified Gaps and Opportunities

### Gap 1: No Multi-Action Framework
All existing work uses binary answer/abstain. No published system operates over {ANSWER, QUALIFY, CLARIFY, CHALLENGE_PREMISE, SEARCH, ABSTAIN} with an explicit utility function. This is AWX's primary contribution.

### Gap 2: No Factorized-State-to-Policy Pipeline
Individual components exist (type classification, knowledge probing, sufficiency verification, stability measurement) but have never been composed into a single factorized state vector feeding a learned policy. AWX's pipeline is novel.

### Gap 3: The Measurement-to-Action Gap
Multiple papers document that models can measure uncertainty without acting on it. No existing system explicitly addresses this gap with a separate decision layer.

### Gap 4: No Joint Evaluation of Richer Actions
AbstentionBench and RefusalBench evaluate binary abstention. No benchmark evaluates the quality of clarifying questions, premise challenges, or qualified answers alongside abstention. AWX's evaluation framework (expected utility over the full action matrix) fills this gap.

### Gap 5: Retrieval-Aware Abstention Policy
Over-searching and negative-context effects are documented separately, but no system learns a policy that jointly optimizes when to search, when to abstain, and when to answer based on retrieval state.

---

## Complete References

### Core Papers

```bibtex
@article{kirichenko2025abstentionbench,
  title={AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions},
  author={Kirichenko, Polina and others},
  journal={arXiv preprint arXiv:2506.09038},
  year={2025}
}

@inproceedings{muhamed2025refusalbench,
  title={RefusalBench: Generative Evaluation of Selective Refusal in Grounded Language Models},
  author={Muhamed, Aashiq and others},
  booktitle={OpenReview},
  year={2025}
}

@article{wang2026riskeval,
  title={Are LLM Decisions Faithful to Verbal Confidence?},
  author={Wang, others},
  journal={arXiv preprint arXiv:2601.07767},
  year={2026}
}

@article{kuhn2024semantic,
  title={Detecting hallucinations in large language models using semantic entropy},
  author={Kuhn, Lorenz and Gal, Yarin and Farquhar, Sebastian},
  journal={Nature},
  volume={586},
  year={2024}
}

@article{xie2026oversearching,
  title={Over-Searching in Search-Augmented Large Language Models},
  author={Xie, others},
  journal={arXiv preprint arXiv:2601.05503},
  year={2026}
}

@inproceedings{feng2024dont,
  title={Don't Hallucinate, Abstain: Identifying LLM Knowledge Gaps via Multi-LLM Collaboration},
  author={Feng, Shangbin and others},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2024}
}

@inproceedings{zhang2024rtuning,
  title={R-Tuning: Instructing Large Language Models to Say `I Don't Know'},
  author={Zhang, Hanning and others},
  booktitle={Proceedings of NAACL},
  year={2024}
}

@article{cherian2024conformal,
  title={Mitigating LLM Hallucinations via Conformal Abstention},
  author={Cherian, others},
  journal={arXiv preprint arXiv:2405.01563},
  year={2024}
}
```

### Uncertainty Quantification

```bibtex
@inproceedings{kuhn2023semantic,
  title={Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation},
  author={Kuhn, Lorenz and Gal, Yarin and Farquhar, Sebastian},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2023},
  note={Oral Presentation}
}

@inproceedings{quach2024conformal,
  title={Conformal Language Modeling},
  author={Quach, Victor and others},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024}
}

@inproceedings{slobodkin2024probing,
  title={Probing Hallucination from Hidden States},
  author={Slobodkin, Aviv and others},
  booktitle={Proceedings of the 62nd Annual Meeting of the ACL},
  year={2024}
}

@article{kadavath2022language,
  title={Language Models (Mostly) Know What They Know},
  author={Kadavath, Saurav and others},
  journal={arXiv preprint arXiv:2207.05221},
  year={2022}
}

@article{mei2025reasoning,
  title={Reasoning Model Confidence Calibration},
  author={Mei, others},
  journal={arXiv preprint},
  year={2025}
}
```

### RAG and Retrieval

```bibtex
@article{zhou2025ralm,
  title={Do Retrieval Augmented Language Models Know When They Don't Know?},
  author={Zhou, others},
  journal={arXiv preprint arXiv:2509.01476},
  year={2025}
}

@article{joren2024sufficient,
  title={Sufficient Context: A New Lens on Retrieval Augmented Generation Systems},
  author={Joren, others},
  year={2024}
}

@article{kim2024cda,
  title={Contrastive Decoding with Abstention},
  author={Kim, others},
  year={2024}
}
```

### Cost-Sensitive and Multi-Action

```bibtex
@article{wen2024survey,
  title={Know Your Limits: A Survey of Abstention in Large Language Models},
  author={Wen, others},
  journal={Transactions of the ACL (TACL)},
  year={2024}
}

@article{zhao2026grace,
  title={GRACE: Structured RL for Abstention},
  author={Zhao, others},
  year={2026}
}

@inproceedings{zhang2025clarification,
  title={Teaching LLMs to Ask Clarifying Questions},
  author={Zhang, others},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}

@article{rottger2024xstest,
  title={XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models},
  author={R{\"o}ttger, Paul and others},
  year={2024}
}
```

### Modular Architectures

```bibtex
@article{routellm2024,
  title={RouteLLM: Learning to Route LLMs with Preference Data},
  author={various},
  year={2024}
}

@article{chen2023frugalgpt,
  title={FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance},
  author={Chen, Lingjiao and Zaharia, Matei and Zou, James},
  journal={arXiv preprint arXiv:2305.05176},
  year={2023}
}

@article{wang2023selfconsistency,
  title={Self-Consistency Improves Chain of Thought Reasoning in Language Models},
  author={Wang, Xuezhi and others},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2023}
}
```
