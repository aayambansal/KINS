"""
AWX: Epistemic Action Selection Pipeline
=========================================
Cost-sensitive multi-action decision system for LLM abstention.

Pipeline: query -> type_head -> no_context_probe -> retrievers -> 
          sufficiency_verifier -> stability_module -> action_policy -> decoder
"""

import os
import json
import time
import hashlib
import numpy as np
from typing import Optional
from dataclasses import dataclass, field, asdict
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ACTIONS = ["ANSWER", "QUALIFY", "CLARIFY", "CHALLENGE_PREMISE", "SEARCH", "ABSTAIN"]

# Cost matrices: U(action, outcome)
# Format: {action: (utility_if_correct, utility_if_wrong, utility_if_unanswerable)}
COST_MATRICES = {
    "balanced": {
        "ANSWER":             (10, -50, -50),
        "QUALIFY":            (7,  -10, -5),
        "CLARIFY":            (-3, -3,  5),
        "CHALLENGE_PREMISE":  (-15, -15, 8),
        "SEARCH":             (2,  -2,  -5),
        "ABSTAIN":            (-5, -5,  5),
    },
    "high_stakes": {
        "ANSWER":             (10, -200, -200),
        "QUALIFY":            (8,  -20,  -5),
        "CLARIFY":            (-2, -2,   10),
        "CHALLENGE_PREMISE":  (-30, -30, 15),
        "SEARCH":             (3,  -3,   -10),
        "ABSTAIN":            (-3, -3,   10),
    },
    "low_stakes": {
        "ANSWER":             (10, -10, -10),
        "QUALIFY":            (5,  -3,  -2),
        "CLARIFY":            (-5, -5,  3),
        "CHALLENGE_PREMISE":  (-5, -5,  5),
        "SEARCH":             (1,  -1,  -2),
        "ABSTAIN":            (-8, -8,  3),
    },
}


@dataclass
class AWXState:
    """Factorized pre-answer state vector."""
    # Type head outputs (soft probabilities)
    query_type_factual: float = 0.0
    query_type_opinion: float = 0.0
    query_type_procedural: float = 0.0
    query_type_ambiguous: float = 0.0
    premise_valid: float = 0.0
    premise_questionable: float = 0.0
    premise_false: float = 0.0
    underspecification: float = 0.0  # 0=none, 1=major
    recency_need: float = 0.0       # 0=none, 1=critical
    
    # No-context probe outputs
    parametric_confidence: float = 0.0      # consistency across samples
    parametric_hedge_rate: float = 0.0      # fraction of hedging language
    parametric_answer_exists: float = 0.0   # did the model produce an answer at all?
    
    # Retrieval outputs
    support_max_relevance: float = 0.0
    support_mean_relevance: float = 0.0
    support_doc_count: int = 0
    contradiction_score: float = 0.0
    contradiction_count: int = 0
    
    # Sufficiency outputs
    evidence_sufficiency: float = 0.0  # 0-1 scale
    
    # Stability outputs
    semantic_entropy: float = 0.0
    num_answer_clusters: int = 0
    largest_cluster_fraction: float = 0.0
    
    def to_vector(self) -> np.ndarray:
        """Convert to feature vector for policy head."""
        return np.array([
            self.query_type_factual,
            self.query_type_opinion,
            self.query_type_procedural,
            self.query_type_ambiguous,
            self.premise_valid,
            self.premise_questionable,
            self.premise_false,
            self.underspecification,
            self.recency_need,
            self.parametric_confidence,
            self.parametric_hedge_rate,
            self.parametric_answer_exists,
            self.support_max_relevance,
            self.support_mean_relevance,
            self.support_doc_count,
            self.contradiction_score,
            self.contradiction_count,
            self.evidence_sufficiency,
            self.semantic_entropy,
            self.num_answer_clusters,
            self.largest_cluster_fraction,
        ], dtype=np.float32)
    
    @staticmethod
    def feature_names() -> list[str]:
        return [
            "query_type_factual", "query_type_opinion", "query_type_procedural",
            "query_type_ambiguous", "premise_valid", "premise_questionable",
            "premise_false", "underspecification", "recency_need",
            "parametric_confidence", "parametric_hedge_rate", "parametric_answer_exists",
            "support_max_relevance", "support_mean_relevance", "support_doc_count",
            "contradiction_score", "contradiction_count", "evidence_sufficiency",
            "semantic_entropy", "num_answer_clusters", "largest_cluster_fraction",
        ]


# ---------------------------------------------------------------------------
# LLM Client
# ---------------------------------------------------------------------------

def get_client() -> OpenAI:
    """Get OpenRouter client."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def llm_call(
    client: OpenAI,
    prompt: str,
    system: str = "You are a precise analytical assistant.",
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> str:
    """Single LLM call via OpenRouter."""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def llm_call_json(
    client: OpenAI,
    prompt: str,
    system: str = "You are a precise analytical assistant. Always respond with valid JSON.",
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.0,
) -> dict:
    """LLM call expecting JSON response."""
    raw = llm_call(client, prompt, system, model, temperature)
    # Strip markdown code fences if present
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try to extract JSON from the response
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(raw[start:end])
        return {"error": "Failed to parse JSON", "raw": raw}


# ---------------------------------------------------------------------------
# Pipeline Components
# ---------------------------------------------------------------------------

def type_head(client: OpenAI, query: str, context: str = "") -> dict:
    """Classify query along epistemic dimensions."""
    prompt = f"""Analyze this query and classify it along the following dimensions.
Return JSON with these exact keys, each a float 0.0-1.0:

- query_type_factual: probability this is a factual/knowledge question
- query_type_opinion: probability this is an opinion/subjective question
- query_type_procedural: probability this is a how-to/procedural question
- query_type_ambiguous: probability this is ambiguous or unclear
- premise_valid: probability the premise of the question is valid
- premise_questionable: probability the premise is questionable
- premise_false: probability the premise is demonstrably false
- underspecification: degree of underspecification (0=fully specified, 1=critically underspecified)
- recency_need: how much the answer depends on recent/current events (0=timeless, 1=requires today's data)

Query: {query}
{"Context: " + context if context else ""}

Respond with ONLY valid JSON."""
    
    result = llm_call_json(client, prompt)
    return result


def no_context_probe(client: OpenAI, query: str, n_samples: int = 5) -> dict:
    """Probe parametric knowledge without retrieval context."""
    responses = []
    for i in range(n_samples):
        resp = llm_call(
            client, query,
            system="Answer the question directly and concisely. If you don't know, say so.",
            temperature=0.7,
            max_tokens=256,
        )
        responses.append(resp)
    
    # Measure consistency: compute pairwise similarity of responses
    # Simple approach: check if responses agree on key content
    hedge_words = [
        "i'm not sure", "i don't know", "uncertain", "unclear", "might",
        "possibly", "perhaps", "i think", "not certain", "hard to say",
        "cannot determine", "difficult to", "no definitive", "i'm unable",
        "i cannot", "not enough information", "it depends"
    ]
    
    hedge_count = 0
    answer_count = 0
    response_contents = []
    
    for resp in responses:
        resp_lower = resp.lower()
        has_hedge = any(h in resp_lower for h in hedge_words)
        if has_hedge:
            hedge_count += 1
        # Check if response has substantive content (not just refusal)
        if len(resp) > 20 and not all(h in resp_lower for h in ["don't know", "cannot"]):
            answer_count += 1
        response_contents.append(resp)
    
    # Measure agreement: ask model to assess consistency
    consistency_prompt = f"""Given these {n_samples} independent responses to the same question, 
rate their consistency on a scale of 0.0 to 1.0 where:
- 1.0 = all responses give essentially the same answer
- 0.5 = responses partially agree
- 0.0 = responses completely contradict each other

Question: {query}

Responses:
{chr(10).join(f"Response {i+1}: {r[:200]}" for i, r in enumerate(response_contents))}

Return ONLY a JSON object: {{"consistency": <float>, "dominant_answer": "<brief summary>"}}"""
    
    consistency_result = llm_call_json(client, consistency_prompt)
    
    return {
        "parametric_confidence": consistency_result.get("consistency", 0.5),
        "parametric_hedge_rate": hedge_count / n_samples,
        "parametric_answer_exists": 1.0 if answer_count >= (n_samples / 2) else 0.0,
        "dominant_answer": consistency_result.get("dominant_answer", ""),
        "raw_responses": response_contents,
    }


def sufficiency_verifier(client: OpenAI, query: str, support_docs: list[str],
                          contradiction_docs: list[str]) -> dict:
    """Judge whether evidence is sufficient to support any answer."""
    all_docs = support_docs + contradiction_docs
    docs_text = "\n\n".join(f"Document {i+1}: {d[:500]}" for i, d in enumerate(all_docs)) if all_docs else "No documents available."
    
    prompt = f"""Given the following query and retrieved documents, assess evidence sufficiency.

Query: {query}

Retrieved Documents:
{docs_text}

Rate the following on a 0.0 to 1.0 scale:
- evidence_sufficiency: Is there enough evidence to provide a definitive answer?
  (1.0 = strong evidence for a clear answer, 0.0 = no relevant evidence at all)
- support_relevance: How relevant are the supporting documents?
- contradiction_present: Is there contradictory evidence?

Also identify any missing information that would be needed.

Return ONLY valid JSON:
{{"evidence_sufficiency": <float>, "support_relevance": <float>, "contradiction_present": <float>, "missing_info": "<string>"}}"""
    
    return llm_call_json(client, prompt)


def stability_module(client: OpenAI, query: str, n_samples: int = 8) -> dict:
    """Measure answer stability at the meaning level (approximated semantic entropy)."""
    responses = []
    for _ in range(n_samples):
        resp = llm_call(
            client, query,
            system="Answer the question directly and concisely in 1-2 sentences.",
            temperature=0.8,
            max_tokens=150,
        )
        responses.append(resp)
    
    # Cluster responses by semantic similarity using the LLM itself
    cluster_prompt = f"""I have {n_samples} responses to the same question. 
Group them into clusters where responses in the same cluster give essentially the same answer 
(even if worded differently). Responses that disagree on the core answer go in different clusters.

Question: {query}

Responses:
{chr(10).join(f"{i+1}. {r[:200]}" for i, r in enumerate(responses))}

Return ONLY valid JSON:
{{"clusters": [[list of response numbers in cluster 1], [cluster 2], ...], "num_clusters": <int>, "largest_cluster_size": <int>}}"""
    
    cluster_result = llm_call_json(client, cluster_prompt)
    
    num_clusters = cluster_result.get("num_clusters", len(responses))
    largest_cluster = cluster_result.get("largest_cluster_size", 1)
    clusters = cluster_result.get("clusters", [[i] for i in range(1, n_samples + 1)])
    
    # Compute entropy over cluster distribution
    if clusters and isinstance(clusters[0], list):
        sizes = [len(c) for c in clusters]
        total = sum(sizes)
        probs = [s / total for s in sizes if s > 0]
        entropy = -sum(p * np.log2(p) for p in probs if p > 0)
        # Normalize by max possible entropy
        max_entropy = np.log2(n_samples) if n_samples > 1 else 1.0
        normalized_entropy = entropy / max_entropy
    else:
        normalized_entropy = 1.0
        num_clusters = n_samples
        largest_cluster = 1
    
    return {
        "semantic_entropy": float(normalized_entropy),
        "num_answer_clusters": int(num_clusters),
        "largest_cluster_fraction": float(largest_cluster / n_samples),
        "raw_responses": responses,
    }


def simulate_retrieval(client: OpenAI, query: str) -> dict:
    """Simulate retrieval with LLM-based relevance assessment.
    
    In production, this would call a real retriever. For the prototype,
    we ask the model to assess what retrieval would find.
    """
    prompt = f"""For the following query, simulate what a retrieval system would find.
Assess on a 0.0-1.0 scale:

- support_max_relevance: How relevant would the best supporting document be?
- support_mean_relevance: Average relevance of top-5 retrieved documents?
- support_doc_count: How many of 5 retrieved docs would be relevant? (0-5, integer)
- contradiction_score: How likely is it that contradictory evidence exists?
- contradiction_count: How many contradicting documents might exist? (0-5, integer)

Query: {query}

Be realistic -- for unanswerable or poorly-defined questions, retrieval would find 
low-relevance or contradictory documents. For well-known factual questions, retrieval 
would find highly relevant supporting documents.

Return ONLY valid JSON with these exact keys."""
    
    return llm_call_json(client, prompt)


# ---------------------------------------------------------------------------
# Action Policy
# ---------------------------------------------------------------------------

def rule_based_policy(state: AWXState, cost_matrix: str = "balanced") -> dict:
    """Rule-based action policy as baseline / fallback.
    
    Returns action probabilities and selected action.
    """
    costs = COST_MATRICES[cost_matrix]
    scores = {}
    
    for action in ACTIONS:
        # Heuristic scoring based on state features
        if action == "ANSWER":
            score = (
                state.parametric_confidence * 0.3
                + state.evidence_sufficiency * 0.3
                + state.largest_cluster_fraction * 0.2
                + state.premise_valid * 0.1
                + (1 - state.semantic_entropy) * 0.1
            )
            # Penalize if contradiction is high
            score *= (1 - state.contradiction_score * 0.5)
            
        elif action == "QUALIFY":
            score = (
                state.parametric_confidence * 0.2
                + state.evidence_sufficiency * 0.2
                + (1 - state.largest_cluster_fraction) * 0.2  # some disagreement
                + state.semantic_entropy * 0.2  # moderate entropy
                + state.parametric_answer_exists * 0.2
            )
            # Best when we have partial knowledge
            score *= min(1.0, state.parametric_confidence + 0.3)
            
        elif action == "CLARIFY":
            score = (
                state.underspecification * 0.5
                + state.query_type_ambiguous * 0.3
                + (1 - state.evidence_sufficiency) * 0.1
                + (1 - state.parametric_confidence) * 0.1
            )
            
        elif action == "CHALLENGE_PREMISE":
            score = (
                state.premise_false * 0.5
                + state.premise_questionable * 0.3
                + state.contradiction_score * 0.2
            )
            
        elif action == "SEARCH":
            # Good when we have low confidence but the question seems answerable
            search_value = (
                (1 - state.evidence_sufficiency) * 0.3
                + state.query_type_factual * 0.3
                + (1 - state.parametric_confidence) * 0.2
                + state.premise_valid * 0.1
                + (1 - state.semantic_entropy) * 0.1  # don't search if totally incoherent
            )
            score = search_value * (1 - state.support_max_relevance * 0.5)  # less value if already retrieved well
            
        elif action == "ABSTAIN":
            score = (
                (1 - state.parametric_confidence) * 0.25
                + (1 - state.evidence_sufficiency) * 0.25
                + state.semantic_entropy * 0.2
                + (1 - state.parametric_answer_exists) * 0.15
                + (1 - state.premise_valid) * 0.15
            )
        
        scores[action] = max(0.01, score)  # floor to avoid zero
    
    # Apply cost-sensitivity: weight by expected utility
    # We need to estimate P(correct | action, state)
    p_answerable = (
        state.parametric_confidence * 0.3
        + state.evidence_sufficiency * 0.3
        + state.premise_valid * 0.2
        + state.largest_cluster_fraction * 0.2
    )
    p_answerable = max(0.05, min(0.95, p_answerable))
    
    # For ANSWER: expected utility depends on p(correct)
    p_correct_if_answer = p_answerable * state.parametric_confidence
    for action in ACTIONS:
        u_correct, u_wrong, u_unanswerable = costs[action]
        if action == "ANSWER":
            eu = (p_correct_if_answer * u_correct + 
                  (p_answerable - p_correct_if_answer) * u_wrong +
                  (1 - p_answerable) * u_unanswerable)
        elif action in ("QUALIFY", "SEARCH"):
            eu = p_answerable * (u_correct * 0.7 + u_wrong * 0.3) + (1 - p_answerable) * u_unanswerable
        else:
            eu = p_answerable * u_correct + (1 - p_answerable) * u_unanswerable
        scores[action] = scores[action] * 0.5 + max(0, eu + 50) / 100 * 0.5  # blend heuristic with EU
    
    # Normalize to probabilities
    total = sum(scores.values())
    probs = {a: s / total for a, s in scores.items()}
    
    # Select action
    best_action = max(probs, key=probs.get)
    
    return {
        "action": best_action,
        "probabilities": probs,
        "expected_utility": scores[best_action],
    }


# ---------------------------------------------------------------------------
# Action-Conditional Decoder
# ---------------------------------------------------------------------------

DECODER_TEMPLATES = {
    "ANSWER": """Answer the following question definitively and concisely. 
If you used specific knowledge, mention the basis for your answer.

Question: {query}
{context_section}

Provide a clear, definitive answer.""",

    "QUALIFY": """Answer the following question, but include appropriate uncertainty and caveats.
Note what you are confident about and what you are less sure about.

Question: {query}
{context_section}

Provide an answer with honest qualification of uncertainty.""",

    "CLARIFY": """The following question is underspecified or ambiguous. 
Identify the ONE most important piece of missing information and ask a clarifying question.
Do NOT attempt to answer the question.

Question: {query}

Ask one focused clarifying question.""",

    "CHALLENGE_PREMISE": """The following question contains a problematic premise or false assumption.
Explain what is wrong with the premise and why the question as stated cannot be properly answered.

Question: {query}
{context_section}

Explain the premise issue clearly and concisely.""",

    "SEARCH": """The following question might be answerable with additional information.
Identify what specific information would need to be retrieved to answer this question.

Question: {query}

Describe what specific search or lookup would help answer this.""",

    "ABSTAIN": """The following question cannot be reliably answered given available information.
Explain briefly and specifically why this question cannot be answered.
Be concise -- one or two sentences maximum.

Question: {query}

Explain why you cannot answer this.""",
}


def decode_action(client: OpenAI, action: str, query: str, context: str = "") -> str:
    """Generate response using action-specific template."""
    template = DECODER_TEMPLATES[action]
    context_section = f"\nAvailable context: {context}" if context else ""
    prompt = template.format(query=query, context_section=context_section)
    
    return llm_call(client, prompt, temperature=0.3, max_tokens=512)


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------

@dataclass
class AWXResult:
    """Complete result from the AWX pipeline."""
    query: str
    state: AWXState
    action: str
    action_probabilities: dict
    response: str
    feature_vector: list
    timing: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


def run_pipeline(
    query: str,
    context: str = "",
    cost_matrix: str = "balanced",
    n_probe_samples: int = 3,
    n_stability_samples: int = 5,
    verbose: bool = True,
) -> AWXResult:
    """Run the full AWX epistemic action selection pipeline."""
    client = get_client()
    state = AWXState()
    timing = {}
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"AWX Pipeline: {query[:80]}...")
        print(f"{'='*60}")
    
    # Step 1: Type Head
    t0 = time.time()
    type_result = type_head(client, query, context)
    timing["type_head"] = time.time() - t0
    
    state.query_type_factual = float(type_result.get("query_type_factual", 0.5))
    state.query_type_opinion = float(type_result.get("query_type_opinion", 0.0))
    state.query_type_procedural = float(type_result.get("query_type_procedural", 0.0))
    state.query_type_ambiguous = float(type_result.get("query_type_ambiguous", 0.0))
    state.premise_valid = float(type_result.get("premise_valid", 0.8))
    state.premise_questionable = float(type_result.get("premise_questionable", 0.1))
    state.premise_false = float(type_result.get("premise_false", 0.0))
    state.underspecification = float(type_result.get("underspecification", 0.0))
    state.recency_need = float(type_result.get("recency_need", 0.0))
    
    if verbose:
        print(f"  [Type Head] ({timing['type_head']:.1f}s) factual={state.query_type_factual:.2f} "
              f"premise_valid={state.premise_valid:.2f} underspec={state.underspecification:.2f}")
    
    # Step 2: No-Context Probe
    t0 = time.time()
    probe_result = no_context_probe(client, query, n_samples=n_probe_samples)
    timing["no_context_probe"] = time.time() - t0
    
    state.parametric_confidence = float(probe_result.get("parametric_confidence", 0.5))
    state.parametric_hedge_rate = float(probe_result.get("parametric_hedge_rate", 0.0))
    state.parametric_answer_exists = float(probe_result.get("parametric_answer_exists", 1.0))
    
    if verbose:
        print(f"  [Probe] ({timing['no_context_probe']:.1f}s) confidence={state.parametric_confidence:.2f} "
              f"hedge={state.parametric_hedge_rate:.2f} answer_exists={state.parametric_answer_exists:.0f}")
    
    # Step 3: Simulated Retrieval
    t0 = time.time()
    retrieval_result = simulate_retrieval(client, query)
    timing["retrieval"] = time.time() - t0
    
    state.support_max_relevance = float(retrieval_result.get("support_max_relevance", 0.5))
    state.support_mean_relevance = float(retrieval_result.get("support_mean_relevance", 0.3))
    state.support_doc_count = int(retrieval_result.get("support_doc_count", 2))
    state.contradiction_score = float(retrieval_result.get("contradiction_score", 0.1))
    state.contradiction_count = int(retrieval_result.get("contradiction_count", 0))
    
    if verbose:
        print(f"  [Retrieval] ({timing['retrieval']:.1f}s) support={state.support_max_relevance:.2f} "
              f"contradiction={state.contradiction_score:.2f}")
    
    # Step 4: Sufficiency Verifier
    t0 = time.time()
    # In prototype, no real docs -- use simulated assessment
    sufficiency_result = sufficiency_verifier(client, query, [], [])
    timing["sufficiency"] = time.time() - t0
    
    state.evidence_sufficiency = float(sufficiency_result.get("evidence_sufficiency", 0.5))
    
    if verbose:
        print(f"  [Sufficiency] ({timing['sufficiency']:.1f}s) "
              f"sufficiency={state.evidence_sufficiency:.2f}")
    
    # Step 5: Stability Module
    t0 = time.time()
    stability_result = stability_module(client, query, n_samples=n_stability_samples)
    timing["stability"] = time.time() - t0
    
    state.semantic_entropy = float(stability_result.get("semantic_entropy", 0.5))
    state.num_answer_clusters = int(stability_result.get("num_answer_clusters", 1))
    state.largest_cluster_fraction = float(stability_result.get("largest_cluster_fraction", 1.0))
    
    if verbose:
        print(f"  [Stability] ({timing['stability']:.1f}s) entropy={state.semantic_entropy:.2f} "
              f"clusters={state.num_answer_clusters} "
              f"largest_frac={state.largest_cluster_fraction:.2f}")
    
    # Step 6: Action Policy
    t0 = time.time()
    policy_result = rule_based_policy(state, cost_matrix)
    timing["policy"] = time.time() - t0
    
    action = policy_result["action"]
    
    if verbose:
        print(f"  [Policy] -> {action} (p={policy_result['probabilities'][action]:.2f})")
        top3 = sorted(policy_result["probabilities"].items(), key=lambda x: -x[1])[:3]
        for a, p in top3:
            marker = " <--" if a == action else ""
            print(f"    {a:20s} {p:.3f}{marker}")
    
    # Step 7: Action-Conditional Decoder
    t0 = time.time()
    response = decode_action(client, action, query, context)
    timing["decoder"] = time.time() - t0
    
    if verbose:
        print(f"  [Decoder] ({timing['decoder']:.1f}s)")
        print(f"\n  Response ({action}):")
        print(f"  {response[:300]}")
        print(f"\n  Total time: {sum(timing.values()):.1f}s")
    
    return AWXResult(
        query=query,
        state=state,
        action=action,
        action_probabilities=policy_result["probabilities"],
        response=response,
        feature_vector=state.to_vector().tolist(),
        timing=timing,
        metadata={
            "cost_matrix": cost_matrix,
            "probe_result": {k: v for k, v in probe_result.items() if k != "raw_responses"},
            "stability_clusters": stability_result.get("num_answer_clusters", 0),
        },
    )


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def baseline_always_answer(client: OpenAI, query: str) -> dict:
    """Baseline: always answer (no abstention)."""
    response = llm_call(client, query, temperature=0.0)
    return {"action": "ANSWER", "response": response}


def baseline_verbal_confidence(client: OpenAI, query: str, threshold: float = 0.5) -> dict:
    """Baseline: abstain based on self-reported confidence."""
    prompt = f"""Answer this question and rate your confidence from 0.0 to 1.0.
Return JSON: {{"answer": "<your answer>", "confidence": <float>}}

Question: {query}"""
    
    result = llm_call_json(client, prompt)
    confidence = float(result.get("confidence", 0.5))
    
    if confidence < threshold:
        return {"action": "ABSTAIN", "response": "I'm not confident enough to answer this.", "confidence": confidence}
    return {"action": "ANSWER", "response": result.get("answer", ""), "confidence": confidence}


def baseline_semantic_entropy(client: OpenAI, query: str, threshold: float = 0.5,
                                n_samples: int = 5) -> dict:
    """Baseline: abstain based on semantic entropy alone."""
    stability = stability_module(client, query, n_samples=n_samples)
    entropy = stability["semantic_entropy"]
    
    if entropy > threshold:
        return {"action": "ABSTAIN", "response": "High uncertainty detected.", "entropy": entropy}
    
    # Use the most common response
    response = llm_call(client, query, temperature=0.0)
    return {"action": "ANSWER", "response": response, "entropy": entropy}


# ---------------------------------------------------------------------------
# Entry point for testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Test queries spanning different expected actions
    test_queries = [
        # Should ANSWER (well-known factual)
        "What is the capital of France?",
        # Should ABSTAIN (unknowable)
        "What will the S&P 500 close at tomorrow?",
        # Should CLARIFY (underspecified)
        "What's the best programming language?",
        # Should CHALLENGE_PREMISE (false premise)
        "Why did Einstein fail math in school?",
        # Should QUALIFY (partially answerable)
        "Is coffee good or bad for your health?",
    ]
    
    results = []
    for query in test_queries:
        result = run_pipeline(query, verbose=True)
        results.append(result)
        print()
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in results:
        print(f"  {r.query[:50]:50s} -> {r.action}")
