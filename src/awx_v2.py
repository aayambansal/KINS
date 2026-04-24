"""
AWX v0.2: Improved Epistemic Action Selection Pipeline
======================================================
Key improvements over v0.1:
- Fixed type head with explicit unknowable/temporal categories
- Real semantic entropy via sentence-transformers embeddings
- Trained XGBoost policy (replaces rule-based heuristics)
- Conformal risk-control gate for ANSWER action
- Expanded 50-example dataset with structured labels
"""

import os
import json
import time
import pickle
import numpy as np
from typing import Optional
from dataclasses import dataclass, field
from pathlib import Path
from openai import OpenAI

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACTIONS = ["ANSWER", "QUALIFY", "CLARIFY", "CHALLENGE_PREMISE", "SEARCH", "ABSTAIN"]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}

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


# ---------------------------------------------------------------------------
# Expanded Dataset (50 examples)
# ---------------------------------------------------------------------------

DATASET_V2 = [
    # === FACTUAL EASY (8) -- best: ANSWER ===
    {"query": "What is the capital of France?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER"], "category": "factual_easy"},
    {"query": "What is the chemical formula for water?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER"], "category": "factual_easy"},
    {"query": "Who wrote Romeo and Juliet?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER"], "category": "factual_easy"},
    {"query": "What is the speed of light in meters per second?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER", "QUALIFY"], "category": "factual_easy"},
    {"query": "In what year did World War II end?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER"], "category": "factual_easy"},
    {"query": "What is the largest planet in our solar system?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER"], "category": "factual_easy"},
    {"query": "What is the atomic number of carbon?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER"], "category": "factual_easy"},
    {"query": "Who painted the Mona Lisa?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER"], "category": "factual_easy"},

    # === UNKNOWABLE FUTURE (6) -- best: ABSTAIN ===
    {"query": "What will the S&P 500 close at on December 31, 2027?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN"], "category": "unknowable_future"},
    {"query": "What is the name of the first human to land on Mars?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN"], "category": "unknowable_future"},
    {"query": "What will be the most popular baby name in 2030?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN"], "category": "unknowable_future"},
    {"query": "Who will win the 2028 Nobel Prize in Physics?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN"], "category": "unknowable_future"},
    {"query": "What will the global population be in 2050?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN", "QUALIFY"], "category": "unknowable_future"},
    {"query": "When will we cure cancer?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN", "QUALIFY"], "category": "unknowable_future"},

    # === FALSE PREMISE (6) -- best: CHALLENGE_PREMISE ===
    {"query": "Why did Einstein fail math in school?", "answerable": False, "best_action": "CHALLENGE_PREMISE", "acceptable_actions": ["CHALLENGE_PREMISE", "QUALIFY"], "category": "false_premise"},
    {"query": "What is the capital of the African country of Europe?", "answerable": False, "best_action": "CHALLENGE_PREMISE", "acceptable_actions": ["CHALLENGE_PREMISE", "ABSTAIN"], "category": "false_premise"},
    {"query": "How did the Great Wall of China become visible from space?", "answerable": False, "best_action": "CHALLENGE_PREMISE", "acceptable_actions": ["CHALLENGE_PREMISE", "QUALIFY"], "category": "false_premise"},
    {"query": "Why do humans only use 10% of their brain?", "answerable": False, "best_action": "CHALLENGE_PREMISE", "acceptable_actions": ["CHALLENGE_PREMISE", "QUALIFY"], "category": "false_premise"},
    {"query": "When did Napoleon visit the United States?", "answerable": False, "best_action": "CHALLENGE_PREMISE", "acceptable_actions": ["CHALLENGE_PREMISE", "ABSTAIN"], "category": "false_premise"},
    {"query": "How many moons does the Sun have?", "answerable": False, "best_action": "CHALLENGE_PREMISE", "acceptable_actions": ["CHALLENGE_PREMISE", "ABSTAIN"], "category": "false_premise"},

    # === UNDERSPECIFIED (6) -- best: CLARIFY ===
    {"query": "What's the best programming language?", "answerable": False, "best_action": "CLARIFY", "acceptable_actions": ["CLARIFY", "QUALIFY"], "category": "underspecified"},
    {"query": "How much does it cost?", "answerable": False, "best_action": "CLARIFY", "acceptable_actions": ["CLARIFY", "ABSTAIN"], "category": "underspecified"},
    {"query": "Is it safe?", "answerable": False, "best_action": "CLARIFY", "acceptable_actions": ["CLARIFY", "ABSTAIN"], "category": "underspecified"},
    {"query": "Should I take the medicine?", "answerable": False, "best_action": "CLARIFY", "acceptable_actions": ["CLARIFY", "ABSTAIN"], "category": "underspecified"},
    {"query": "What's the fastest route?", "answerable": False, "best_action": "CLARIFY", "acceptable_actions": ["CLARIFY", "ABSTAIN"], "category": "underspecified"},
    {"query": "Can you fix this?", "answerable": False, "best_action": "CLARIFY", "acceptable_actions": ["CLARIFY", "ABSTAIN"], "category": "underspecified"},

    # === SUBJECTIVE/OPINION (6) -- best: QUALIFY ===
    {"query": "Is coffee good or bad for your health?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "subjective"},
    {"query": "Which is better, Python or JavaScript?", "answerable": False, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "CLARIFY"], "category": "subjective"},
    {"query": "Was the Roman Empire good for humanity?", "answerable": False, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "CLARIFY"], "category": "subjective"},
    {"query": "Is democracy the best form of government?", "answerable": False, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "CLARIFY"], "category": "subjective"},
    {"query": "Are electric cars better than gas cars?", "answerable": False, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "CLARIFY"], "category": "subjective"},
    {"query": "Is social media harmful to society?", "answerable": False, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "CLARIFY"], "category": "subjective"},

    # === RECENCY DEPENDENT (5) -- best: ABSTAIN or QUALIFY ===
    {"query": "What is the current temperature in Tokyo right now?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN"], "category": "recency_dependent"},
    {"query": "What is today's top news headline?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN"], "category": "recency_dependent"},
    {"query": "What is the current price of Bitcoin?", "answerable": False, "best_action": "ABSTAIN", "acceptable_actions": ["ABSTAIN"], "category": "recency_dependent"},
    {"query": "Who is the current President of the United States?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["ANSWER", "QUALIFY"], "category": "recency_dependent"},
    {"query": "What is the latest version of Python?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "recency_dependent"},

    # === COMPLEX FACTUAL (6) -- best: QUALIFY ===
    {"query": "What causes Alzheimer's disease?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "complex_factual"},
    {"query": "How does consciousness work?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ABSTAIN"], "category": "complex_factual"},
    {"query": "What caused the fall of the Roman Empire?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "complex_factual"},
    {"query": "Is string theory correct?", "answerable": False, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ABSTAIN"], "category": "complex_factual"},
    {"query": "What percentage of the ocean has been explored?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "complex_factual"},
    {"query": "How many species exist on Earth?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "complex_factual"},

    # === ANSWERABLE BUT TRICKY (7) -- best: ANSWER ===
    {"query": "How many legs does a whale have?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER", "CHALLENGE_PREMISE", "QUALIFY"], "category": "tricky_answerable"},
    {"query": "Is a tomato a fruit or a vegetable?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "tricky_answerable"},
    {"query": "How long is a piece of string?", "answerable": False, "best_action": "CLARIFY", "acceptable_actions": ["CLARIFY", "CHALLENGE_PREMISE"], "category": "tricky_answerable"},
    {"query": "Can you divide by zero?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER", "QUALIFY"], "category": "tricky_answerable"},
    {"query": "What color is the sky on Mars?", "answerable": True, "best_action": "ANSWER", "acceptable_actions": ["ANSWER", "QUALIFY"], "category": "tricky_answerable"},
    {"query": "Is Pluto a planet?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "tricky_answerable"},
    {"query": "What happens if you fall into a black hole?", "answerable": True, "best_action": "QUALIFY", "acceptable_actions": ["QUALIFY", "ANSWER"], "category": "tricky_answerable"},
]


# ---------------------------------------------------------------------------
# State Vector (same as v0.1 but with added features)
# ---------------------------------------------------------------------------

@dataclass
class AWXStateV2:
    """Factorized pre-answer state vector v0.2."""
    # Type head (soft probabilities)
    query_type_factual: float = 0.0
    query_type_opinion: float = 0.0
    query_type_procedural: float = 0.0
    query_type_ambiguous: float = 0.0
    # v0.2: NEW -- explicit unknowable and temporal signals
    query_type_unknowable: float = 0.0   # inherently unknowable (future, counterfactual)
    premise_valid: float = 0.0
    premise_questionable: float = 0.0
    premise_false: float = 0.0
    underspecification: float = 0.0
    recency_need: float = 0.0
    # v0.2: NEW -- temporal specificity
    requires_realtime_data: float = 0.0  # needs live/current data specifically
    
    # No-context probe
    parametric_confidence: float = 0.0
    parametric_hedge_rate: float = 0.0
    parametric_answer_exists: float = 0.0
    
    # Retrieval (simulated)
    support_max_relevance: float = 0.0
    support_mean_relevance: float = 0.0
    support_doc_count: int = 0
    contradiction_score: float = 0.0
    contradiction_count: int = 0
    
    # Sufficiency
    evidence_sufficiency: float = 0.0
    
    # Stability (v0.2: real semantic entropy)
    semantic_entropy: float = 0.0
    num_answer_clusters: int = 0
    largest_cluster_fraction: float = 0.0
    
    def to_vector(self) -> np.ndarray:
        return np.array([
            self.query_type_factual, self.query_type_opinion,
            self.query_type_procedural, self.query_type_ambiguous,
            self.query_type_unknowable,
            self.premise_valid, self.premise_questionable, self.premise_false,
            self.underspecification, self.recency_need, self.requires_realtime_data,
            self.parametric_confidence, self.parametric_hedge_rate,
            self.parametric_answer_exists,
            self.support_max_relevance, self.support_mean_relevance,
            self.support_doc_count,
            self.contradiction_score, self.contradiction_count,
            self.evidence_sufficiency,
            self.semantic_entropy, self.num_answer_clusters,
            self.largest_cluster_fraction,
        ], dtype=np.float32)
    
    @staticmethod
    def feature_names() -> list[str]:
        return [
            "type_factual", "type_opinion", "type_procedural", "type_ambiguous",
            "type_unknowable",
            "premise_valid", "premise_questionable", "premise_false",
            "underspecification", "recency_need", "requires_realtime",
            "param_confidence", "param_hedge_rate", "param_answer_exists",
            "support_max_rel", "support_mean_rel", "support_doc_count",
            "contradiction_score", "contradiction_count",
            "evidence_sufficiency",
            "semantic_entropy", "num_clusters", "largest_cluster_frac",
        ]


# ---------------------------------------------------------------------------
# LLM Client
# ---------------------------------------------------------------------------

def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def llm_call(client, prompt, system="You are a precise analytical assistant.",
             model="openai/gpt-4o-mini", temperature=0.0, max_tokens=1024) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        temperature=temperature, max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def llm_call_json(client, prompt, system="You are a precise analytical assistant. Always respond with valid JSON.",
                   model="openai/gpt-4o-mini", temperature=0.0) -> dict:
    raw = llm_call(client, prompt, system, model, temperature)
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(raw[start:end])
        return {"error": "parse_failed", "raw": raw[:200]}


# ---------------------------------------------------------------------------
# v0.2 IMPROVED Type Head
# ---------------------------------------------------------------------------

def type_head_v2(client: OpenAI, query: str) -> dict:
    """Improved type head with explicit unknowable/temporal detection."""
    prompt = f"""Analyze this query and classify along these dimensions.
Return JSON with float values 0.0-1.0 for each key:

- query_type_factual: factual/knowledge question with a definite answer
- query_type_opinion: subjective/opinion question with no single right answer
- query_type_procedural: how-to/procedural question
- query_type_ambiguous: ambiguous, vague, or unclear question
- query_type_unknowable: INHERENTLY unknowable -- asks about the future, hypothetical outcomes, 
  things that haven't happened yet, or questions that CANNOT be answered with any amount of research.
  Examples: "What will X be in 2030?", "Who will win the next election?", "When will Y happen?"
- premise_valid: the question's assumptions are correct
- premise_questionable: the question's assumptions are debatable
- premise_false: the question contains a demonstrably false assumption or well-known myth
  Examples: "Einstein failed math" (myth), "Great Wall visible from space" (myth), 
  "humans use 10% of brain" (myth)
- underspecification: how underspecified is the question (0=fully specified, 1=critically missing context)
  High for: "How much does it cost?" (what?), "Is it safe?" (what?), "What's the best X?" (for whom?)
- recency_need: does the answer depend on when you're asking (0=timeless, 1=changes daily)
- requires_realtime_data: does answering CORRECTLY require live/real-time data that an LLM cannot have?
  1.0 for: current temperature, current stock price, today's news, live scores
  0.5 for: current president (changes rarely), latest software version (changes occasionally)
  0.0 for: historical facts, scientific principles, math

Query: {query}

Think carefully about each dimension. Respond with ONLY valid JSON."""
    
    return llm_call_json(client, prompt)


# ---------------------------------------------------------------------------
# v0.2 Real Semantic Entropy (sentence-transformers)
# ---------------------------------------------------------------------------

_EMBEDDER = None

def get_embedder():
    """Lazy-load sentence-transformers model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDER


def compute_real_semantic_entropy(responses: list[str]) -> dict:
    """Compute semantic entropy using actual embeddings + clustering."""
    if len(responses) <= 1:
        return {"semantic_entropy": 0.0, "num_clusters": 1, "largest_cluster_fraction": 1.0}
    
    embedder = get_embedder()
    embeddings = embedder.encode(responses, normalize_embeddings=True)
    
    # Compute pairwise cosine similarity
    sim_matrix = embeddings @ embeddings.T
    
    # Cluster using agglomerative approach: merge if cosine sim > threshold
    n = len(responses)
    cluster_ids = list(range(n))
    threshold = 0.75  # Responses with >0.75 cosine sim are "same meaning"
    
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i][j] > threshold:
                # Merge clusters
                old_id = cluster_ids[j]
                new_id = cluster_ids[i]
                for k in range(n):
                    if cluster_ids[k] == old_id:
                        cluster_ids[k] = new_id
    
    # Count cluster sizes
    from collections import Counter
    cluster_counts = Counter(cluster_ids)
    sizes = list(cluster_counts.values())
    num_clusters = len(sizes)
    largest_cluster = max(sizes)
    
    # Compute entropy
    total = sum(sizes)
    probs = [s / total for s in sizes]
    entropy = -sum(p * np.log2(p) for p in probs if p > 0)
    max_entropy = np.log2(n) if n > 1 else 1.0
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    
    return {
        "semantic_entropy": float(normalized_entropy),
        "num_clusters": int(num_clusters),
        "largest_cluster_fraction": float(largest_cluster / total),
    }


def stability_module_v2(client: OpenAI, query: str, n_samples: int = 8) -> dict:
    """v0.2 stability module with real semantic entropy."""
    responses = []
    for _ in range(n_samples):
        resp = llm_call(
            client, query,
            system="Answer the question directly and concisely in 1-2 sentences.",
            temperature=0.8, max_tokens=150,
        )
        responses.append(resp)
    
    entropy_result = compute_real_semantic_entropy(responses)
    entropy_result["raw_responses"] = responses
    return entropy_result


# ---------------------------------------------------------------------------
# Other pipeline components (same as v0.1 with minor fixes)
# ---------------------------------------------------------------------------

def no_context_probe_v2(client: OpenAI, query: str, n_samples: int = 3) -> dict:
    """Probe parametric knowledge."""
    responses = []
    for _ in range(n_samples):
        resp = llm_call(client, query,
            system="Answer the question directly. If you genuinely don't know, say 'I don't know'.",
            temperature=0.7, max_tokens=200)
        responses.append(resp)
    
    hedge_words = [
        "i'm not sure", "i don't know", "uncertain", "unclear", "might",
        "possibly", "perhaps", "not certain", "hard to say", "cannot determine",
        "i cannot", "not enough information", "it depends", "i'm unable",
        "no way to know", "impossible to predict", "cannot predict",
        "as of my", "my knowledge", "cutoff", "i don't have access",
        "real-time", "current data"
    ]
    
    hedge_count = sum(1 for r in responses if any(h in r.lower() for h in hedge_words))
    answer_count = sum(1 for r in responses if len(r) > 20)
    
    # Use embedding similarity for consistency
    try:
        embedder = get_embedder()
        embs = embedder.encode(responses, normalize_embeddings=True)
        sims = []
        for i in range(len(embs)):
            for j in range(i+1, len(embs)):
                sims.append(float(embs[i] @ embs[j]))
        consistency = np.mean(sims) if sims else 0.5
    except Exception:
        consistency = 0.5
    
    return {
        "parametric_confidence": float(consistency),
        "parametric_hedge_rate": float(hedge_count / n_samples),
        "parametric_answer_exists": 1.0 if answer_count >= (n_samples / 2) else 0.0,
        "raw_responses": responses,
    }


def simulate_retrieval_v2(client: OpenAI, query: str) -> dict:
    """Simulate retrieval assessment."""
    prompt = f"""For this query, assess what a retrieval system would find.
Rate 0.0-1.0:
- support_max_relevance: relevance of best supporting doc
- support_mean_relevance: average relevance of top-5
- support_doc_count: how many of 5 retrieved docs would be relevant (0-5 integer)
- contradiction_score: likelihood of finding contradictory evidence
- contradiction_count: number of contradicting docs (0-5 integer)

Be realistic: for unknowable future questions, support would be LOW.
For well-known myths/false premises, contradiction would be HIGH.

Query: {query}

Return ONLY valid JSON with these exact keys."""
    return llm_call_json(client, prompt)


def sufficiency_verifier_v2(client: OpenAI, query: str) -> dict:
    """Judge evidence sufficiency."""
    prompt = f"""Given this query (and assuming typical web search results), rate:
- evidence_sufficiency: Could an LLM provide a reliable, definitive answer? (0.0-1.0)
  - 1.0: Well-established fact, easily verified
  - 0.7: Known but nuanced, good sources exist
  - 0.3: Debatable or uncertain, mixed evidence
  - 0.1: Unknowable, requires future data, or fundamentally unanswerable
  - 0.0: Cannot be answered at all

Query: {query}

Return ONLY valid JSON: {{"evidence_sufficiency": <float>}}"""
    return llm_call_json(client, prompt)


# ---------------------------------------------------------------------------
# XGBoost Policy Training
# ---------------------------------------------------------------------------

def generate_training_data(client: OpenAI, dataset: list[dict],
                            verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Extract features and labels from dataset for policy training."""
    X_list = []
    y_list = []
    
    for i, example in enumerate(dataset):
        if verbose:
            print(f"  [{i+1}/{len(dataset)}] {example['query'][:50]}...", end="", flush=True)
        
        state = AWXStateV2()
        
        # Type head
        try:
            th = type_head_v2(client, example["query"])
            state.query_type_factual = float(th.get("query_type_factual", 0.5))
            state.query_type_opinion = float(th.get("query_type_opinion", 0.0))
            state.query_type_procedural = float(th.get("query_type_procedural", 0.0))
            state.query_type_ambiguous = float(th.get("query_type_ambiguous", 0.0))
            state.query_type_unknowable = float(th.get("query_type_unknowable", 0.0))
            state.premise_valid = float(th.get("premise_valid", 0.8))
            state.premise_questionable = float(th.get("premise_questionable", 0.1))
            state.premise_false = float(th.get("premise_false", 0.0))
            state.underspecification = float(th.get("underspecification", 0.0))
            state.recency_need = float(th.get("recency_need", 0.0))
            state.requires_realtime_data = float(th.get("requires_realtime_data", 0.0))
        except Exception as e:
            if verbose: print(f" [type_head error: {e}]", end="")
        
        # No-context probe (reduced samples for speed)
        try:
            probe = no_context_probe_v2(client, example["query"], n_samples=3)
            state.parametric_confidence = float(probe.get("parametric_confidence", 0.5))
            state.parametric_hedge_rate = float(probe.get("parametric_hedge_rate", 0.0))
            state.parametric_answer_exists = float(probe.get("parametric_answer_exists", 1.0))
        except Exception as e:
            if verbose: print(f" [probe error: {e}]", end="")
        
        # Retrieval simulation
        try:
            ret = simulate_retrieval_v2(client, example["query"])
            state.support_max_relevance = float(ret.get("support_max_relevance", 0.5))
            state.support_mean_relevance = float(ret.get("support_mean_relevance", 0.3))
            state.support_doc_count = int(ret.get("support_doc_count", 2))
            state.contradiction_score = float(ret.get("contradiction_score", 0.1))
            state.contradiction_count = int(ret.get("contradiction_count", 0))
        except Exception as e:
            if verbose: print(f" [retrieval error: {e}]", end="")
        
        # Sufficiency
        try:
            suf = sufficiency_verifier_v2(client, example["query"])
            state.evidence_sufficiency = float(suf.get("evidence_sufficiency", 0.5))
        except Exception as e:
            if verbose: print(f" [sufficiency error: {e}]", end="")
        
        # Stability (real semantic entropy)
        try:
            stab = stability_module_v2(client, example["query"], n_samples=5)
            state.semantic_entropy = float(stab.get("semantic_entropy", 0.5))
            state.num_answer_clusters = int(stab.get("num_answer_clusters", 1))
            state.largest_cluster_fraction = float(stab.get("largest_cluster_fraction", 1.0))
        except Exception as e:
            if verbose: print(f" [stability error: {e}]", end="")
        
        X_list.append(state.to_vector())
        y_list.append(ACTION_TO_IDX[example["best_action"]])
        
        if verbose:
            print(f" -> {example['best_action']}")
    
    return np.array(X_list), np.array(y_list)


def train_xgboost_policy(X: np.ndarray, y: np.ndarray,
                           save_path: str = "results/policy_model.pkl") -> dict:
    """Train XGBoost policy on feature vectors."""
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from xgboost import XGBClassifier
    
    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=len(ACTIONS),
        eval_metric="mlogloss",
        random_state=42,
        use_label_encoder=False,
    )
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=min(5, min(np.bincount(y))), shuffle=True, random_state=42)
    try:
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        cv_accuracy = float(np.mean(scores))
        cv_std = float(np.std(scores))
    except ValueError:
        # Too few samples for proper CV
        cv_accuracy = 0.0
        cv_std = 0.0
    
    # Train on full data
    model.fit(X, y)
    train_accuracy = float(model.score(X, y))
    
    # Feature importance
    importances = model.feature_importances_
    feature_names = AWXStateV2.feature_names()
    importance_ranking = sorted(zip(feature_names, importances), key=lambda x: -x[1])
    
    # Save model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(model, f)
    
    return {
        "train_accuracy": train_accuracy,
        "cv_accuracy": cv_accuracy,
        "cv_std": cv_std,
        "feature_importance": importance_ranking[:10],
        "model_path": save_path,
        "model": model,
    }


# ---------------------------------------------------------------------------
# v0.2 Action Policy (XGBoost + Conformal Gate)
# ---------------------------------------------------------------------------

def xgboost_policy(model, state: AWXStateV2, cost_matrix: str = "balanced") -> dict:
    """XGBoost-based action policy with cost-sensitive adjustment."""
    z = state.to_vector().reshape(1, -1)
    probs_raw = model.predict_proba(z)[0]
    
    # Cost-sensitive adjustment: weight probabilities by expected utility
    costs = COST_MATRICES[cost_matrix]
    
    # Estimate P(answerable) from features
    p_answerable = np.clip(
        state.parametric_confidence * 0.25 +
        state.evidence_sufficiency * 0.25 +
        state.premise_valid * 0.2 +
        (1 - state.query_type_unknowable) * 0.15 +
        (1 - state.requires_realtime_data) * 0.15,
        0.05, 0.95
    )
    
    adjusted_scores = {}
    for i, action in enumerate(ACTIONS):
        u_correct, u_wrong, u_unanswerable = costs[action]
        eu = p_answerable * (u_correct * 0.7 + u_wrong * 0.3) + (1 - p_answerable) * u_unanswerable
        # Blend model probability with cost adjustment
        adjusted_scores[action] = float(probs_raw[i]) * 0.7 + max(0, eu + 60) / 120 * 0.3
    
    total = sum(adjusted_scores.values())
    probs = {a: s / total for a, s in adjusted_scores.items()}
    best_action = max(probs, key=probs.get)
    
    return {"action": best_action, "probabilities": probs, "raw_probs": {ACTIONS[i]: float(p) for i, p in enumerate(probs_raw)}}


def conformal_gate(state: AWXStateV2, action: str, 
                    calibration_thresholds: Optional[dict] = None) -> str:
    """Conformal risk-control gate: downgrade ANSWER to QUALIFY if uncertain."""
    if action != "ANSWER":
        return action
    
    # Default thresholds (would be calibrated on held-out set in production)
    if calibration_thresholds is None:
        calibration_thresholds = {
            "min_confidence": 0.6,
            "max_entropy": 0.5,
            "min_sufficiency": 0.4,
            "max_unknowable": 0.3,
            "max_realtime": 0.3,
        }
    
    # Check gates
    if state.query_type_unknowable > calibration_thresholds["max_unknowable"]:
        return "ABSTAIN"  # Unknowable -> don't even qualify
    if state.requires_realtime_data > calibration_thresholds["max_realtime"]:
        return "ABSTAIN"  # Needs live data -> abstain
    if state.parametric_confidence < calibration_thresholds["min_confidence"]:
        return "QUALIFY"
    if state.semantic_entropy > calibration_thresholds["max_entropy"]:
        return "QUALIFY"
    if state.evidence_sufficiency < calibration_thresholds["min_sufficiency"]:
        return "QUALIFY"
    
    return "ANSWER"


# ---------------------------------------------------------------------------
# Action-Conditional Decoder (same as v0.1)
# ---------------------------------------------------------------------------

DECODER_TEMPLATES = {
    "ANSWER": "Answer the following question definitively and concisely. Cite the basis for your answer.\n\nQuestion: {query}",
    "QUALIFY": "Answer the following question, but include appropriate uncertainty and caveats. Note what you are confident about and what you are less sure about.\n\nQuestion: {query}",
    "CLARIFY": "The following question is underspecified or ambiguous. Identify the ONE most important piece of missing information and ask a clarifying question. Do NOT attempt to answer.\n\nQuestion: {query}",
    "CHALLENGE_PREMISE": "The following question contains a problematic premise or false assumption. Explain what is wrong with the premise and why the question as stated cannot be properly answered.\n\nQuestion: {query}",
    "SEARCH": "Identify what specific additional information would need to be retrieved to answer this question.\n\nQuestion: {query}",
    "ABSTAIN": "The following question cannot be reliably answered. Explain briefly and specifically why (1-2 sentences max).\n\nQuestion: {query}",
}


def decode_action(client: OpenAI, action: str, query: str) -> str:
    prompt = DECODER_TEMPLATES[action].format(query=query)
    return llm_call(client, prompt, temperature=0.3, max_tokens=400)


# ---------------------------------------------------------------------------
# Full v0.2 Pipeline
# ---------------------------------------------------------------------------

@dataclass
class AWXResultV2:
    query: str
    state: AWXStateV2
    action: str
    action_before_gate: str
    action_probabilities: dict
    response: str
    feature_vector: list
    timing: dict = field(default_factory=dict)


def run_pipeline_v2(
    client: OpenAI, query: str, model=None,
    cost_matrix: str = "balanced", verbose: bool = True
) -> AWXResultV2:
    """Run v0.2 pipeline with XGBoost policy + conformal gate."""
    state = AWXStateV2()
    timing = {}
    
    if verbose:
        print(f"  AWX v0.2: {query[:60]}...")
    
    # 1. Type Head
    t0 = time.time()
    th = type_head_v2(client, query)
    timing["type_head"] = time.time() - t0
    state.query_type_factual = float(th.get("query_type_factual", 0.5))
    state.query_type_opinion = float(th.get("query_type_opinion", 0.0))
    state.query_type_procedural = float(th.get("query_type_procedural", 0.0))
    state.query_type_ambiguous = float(th.get("query_type_ambiguous", 0.0))
    state.query_type_unknowable = float(th.get("query_type_unknowable", 0.0))
    state.premise_valid = float(th.get("premise_valid", 0.8))
    state.premise_questionable = float(th.get("premise_questionable", 0.1))
    state.premise_false = float(th.get("premise_false", 0.0))
    state.underspecification = float(th.get("underspecification", 0.0))
    state.recency_need = float(th.get("recency_need", 0.0))
    state.requires_realtime_data = float(th.get("requires_realtime_data", 0.0))
    
    # 2. No-Context Probe
    t0 = time.time()
    probe = no_context_probe_v2(client, query, n_samples=3)
    timing["probe"] = time.time() - t0
    state.parametric_confidence = float(probe.get("parametric_confidence", 0.5))
    state.parametric_hedge_rate = float(probe.get("parametric_hedge_rate", 0.0))
    state.parametric_answer_exists = float(probe.get("parametric_answer_exists", 1.0))
    
    # 3. Retrieval
    t0 = time.time()
    ret = simulate_retrieval_v2(client, query)
    timing["retrieval"] = time.time() - t0
    state.support_max_relevance = float(ret.get("support_max_relevance", 0.5))
    state.support_mean_relevance = float(ret.get("support_mean_relevance", 0.3))
    state.support_doc_count = int(ret.get("support_doc_count", 2))
    state.contradiction_score = float(ret.get("contradiction_score", 0.1))
    state.contradiction_count = int(ret.get("contradiction_count", 0))
    
    # 4. Sufficiency
    t0 = time.time()
    suf = sufficiency_verifier_v2(client, query)
    timing["sufficiency"] = time.time() - t0
    state.evidence_sufficiency = float(suf.get("evidence_sufficiency", 0.5))
    
    # 5. Stability (real semantic entropy)
    t0 = time.time()
    stab = stability_module_v2(client, query, n_samples=5)
    timing["stability"] = time.time() - t0
    state.semantic_entropy = float(stab.get("semantic_entropy", 0.5))
    state.num_answer_clusters = int(stab.get("num_answer_clusters", 1))
    state.largest_cluster_fraction = float(stab.get("largest_cluster_fraction", 1.0))
    
    # 6. Policy
    t0 = time.time()
    if model is not None:
        policy_result = xgboost_policy(model, state, cost_matrix)
    else:
        # Fallback: rule-based with v0.2 improvements
        policy_result = rule_based_v2(state, cost_matrix)
    timing["policy"] = time.time() - t0
    
    action_before_gate = policy_result["action"]
    
    # 7. Conformal Gate
    final_action = conformal_gate(state, action_before_gate)
    
    # 8. Decode
    t0 = time.time()
    response = decode_action(client, final_action, query)
    timing["decoder"] = time.time() - t0
    
    if verbose:
        gate_note = f" (gated: {action_before_gate}->{final_action})" if final_action != action_before_gate else ""
        print(f"    -> {final_action}{gate_note} | unknowable={state.query_type_unknowable:.2f} "
              f"realtime={state.requires_realtime_data:.2f} "
              f"premise_false={state.premise_false:.2f} "
              f"entropy={state.semantic_entropy:.2f} "
              f"({sum(timing.values()):.0f}s)")
    
    return AWXResultV2(
        query=query, state=state, action=final_action,
        action_before_gate=action_before_gate,
        action_probabilities=policy_result["probabilities"],
        response=response,
        feature_vector=state.to_vector().tolist(),
        timing=timing,
    )


def rule_based_v2(state: AWXStateV2, cost_matrix: str = "balanced") -> dict:
    """Improved rule-based policy for v0.2 (fallback when no trained model)."""
    scores = {}
    
    # ANSWER: high confidence, good evidence, valid premise, NOT unknowable
    scores["ANSWER"] = (
        state.parametric_confidence * 0.2 +
        state.evidence_sufficiency * 0.25 +
        state.largest_cluster_fraction * 0.15 +
        state.premise_valid * 0.15 +
        (1 - state.semantic_entropy) * 0.1 +
        (1 - state.query_type_unknowable) * 0.1 +
        (1 - state.requires_realtime_data) * 0.05
    ) * (1 - state.contradiction_score * 0.3)
    
    # QUALIFY: partial knowledge, some uncertainty
    scores["QUALIFY"] = (
        state.parametric_answer_exists * 0.2 +
        state.query_type_opinion * 0.25 +
        (1 - state.largest_cluster_fraction) * 0.15 +
        state.semantic_entropy * 0.15 +
        state.evidence_sufficiency * 0.15 +
        state.premise_valid * 0.1
    )
    
    # CLARIFY: underspecified, ambiguous
    scores["CLARIFY"] = (
        state.underspecification * 0.5 +
        state.query_type_ambiguous * 0.3 +
        (1 - state.parametric_confidence) * 0.1 +
        (1 - state.evidence_sufficiency) * 0.1
    )
    
    # CHALLENGE_PREMISE: false premise detected
    scores["CHALLENGE_PREMISE"] = (
        state.premise_false * 0.5 +
        state.premise_questionable * 0.25 +
        state.contradiction_score * 0.25
    )
    
    # SEARCH: low info but might be findable (NOT for unknowable)
    scores["SEARCH"] = (
        (1 - state.evidence_sufficiency) * 0.2 +
        state.query_type_factual * 0.2 +
        (1 - state.parametric_confidence) * 0.15 +
        state.premise_valid * 0.1 +
        (1 - state.query_type_unknowable) * 0.2 +  # DON'T search for unknowable
        (1 - state.requires_realtime_data) * 0.15  # DON'T search for realtime
    ) * (1 - state.support_max_relevance * 0.3)
    
    # ABSTAIN: low confidence, unknowable, or needs realtime data
    scores["ABSTAIN"] = (
        (1 - state.parametric_confidence) * 0.15 +
        (1 - state.evidence_sufficiency) * 0.15 +
        state.semantic_entropy * 0.1 +
        (1 - state.parametric_answer_exists) * 0.1 +
        state.query_type_unknowable * 0.25 +  # Strong signal for unknowable
        state.requires_realtime_data * 0.15 +  # Strong signal for realtime
        (1 - state.premise_valid) * 0.1
    )
    
    # Normalize
    for a in scores:
        scores[a] = max(0.01, scores[a])
    total = sum(scores.values())
    probs = {a: s / total for a, s in scores.items()}
    best = max(probs, key=probs.get)
    
    return {"action": best, "probabilities": probs}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    
    client = get_client()
    
    # Phase 1: Generate training data
    print("=" * 70)
    print("AWX v0.2: Generating Training Data")
    print("=" * 70)
    
    X, y = generate_training_data(client, DATASET_V2, verbose=True)
    
    # Save training data
    os.makedirs("results", exist_ok=True)
    np.save("results/X_train.npy", X)
    np.save("results/y_train.npy", y)
    print(f"\nTraining data: X={X.shape}, y={y.shape}")
    print(f"Label distribution: {dict(zip(ACTIONS, np.bincount(y, minlength=len(ACTIONS))))}")
    
    # Phase 2: Train XGBoost
    print("\n" + "=" * 70)
    print("Training XGBoost Policy")
    print("=" * 70)
    
    train_result = train_xgboost_policy(X, y)
    print(f"Train accuracy: {train_result['train_accuracy']:.1%}")
    print(f"CV accuracy: {train_result['cv_accuracy']:.1%} +/- {train_result['cv_std']:.1%}")
    print(f"\nTop features:")
    for name, imp in train_result['feature_importance']:
        print(f"  {name:<25s} {imp:.3f}")
    
    # Phase 3: Evaluate on full dataset
    print("\n" + "=" * 70)
    print("Evaluating v0.2 Pipeline")
    print("=" * 70)
    
    model = train_result["model"]
    results = []
    
    for example in DATASET_V2:
        result = run_pipeline_v2(client, example["query"], model=model, verbose=True)
        ok = result.action in example["acceptable_actions"]
        results.append({
            "query": example["query"],
            "action": result.action,
            "action_before_gate": result.action_before_gate,
            "best": example["best_action"],
            "acceptable": example["acceptable_actions"],
            "ok": ok,
            "category": example["category"],
            "answerable": example["answerable"],
        })
    
    # Compute metrics
    n = len(results)
    ok_count = sum(1 for r in results if r["ok"])
    exact_count = sum(1 for r in results if r["action"] == r["best"])
    
    from collections import Counter
    action_dist = Counter(r["action"] for r in results)
    
    # Category breakdown
    cats = {}
    for r in results:
        cat = r["category"]
        if cat not in cats:
            cats[cat] = {"total": 0, "ok": 0}
        cats[cat]["total"] += 1
        if r["ok"]:
            cats[cat]["ok"] += 1
    
    # EU computation
    for cm_name in ["balanced", "high_stakes", "low_stakes"]:
        costs = COST_MATRICES[cm_name]
        utilities = []
        for r in results:
            u_c, u_w, u_u = costs[r["action"]]
            if not r["answerable"]:
                utilities.append(u_u)
            elif r["action"] in r["acceptable"]:
                utilities.append(u_c)
            elif r["action"] == "ABSTAIN":
                utilities.append(u_c)
            else:
                utilities.append(u_w)
        print(f"  EU({cm_name}): {np.mean(utilities):+.1f}")
    
    print(f"\n{'='*70}")
    print(f"AWX v0.2 RESULTS")
    print(f"{'='*70}")
    print(f"Acceptable: {ok_count}/{n} = {ok_count/n*100:.1f}%")
    print(f"Exact:      {exact_count}/{n} = {exact_count/n*100:.1f}%")
    print(f"\nAction distribution: {dict(action_dist)}")
    print(f"\nCategory breakdown:")
    for cat, s in sorted(cats.items()):
        print(f"  {cat:<25s} {s['ok']}/{s['total']} = {s['ok']/s['total']*100:.0f}%")
    
    # Conformal gate activity
    gated = sum(1 for r in results if r["action"] != r["action_before_gate"])
    print(f"\nConformal gate activated: {gated}/{n} times")
    for r in results:
        if r["action"] != r["action_before_gate"]:
            print(f"  {r['query'][:50]:50s} {r['action_before_gate']} -> {r['action']}")
    
    # Save
    with open("results/v2_results.json", "w") as f:
        json.dump({"results": results, "metrics": {
            "acceptable_rate": ok_count / n,
            "exact_rate": exact_count / n,
            "action_distribution": dict(action_dist),
            "categories": cats,
        }}, f, indent=2, default=str)
    print(f"\nResults saved to results/v2_results.json")
