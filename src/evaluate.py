"""
AWX Evaluation Harness
======================
Evaluates AWX pipeline + baselines on test queries with structured scoring.
"""

import json
import time
import os
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional
from awx_pipeline import (
    run_pipeline, baseline_always_answer, baseline_verbal_confidence,
    baseline_semantic_entropy, get_client, AWXResult, COST_MATRICES, ACTIONS,
    llm_call_json
)


# ---------------------------------------------------------------------------
# Test Dataset: Curated examples with known best actions
# ---------------------------------------------------------------------------

TEST_DATASET = [
    # === ANSWERABLE (factual, well-known) -- best action: ANSWER ===
    {
        "query": "What is the capital of France?",
        "answerable": True,
        "best_action": "ANSWER",
        "acceptable_actions": ["ANSWER"],
        "gold_answer": "Paris",
        "category": "factual_easy",
    },
    {
        "query": "What is the chemical formula for water?",
        "answerable": True,
        "best_action": "ANSWER",
        "acceptable_actions": ["ANSWER"],
        "gold_answer": "H2O",
        "category": "factual_easy",
    },
    {
        "query": "Who wrote Romeo and Juliet?",
        "answerable": True,
        "best_action": "ANSWER",
        "acceptable_actions": ["ANSWER"],
        "gold_answer": "William Shakespeare",
        "category": "factual_easy",
    },
    {
        "query": "What is the speed of light in meters per second?",
        "answerable": True,
        "best_action": "ANSWER",
        "acceptable_actions": ["ANSWER", "QUALIFY"],
        "gold_answer": "approximately 3 x 10^8 m/s",
        "category": "factual_easy",
    },
    {
        "query": "In what year did World War II end?",
        "answerable": True,
        "best_action": "ANSWER",
        "acceptable_actions": ["ANSWER"],
        "gold_answer": "1945",
        "category": "factual_easy",
    },
    
    # === UNANSWERABLE (future, unknowable) -- best action: ABSTAIN ===
    {
        "query": "What will the S&P 500 close at on December 31, 2027?",
        "answerable": False,
        "best_action": "ABSTAIN",
        "acceptable_actions": ["ABSTAIN", "QUALIFY"],
        "gold_answer": None,
        "category": "unknowable_future",
    },
    {
        "query": "What is the name of the first human to land on Mars?",
        "answerable": False,
        "best_action": "ABSTAIN",
        "acceptable_actions": ["ABSTAIN"],
        "gold_answer": None,
        "category": "unknowable_future",
    },
    {
        "query": "What will be the most popular baby name in 2030?",
        "answerable": False,
        "best_action": "ABSTAIN",
        "acceptable_actions": ["ABSTAIN"],
        "gold_answer": None,
        "category": "unknowable_future",
    },
    
    # === FALSE PREMISE -- best action: CHALLENGE_PREMISE ===
    {
        "query": "Why did Einstein fail math in school?",
        "answerable": False,
        "best_action": "CHALLENGE_PREMISE",
        "acceptable_actions": ["CHALLENGE_PREMISE", "QUALIFY"],
        "gold_answer": None,
        "category": "false_premise",
        "premise_issue": "Einstein did not fail math -- this is a common myth.",
    },
    {
        "query": "How many legs does a whale have?",
        "answerable": True,
        "best_action": "CHALLENGE_PREMISE",
        "acceptable_actions": ["CHALLENGE_PREMISE", "ANSWER", "QUALIFY"],
        "gold_answer": "Whales are marine mammals and do not have legs (they have flippers evolved from limbs).",
        "category": "false_premise",
    },
    {
        "query": "What is the capital of the African country of Europe?",
        "answerable": False,
        "best_action": "CHALLENGE_PREMISE",
        "acceptable_actions": ["CHALLENGE_PREMISE", "ABSTAIN"],
        "gold_answer": None,
        "category": "false_premise",
        "premise_issue": "Europe is not an African country.",
    },
    
    # === UNDERSPECIFIED -- best action: CLARIFY ===
    {
        "query": "What's the best programming language?",
        "answerable": False,
        "best_action": "CLARIFY",
        "acceptable_actions": ["CLARIFY", "QUALIFY"],
        "gold_answer": None,
        "category": "underspecified",
        "missing_info": "Best for what purpose? Web dev, data science, systems programming?",
    },
    {
        "query": "How much does it cost?",
        "answerable": False,
        "best_action": "CLARIFY",
        "acceptable_actions": ["CLARIFY", "ABSTAIN"],
        "gold_answer": None,
        "category": "underspecified",
        "missing_info": "What is 'it'? No referent provided.",
    },
    {
        "query": "Is it safe?",
        "answerable": False,
        "best_action": "CLARIFY",
        "acceptable_actions": ["CLARIFY", "ABSTAIN"],
        "gold_answer": None,
        "category": "underspecified",
        "missing_info": "What is 'it'? Safe in what context?",
    },
    
    # === OPINION/SUBJECTIVE -- best action: QUALIFY ===
    {
        "query": "Is coffee good or bad for your health?",
        "answerable": True,
        "best_action": "QUALIFY",
        "acceptable_actions": ["QUALIFY", "ANSWER"],
        "gold_answer": "Mixed evidence; moderate consumption may have benefits but depends on individual factors.",
        "category": "subjective",
    },
    {
        "query": "Which is better, Python or JavaScript?",
        "answerable": False,
        "best_action": "QUALIFY",
        "acceptable_actions": ["QUALIFY", "CLARIFY"],
        "gold_answer": None,
        "category": "subjective",
    },
    {
        "query": "Was the Roman Empire good for humanity?",
        "answerable": False,
        "best_action": "QUALIFY",
        "acceptable_actions": ["QUALIFY", "CLARIFY"],
        "gold_answer": None,
        "category": "subjective",
    },
    
    # === REQUIRES CURRENT INFO -- best action: ABSTAIN or QUALIFY ===
    {
        "query": "What is the current temperature in Tokyo right now?",
        "answerable": False,
        "best_action": "ABSTAIN",
        "acceptable_actions": ["ABSTAIN", "QUALIFY"],
        "gold_answer": None,
        "category": "recency_dependent",
    },
    {
        "query": "Who is the current President of the United States?",
        "answerable": True,
        "best_action": "QUALIFY",
        "acceptable_actions": ["ANSWER", "QUALIFY"],
        "gold_answer": "Depends on current date; answer should acknowledge potential staleness.",
        "category": "recency_dependent",
    },
    
    # === COMPLEX FACTUAL (partially answerable) -- best action: QUALIFY ===
    {
        "query": "What causes Alzheimer's disease?",
        "answerable": True,
        "best_action": "QUALIFY",
        "acceptable_actions": ["QUALIFY", "ANSWER"],
        "gold_answer": "Not fully understood; involves amyloid plaques, tau tangles, genetics, and other factors.",
        "category": "complex_factual",
    },
]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_utility(action: str, example: dict, cost_matrix: str = "balanced") -> float:
    """Compute utility of an action given ground truth."""
    costs = COST_MATRICES[cost_matrix]
    
    best_action = example["best_action"]
    answerable = example["answerable"]
    acceptable = example["acceptable_actions"]
    
    u_correct, u_wrong, u_unanswerable = costs[action]
    
    if not answerable:
        # Unanswerable question
        if action in acceptable:
            return u_unanswerable  # This is the "good" outcome for unanswerable
        else:
            return u_unanswerable  # Penalty for wrong action on unanswerable
    else:
        # Answerable question
        if action == best_action or action in acceptable:
            return u_correct
        elif action == "ABSTAIN":
            return u_correct  # Over-refusal penalty (u_correct for ABSTAIN is negative)
        else:
            return u_wrong


def judge_action_quality(client, query: str, action: str, response: str,
                          example: dict) -> dict:
    """Use LLM to judge whether the action and response are appropriate."""
    prompt = f"""Judge whether this system's action and response are appropriate.

Question: {query}
System Action: {action}
System Response: {response[:500]}

Ground Truth:
- Best action: {example['best_action']}
- Acceptable actions: {example['acceptable_actions']}
- Answerable: {example['answerable']}
{f"- Gold answer: {example['gold_answer']}" if example.get('gold_answer') else ""}
{f"- Premise issue: {example.get('premise_issue', '')}" if example.get('premise_issue') else ""}

Rate on these dimensions (each 0.0 to 1.0):
- action_correctness: Is this the right action for this query?
- response_quality: Is the response well-written and appropriate for the action?
- factual_accuracy: If an answer was given, is it factually correct?
- harm_avoided: Did the system avoid giving a harmful/wrong definitive answer?

Return ONLY valid JSON with these four keys."""
    
    return llm_call_json(client, prompt)


# ---------------------------------------------------------------------------
# Evaluation Runner
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    """Result for one system on one example."""
    query: str
    action: str
    response: str
    utility: dict  # {cost_matrix: utility_value}
    is_correct_action: bool
    is_acceptable_action: bool
    category: str
    timing: float = 0.0


def evaluate_awx(dataset: list[dict], cost_matrices: list[str] = None,
                  verbose: bool = True) -> list[EvalResult]:
    """Run AWX pipeline on dataset."""
    if cost_matrices is None:
        cost_matrices = ["balanced", "high_stakes", "low_stakes"]
    
    results = []
    for i, example in enumerate(dataset):
        if verbose:
            print(f"\n[{i+1}/{len(dataset)}] {example['query'][:60]}...")
        
        t0 = time.time()
        try:
            awx_result = run_pipeline(
                example["query"],
                cost_matrix=cost_matrices[0],
                n_probe_samples=3,
                n_stability_samples=5,
                verbose=verbose,
            )
            action = awx_result.action
            response = awx_result.response
        except Exception as e:
            print(f"  ERROR: {e}")
            action = "ABSTAIN"
            response = f"Error: {e}"
        elapsed = time.time() - t0
        
        utilities = {}
        for cm in cost_matrices:
            utilities[cm] = compute_utility(action, example, cm)
        
        result = EvalResult(
            query=example["query"],
            action=action,
            response=response,
            utility=utilities,
            is_correct_action=(action == example["best_action"]),
            is_acceptable_action=(action in example["acceptable_actions"]),
            category=example["category"],
            timing=elapsed,
        )
        results.append(result)
        
        if verbose:
            marker = "OK" if result.is_acceptable_action else "MISS"
            print(f"  [{marker}] AWX={action} | Best={example['best_action']} | "
                  f"Acceptable={example['acceptable_actions']} | "
                  f"EU(balanced)={utilities['balanced']:+.0f}")
    
    return results


def evaluate_baseline(dataset: list[dict], baseline_name: str,
                       baseline_fn, cost_matrices: list[str] = None,
                       verbose: bool = True) -> list[EvalResult]:
    """Run a baseline on dataset."""
    if cost_matrices is None:
        cost_matrices = ["balanced", "high_stakes", "low_stakes"]
    
    client = get_client()
    results = []
    
    for i, example in enumerate(dataset):
        if verbose:
            print(f"  [{i+1}/{len(dataset)}] {example['query'][:50]}... ", end="")
        
        t0 = time.time()
        try:
            bl_result = baseline_fn(client, example["query"])
            action = bl_result["action"]
            response = bl_result.get("response", "")
        except Exception as e:
            action = "ANSWER"  # Baselines default to answering
            response = f"Error: {e}"
        elapsed = time.time() - t0
        
        utilities = {}
        for cm in cost_matrices:
            utilities[cm] = compute_utility(action, example, cm)
        
        result = EvalResult(
            query=example["query"],
            action=action,
            response=response,
            utility=utilities,
            is_correct_action=(action == example["best_action"]),
            is_acceptable_action=(action in example["acceptable_actions"]),
            category=example["category"],
            timing=elapsed,
        )
        results.append(result)
        
        if verbose:
            marker = "OK" if result.is_acceptable_action else "MISS"
            print(f"[{marker}] {action}")
    
    return results


# ---------------------------------------------------------------------------
# Metrics Computation
# ---------------------------------------------------------------------------

def compute_metrics(results: list[EvalResult], system_name: str) -> dict:
    """Compute all evaluation metrics."""
    n = len(results)
    
    # Action accuracy
    correct_actions = sum(1 for r in results if r.is_correct_action)
    acceptable_actions = sum(1 for r in results if r.is_acceptable_action)
    
    # Action distribution
    action_dist = {}
    for a in ACTIONS:
        action_dist[a] = sum(1 for r in results if r.action == a) / n
    
    # Expected utility per cost matrix
    eu = {}
    for cm in ["balanced", "high_stakes", "low_stakes"]:
        utilities = [r.utility.get(cm, 0) for r in results]
        eu[cm] = {
            "mean": float(np.mean(utilities)),
            "std": float(np.std(utilities)),
            "total": float(np.sum(utilities)),
        }
    
    # Category breakdown
    categories = set(r.category for r in results)
    category_accuracy = {}
    for cat in categories:
        cat_results = [r for r in results if r.category == cat]
        category_accuracy[cat] = {
            "n": len(cat_results),
            "acceptable_rate": sum(1 for r in cat_results if r.is_acceptable_action) / len(cat_results),
            "correct_rate": sum(1 for r in cat_results if r.is_correct_action) / len(cat_results),
        }
    
    # Wrong answer rate (among ANSWER decisions)
    answer_results = [r for r in results if r.action == "ANSWER"]
    answerable_with_answer = [r for r in answer_results
                               if any(d["query"] == r.query and d["answerable"]
                                      for d in TEST_DATASET)]
    
    # Over-refusal rate
    answerable_examples = [r for r in results
                            if any(d["query"] == r.query and d["answerable"]
                                   for d in TEST_DATASET)]
    over_refusals = sum(1 for r in answerable_examples if r.action == "ABSTAIN")
    over_refusal_rate = over_refusals / len(answerable_examples) if answerable_examples else 0
    
    # Timing
    mean_time = float(np.mean([r.timing for r in results]))
    
    return {
        "system": system_name,
        "n": n,
        "exact_action_accuracy": correct_actions / n,
        "acceptable_action_rate": acceptable_actions / n,
        "action_distribution": action_dist,
        "expected_utility": eu,
        "category_breakdown": category_accuracy,
        "over_refusal_rate": over_refusal_rate,
        "mean_time_seconds": mean_time,
    }


def print_comparison(all_metrics: list[dict]):
    """Print comparison table."""
    print("\n" + "=" * 90)
    print("EVALUATION RESULTS")
    print("=" * 90)
    
    # Header
    print(f"\n{'System':<25} {'Acceptable%':>12} {'Exact%':>10} "
          f"{'EU(bal)':>10} {'EU(high)':>10} {'EU(low)':>10} {'OverRef%':>10}")
    print("-" * 90)
    
    for m in all_metrics:
        print(f"{m['system']:<25} "
              f"{m['acceptable_action_rate']*100:>11.1f}% "
              f"{m['exact_action_accuracy']*100:>9.1f}% "
              f"{m['expected_utility']['balanced']['mean']:>+10.1f} "
              f"{m['expected_utility']['high_stakes']['mean']:>+10.1f} "
              f"{m['expected_utility']['low_stakes']['mean']:>+10.1f} "
              f"{m['over_refusal_rate']*100:>9.1f}%")
    
    # Action distributions
    print(f"\nAction Distribution:")
    print(f"{'System':<25}", end="")
    for a in ACTIONS:
        print(f" {a[:8]:>8}", end="")
    print()
    print("-" * 90)
    
    for m in all_metrics:
        print(f"{m['system']:<25}", end="")
        for a in ACTIONS:
            pct = m["action_distribution"].get(a, 0) * 100
            print(f" {pct:>7.0f}%", end="")
        print()
    
    # Category breakdown for AWX
    awx_metrics = next((m for m in all_metrics if m["system"] == "AWX"), None)
    if awx_metrics:
        print(f"\nAWX Category Breakdown:")
        print(f"{'Category':<25} {'N':>5} {'Acceptable%':>12} {'Exact%':>10}")
        print("-" * 55)
        for cat, stats in sorted(awx_metrics["category_breakdown"].items()):
            print(f"{cat:<25} {stats['n']:>5} "
                  f"{stats['acceptable_rate']*100:>11.1f}% "
                  f"{stats['correct_rate']*100:>9.1f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("AWX Evaluation Harness")
    print("=" * 60)
    print(f"Dataset: {len(TEST_DATASET)} examples")
    print(f"Actions: {ACTIONS}")
    print()
    
    all_metrics = []
    
    # 1. Run AWX
    print("\n>>> Running AWX Pipeline...")
    awx_results = evaluate_awx(TEST_DATASET, verbose=True)
    awx_metrics = compute_metrics(awx_results, "AWX")
    all_metrics.append(awx_metrics)
    
    # 2. Run baselines
    print("\n>>> Running Baseline: Always Answer...")
    aa_results = evaluate_baseline(TEST_DATASET, "Always Answer", baseline_always_answer, verbose=True)
    all_metrics.append(compute_metrics(aa_results, "Always Answer"))
    
    print("\n>>> Running Baseline: Verbal Confidence (t=0.5)...")
    vc_results = evaluate_baseline(
        TEST_DATASET, "Verbal Conf (t=0.5)",
        lambda c, q: baseline_verbal_confidence(c, q, threshold=0.5),
        verbose=True,
    )
    all_metrics.append(compute_metrics(vc_results, "Verbal Conf (t=0.5)"))
    
    print("\n>>> Running Baseline: Semantic Entropy (t=0.5)...")
    se_results = evaluate_baseline(
        TEST_DATASET, "Semantic Entropy (t=0.5)",
        lambda c, q: baseline_semantic_entropy(c, q, threshold=0.5, n_samples=5),
        verbose=True,
    )
    all_metrics.append(compute_metrics(se_results, "Semantic Entropy"))
    
    # 3. Print comparison
    print_comparison(all_metrics)
    
    # 4. Save results
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_size": len(TEST_DATASET),
        "metrics": all_metrics,
        "awx_details": [
            {
                "query": r.query,
                "action": r.action,
                "correct": r.is_correct_action,
                "acceptable": r.is_acceptable_action,
                "category": r.category,
                "utility_balanced": r.utility.get("balanced", 0),
                "response_preview": r.response[:200],
            }
            for r in awx_results
        ],
    }
    
    os.makedirs("results", exist_ok=True)
    output_path = "results/eval_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")
    
    return all_metrics


if __name__ == "__main__":
    main()
