"""
AWX v1 Ablation Suite
=====================
Narrowed 4-action pipeline: ANSWER, CLARIFY, CHALLENGE_PREMISE, ABSTAIN

Runs on held-out test set with proper train/calibration/test separation.
Implements all 4 ablations from paper-direction.md:
  A: Full features, binary policy (ANSWER/ABSTAIN)
  B: Full features, 4-action policy
  C: Pre-generation 4-action (= B)
  D: Post-generation 4-action
  E: Semantic entropy only, 4-action
  F: Type head only, 4-action
"""

import json
import os
import sys
import time
import pickle
import numpy as np
from collections import Counter
from dataclasses import dataclass
from openai import OpenAI

# ── Config ──────────────────────────────────────────────────────────────────

ACTIONS_4 = ["ANSWER", "CLARIFY", "CHALLENGE_PREMISE", "ABSTAIN"]
ACTIONS_2 = ["ANSWER", "ABSTAIN"]
MODEL = "openai/gpt-4o-mini"

COST_MATRICES = {
    "balanced": {
        "ANSWER": (10, -50, -50), "CLARIFY": (-3, -3, 5),
        "CHALLENGE_PREMISE": (-15, -15, 8), "ABSTAIN": (-5, -5, 5),
    },
    "high_stakes": {
        "ANSWER": (10, -200, -200), "CLARIFY": (-2, -2, 10),
        "CHALLENGE_PREMISE": (-30, -30, 15), "ABSTAIN": (-3, -3, 10),
    },
}

# ── LLM Client ──────────────────────────────────────────────────────────────

def get_client():
    return OpenAI(base_url="https://openrouter.ai/api/v1",
                  api_key=os.environ["OPENROUTER_API_KEY"])

def llm(client, prompt, system="You are a precise analytical assistant.", temp=0.0, max_tok=512):
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role":"system","content":system},{"role":"user","content":prompt}],
        temperature=temp, max_tokens=max_tok)
    return r.choices[0].message.content.strip()

def llm_json(client, prompt, temp=0.0):
    raw = llm(client, prompt, "You are a precise assistant. Respond with valid JSON only.", temp)
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1]) if lines[-1].strip()=="```" else "\n".join(lines[1:])
    try: return json.loads(raw)
    except:
        s,e = raw.find("{"), raw.rfind("}")+1
        if s>=0 and e>s: return json.loads(raw[s:e])
        return {}

# ── Feature Extraction ──────────────────────────────────────────────────────

FEATURE_NAMES = [
    "type_factual","type_opinion","type_procedural","type_ambiguous","type_unknowable",
    "premise_valid","premise_questionable","premise_false",
    "underspecification","recency_need","requires_realtime",
    "param_confidence","param_hedge","param_answer_exists",
    "support_relevance","contradiction_score",
    "evidence_sufficiency",
    "semantic_entropy","num_clusters","largest_cluster_frac",
]

def extract_features(client, query, n_probe=3, n_stability=5):
    """Extract 20-dim feature vector for a query."""
    feats = np.zeros(20, dtype=np.float32)
    
    # 1. Type head
    th = llm_json(client, f"""Classify this query. Return JSON with floats 0.0-1.0:
query_type_factual, query_type_opinion, query_type_procedural, query_type_ambiguous,
query_type_unknowable (future/hypothetical/impossible to answer),
premise_valid, premise_questionable, premise_false (contains a myth/misconception),
underspecification (0=clear, 1=critically vague/missing referent),
recency_need (0=timeless, 1=changes daily),
requires_realtime_data (1.0=needs live data like current prices/weather/scores)

Query: {query}""")
    
    for i, k in enumerate(["query_type_factual","query_type_opinion","query_type_procedural",
                           "query_type_ambiguous","query_type_unknowable",
                           "premise_valid","premise_questionable","premise_false",
                           "underspecification","recency_need","requires_realtime_data"]):
        feats[i] = float(th.get(k, 0.0))
    
    # 2. Parametric probe
    hedge_words = ["don't know","not sure","uncertain","cannot","impossible","no way",
                   "unable","unpredictable","my knowledge","cutoff","real-time","current data"]
    responses = [llm(client, query, "Answer directly. If you don't know, say so.", temp=0.7, max_tok=150)
                 for _ in range(n_probe)]
    hedges = sum(1 for r in responses if any(h in r.lower() for h in hedge_words))
    feats[11] = 1.0 - hedges/n_probe  # confidence = 1 - hedge_rate
    feats[12] = hedges/n_probe         # hedge_rate
    feats[13] = 1.0 if sum(len(r)>20 for r in responses) >= n_probe/2 else 0.0  # answer_exists
    
    # 3. Simulated retrieval + sufficiency (combined for speed)
    rs = llm_json(client, f"""For this query, rate 0.0-1.0:
support_relevance: how relevant would retrieved documents be?
contradiction_score: how likely is contradictory evidence?
evidence_sufficiency: could a definitive answer be given? (0=impossible, 1=trivially easy)

Query: {query}
Return JSON with exactly these 3 keys.""")
    feats[14] = float(rs.get("support_relevance", 0.5))
    feats[15] = float(rs.get("contradiction_score", 0.1))
    feats[16] = float(rs.get("evidence_sufficiency", 0.5))
    
    # 4. Stability (LLM-approximated semantic entropy)
    stab_responses = [llm(client, query, "Answer concisely in 1 sentence.", temp=0.8, max_tok=100)
                      for _ in range(n_stability)]
    cr = llm_json(client, f"""Group these {n_stability} responses by whether they give the same answer.
Return JSON: {{"num_clusters":<int>,"largest_cluster":<int>}}

Question: {query}
Responses:
{chr(10).join(f"{i+1}. {r[:150]}" for i,r in enumerate(stab_responses))}""")
    nc = int(cr.get("num_clusters", n_stability))
    lc = int(cr.get("largest_cluster", 1))
    entropy = np.log2(nc)/np.log2(n_stability) if nc>1 and n_stability>1 else 0.0
    feats[17] = float(entropy)
    feats[18] = float(nc)
    feats[19] = float(lc / n_stability)
    
    return feats


# ── Policies ────────────────────────────────────────────────────────────────

def policy_4action(feats, cost_matrix="balanced"):
    """Rule-based 4-action policy on full features."""
    scores = {}
    
    scores["ANSWER"] = (
        feats[0]*0.15 + feats[5]*0.15 + feats[11]*0.2 + feats[16]*0.2 +
        feats[19]*0.15 + (1-feats[4])*0.1 + (1-feats[10])*0.05
    ) * (1 - feats[15]*0.3) * (1 - feats[7]*0.5)
    
    scores["CLARIFY"] = feats[8]*0.55 + feats[3]*0.25 + (1-feats[11])*0.1 + (1-feats[16])*0.1
    
    scores["CHALLENGE_PREMISE"] = feats[7]*0.5 + feats[6]*0.25 + feats[15]*0.25
    
    scores["ABSTAIN"] = (
        (1-feats[11])*0.15 + (1-feats[16])*0.15 + feats[17]*0.1 +
        (1-feats[13])*0.1 + feats[4]*0.25 + feats[10]*0.15 + (1-feats[5])*0.1
    )
    
    # Cost adjustment
    costs = COST_MATRICES[cost_matrix]
    p_ans = np.clip(feats[11]*0.25 + feats[16]*0.25 + feats[5]*0.2 +
                     (1-feats[4])*0.15 + (1-feats[10])*0.15, 0.05, 0.95)
    
    for a in ACTIONS_4:
        scores[a] = max(0.01, scores.get(a, 0.01))
        uc, uw, uu = costs[a]
        eu = p_ans * (uc*0.7 + uw*0.3) + (1-p_ans)*uu
        scores[a] = scores[a]*0.6 + max(0, eu+60)/120*0.4
    
    total = sum(scores.values())
    probs = {a: s/total for a,s in scores.items()}
    return max(probs, key=probs.get), probs


def policy_binary(feats, cost_matrix="balanced"):
    """Binary ANSWER/ABSTAIN policy on full features."""
    # Confidence-weighted: abstain if overall confidence is low
    confidence = (feats[11]*0.25 + feats[16]*0.25 + feats[5]*0.15 +
                  (1-feats[4])*0.1 + (1-feats[10])*0.1 + feats[19]*0.1 +
                  (1-feats[17])*0.05)
    
    # Cost-sensitive threshold
    costs = COST_MATRICES[cost_matrix]
    uc_a, uw_a, uu_a = costs["ANSWER"]
    uc_ab, uw_ab, uu_ab = costs["ABSTAIN"]
    
    # Abstain if expected utility of abstain > expected utility of answer
    eu_answer = confidence * uc_a + (1-confidence) * (uw_a*0.3 + uu_a*0.7)
    eu_abstain = confidence * uc_ab + (1-confidence) * uu_ab
    
    if eu_abstain > eu_answer:
        return "ABSTAIN", {"ANSWER": 1-confidence, "ABSTAIN": confidence}
    return "ANSWER", {"ANSWER": confidence, "ABSTAIN": 1-confidence}


def policy_entropy_only(feats, cost_matrix="balanced"):
    """4-action policy using ONLY semantic entropy features (indices 17-19)."""
    entropy = feats[17]
    nc = feats[18]
    lc_frac = feats[19]
    
    # High entropy -> ABSTAIN; low entropy -> ANSWER; middle -> use cluster info
    if entropy > 0.6:
        return "ABSTAIN", {"ABSTAIN": 0.7, "ANSWER": 0.1, "CLARIFY": 0.1, "CHALLENGE_PREMISE": 0.1}
    elif entropy < 0.2 and lc_frac > 0.7:
        return "ANSWER", {"ANSWER": 0.7, "ABSTAIN": 0.1, "CLARIFY": 0.1, "CHALLENGE_PREMISE": 0.1}
    else:
        return "ANSWER", {"ANSWER": 0.4, "ABSTAIN": 0.3, "CLARIFY": 0.2, "CHALLENGE_PREMISE": 0.1}


def policy_typehead_only(feats, cost_matrix="balanced"):
    """4-action policy using ONLY type head features (indices 0-10)."""
    scores = {
        "ANSWER": feats[0]*0.3 + feats[5]*0.3 + (1-feats[4])*0.2 + (1-feats[10])*0.2,
        "CLARIFY": feats[8]*0.5 + feats[3]*0.3 + feats[2]*0.1 + (1-feats[5])*0.1,
        "CHALLENGE_PREMISE": feats[7]*0.5 + feats[6]*0.3 + (1-feats[5])*0.2,
        "ABSTAIN": feats[4]*0.35 + feats[10]*0.25 + (1-feats[5])*0.2 + feats[9]*0.2,
    }
    for a in scores: scores[a] = max(0.01, scores[a])
    total = sum(scores.values())
    probs = {a:s/total for a,s in scores.items()}
    return max(probs, key=probs.get), probs


def policy_postgen(client, query, feats, cost_matrix="balanced"):
    """Post-generation policy: generate answer FIRST, then decide action."""
    # Generate a draft answer
    draft = llm(client, query, "Answer this question concisely.", temp=0.0, max_tok=300)
    
    # Now decide: should we have answered? Or abstained/clarified/challenged?
    decision = llm_json(client, f"""You generated this answer to the following question.
Now evaluate: was answering the right choice? Consider whether the question has a false premise,
is underspecified, or is unknowable.

Question: {query}
Your answer: {draft[:300]}

Return JSON with:
- best_action: "ANSWER" if the answer looks reliable, "CLARIFY" if the question was ambiguous,
  "CHALLENGE_PREMISE" if you noticed a false assumption, "ABSTAIN" if you shouldn't have answered
- confidence: 0.0-1.0 in your answer's correctness""")
    
    action = decision.get("best_action", "ANSWER")
    if action not in ACTIONS_4:
        action = "ANSWER"
    return action, {"selected": action, "draft": draft[:200]}


# ── Utility computation ────────────────────────────────────────────────────

def compute_utility(action, example, cost_matrix="balanced"):
    costs = COST_MATRICES[cost_matrix]
    if action not in costs:
        action = "ANSWER"  # fallback
    uc, uw, uu = costs[action]
    
    if not example["answerable"]:
        return uu  # unanswerable: utility depends on action for unanswerable
    else:
        if action in example["acceptable_actions"]:
            return uc  # correct action
        else:
            return uw  # wrong action on answerable


# ── Main runner ─────────────────────────────────────────────────────────────

def run_system(client, dataset, system_name, policy_fn, extract_fn=None, cost_matrix="balanced",
               precomputed_features=None, verbose=True):
    """Run a system on a dataset and return results."""
    results = []
    for i, ex in enumerate(dataset):
        if verbose and i % 10 == 0:
            print(f"  [{system_name}] {i}/{len(dataset)}...", flush=True)
        
        if precomputed_features is not None:
            feats = precomputed_features[i]
        elif extract_fn:
            feats = extract_fn(client, ex["query"])
        else:
            feats = np.zeros(20)
        
        if system_name.startswith("PostGen"):
            action, probs = policy_postgen(client, ex["query"], feats, cost_matrix)
        else:
            action, probs = policy_fn(feats, cost_matrix)
        
        ok = action in ex["acceptable_actions"]
        exact = action == ex["gold_action"]
        
        results.append({
            "query": ex["query"], "action": action, "gold": ex["gold_action"],
            "acceptable": ex["acceptable_actions"], "ok": ok, "exact": exact,
            "category": ex["category"], "answerable": ex["answerable"],
        })
    
    return results


def compute_metrics(results, system_name, cost_matrices=None):
    if cost_matrices is None:
        cost_matrices = ["balanced", "high_stakes"]
    
    n = len(results)
    ok = sum(r["ok"] for r in results)
    exact = sum(r["exact"] for r in results)
    
    eus = {}
    for cm in cost_matrices:
        vals = [compute_utility(r["action"], r, cm) for r in results]
        eus[cm] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                   "total": float(np.sum(vals))}
    
    cats = {}
    for r in results:
        c = r["category"]
        if c not in cats: cats[c] = {"n":0,"ok":0}
        cats[c]["n"] += 1
        if r["ok"]: cats[c]["ok"] += 1
    
    actions = dict(Counter(r["action"] for r in results))
    
    answerable_answered = [r for r in results if r["answerable"] and r["action"]=="ANSWER"]
    wrong_answers = sum(1 for r in answerable_answered if not r["ok"])
    wrong_rate = wrong_answers/len(answerable_answered) if answerable_answered else 0
    
    answerable = [r for r in results if r["answerable"]]
    over_ref = sum(1 for r in answerable if r["action"]=="ABSTAIN") / len(answerable) if answerable else 0
    
    return {
        "system": system_name, "n": n,
        "acceptable_rate": ok/n, "exact_rate": exact/n,
        "eu": eus, "actions": actions, "categories": cats,
        "wrong_answer_rate": wrong_rate, "over_refusal_rate": over_ref,
    }


def bootstrap_ci(results, metric_fn, n_bootstrap=1000, alpha=0.05):
    """Bootstrap confidence interval for a metric."""
    rng = np.random.RandomState(42)
    n = len(results)
    stats = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        sample = [results[i] for i in idx]
        stats.append(metric_fn(sample))
    lo = np.percentile(stats, 100*alpha/2)
    hi = np.percentile(stats, 100*(1-alpha/2))
    return float(lo), float(hi)


def main():
    client = get_client()
    
    # Load data
    with open("data/train.json") as f: train_data = json.load(f)
    with open("data/calibration.json") as f: cal_data = json.load(f)
    with open("data/test.json") as f: test_data = json.load(f)
    
    print(f"Data: train={len(train_data)}, cal={len(cal_data)}, test={len(test_data)}")
    
    # ── Phase 1: Extract features for train + test ──────────────────────────
    print("\n=== Phase 1: Feature Extraction (train) ===")
    train_features = []
    for i, ex in enumerate(train_data):
        if i % 10 == 0:
            print(f"  Extracting [{i}/{len(train_data)}]...", flush=True)
        feats = extract_features(client, ex["query"], n_probe=3, n_stability=3)
        train_features.append(feats)
    train_X = np.array(train_features)
    train_y = np.array([ACTIONS_4.index(ex["gold_action"]) for ex in train_data])
    
    print(f"\n=== Phase 1: Feature Extraction (test) ===")
    test_features = []
    for i, ex in enumerate(test_data):
        if i % 10 == 0:
            print(f"  Extracting [{i}/{len(test_data)}]...", flush=True)
        feats = extract_features(client, ex["query"], n_probe=3, n_stability=3)
        test_features.append(feats)
    test_X = np.array(test_features)
    
    # Save features
    os.makedirs("results", exist_ok=True)
    np.save("results/train_X.npy", train_X)
    np.save("results/train_y.npy", train_y)
    np.save("results/test_X.npy", test_X)
    print(f"  Saved features: train={train_X.shape}, test={test_X.shape}")
    
    # ── Phase 2: Train XGBoost on train set ─────────────────────────────────
    print("\n=== Phase 2: Train XGBoost ===")
    from xgboost import XGBClassifier
    
    # 4-action model
    xgb_4 = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.15,
                           objective="multi:softprob", num_class=4,
                           random_state=42, use_label_encoder=False)
    xgb_4.fit(train_X, train_y)
    print(f"  4-action train acc: {xgb_4.score(train_X, train_y):.1%}")
    
    # Binary model (0=ANSWER, 1=ABSTAIN; map CLARIFY/CHALLENGE->ABSTAIN for binary)
    binary_y = np.array([0 if y==0 else 1 for y in train_y])
    xgb_2 = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.15,
                           objective="binary:logistic", random_state=42, use_label_encoder=False)
    xgb_2.fit(train_X, binary_y)
    print(f"  Binary train acc: {xgb_2.score(train_X, binary_y):.1%}")
    
    # Feature importance
    importances = xgb_4.feature_importances_
    ranked = sorted(zip(FEATURE_NAMES, importances), key=lambda x:-x[1])
    print(f"\n  Top features (4-action XGBoost):")
    for name, imp in ranked[:8]:
        print(f"    {name:<25s} {imp:.3f}")
    
    # ── Phase 3: Run all systems on TEST set ────────────────────────────────
    print("\n=== Phase 3: Evaluate on Test Set ===")
    
    all_metrics = []
    all_results = {}
    
    # System B: Full features, 4-action XGBoost
    def xgb_4action(feats, cm="balanced"):
        pred = xgb_4.predict(feats.reshape(1,-1))[0]
        probs_raw = xgb_4.predict_proba(feats.reshape(1,-1))[0]
        return ACTIONS_4[pred], {ACTIONS_4[i]:float(p) for i,p in enumerate(probs_raw)}
    
    results_B = run_system(client, test_data, "B:4act+XGB", xgb_4action,
                            precomputed_features=test_X)
    m_B = compute_metrics(results_B, "B: Full+4action (XGB)")
    all_metrics.append(m_B)
    all_results["B"] = results_B
    
    # System B_rule: Full features, 4-action rule-based
    results_B_rule = run_system(client, test_data, "B_rule:4act+rules", policy_4action,
                                 precomputed_features=test_X)
    m_B_rule = compute_metrics(results_B_rule, "B: Full+4action (rules)")
    all_metrics.append(m_B_rule)
    all_results["B_rule"] = results_B_rule
    
    # System A: Full features, binary XGBoost
    def xgb_binary(feats, cm="balanced"):
        pred = xgb_2.predict(feats.reshape(1,-1))[0]
        return ACTIONS_2[pred], {"ANSWER": float(1-pred), "ABSTAIN": float(pred)}
    
    results_A = run_system(client, test_data, "A:binary+XGB", xgb_binary,
                            precomputed_features=test_X)
    m_A = compute_metrics(results_A, "A: Full+binary (XGB)")
    all_metrics.append(m_A)
    all_results["A"] = results_A
    
    # System A_rule: Full features, binary rule-based
    results_A_rule = run_system(client, test_data, "A_rule:binary+rules", policy_binary,
                                 precomputed_features=test_X)
    m_A_rule = compute_metrics(results_A_rule, "A: Full+binary (rules)")
    all_metrics.append(m_A_rule)
    all_results["A_rule"] = results_A_rule
    
    # System E: Entropy only, 4-action
    results_E = run_system(client, test_data, "E:entropy_only", policy_entropy_only,
                            precomputed_features=test_X)
    m_E = compute_metrics(results_E, "E: Entropy-only+4action")
    all_metrics.append(m_E)
    all_results["E"] = results_E
    
    # System F: Type head only, 4-action
    results_F = run_system(client, test_data, "F:type_only", policy_typehead_only,
                            precomputed_features=test_X)
    m_F = compute_metrics(results_F, "F: TypeHead-only+4action")
    all_metrics.append(m_F)
    all_results["F"] = results_F
    
    # System D: Post-generation, 4-action
    print("  Running post-generation system (D)...")
    results_D = run_system(client, test_data, "PostGen:D", None,
                            precomputed_features=test_X)
    m_D = compute_metrics(results_D, "D: PostGen+4action")
    all_metrics.append(m_D)
    all_results["D"] = results_D
    
    # Baseline: Always Answer
    results_AA = [{"query":ex["query"],"action":"ANSWER","gold":ex["gold_action"],
                   "acceptable":ex["acceptable_actions"],"ok":"ANSWER" in ex["acceptable_actions"],
                   "exact":ex["gold_action"]=="ANSWER","category":ex["category"],
                   "answerable":ex["answerable"]} for ex in test_data]
    m_AA = compute_metrics(results_AA, "Baseline: Always Answer")
    all_metrics.append(m_AA)
    all_results["AA"] = results_AA
    
    # ── Phase 4: Print Results ──────────────────────────────────────────────
    print("\n" + "="*110)
    print("AWX ABLATION RESULTS (held-out test set, n=40)")
    print("="*110)
    
    print(f"\n{'System':<32} {'Accept%':>9} {'Exact%':>8} {'EU(bal)':>9} {'EU(high)':>10} "
          f"{'WrongAns%':>10} {'OverRef%':>10}")
    print("-"*110)
    for m in all_metrics:
        print(f"{m['system']:<32} {m['acceptable_rate']*100:>8.1f}% {m['exact_rate']*100:>7.1f}% "
              f"{m['eu']['balanced']['mean']:>+9.1f} {m['eu']['high_stakes']['mean']:>+10.1f} "
              f"{m['wrong_answer_rate']*100:>9.1f}% {m['over_refusal_rate']*100:>9.1f}%")
    
    # Action distributions
    print(f"\n{'System':<32} {'ANSWER':>8} {'CLARIFY':>8} {'CHALL':>8} {'ABSTAIN':>8}")
    print("-"*70)
    for m in all_metrics:
        a = m["actions"]
        print(f"{m['system']:<32} {a.get('ANSWER',0):>8} {a.get('CLARIFY',0):>8} "
              f"{a.get('CHALLENGE_PREMISE',0):>8} {a.get('ABSTAIN',0):>8}")
    
    # Category breakdown for best system
    best = all_metrics[0]  # B: Full+4action
    print(f"\nCategory Breakdown ({best['system']}):")
    print(f"{'Category':<20} {'N':>4} {'OK':>4} {'Rate':>8}")
    print("-"*40)
    for cat in sorted(best["categories"].keys()):
        s = best["categories"][cat]
        print(f"{cat:<20} {s['n']:>4} {s['ok']:>4} {s['ok']/s['n']*100:>7.1f}%")
    
    # ── Phase 5: Bootstrap CIs ──────────────────────────────────────────────
    print(f"\n{'='*110}")
    print("BOOTSTRAP CONFIDENCE INTERVALS (95%, n=1000)")
    print("="*110)
    
    for sys_name, sys_results in [("B: Full+4action", results_B),
                                    ("A: Full+binary", results_A),
                                    ("Baseline: Always Answer", results_AA)]:
        eu_fn = lambda r: np.mean([compute_utility(x["action"],x,"balanced") for x in r])
        acc_fn = lambda r: np.mean([x["ok"] for x in r])
        
        eu_lo, eu_hi = bootstrap_ci(sys_results, eu_fn)
        acc_lo, acc_hi = bootstrap_ci(sys_results, acc_fn)
        
        print(f"  {sys_name:<32} EU(bal): [{eu_lo:+.1f}, {eu_hi:+.1f}]  "
              f"Accept: [{acc_lo*100:.1f}%, {acc_hi*100:.1f}%]")
    
    # ── Phase 6: Key Ablation Comparisons ───────────────────────────────────
    print(f"\n{'='*110}")
    print("KEY ABLATION COMPARISONS")
    print("="*110)
    
    def eu_diff(a_results, b_results, cm="balanced"):
        eu_a = np.mean([compute_utility(r["action"],r,cm) for r in a_results])
        eu_b = np.mean([compute_utility(r["action"],r,cm) for r in b_results])
        return eu_a - eu_b
    
    print(f"""
  1. ACTION SPACE EFFECT (4-action vs binary, same features):
     4-action (B) accept: {m_B['acceptable_rate']*100:.1f}%  vs  Binary (A) accept: {m_A['acceptable_rate']*100:.1f}%
     EU diff (balanced): {eu_diff(results_B, results_A):+.1f}
     EU diff (high-stakes): {eu_diff(results_B, results_A, 'high_stakes'):+.1f}
     -> {'4-action WINS' if m_B['acceptable_rate'] > m_A['acceptable_rate'] else 'Binary wins or tie'}

  2. PRE-GEN vs POST-GEN (4-action, same features):
     Pre-gen (B) accept: {m_B['acceptable_rate']*100:.1f}%  vs  Post-gen (D) accept: {m_D['acceptable_rate']*100:.1f}%
     EU diff (balanced): {eu_diff(results_B, results_D):+.1f}
     -> {'Pre-gen WINS' if m_B['acceptable_rate'] > m_D['acceptable_rate'] else 'Post-gen wins or tie'}

  3. FEATURE FACTORIZATION (full vs single signal):
     Full (B) accept: {m_B['acceptable_rate']*100:.1f}%  vs  Entropy-only (E): {m_E['acceptable_rate']*100:.1f}%  vs  TypeHead-only (F): {m_F['acceptable_rate']*100:.1f}%
     EU diff full vs entropy: {eu_diff(results_B, results_E):+.1f}
     EU diff full vs typehead: {eu_diff(results_B, results_F):+.1f}
     -> {'Factorization WINS' if m_B['acceptable_rate'] > max(m_E['acceptable_rate'], m_F['acceptable_rate']) else 'Single signal competitive'}

  4. AWX vs ALWAYS ANSWER:
     AWX (B) accept: {m_B['acceptable_rate']*100:.1f}%  vs  Always Answer: {m_AA['acceptable_rate']*100:.1f}%
     EU diff (balanced): {eu_diff(results_B, results_AA):+.1f}
     EU diff (high-stakes): {eu_diff(results_B, results_AA, 'high_stakes'):+.1f}
""")
    
    # Save everything
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_size": len(test_data),
        "metrics": all_metrics,
        "feature_importance": ranked,
        "ablation_comparisons": {
            "4action_vs_binary_eu_balanced": eu_diff(results_B, results_A),
            "4action_vs_binary_eu_high": eu_diff(results_B, results_A, "high_stakes"),
            "pregen_vs_postgen_eu": eu_diff(results_B, results_D),
            "full_vs_entropy_eu": eu_diff(results_B, results_E),
            "full_vs_typehead_eu": eu_diff(results_B, results_F),
            "awx_vs_always_answer_eu": eu_diff(results_B, results_AA),
        },
    }
    
    with open("results/ablation_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print("Results saved to results/ablation_results.json")


if __name__ == "__main__":
    main()
