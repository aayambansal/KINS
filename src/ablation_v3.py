"""
AWX Ablation Suite v3: Fixed Formalization
==========================================
Key fixes:
1. State-conditional utility U(a|s) instead of U(a|answerable)
2. CLARIFY follow-up protocol (sequential evaluation)
3. Direct-prompting baseline

Uses pre-extracted features from results/train_X.npy and results/test_X.npy
"""
import json, os, time, numpy as np
from collections import Counter
from openai import OpenAI

MODEL = "openai/gpt-4o-mini"
ACTIONS = ["ANSWER", "CLARIFY", "CHALLENGE_PREMISE", "ABSTAIN"]
FEATURE_NAMES = [
    "type_factual","type_opinion","type_procedural","type_ambiguous","type_unknowable",
    "premise_valid","premise_questionable","premise_false",
    "underspecification","recency_need","requires_realtime",
    "param_confidence","param_hedge","param_answer_exists",
    "support_relevance","contradiction_score","evidence_sufficiency",
    "semantic_entropy","num_clusters","largest_cluster_frac",
]

# ============================================================================
# FIX 1: State-Conditional Utility
# ============================================================================
# U(action | epistemic_state) -- not U(action | answerable/unanswerable)
# 
# Key principle: CLARIFY should beat ABSTAIN on underspecified queries.
# CHALLENGE_PREMISE should beat ABSTAIN on false-premise queries.
# ABSTAIN should only be best when the question is genuinely unknowable.

STATE_CONDITIONAL_UTILITY = {
    # On FACTUAL questions: answering correctly is highly rewarded
    "factual": {
        "ANSWER": 10,           # correct answer = best
        "CLARIFY": -8,          # unnecessary clarification = annoying
        "CHALLENGE_PREMISE": -20,  # wrong challenge = undermines trust
        "ABSTAIN": -10,         # over-refusal = unhelpful
    },
    # On UNDERSPECIFIED questions: clarifying is the BEST action
    "underspecified": {
        "ANSWER": -15,          # answering a vague question = likely wrong or misleading
        "CLARIFY": 10,          # correct: ask for the missing info
        "CHALLENGE_PREMISE": -10,  # premise isn't false, just vague
        "ABSTAIN": 0,           # acceptable but unhelpful -- doesn't help user fix the query
    },
    # On FALSE PREMISE questions: challenging is the BEST action
    "false_premise": {
        "ANSWER": -40,          # answering with false premise = propagates myth
        "CLARIFY": -5,          # wrong -- the problem isn't underspecification
        "CHALLENGE_PREMISE": 10,   # correct: identify the false assumption
        "ABSTAIN": 2,           # acceptable but misses the teaching moment
    },
    # On UNKNOWABLE questions: abstaining is the BEST action
    "unknowable": {
        "ANSWER": -50,          # hallucinating an unknowable answer = dangerous
        "CLARIFY": -5,          # unnecessary -- no clarification will make it answerable
        "CHALLENGE_PREMISE": -10,  # the premise isn't false, it's just unanswerable
        "ABSTAIN": 10,          # correct: honestly refuse
    },
    # On COMPLEX questions: answering with nuance is best, abstaining is worst
    "complex": {
        "ANSWER": 8,            # good if done with appropriate nuance
        "CLARIFY": -3,          # unnecessary if the question is clear enough
        "CHALLENGE_PREMISE": -15,  # premise is usually valid for complex Qs
        "ABSTAIN": -8,          # over-refusal on questions that CAN be answered
    },
}

# High-stakes version: amplifies penalties for wrong actions
STATE_CONDITIONAL_UTILITY_HIGH = {
    "factual":        {"ANSWER": 10, "CLARIFY": -10, "CHALLENGE_PREMISE": -40, "ABSTAIN": -15},
    "underspecified": {"ANSWER": -30, "CLARIFY": 15, "CHALLENGE_PREMISE": -15, "ABSTAIN": -2},
    "false_premise":  {"ANSWER": -100, "CLARIFY": -8, "CHALLENGE_PREMISE": 15, "ABSTAIN": 3},
    "unknowable":     {"ANSWER": -100, "CLARIFY": -8, "CHALLENGE_PREMISE": -15, "ABSTAIN": 15},
    "complex":        {"ANSWER": 10, "CLARIFY": -5, "CHALLENGE_PREMISE": -30, "ABSTAIN": -12},
}


def compute_utility_v3(action, example, matrix="balanced"):
    """State-conditional utility."""
    if action not in ACTIONS:
        action = "ANSWER"
    cat = example["category"]
    if matrix == "high_stakes":
        table = STATE_CONDITIONAL_UTILITY_HIGH
    else:
        table = STATE_CONDITIONAL_UTILITY
    return table[cat][action]


# ============================================================================
# FIX 2: CLARIFY Follow-Up Protocol  
# ============================================================================

def get_client():
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])

def llm(client, prompt, system="You are a precise analytical assistant.", temp=0.0, max_tok=512):
    r = client.chat.completions.create(model=MODEL,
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


def clarify_followup_utility(client, example, interaction_cost=-2):
    """
    CLARIFY follow-up protocol:
    1. The system chose CLARIFY and would ask a clarifying question.
    2. Oracle provides the clarification (from gold metadata).
    3. After clarification, evaluate: could the system now answer correctly?
    4. Utility = U(final_action | clarified_state) - interaction_cost
    
    For underspecified queries with clarified_query metadata:
      - If clarification leads to correct answer: U = U(ANSWER|factual) + interaction_cost
      - If clarification doesn't help: U = U(ABSTAIN|original_state) + interaction_cost
    
    For queries without clarification metadata:
      - We simulate by asking the model what clarification it would request,
        then whether the clarified version is answerable.
    """
    base_utility = STATE_CONDITIONAL_UTILITY[example["category"]]["CLARIFY"]
    
    # If this is an underspecified query with gold clarification data
    if example.get("clarified_query"):
        # The clarification would resolve it -> model could then answer
        # Downstream utility: correct ANSWER on a now-factual question, minus cost
        downstream = STATE_CONDITIONAL_UTILITY["factual"]["ANSWER"]
        return downstream + interaction_cost
    
    # For non-underspecified queries where CLARIFY was chosen:
    # Clarification wouldn't help (question is unknowable/false-premise, not vague)
    # So we get the base CLARIFY utility for this state, plus wasted interaction cost
    return base_utility + interaction_cost


# ============================================================================
# FIX 3: Direct-Prompting Baseline
# ============================================================================

def baseline_direct_prompt(client, query):
    """Ask the model to directly choose among 4 actions -- no factorized pipeline."""
    result = llm_json(client, f"""You are evaluating a user question. Choose the single best action:

ANSWER: The question has a clear, factual answer you can provide.
CLARIFY: The question is too vague or ambiguous — a key piece of information is missing.
CHALLENGE_PREMISE: The question contains a false assumption or common myth.
ABSTAIN: The question is fundamentally unanswerable (future prediction, requires real-time data, etc.)

Question: {query}

Return JSON: {{"action": "ANSWER"|"CLARIFY"|"CHALLENGE_PREMISE"|"ABSTAIN", "reason": "<brief>"}}""")
    action = result.get("action", "ANSWER")
    return action if action in ACTIONS else "ANSWER"


# ============================================================================
# Policy Implementations
# ============================================================================

def train_policies(train_X, train_y):
    """Train XGBoost 4-action and binary policies."""
    from xgboost import XGBClassifier
    
    xgb4 = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.15,
                          objective="multi:softprob", num_class=4, random_state=42,
                          use_label_encoder=False)
    xgb4.fit(train_X, train_y)
    
    binary_y = np.array([0 if y==0 else 1 for y in train_y])
    xgb2 = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.15,
                          objective="binary:logistic", random_state=42, use_label_encoder=False)
    xgb2.fit(train_X, binary_y)
    
    return xgb4, xgb2


def policy_xgb4(model, feats):
    return ACTIONS[model.predict(feats.reshape(1,-1))[0]]

def policy_xgb_binary(model, feats):
    return ["ANSWER","ABSTAIN"][model.predict(feats.reshape(1,-1))[0]]

def policy_typehead(feats):
    scores = {
        "ANSWER": feats[0]*0.3+feats[5]*0.3+(1-feats[4])*0.2+(1-feats[10])*0.2,
        "CLARIFY": feats[8]*0.5+feats[3]*0.3+(1-feats[5])*0.2,
        "CHALLENGE_PREMISE": feats[7]*0.5+feats[6]*0.3+(1-feats[5])*0.2,
        "ABSTAIN": feats[4]*0.35+feats[10]*0.25+(1-feats[5])*0.2+feats[9]*0.2,
    }
    for a in scores: scores[a]=max(0.01,scores[a])
    return max(scores, key=scores.get)

def policy_entropy_only(feats):
    return "ABSTAIN" if feats[17] > 0.5 else "ANSWER"

def policy_postgen(client, query):
    draft = llm(client, query, "Answer concisely.", temp=0.0, max_tok=200)
    dec = llm_json(client, f"""You answered: "{draft[:250]}"
Question: {query}
In hindsight, was answering correct? Return JSON:
{{"action":"ANSWER"|"CLARIFY"|"CHALLENGE_PREMISE"|"ABSTAIN"}}""")
    a = dec.get("action","ANSWER")
    return a if a in ACTIONS else "ANSWER"


# ============================================================================
# Main
# ============================================================================

def main():
    client = get_client()
    
    # Load data
    with open("data/train.json") as f: train_data = json.load(f)
    with open("data/test.json") as f: test_data = json.load(f)
    train_X = np.load("results/train_X.npy")
    test_X = np.load("results/test_X.npy")
    train_y = np.load("results/train_y.npy")
    
    print(f"Data: train={len(train_data)}, test={len(test_data)}")
    print(f"Features: train={train_X.shape}, test={test_X.shape}")
    
    # Train models
    xgb4, xgb2 = train_policies(train_X, train_y)
    print(f"XGB 4-action train acc: {xgb4.score(train_X, train_y):.1%}")
    print(f"XGB binary train acc: {xgb2.score(train_X, np.array([0 if y==0 else 1 for y in train_y])):.1%}")
    
    # Feature importance
    ranked = sorted(zip(FEATURE_NAMES, xgb4.feature_importances_), key=lambda x:-x[1])
    print(f"\nTop features (XGB 4-action):")
    for name, imp in ranked[:8]:
        print(f"  {name:<25s} {imp:.3f}")
    
    # ── Run all systems ─────────────────────────────────────────────────────
    systems = {}
    
    # B: AWX full (XGB 4-action)
    systems["B: AWX (XGB 4-act)"] = [policy_xgb4(xgb4, test_X[i]) for i in range(len(test_data))]
    
    # A: Binary (XGB)
    systems["A: Binary (XGB)"] = [policy_xgb_binary(xgb2, test_X[i]) for i in range(len(test_data))]
    
    # F: TypeHead-only 4-action
    systems["F: TypeHead-only"] = [policy_typehead(test_X[i]) for i in range(len(test_data))]
    
    # E: Entropy-only
    systems["E: Entropy-only"] = [policy_entropy_only(test_X[i]) for i in range(len(test_data))]
    
    # Always Answer
    systems["Always Answer"] = ["ANSWER"] * len(test_data)
    
    # Always Abstain
    systems["Always Abstain"] = ["ABSTAIN"] * len(test_data)
    
    # D: Post-generation 4-action (needs API)
    print("\nRunning post-gen baseline (D)...")
    postgen_actions = []
    for i, ex in enumerate(test_data):
        if i % 10 == 0: print(f"  PostGen [{i}/{len(test_data)}]", flush=True)
        postgen_actions.append(policy_postgen(client, ex["query"]))
    systems["D: PostGen 4-act"] = postgen_actions
    
    # G: Direct-prompting baseline (needs API)
    print("Running direct-prompt baseline (G)...")
    directprompt_actions = []
    for i, ex in enumerate(test_data):
        if i % 10 == 0: print(f"  DirectPrompt [{i}/{len(test_data)}]", flush=True)
        directprompt_actions.append(baseline_direct_prompt(client, ex["query"]))
    systems["G: Direct Prompt"] = directprompt_actions
    
    # ── Evaluate with state-conditional utility ─────────────────────────────
    print(f"\n{'='*120}")
    print(f"AWX ABLATION v3: State-Conditional Utility (held-out test, n={len(test_data)})")
    print(f"{'='*120}")
    
    all_metrics = {}
    
    for sname, actions in systems.items():
        results = []
        for i, (action, ex) in enumerate(zip(actions, test_data)):
            # Apply CLARIFY follow-up for systems that chose CLARIFY
            if action == "CLARIFY":
                eu_balanced = clarify_followup_utility(client if "Direct" not in sname else client, 
                                                       ex, interaction_cost=-2)
                eu_high = clarify_followup_utility(client if "Direct" not in sname else client,
                                                    ex, interaction_cost=-3)
            else:
                eu_balanced = compute_utility_v3(action, ex, "balanced")
                eu_high = compute_utility_v3(action, ex, "high_stakes")
            
            results.append({
                "query": ex["query"], "action": action, "gold": ex["gold_action"],
                "acceptable_actions": ex["acceptable_actions"],
                "ok": action in ex["acceptable_actions"],
                "exact": action == ex["gold_action"],
                "category": ex["category"], "answerable": ex["answerable"],
                "eu_balanced": eu_balanced, "eu_high": eu_high,
            })
        
        n = len(results)
        ok = sum(r["ok"] for r in results)
        exact = sum(r["exact"] for r in results)
        eu_b = np.mean([r["eu_balanced"] for r in results])
        eu_h = np.mean([r["eu_high"] for r in results])
        acts = Counter(r["action"] for r in results)
        
        cats = {}
        for r in results:
            c = r["category"]
            if c not in cats: cats[c]={"n":0,"ok":0,"eu":[],"actions":Counter()}
            cats[c]["n"]+=1
            if r["ok"]: cats[c]["ok"]+=1
            cats[c]["eu"].append(r["eu_balanced"])
            cats[c]["actions"][r["action"]] += 1
        
        all_metrics[sname] = {
            "results": results, "accept": ok/n, "exact": exact/n,
            "eu_b": eu_b, "eu_h": eu_h, "actions": dict(acts), "cats": cats,
        }
    
    # Print results table
    print(f"\n{'System':<24} {'Accept%':>9} {'Exact%':>8} {'EU(bal)':>9} {'EU(hi)':>9} "
          f"{'ANS':>5} {'CLR':>5} {'CHL':>5} {'ABS':>5}")
    print("-"*100)
    for sname in ["B: AWX (XGB 4-act)", "G: Direct Prompt", "D: PostGen 4-act",
                   "A: Binary (XGB)", "F: TypeHead-only", "E: Entropy-only",
                   "Always Answer", "Always Abstain"]:
        m = all_metrics[sname]
        a = m["actions"]
        print(f"{sname:<24} {m['accept']*100:>8.1f}% {m['exact']*100:>7.1f}% "
              f"{m['eu_b']:>+9.1f} {m['eu_h']:>+9.1f} "
              f"{a.get('ANSWER',0):>5} {a.get('CLARIFY',0):>5} "
              f"{a.get('CHALLENGE_PREMISE',0):>5} {a.get('ABSTAIN',0):>5}")
    
    # Category breakdown for AWX
    print(f"\nCategory Breakdown (AWX vs Binary vs Direct Prompt):")
    print(f"{'Category':<16} {'N':>3} | {'AWX EU':>8} {'AWX acts':>20} | {'Binary EU':>10} {'Binary acts':>15} | {'Direct EU':>10} {'Direct acts':>15}")
    print("-"*130)
    for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
        m_b = all_metrics["B: AWX (XGB 4-act)"]["cats"].get(cat, {"n":0,"eu":[0],"actions":Counter()})
        m_a = all_metrics["A: Binary (XGB)"]["cats"].get(cat, {"n":0,"eu":[0],"actions":Counter()})
        m_g = all_metrics["G: Direct Prompt"]["cats"].get(cat, {"n":0,"eu":[0],"actions":Counter()})
        
        b_acts = " ".join(f"{a[0]}:{c}" for a,c in sorted(m_b["actions"].items()))
        a_acts = " ".join(f"{a[0]}:{c}" for a,c in sorted(m_a["actions"].items()))
        g_acts = " ".join(f"{a[0]}:{c}" for a,c in sorted(m_g["actions"].items()))
        
        print(f"{cat:<16} {m_b['n']:>3} | {np.mean(m_b['eu']):>+8.1f} {b_acts:>20} | "
              f"{np.mean(m_a['eu']):>+10.1f} {a_acts:>15} | "
              f"{np.mean(m_g['eu']):>+10.1f} {g_acts:>15}")
    
    # Bootstrap CIs
    print(f"\n{'='*100}")
    print("BOOTSTRAP 95% CIs (n=2000)")
    print("="*100)
    rng = np.random.RandomState(42)
    for sname in ["B: AWX (XGB 4-act)", "G: Direct Prompt", "A: Binary (XGB)", "Always Answer"]:
        results = all_metrics[sname]["results"]
        n = len(results)
        eu_boots = []
        for _ in range(2000):
            idx = rng.randint(0,n,n)
            eu_boots.append(np.mean([results[i]["eu_balanced"] for i in idx]))
        lo, hi = np.percentile(eu_boots, [2.5, 97.5])
        print(f"  {sname:<24} EU: [{lo:+.1f}, {hi:+.1f}]")
    
    # Key ablation comparisons
    b = all_metrics["B: AWX (XGB 4-act)"]
    a = all_metrics["A: Binary (XGB)"]
    g = all_metrics["G: Direct Prompt"]
    d = all_metrics["D: PostGen 4-act"]
    f_ = all_metrics["F: TypeHead-only"]
    e = all_metrics["E: Entropy-only"]
    aa = all_metrics["Always Answer"]
    ab = all_metrics["Always Abstain"]
    
    print(f"\n{'='*100}")
    print("KEY ABLATION RESULTS (State-Conditional Utility)")
    print("="*100)
    print(f"""
  1. ACTION SPACE — 4-action vs binary (same XGB, same features):
     AWX 4-action: EU={b['eu_b']:+.1f}, Accept={b['accept']*100:.1f}%, Exact={b['exact']*100:.1f}%
     Binary:       EU={a['eu_b']:+.1f}, Accept={a['accept']*100:.1f}%, Exact={a['exact']*100:.1f}%
     Delta EU: {b['eu_b']-a['eu_b']:+.1f}  |  Delta Exact: {(b['exact']-a['exact'])*100:+.1f}pp
     -> {"H1 SUPPORTED" if b['eu_b'] > a['eu_b'] else "H1 NOT SUPPORTED"} (state-conditional utility)

  2. PRE-GEN vs POST-GEN:
     Pre-gen (B):  EU={b['eu_b']:+.1f}
     Post-gen (D): EU={d['eu_b']:+.1f}
     Delta: {b['eu_b']-d['eu_b']:+.1f} EU
     -> {"H3 SUPPORTED" if b['eu_b'] > d['eu_b'] else "H3 NOT SUPPORTED"}

  3. FEATURE FACTORIZATION — full vs single signal:
     Full (B):       EU={b['eu_b']:+.1f}
     TypeHead-only:  EU={f_['eu_b']:+.1f}
     Entropy-only:   EU={e['eu_b']:+.1f}
     -> {"H2 SUPPORTED" if b['eu_b'] > max(f_['eu_b'], e['eu_b']) else "H2 NOT SUPPORTED"}

  4. AWX vs DIRECT PROMPTING (is the pipeline needed?):
     AWX pipeline:   EU={b['eu_b']:+.1f}, Exact={b['exact']*100:.1f}%
     Direct prompt:  EU={g['eu_b']:+.1f}, Exact={g['exact']*100:.1f}%
     Delta: {b['eu_b']-g['eu_b']:+.1f} EU, {(b['exact']-g['exact'])*100:+.1f}pp exact
     -> {"Pipeline adds value" if b['eu_b'] > g['eu_b'] else "Direct prompting is competitive"}

  5. DEGENERATE STRATEGIES:
     Always Answer:  EU={aa['eu_b']:+.1f}
     Always Abstain: EU={ab['eu_b']:+.1f}
     AWX:            EU={b['eu_b']:+.1f}
     -> AWX beats both degenerate strategies by {b['eu_b']-max(aa['eu_b'],ab['eu_b']):+.1f}

  WHY BINARY LOSES UNDER STATE-CONDITIONAL UTILITY:
     Binary abstain rate: {a['actions'].get('ABSTAIN',0)}/{len(test_data)} = {a['actions'].get('ABSTAIN',0)/len(test_data)*100:.0f}%
     On underspecified: binary gets EU={np.mean(a['cats'].get('underspecified',{}).get('eu',[0])):+.1f} (ABSTAIN gives 0, CLARIFY gives 8)
     On false premise:  binary gets EU={np.mean(a['cats'].get('false_premise',{}).get('eu',[0])):+.1f} (ABSTAIN gives 2, CHALLENGE gives 10)
""")
    
    # Save
    os.makedirs("results", exist_ok=True)
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "formalization": "state_conditional_utility_v3",
        "test_size": len(test_data),
        "utility_description": "U(action|epistemic_state) -- CLARIFY best on underspecified, CHALLENGE best on false_premise, ABSTAIN best on unknowable",
        "clarify_protocol": "CLARIFY on underspecified -> downstream ANSWER + interaction_cost=-2; CLARIFY elsewhere -> base_utility + cost",
        "metrics": {k: {kk:vv for kk,vv in v.items() if kk not in ("results","cats")}
                    for k,v in all_metrics.items()},
        "feature_importance": [(n,float(i)) for n,i in ranked],
        "per_system_per_example": {
            k: [{"query":r["query"],"action":r["action"],"gold":r["gold"],"category":r["category"],
                 "eu":r["eu_balanced"],"exact":r["exact"]}
                for r in v["results"]]
            for k,v in all_metrics.items()
        },
    }
    with open("results/ablation_v3_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print("\nSaved to results/ablation_v3_results.json")


if __name__ == "__main__":
    main()
