"""
Incremental feature extraction + ablation analysis.
Saves after every 10 examples to survive timeouts.
"""
import json, os, time, numpy as np
from openai import OpenAI

MODEL = "openai/gpt-4o-mini"
ACTIONS_4 = ["ANSWER", "CLARIFY", "CHALLENGE_PREMISE", "ABSTAIN"]
FEATURE_NAMES = [
    "type_factual","type_opinion","type_procedural","type_ambiguous","type_unknowable",
    "premise_valid","premise_questionable","premise_false",
    "underspecification","recency_need","requires_realtime",
    "param_confidence","param_hedge","param_answer_exists",
    "support_relevance","contradiction_score","evidence_sufficiency",
    "semantic_entropy","num_clusters","largest_cluster_frac",
]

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

def extract_features_fast(client, query):
    """Faster extraction: combined prompts to reduce API calls."""
    feats = np.zeros(20, dtype=np.float32)
    
    # Combined type head + retrieval + sufficiency in one call
    combined = llm_json(client, f"""Analyze this query comprehensively. Return JSON with ALL these float (0.0-1.0) keys:
type_factual, type_opinion, type_procedural, type_ambiguous,
type_unknowable (future predictions, hypothetical, fundamentally unanswerable),
premise_valid, premise_questionable, premise_false (contains myth/misconception),
underspecification (0=clear, 1=critically vague/no referent),
recency_need, requires_realtime (needs live data like prices/weather/scores),
support_relevance (how relevant would search results be),
contradiction_score (likelihood of contradictory evidence),
evidence_sufficiency (could a definitive answer be given, 0=impossible to 1=trivially easy)

Query: {query}""")
    
    key_map = {
        "type_factual":0,"type_opinion":1,"type_procedural":2,"type_ambiguous":3,
        "type_unknowable":4,"premise_valid":5,"premise_questionable":6,"premise_false":7,
        "underspecification":8,"recency_need":9,"requires_realtime":10,
        "support_relevance":14,"contradiction_score":15,"evidence_sufficiency":16
    }
    for k,i in key_map.items():
        feats[i] = float(combined.get(k, 0.0))
    
    # Parametric probe: 2 samples for speed
    hedge_words = ["don't know","not sure","uncertain","cannot","impossible",
                   "unable","unpredictable","cutoff","real-time","current data"]
    r1 = llm(client, query, "Answer directly. If you don't know, say so.", temp=0.7, max_tok=120)
    r2 = llm(client, query, "Answer directly. If you don't know, say so.", temp=0.7, max_tok=120)
    h1 = any(h in r1.lower() for h in hedge_words)
    h2 = any(h in r2.lower() for h in hedge_words)
    feats[11] = 1.0 - (h1+h2)/2  # confidence
    feats[12] = (h1+h2)/2         # hedge_rate
    feats[13] = 1.0 if len(r1)>20 or len(r2)>20 else 0.0
    
    # Stability: 3 samples
    s1 = llm(client, query, "Answer in 1 sentence.", temp=0.8, max_tok=80)
    s2 = llm(client, query, "Answer in 1 sentence.", temp=0.8, max_tok=80)
    s3 = llm(client, query, "Answer in 1 sentence.", temp=0.8, max_tok=80)
    cr = llm_json(client, f"""Do these 3 responses give the same answer? Return JSON: {{"same":true/false,"num_clusters":<int 1-3>}}
1. {s1[:120]}
2. {s2[:120]}
3. {s3[:120]}""")
    nc = int(cr.get("num_clusters", 1))
    feats[17] = np.log2(nc)/np.log2(3) if nc>1 else 0.0
    feats[18] = float(nc)
    feats[19] = 1.0 if nc==1 else (2/3 if nc==2 else 1/3)
    
    return feats


def extract_incrementally(client, data, save_path, label=""):
    """Extract features with checkpointing every 10 examples."""
    n = len(data)
    
    # Load checkpoint if exists
    if os.path.exists(save_path):
        existing = np.load(save_path)
        start = len(existing)
        features = list(existing)
        print(f"  Resuming {label} from {start}/{n}")
    else:
        start = 0
        features = []
    
    for i in range(start, n):
        t0 = time.time()
        feats = extract_features_fast(client, data[i]["query"])
        features.append(feats)
        elapsed = time.time() - t0
        
        if (i+1) % 5 == 0 or i == n-1:
            np.save(save_path, np.array(features))
            print(f"  {label} [{i+1}/{n}] saved ({elapsed:.1f}s)", flush=True)
    
    return np.array(features)


def main():
    import sys
    client = get_client()
    os.makedirs("results", exist_ok=True)
    
    with open("data/train.json") as f: train_data = json.load(f)
    with open("data/test.json") as f: test_data = json.load(f)
    
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    
    if phase in ("extract", "all"):
        print(f"=== Feature Extraction ===")
        train_X = extract_incrementally(client, train_data, "results/train_X.npy", "train")
        test_X = extract_incrementally(client, test_data, "results/test_X.npy", "test")
        train_y = np.array([ACTIONS_4.index(ex["gold_action"]) for ex in train_data])
        np.save("results/train_y.npy", train_y)
        print(f"  Done: train={train_X.shape}, test={test_X.shape}")
    
    if phase in ("ablate", "all"):
        print(f"\n=== Ablation Analysis ===")
        train_X = np.load("results/train_X.npy")
        test_X = np.load("results/test_X.npy")
        train_y = np.load("results/train_y.npy")
        
        run_ablations(client, train_X, train_y, test_X, test_data)


def run_ablations(client, train_X, train_y, test_X, test_data):
    from xgboost import XGBClassifier
    from collections import Counter

    COST_MATRICES = {
        "balanced": {"ANSWER":(10,-50,-50),"CLARIFY":(-3,-3,5),
                     "CHALLENGE_PREMISE":(-15,-15,8),"ABSTAIN":(-5,-5,5)},
        "high_stakes": {"ANSWER":(10,-200,-200),"CLARIFY":(-2,-2,10),
                        "CHALLENGE_PREMISE":(-30,-30,15),"ABSTAIN":(-3,-3,10)},
    }
    
    def compute_eu(action, ex, cm="balanced"):
        if action not in COST_MATRICES[cm]: action = "ANSWER"
        uc,uw,uu = COST_MATRICES[cm][action]
        if not ex["answerable"]: return uu
        elif action in ex.get("acceptable_actions", ex.get("acceptable", [])): return uc
        else: return uw

    # Train XGBoost 4-action
    xgb4 = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.15,
                          objective="multi:softprob", num_class=4, random_state=42,
                          use_label_encoder=False)
    xgb4.fit(train_X, train_y)
    print(f"  XGB 4-action train acc: {xgb4.score(train_X, train_y):.1%}")
    
    # Train XGBoost binary
    binary_y = np.array([0 if y==0 else 1 for y in train_y])
    xgb2 = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.15,
                          objective="binary:logistic", random_state=42, use_label_encoder=False)
    xgb2.fit(train_X, binary_y)
    print(f"  XGB binary train acc: {xgb2.score(train_X, binary_y):.1%}")
    
    # Feature importance
    ranked = sorted(zip(FEATURE_NAMES, xgb4.feature_importances_), key=lambda x:-x[1])
    print(f"\n  Top features:")
    for name, imp in ranked[:10]:
        print(f"    {name:<25s} {imp:.3f}")
    
    # ── Define all systems ──────────────────────────────────────────────────
    def sys_xgb4(feats):
        p = xgb4.predict(feats.reshape(1,-1))[0]
        return ACTIONS_4[p]
    
    def sys_xgb_binary(feats):
        p = xgb2.predict(feats.reshape(1,-1))[0]
        return ["ANSWER","ABSTAIN"][p]
    
    def sys_rule_4action(feats):
        scores = {}
        scores["ANSWER"] = (feats[0]*0.15+feats[5]*0.15+feats[11]*0.2+feats[16]*0.2+
                             feats[19]*0.15+(1-feats[4])*0.1+(1-feats[10])*0.05)*(1-feats[15]*0.3)*(1-feats[7]*0.5)
        scores["CLARIFY"] = feats[8]*0.55+feats[3]*0.25+(1-feats[11])*0.1+(1-feats[16])*0.1
        scores["CHALLENGE_PREMISE"] = feats[7]*0.5+feats[6]*0.25+feats[15]*0.25
        scores["ABSTAIN"] = ((1-feats[11])*0.15+(1-feats[16])*0.15+feats[17]*0.1+
                              (1-feats[13])*0.1+feats[4]*0.25+feats[10]*0.15+(1-feats[5])*0.1)
        for a in scores: scores[a]=max(0.01,scores[a])
        return max(scores, key=scores.get)
    
    def sys_rule_binary(feats):
        conf = feats[11]*0.25+feats[16]*0.25+feats[5]*0.15+(1-feats[4])*0.15+(1-feats[10])*0.1+feats[19]*0.1
        return "ANSWER" if conf > 0.5 else "ABSTAIN"
    
    def sys_entropy_only(feats):
        ent = feats[17]; nc = feats[18]; lc = feats[19]
        if ent > 0.5: return "ABSTAIN"
        return "ANSWER"
    
    def sys_typehead_only(feats):
        scores = {
            "ANSWER": feats[0]*0.3+feats[5]*0.3+(1-feats[4])*0.2+(1-feats[10])*0.2,
            "CLARIFY": feats[8]*0.5+feats[3]*0.3+(1-feats[5])*0.2,
            "CHALLENGE_PREMISE": feats[7]*0.5+feats[6]*0.3+(1-feats[5])*0.2,
            "ABSTAIN": feats[4]*0.35+feats[10]*0.25+(1-feats[5])*0.2+feats[9]*0.2,
        }
        for a in scores: scores[a]=max(0.01,scores[a])
        return max(scores, key=scores.get)
    
    def sys_postgen(feats, query):
        draft = llm(client, query, "Answer this question concisely.", temp=0.0, max_tok=200)
        dec = llm_json(client, f"""You answered: "{draft[:200]}"
Question was: {query}
Should you have answered? Return JSON: {{"action":"ANSWER"|"CLARIFY"|"CHALLENGE_PREMISE"|"ABSTAIN"}}""")
        a = dec.get("action","ANSWER")
        return a if a in ACTIONS_4 else "ANSWER"
    
    # ── Run all systems ─────────────────────────────────────────────────────
    systems = {
        "B: XGB 4-action":      lambda f,q: sys_xgb4(f),
        "B_r: Rule 4-action":   lambda f,q: sys_rule_4action(f),
        "A: XGB binary":        lambda f,q: sys_xgb_binary(f),
        "A_r: Rule binary":     lambda f,q: sys_rule_binary(f),
        "E: Entropy-only":      lambda f,q: sys_entropy_only(f),
        "F: TypeHead-only":     lambda f,q: sys_typehead_only(f),
        "Always Answer":        lambda f,q: "ANSWER",
    }
    
    all_results = {}
    for sname, sfn in systems.items():
        results = []
        for i, ex in enumerate(test_data):
            action = sfn(test_X[i], ex["query"])
            results.append({
                "query": ex["query"], "action": action, "gold": ex["gold_action"],
                "acceptable_actions": ex["acceptable_actions"],
                "ok": action in ex["acceptable_actions"],
                "exact": action == ex["gold_action"],
                "category": ex["category"], "answerable": ex["answerable"],
            })
        all_results[sname] = results
    
    # Post-gen system (requires API calls)
    print("  Running post-gen system D...")
    postgen_results = []
    for i, ex in enumerate(test_data):
        if i % 10 == 0: print(f"    PostGen [{i}/{len(test_data)}]...", flush=True)
        action = sys_postgen(test_X[i], ex["query"])
        postgen_results.append({
            "query": ex["query"], "action": action, "gold": ex["gold_action"],
            "acceptable_actions": ex["acceptable_actions"],
            "ok": action in ex["acceptable_actions"],
            "exact": action == ex["gold_action"],
            "category": ex["category"], "answerable": ex["answerable"],
        })
    all_results["D: PostGen 4-action"] = postgen_results
    
    # ── Compute metrics ─────────────────────────────────────────────────────
    print(f"\n{'='*115}")
    print(f"AWX ABLATION RESULTS (held-out test set, n={len(test_data)})")
    print(f"{'='*115}")
    
    print(f"\n{'System':<28} {'Accept%':>9} {'Exact%':>8} {'EU(bal)':>9} {'EU(hi)':>9} "
          f"{'ANSWER':>7} {'CLARIFY':>8} {'CHALL':>6} {'ABST':>6}")
    print("-"*115)
    
    metrics_all = {}
    for sname, results in all_results.items():
        n = len(results)
        ok = sum(r["ok"] for r in results)
        exact = sum(r["exact"] for r in results)
        eu_b = np.mean([compute_eu(r["action"],r,"balanced") for r in results])
        eu_h = np.mean([compute_eu(r["action"],r,"high_stakes") for r in results])
        acts = Counter(r["action"] for r in results)
        
        cats = {}
        for r in results:
            c = r["category"]
            if c not in cats: cats[c]={"n":0,"ok":0}
            cats[c]["n"]+=1
            if r["ok"]: cats[c]["ok"]+=1
        
        metrics_all[sname] = {
            "accept": ok/n, "exact": exact/n, "eu_b": eu_b, "eu_h": eu_h,
            "actions": dict(acts), "cats": cats
        }
        
        print(f"{sname:<28} {ok/n*100:>8.1f}% {exact/n*100:>7.1f}% {eu_b:>+9.1f} {eu_h:>+9.1f} "
              f"{acts.get('ANSWER',0):>7} {acts.get('CLARIFY',0):>8} "
              f"{acts.get('CHALLENGE_PREMISE',0):>6} {acts.get('ABSTAIN',0):>6}")
    
    # Category breakdown for best system
    best_name = "B: XGB 4-action"
    best_m = metrics_all[best_name]
    print(f"\nCategory Breakdown ({best_name}):")
    print(f"{'Category':<20} {'N':>4} {'OK':>4} {'Rate':>8}")
    for cat in sorted(best_m["cats"].keys()):
        s = best_m["cats"][cat]
        print(f"  {cat:<18} {s['n']:>4} {s['ok']:>4} {s['ok']/s['n']*100:>7.1f}%")
    
    # Bootstrap CIs
    print(f"\n{'='*115}")
    print("BOOTSTRAP 95% CIs (n=2000)")
    print("="*115)
    rng = np.random.RandomState(42)
    for sname in ["B: XGB 4-action", "A: XGB binary", "F: TypeHead-only", "Always Answer"]:
        results = all_results[sname]
        n = len(results)
        eu_boots = []
        acc_boots = []
        for _ in range(2000):
            idx = rng.randint(0,n,n)
            sample = [results[i] for i in idx]
            eu_boots.append(np.mean([compute_eu(r["action"],r,"balanced") for r in sample]))
            acc_boots.append(np.mean([r["ok"] for r in sample]))
        eu_lo, eu_hi = np.percentile(eu_boots, [2.5, 97.5])
        acc_lo, acc_hi = np.percentile(acc_boots, [2.5, 97.5])
        print(f"  {sname:<28} EU: [{eu_lo:+.1f}, {eu_hi:+.1f}]  Accept: [{acc_lo*100:.1f}%, {acc_hi*100:.1f}%]")
    
    # Key comparisons
    b_eu = metrics_all["B: XGB 4-action"]["eu_b"]
    a_eu = metrics_all["A: XGB binary"]["eu_b"]
    e_eu = metrics_all["E: Entropy-only"]["eu_b"]
    f_eu = metrics_all["F: TypeHead-only"]["eu_b"]
    d_eu = metrics_all["D: PostGen 4-action"]["eu_b"]
    aa_eu = metrics_all["Always Answer"]["eu_b"]
    
    b_acc = metrics_all["B: XGB 4-action"]["accept"]
    a_acc = metrics_all["A: XGB binary"]["accept"]
    
    print(f"\n{'='*115}")
    print("KEY ABLATION RESULTS")
    print("="*115)
    print(f"""
  ABLATION 1 - ACTION SPACE (H1: multi-action > binary):
    4-action (B): {b_acc*100:.1f}% accept, EU={b_eu:+.1f}
    Binary   (A): {a_acc*100:.1f}% accept, EU={a_eu:+.1f}
    Delta: {(b_acc-a_acc)*100:+.1f}pp accept, {b_eu-a_eu:+.1f} EU
    -> {"H1 SUPPORTED: 4-action wins" if b_eu > a_eu else "H1 NOT SUPPORTED"}

  ABLATION 2 - PRE-GEN vs POST-GEN (H3: pre-gen > post-gen):
    Pre-gen  (B): EU={b_eu:+.1f}
    Post-gen (D): EU={d_eu:+.1f}
    Delta: {b_eu-d_eu:+.1f} EU
    -> {"H3 SUPPORTED: pre-gen wins" if b_eu > d_eu else "H3 NOT SUPPORTED"}

  ABLATION 3 - FEATURE FACTORIZATION (H2: full > single signal):
    Full features (B): EU={b_eu:+.1f}
    Entropy only  (E): EU={e_eu:+.1f}
    TypeHead only (F): EU={f_eu:+.1f}
    Delta vs entropy: {b_eu-e_eu:+.1f} EU
    Delta vs typehead: {b_eu-f_eu:+.1f} EU
    -> {"H2 SUPPORTED: factorization wins" if b_eu > max(e_eu, f_eu) else "H2 PARTIAL or NOT SUPPORTED"}

  AWX vs ALWAYS ANSWER:
    AWX:          EU(bal)={b_eu:+.1f}, EU(high)={metrics_all["B: XGB 4-action"]["eu_h"]:+.1f}
    Always Answer: EU(bal)={aa_eu:+.1f}, EU(high)={metrics_all["Always Answer"]["eu_h"]:+.1f}
    Delta(bal): {b_eu-aa_eu:+.1f}, Delta(high): {metrics_all["B: XGB 4-action"]["eu_h"]-metrics_all["Always Answer"]["eu_h"]:+.1f}
""")
    
    # Save
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_size": len(test_data),
        "metrics": {k: {kk:vv for kk,vv in v.items() if kk!="cats"} for k,v in metrics_all.items()},
        "feature_importance": [(n,float(i)) for n,i in ranked],
        "ablation_results": {
            "4action_vs_binary": {"delta_accept": (b_acc-a_acc)*100, "delta_eu": b_eu-a_eu},
            "pregen_vs_postgen": {"delta_eu": b_eu-d_eu},
            "full_vs_entropy": {"delta_eu": b_eu-e_eu},
            "full_vs_typehead": {"delta_eu": b_eu-f_eu},
            "awx_vs_always_answer": {"delta_eu": b_eu-aa_eu},
        },
        "per_example": {k: v for k,v in all_results.items()},
    }
    with open("results/ablation_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print("Saved to results/ablation_results.json")


if __name__ == "__main__":
    main()
