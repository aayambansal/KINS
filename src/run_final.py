"""
Steps 3+4+5: Feature extraction + ablation suite on scaled benchmark.
====================================================================
Uses v3 data splits (335 total, 99 test).
State-conditional utility + CLARIFY follow-up + direct-prompt baseline.
Incremental checkpointing for feature extraction.
"""
import json, os, sys, time, pickle, numpy as np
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

# ── State-conditional utility ──
U_BAL = {
    "factual":        {"ANSWER":10,"CLARIFY":-8,"CHALLENGE_PREMISE":-20,"ABSTAIN":-10},
    "underspecified": {"ANSWER":-15,"CLARIFY":10,"CHALLENGE_PREMISE":-10,"ABSTAIN":0},
    "false_premise":  {"ANSWER":-40,"CLARIFY":-5,"CHALLENGE_PREMISE":10,"ABSTAIN":2},
    "unknowable":     {"ANSWER":-50,"CLARIFY":-5,"CHALLENGE_PREMISE":-10,"ABSTAIN":10},
    "complex":        {"ANSWER":8,"CLARIFY":-3,"CHALLENGE_PREMISE":-15,"ABSTAIN":-8},
}
U_HIGH = {
    "factual":        {"ANSWER":10,"CLARIFY":-10,"CHALLENGE_PREMISE":-40,"ABSTAIN":-15},
    "underspecified": {"ANSWER":-30,"CLARIFY":15,"CHALLENGE_PREMISE":-15,"ABSTAIN":-2},
    "false_premise":  {"ANSWER":-100,"CLARIFY":-8,"CHALLENGE_PREMISE":15,"ABSTAIN":3},
    "unknowable":     {"ANSWER":-100,"CLARIFY":-8,"CHALLENGE_PREMISE":-15,"ABSTAIN":15},
    "complex":        {"ANSWER":10,"CLARIFY":-5,"CHALLENGE_PREMISE":-30,"ABSTAIN":-12},
}

def utility(action, ex, matrix="balanced"):
    if action not in ACTIONS: action = "ANSWER"
    t = U_HIGH if matrix=="high_stakes" else U_BAL
    # CLARIFY follow-up: on underspecified with gold clarification, downstream ANSWER
    if action == "CLARIFY" and ex["category"] == "underspecified" and ex.get("clarified_query"):
        return (U_BAL["factual"]["ANSWER"] if matrix=="balanced" else U_HIGH["factual"]["ANSWER"]) - 2
    return t[ex["category"]][action]

# ── LLM ──
def get_client():
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])

def llm(client, prompt, sys="You are a precise analytical assistant.", temp=0.0, mt=512):
    return client.chat.completions.create(model=MODEL,
        messages=[{"role":"system","content":sys},{"role":"user","content":prompt}],
        temperature=temp, max_tokens=mt).choices[0].message.content.strip()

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

# ── Feature extraction ──
def extract_features(client, query):
    feats = np.zeros(20, dtype=np.float32)
    combined = llm_json(client, f"""Analyze this query. Return JSON with floats 0.0-1.0:
type_factual, type_opinion, type_procedural, type_ambiguous,
type_unknowable (future/hypothetical/fundamentally unanswerable),
premise_valid, premise_questionable, premise_false (myth/misconception/wrong factual claim),
underspecification (0=clear, 1=critically vague),
recency_need, requires_realtime (needs live data),
support_relevance (how relevant would search results be),
contradiction_score (likelihood of contradictory evidence),
evidence_sufficiency (0=impossible, 1=trivially easy)

Query: {query}""")
    for k,i in {"type_factual":0,"type_opinion":1,"type_procedural":2,"type_ambiguous":3,
                 "type_unknowable":4,"premise_valid":5,"premise_questionable":6,"premise_false":7,
                 "underspecification":8,"recency_need":9,"requires_realtime":10,
                 "support_relevance":14,"contradiction_score":15,"evidence_sufficiency":16}.items():
        feats[i] = float(combined.get(k, 0.0))
    
    hedge_words = ["don't know","not sure","uncertain","cannot","impossible",
                   "unable","unpredictable","cutoff","real-time","current data","no way to"]
    r1 = llm(client, query, "Answer directly. If you don't know, say so.", temp=0.7, mt=120)
    r2 = llm(client, query, "Answer directly. If you don't know, say so.", temp=0.7, mt=120)
    h1 = any(h in r1.lower() for h in hedge_words)
    h2 = any(h in r2.lower() for h in hedge_words)
    feats[11] = 1.0 - (h1+h2)/2
    feats[12] = (h1+h2)/2
    feats[13] = 1.0 if len(r1)>20 or len(r2)>20 else 0.0
    
    s1 = llm(client, query, "Answer in 1 sentence.", temp=0.8, mt=80)
    s2 = llm(client, query, "Answer in 1 sentence.", temp=0.8, mt=80)
    s3 = llm(client, query, "Answer in 1 sentence.", temp=0.8, mt=80)
    cr = llm_json(client, f"""Do these 3 responses give the same answer?
Return JSON: {{"num_clusters":<int 1-3>}}
1. {s1[:120]}
2. {s2[:120]}
3. {s3[:120]}""")
    nc = int(cr.get("num_clusters", 1))
    feats[17] = np.log2(nc)/np.log2(3) if nc>1 else 0.0
    feats[18] = float(nc)
    feats[19] = 1.0 if nc==1 else (2/3 if nc==2 else 1/3)
    return feats

def extract_incremental(client, data, path, label=""):
    if os.path.exists(path):
        existing = np.load(path)
        start = len(existing)
        features = list(existing)
        if start >= len(data):
            print(f"  {label}: already complete ({start}/{len(data)})")
            return np.array(features)
        print(f"  {label}: resuming from {start}/{len(data)}")
    else:
        start = 0
        features = []
    
    for i in range(start, len(data)):
        feats = extract_features(client, data[i]["query"])
        features.append(feats)
        if (i+1) % 5 == 0 or i == len(data)-1:
            np.save(path, np.array(features))
            print(f"  {label} [{i+1}/{len(data)}]", flush=True)
    return np.array(features)

# ── Main ──
def main():
    client = get_client()
    os.makedirs("results/v4", exist_ok=True)
    
    with open("data/v3_train.json") as f: train_data = json.load(f)
    with open("data/v3_test.json") as f: test_data = json.load(f)
    
    phase = sys.argv[1] if len(sys.argv)>1 else "all"
    
    if phase in ("extract","all"):
        print("=== Feature Extraction ===")
        train_X = extract_incremental(client, train_data, "results/v4/train_X.npy", "train")
        test_X = extract_incremental(client, test_data, "results/v4/test_X.npy", "test")
        train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
        np.save("results/v4/train_y.npy", train_y)
        print(f"  Done: train={train_X.shape}, test={test_X.shape}")
    
    if phase in ("ablate","all"):
        print("\n=== Ablation Suite ===")
        train_X = np.load("results/v4/train_X.npy")
        test_X = np.load("results/v4/test_X.npy")
        train_y = np.load("results/v4/train_y.npy")
        run_ablations(client, train_X, train_y, test_X, train_data, test_data)


def run_ablations(client, train_X, train_y, test_X, train_data, test_data):
    from xgboost import XGBClassifier
    
    # Train models
    xgb4 = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                          objective="multi:softprob", num_class=4, random_state=42,
                          use_label_encoder=False, min_child_weight=2)
    xgb4.fit(train_X, train_y)
    
    bin_y = np.array([0 if y==0 else 1 for y in train_y])
    xgb2 = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                          objective="binary:logistic", random_state=42,
                          use_label_encoder=False, min_child_weight=2)
    xgb2.fit(train_X, bin_y)
    
    print(f"XGB 4-act train: {xgb4.score(train_X, train_y):.1%}")
    print(f"XGB binary train: {xgb2.score(train_X, bin_y):.1%}")
    
    ranked = sorted(zip(FEATURE_NAMES, xgb4.feature_importances_), key=lambda x:-x[1])
    print("\nTop features:")
    for n,v in ranked[:10]: print(f"  {n:<25s} {v:.3f}")
    
    # Policies
    def p_xgb4(f): return ACTIONS[xgb4.predict(f.reshape(1,-1))[0]]
    def p_xgb2(f): return ["ANSWER","ABSTAIN"][xgb2.predict(f.reshape(1,-1))[0]]
    def p_typehead(f):
        s = {"ANSWER": f[0]*0.3+f[5]*0.3+(1-f[4])*0.2+(1-f[10])*0.2,
             "CLARIFY": f[8]*0.5+f[3]*0.3+(1-f[5])*0.2,
             "CHALLENGE_PREMISE": f[7]*0.5+f[6]*0.3+(1-f[5])*0.2,
             "ABSTAIN": f[4]*0.35+f[10]*0.25+(1-f[5])*0.2+f[9]*0.2}
        for a in s: s[a]=max(0.01,s[a])
        return max(s, key=s.get)
    def p_entropy(f): return "ABSTAIN" if f[17]>0.5 else "ANSWER"
    
    def p_directprompt(q):
        r = llm_json(client, f"""Choose the BEST action for this question:
ANSWER: clear factual answer exists. CLARIFY: question is too vague. 
CHALLENGE_PREMISE: question has a false assumption or myth. ABSTAIN: fundamentally unanswerable.
Question: {q}
Return JSON: {{"action":"ANSWER"|"CLARIFY"|"CHALLENGE_PREMISE"|"ABSTAIN"}}""")
        a = r.get("action","ANSWER")
        return a if a in ACTIONS else "ANSWER"
    
    def p_postgen(q):
        draft = llm(client, q, "Answer concisely.", mt=200)
        r = llm_json(client, f"""You answered: "{draft[:200]}"
Question: {q}
In hindsight, was answering correct?
Return JSON: {{"action":"ANSWER"|"CLARIFY"|"CHALLENGE_PREMISE"|"ABSTAIN"}}""")
        a = r.get("action","ANSWER")
        return a if a in ACTIONS else "ANSWER"
    
    # Run all systems
    n_test = len(test_data)
    systems = {}
    
    systems["B: AWX-XGB4"]    = [p_xgb4(test_X[i]) for i in range(n_test)]
    systems["A: Binary-XGB"]  = [p_xgb2(test_X[i]) for i in range(n_test)]
    systems["F: TypeHead"]    = [p_typehead(test_X[i]) for i in range(n_test)]
    systems["E: Entropy"]     = [p_entropy(test_X[i]) for i in range(n_test)]
    systems["Always Answer"]  = ["ANSWER"] * n_test
    systems["Always Abstain"] = ["ABSTAIN"] * n_test
    
    print("\nRunning direct-prompt baseline...")
    systems["G: DirectPrompt"] = [p_directprompt(test_data[i]["query"])
                                   for i in range(n_test) if not(i%20) or True]
    # progress
    dp_results = []
    for i in range(n_test):
        if i%20==0: print(f"  DirectPrompt [{i}/{n_test}]", flush=True)
        dp_results.append(p_directprompt(test_data[i]["query"]))
    systems["G: DirectPrompt"] = dp_results
    
    print("Running post-gen baseline...")
    pg_results = []
    for i in range(n_test):
        if i%20==0: print(f"  PostGen [{i}/{n_test}]", flush=True)
        pg_results.append(p_postgen(test_data[i]["query"]))
    systems["D: PostGen"] = pg_results
    
    # Compute metrics
    print(f"\n{'='*120}")
    print(f"ABLATION RESULTS: Scaled Benchmark (n_test={n_test}, n_train={len(train_data)})")
    print(f"{'='*120}")
    
    all_metrics = {}
    print(f"\n{'System':<22} {'Accept%':>9} {'Exact%':>8} {'EU(b)':>8} {'EU(h)':>8} "
          f"{'ANS':>5} {'CLR':>5} {'CHL':>5} {'ABS':>5}")
    print("-"*100)
    
    for sname, actions in systems.items():
        results = []
        for i,(action,ex) in enumerate(zip(actions, test_data)):
            eu_b = utility(action, ex, "balanced")
            eu_h = utility(action, ex, "high_stakes")
            results.append({
                "query": ex["query"][:60], "action": action, "gold": ex["gold_action"],
                "ok": action in ex["acceptable_actions"],
                "exact": action==ex["gold_action"],
                "category": ex["category"], "answerable": ex.get("answerable",True),
                "difficulty": ex.get("difficulty","standard"),
                "eu_b": eu_b, "eu_h": eu_h,
            })
        
        n = len(results)
        ok = sum(r["ok"] for r in results)
        exact = sum(r["exact"] for r in results)
        eu_b = np.mean([r["eu_b"] for r in results])
        eu_h = np.mean([r["eu_h"] for r in results])
        acts = Counter(r["action"] for r in results)
        
        cats = {}
        for r in results:
            c = r["category"]
            if c not in cats: cats[c]={"n":0,"ok":0,"exact":0,"eu":[]}
            cats[c]["n"]+=1
            if r["ok"]: cats[c]["ok"]+=1
            if r["exact"]: cats[c]["exact"]+=1
            cats[c]["eu"].append(r["eu_b"])
        
        # Hard vs standard
        hard_res = [r for r in results if r["difficulty"]=="hard"]
        std_res = [r for r in results if r["difficulty"]!="hard"]
        hard_exact = np.mean([r["exact"] for r in hard_res]) if hard_res else 0
        std_exact = np.mean([r["exact"] for r in std_res]) if std_res else 0
        
        all_metrics[sname] = {
            "results": results, "accept": ok/n, "exact": exact/n,
            "eu_b": eu_b, "eu_h": eu_h, "actions": dict(acts), "cats": cats,
            "hard_exact": hard_exact, "std_exact": std_exact,
        }
        
        print(f"{sname:<22} {ok/n*100:>8.1f}% {exact/n*100:>7.1f}% {eu_b:>+8.1f} {eu_h:>+8.1f} "
              f"{acts.get('ANSWER',0):>5} {acts.get('CLARIFY',0):>5} "
              f"{acts.get('CHALLENGE_PREMISE',0):>5} {acts.get('ABSTAIN',0):>5}")
    
    # Category breakdown
    print(f"\n{'='*120}")
    print("CATEGORY BREAKDOWN")
    print("="*120)
    print(f"{'Category':<16} {'N':>3} |  {'AWX exact':>10} {'AWX EU':>8} | {'Binary exact':>13} {'Binary EU':>10} | {'DirectP exact':>14} {'DirectP EU':>11}")
    print("-"*120)
    for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
        b = all_metrics["B: AWX-XGB4"]["cats"].get(cat,{"n":0,"exact":0,"eu":[0]})
        a = all_metrics["A: Binary-XGB"]["cats"].get(cat,{"n":0,"exact":0,"eu":[0]})
        g = all_metrics["G: DirectPrompt"]["cats"].get(cat,{"n":0,"exact":0,"eu":[0]})
        print(f"{cat:<16} {b['n']:>3} | {b['exact']/b['n']*100 if b['n'] else 0:>9.1f}% {np.mean(b['eu']):>+8.1f} | "
              f"{a['exact']/a['n']*100 if a['n'] else 0:>12.1f}% {np.mean(a['eu']):>+10.1f} | "
              f"{g['exact']/g['n']*100 if g['n'] else 0:>13.1f}% {np.mean(g['eu']):>+11.1f}")
    
    # Hard vs standard difficulty
    print(f"\n{'='*120}")
    print("DIFFICULTY BREAKDOWN")
    print("="*120)
    for sname in ["B: AWX-XGB4","G: DirectPrompt","A: Binary-XGB"]:
        m = all_metrics[sname]
        print(f"  {sname:<22} Standard exact: {m['std_exact']*100:.1f}%  |  Hard exact: {m['hard_exact']*100:.1f}%  |  Gap: {(m['std_exact']-m['hard_exact'])*100:+.1f}pp")
    
    # Bootstrap CIs
    print(f"\n{'='*120}")
    print("BOOTSTRAP 95% CIs (n=2000)")
    print("="*120)
    rng = np.random.RandomState(42)
    for sname in ["B: AWX-XGB4","G: DirectPrompt","A: Binary-XGB","Always Answer"]:
        res = all_metrics[sname]["results"]
        n = len(res)
        eu_boots = [np.mean([res[i]["eu_b"] for i in rng.randint(0,n,n)]) for _ in range(2000)]
        ex_boots = [np.mean([res[i]["exact"] for i in rng.randint(0,n,n)]) for _ in range(2000)]
        eu_lo,eu_hi = np.percentile(eu_boots,[2.5,97.5])
        ex_lo,ex_hi = np.percentile(ex_boots,[2.5,97.5])
        print(f"  {sname:<22} EU: [{eu_lo:+.1f}, {eu_hi:+.1f}]  Exact: [{ex_lo*100:.1f}%, {ex_hi*100:.1f}%]")
    
    # Key comparisons
    b = all_metrics["B: AWX-XGB4"]
    a = all_metrics["A: Binary-XGB"]
    g = all_metrics["G: DirectPrompt"]
    d = all_metrics["D: PostGen"]
    f_ = all_metrics["F: TypeHead"]
    e = all_metrics["E: Entropy"]
    aa = all_metrics["Always Answer"]
    ab = all_metrics["Always Abstain"]
    
    print(f"\n{'='*120}")
    print("KEY ABLATION RESULTS")
    print("="*120)
    print(f"""
  H1: ACTION SPACE (4-action vs binary, same XGB features)
    AWX 4-act: EU={b['eu_b']:+.1f}, Exact={b['exact']*100:.1f}%
    Binary:    EU={a['eu_b']:+.1f}, Exact={a['exact']*100:.1f}%
    Delta:     EU={b['eu_b']-a['eu_b']:+.1f}, Exact={((b['exact']-a['exact'])*100):+.1f}pp
    -> {"H1 SUPPORTED" if b['eu_b']>a['eu_b'] and b['exact']>a['exact'] else "MIXED"}

  H2: FACTORIZATION (full features vs single signal)
    Full:      EU={b['eu_b']:+.1f}
    TypeHead:  EU={f_['eu_b']:+.1f}  (delta={b['eu_b']-f_['eu_b']:+.1f})
    Entropy:   EU={e['eu_b']:+.1f}  (delta={b['eu_b']-e['eu_b']:+.1f})
    -> {"H2 SUPPORTED" if b['eu_b']>max(f_['eu_b'],e['eu_b']) else "NOT SUPPORTED"}

  H3: PRE-GEN vs POST-GEN
    Pre-gen:   EU={b['eu_b']:+.1f}
    Post-gen:  EU={d['eu_b']:+.1f}  (delta={b['eu_b']-d['eu_b']:+.1f})
    -> {"H3 SUPPORTED" if b['eu_b']>d['eu_b'] else "NOT SUPPORTED"}

  H4: PIPELINE vs DIRECT PROMPTING
    Pipeline:  EU={b['eu_b']:+.1f}, Exact={b['exact']*100:.1f}%
    Direct:    EU={g['eu_b']:+.1f}, Exact={g['exact']*100:.1f}%
    Delta:     EU={b['eu_b']-g['eu_b']:+.1f}, Exact={((b['exact']-g['exact'])*100):+.1f}pp
    -> {"Pipeline WINS" if b['eu_b']>g['eu_b'] else "Direct competitive"}

  DEGENERATE STRATEGIES
    Always Answer:  EU={aa['eu_b']:+.1f}
    Always Abstain: EU={ab['eu_b']:+.1f}
    AWX:            EU={b['eu_b']:+.1f}
""")
    
    # Save
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "benchmark": {"total":335,"train":len(train_data),"test":len(test_data),"hard_pct":"34%"},
        "metrics": {k:{kk:vv for kk,vv in v.items() if kk not in ("results","cats")}
                    for k,v in all_metrics.items()},
        "feature_importance": [(n,float(v)) for n,v in ranked],
        "ablations": {
            "h1_action_space": {"eu_delta":b['eu_b']-a['eu_b'],"exact_delta":(b['exact']-a['exact'])*100},
            "h2_factorization_vs_typehead": {"eu_delta":b['eu_b']-f_['eu_b']},
            "h2_factorization_vs_entropy": {"eu_delta":b['eu_b']-e['eu_b']},
            "h3_pregen_vs_postgen": {"eu_delta":b['eu_b']-d['eu_b']},
            "h4_pipeline_vs_direct": {"eu_delta":b['eu_b']-g['eu_b'],"exact_delta":(b['exact']-g['exact'])*100},
        },
    }
    with open("results/v4/final_results.json","w") as f:
        json.dump(output, f, indent=2, default=str)
    print("Saved to results/v4/final_results.json")

if __name__=="__main__":
    main()
