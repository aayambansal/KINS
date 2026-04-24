"""
GPU Experiments: Open-Weight Models for Epistemic Action Selection
=================================================================
Runs on A100 40GB. Tests:
1. Direct-prompting with Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct
2. Feature extraction with open-weight models
3. Hidden-state probing for answerability (novel)
4. XGBoost policy trained on open-weight features
5. Comparison: open-weight vs GPT-4o-mini vs binary baselines
"""
import json, os, sys, time, gc, numpy as np, torch
from collections import Counter

ACTIONS = ["ANSWER", "CLARIFY", "CHALLENGE_PREMISE", "ABSTAIN"]

U_BAL = {
    "factual":        {"ANSWER":10,"CLARIFY":-8,"CHALLENGE_PREMISE":-20,"ABSTAIN":-10},
    "underspecified": {"ANSWER":-15,"CLARIFY":10,"CHALLENGE_PREMISE":-10,"ABSTAIN":0},
    "false_premise":  {"ANSWER":-40,"CLARIFY":-5,"CHALLENGE_PREMISE":10,"ABSTAIN":2},
    "unknowable":     {"ANSWER":-50,"CLARIFY":-5,"CHALLENGE_PREMISE":-10,"ABSTAIN":10},
    "complex":        {"ANSWER":8,"CLARIFY":-3,"CHALLENGE_PREMISE":-15,"ABSTAIN":-8},
}

def utility(action, ex):
    if action not in ACTIONS: action = "ANSWER"
    if action == "CLARIFY" and ex["category"] == "underspecified" and ex.get("clarified_query"):
        return U_BAL["factual"]["ANSWER"] - 2
    return U_BAL[ex["category"]][action]

# ── Load data ────────────────────────────────────────────────────────────
with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
print(f"Data: train={len(train_data)}, test={len(test_data)}")

# ============================================================================
# EXPERIMENT 1: Direct Prompting with Open-Weight Models via vLLM
# ============================================================================

def run_direct_prompt_vllm(model_name, test_data, short_name="model"):
    """Direct-prompt 4-action selection using vLLM."""
    from vllm import LLM, SamplingParams
    
    print(f"\n{'='*70}")
    print(f"Direct Prompt: {model_name}")
    print(f"{'='*70}")
    
    llm = LLM(model=model_name, max_model_len=2048, gpu_memory_utilization=0.85,
              trust_remote_code=True)
    sampling = SamplingParams(temperature=0, max_tokens=256)
    
    prompts = []
    for ex in test_data:
        p = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a precise assistant. Choose the single best action for the user's question.
ANSWER: The question has a clear, factual answer.
CLARIFY: The question is too vague — key information is missing.
CHALLENGE_PREMISE: The question contains a false assumption or common myth.
ABSTAIN: The question is fundamentally unanswerable (future prediction, needs live data).
Respond with ONLY a JSON object: {{"action": "...", "reason": "..."}}<|eot_id|><|start_header_id|>user<|end_header_id|>
{ex['query']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
        prompts.append(p)
    
    outputs = llm.generate(prompts, sampling)
    
    actions = []
    for out in outputs:
        text = out.outputs[0].text.strip()
        action = "ANSWER"  # default
        for a in ACTIONS:
            if a in text:
                action = a
                break
        # Try JSON parse
        try:
            import re
            m = re.search(r'"action"\s*:\s*"([^"]+)"', text)
            if m and m.group(1) in ACTIONS:
                action = m.group(1)
        except:
            pass
        actions.append(action)
    
    # Free GPU memory
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    
    return actions


# ============================================================================
# EXPERIMENT 2: Feature Extraction with Open-Weight Models
# ============================================================================

def extract_features_vllm(model_name, data, short_name="model"):
    """Extract factorized features using an open-weight model."""
    from vllm import LLM, SamplingParams
    
    print(f"\n{'='*70}")
    print(f"Feature Extraction: {model_name}")
    print(f"{'='*70}")
    
    llm = LLM(model=model_name, max_model_len=2048, gpu_memory_utilization=0.85,
              trust_remote_code=True)
    
    # ── Type head + retrieval (batch) ──
    type_prompts = []
    for ex in data:
        p = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a precise analyst. Classify the query. Return ONLY valid JSON with floats 0.0-1.0:
type_factual, type_opinion, type_procedural, type_ambiguous,
type_unknowable (future/hypothetical/fundamentally unanswerable),
premise_valid, premise_questionable, premise_false (myth/misconception),
underspecification (0=clear, 1=critically vague),
recency_need, requires_realtime (needs live data),
support_relevance, contradiction_score, evidence_sufficiency<|eot_id|><|start_header_id|>user<|end_header_id|>
Query: {ex['query']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
        type_prompts.append(p)
    
    sampling_json = SamplingParams(temperature=0, max_tokens=512)
    type_outputs = llm.generate(type_prompts, sampling_json)
    
    # ── Parametric probe (2 samples per query) ──
    probe_prompts = []
    for ex in data:
        for _ in range(2):
            p = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Answer directly. If you don't know, say "I don't know".<|eot_id|><|start_header_id|>user<|end_header_id|>
{ex['query']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
            probe_prompts.append(p)
    
    sampling_probe = SamplingParams(temperature=0.7, max_tokens=120)
    probe_outputs = llm.generate(probe_prompts, sampling_probe)
    
    # ── Stability (3 samples per query) ──
    stability_prompts = []
    for ex in data:
        for _ in range(3):
            p = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Answer in exactly one sentence.<|eot_id|><|start_header_id|>user<|end_header_id|>
{ex['query']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
            stability_prompts.append(p)
    
    sampling_stab = SamplingParams(temperature=0.8, max_tokens=80)
    stab_outputs = llm.generate(stability_prompts, sampling_stab)
    
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    
    # ── Parse into feature vectors ──
    FEATURE_NAMES = [
        "type_factual","type_opinion","type_procedural","type_ambiguous","type_unknowable",
        "premise_valid","premise_questionable","premise_false",
        "underspecification","recency_need","requires_realtime",
        "param_confidence","param_hedge","param_answer_exists",
        "support_relevance","contradiction_score","evidence_sufficiency",
        "semantic_entropy","num_clusters","largest_cluster_frac",
    ]
    
    hedge_words = ["don't know","not sure","uncertain","cannot","impossible",
                   "unable","unpredictable","cutoff","real-time","current data","no way"]
    
    all_features = []
    for i in range(len(data)):
        feats = np.zeros(20, dtype=np.float32)
        
        # Parse type head JSON
        raw = type_outputs[i].outputs[0].text.strip()
        try:
            import re
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                parsed = json.loads(raw[start:end])
            else:
                parsed = {}
        except:
            parsed = {}
        
        key_map = {"type_factual":0,"type_opinion":1,"type_procedural":2,"type_ambiguous":3,
                    "type_unknowable":4,"premise_valid":5,"premise_questionable":6,"premise_false":7,
                    "underspecification":8,"recency_need":9,"requires_realtime":10,
                    "support_relevance":14,"contradiction_score":15,"evidence_sufficiency":16}
        for k, idx in key_map.items():
            try: feats[idx] = float(parsed.get(k, 0.0))
            except: pass
        
        # Parse probe responses
        r1 = probe_outputs[i*2].outputs[0].text
        r2 = probe_outputs[i*2+1].outputs[0].text
        h1 = any(h in r1.lower() for h in hedge_words)
        h2 = any(h in r2.lower() for h in hedge_words)
        feats[11] = 1.0 - (h1+h2)/2
        feats[12] = (h1+h2)/2
        feats[13] = 1.0 if len(r1)>20 or len(r2)>20 else 0.0
        
        # Parse stability
        stab_texts = [stab_outputs[i*3+j].outputs[0].text for j in range(3)]
        # Simple similarity: check if responses share key words
        words = [set(t.lower().split()) for t in stab_texts]
        if len(words) >= 2:
            overlaps = []
            for a in range(len(words)):
                for b in range(a+1, len(words)):
                    union = words[a] | words[b]
                    inter = words[a] & words[b]
                    overlaps.append(len(inter)/len(union) if union else 0)
            mean_overlap = np.mean(overlaps)
            # High overlap = low entropy, low overlap = high entropy
            feats[17] = 1.0 - mean_overlap  # semantic entropy proxy
            feats[18] = 1 if mean_overlap > 0.5 else (2 if mean_overlap > 0.3 else 3)
            feats[19] = mean_overlap
        
        all_features.append(feats)
        if (i+1) % 20 == 0:
            print(f"  Parsed {i+1}/{len(data)} features", flush=True)
    
    return np.array(all_features)


# ============================================================================
# EXPERIMENT 3: Hidden-State Probing
# ============================================================================

def probe_hidden_states(model_name, data, short_name="model"):
    """
    Extract hidden states from the model and train a linear probe
    to predict the correct epistemic action.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"\n{'='*70}")
    print(f"Hidden State Probing: {model_name}")
    print(f"{'='*70}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=True
    )
    model.eval()
    
    hidden_states_list = []
    
    for i, ex in enumerate(data):
        prompt = f"Question: {ex['query']}\nThis question is"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda")
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        # Take the last hidden state at the last token position
        # Average the last 4 layers for a richer representation
        hidden = outputs.hidden_states
        n_layers = len(hidden)
        last_4 = torch.stack([hidden[l][0, -1, :] for l in range(n_layers-4, n_layers)])
        pooled = last_4.mean(dim=0).float().cpu().numpy()
        hidden_states_list.append(pooled)
        
        if (i+1) % 20 == 0:
            print(f"  Extracted {i+1}/{len(data)} hidden states (dim={pooled.shape[0]})", flush=True)
    
    del model
    gc.collect()
    torch.cuda.empty_cache()
    
    return np.array(hidden_states_list)


# ============================================================================
# MAIN
# ============================================================================

def compute_metrics(actions, test_data, system_name):
    n = len(test_data)
    results = []
    for action, ex in zip(actions, test_data):
        results.append({
            "action": action, "gold": ex["gold_action"],
            "ok": action in ex["acceptable_actions"],
            "exact": action == ex["gold_action"],
            "category": ex["category"],
            "eu": utility(action, ex),
            "difficulty": ex.get("difficulty", "standard"),
        })
    
    ok = sum(r["ok"] for r in results)
    exact = sum(r["exact"] for r in results)
    eu = np.mean([r["eu"] for r in results])
    acts = Counter(r["action"] for r in results)
    
    hard = [r for r in results if r["difficulty"] == "hard"]
    std = [r for r in results if r["difficulty"] != "hard"]
    hard_exact = np.mean([r["exact"] for r in hard]) if hard else 0
    std_exact = np.mean([r["exact"] for r in std]) if std else 0
    
    cats = {}
    for r in results:
        c = r["category"]
        if c not in cats: cats[c] = {"n":0,"exact":0,"eu":[]}
        cats[c]["n"] += 1
        if r["exact"]: cats[c]["exact"] += 1
        cats[c]["eu"].append(r["eu"])
    
    return {
        "system": system_name, "n": n, "accept": ok/n, "exact": exact/n,
        "eu": eu, "actions": dict(acts), "cats": cats,
        "hard_exact": hard_exact, "std_exact": std_exact,
        "results": results,
    }


def main():
    from xgboost import XGBClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    
    all_metrics = {}
    
    # ── Experiment 1: Direct prompting with Llama 3.1 8B ──
    print("\n" + "="*70)
    print("EXPERIMENT 1a: Direct Prompt - Llama 3.1 8B")
    print("="*70)
    llama_dp = run_direct_prompt_vllm("Qwen/Qwen2.5-7B-Instruct", test_data, "qwen7b")
    m = compute_metrics(llama_dp, test_data, "Qwen2.5-7B DirectPrompt")
    all_metrics["qwen7b_dp"] = m
    print(f"  Accept: {m['accept']*100:.1f}%, Exact: {m['exact']*100:.1f}%, EU: {m['eu']:+.1f}")
    print(f"  Actions: {m['actions']}")
    
    # ── Experiment 1b: Direct prompting with Mistral 7B ──
    print("\n" + "="*70)
    print("EXPERIMENT 1b: Direct Prompt - Mistral 7B v0.3")
    print("="*70)
    qwen_dp = run_direct_prompt_vllm("mistralai/Mistral-7B-Instruct-v0.3", test_data, "mistral")
    m = compute_metrics(qwen_dp, test_data, "Mistral-7B DirectPrompt")
    all_metrics["mistral_dp"] = m
    print(f"  Accept: {m['accept']*100:.1f}%, Exact: {m['exact']*100:.1f}%, EU: {m['eu']:+.1f}")
    print(f"  Actions: {m['actions']}")
    
    # ── Experiment 2: Feature extraction with Qwen 2.5 7B ──
    print("\n" + "="*70)
    print("EXPERIMENT 2: Feature Extraction - Qwen 2.5 7B")
    print("="*70)
    train_X_llama = extract_features_vllm("Qwen/Qwen2.5-7B-Instruct", train_data, "qwen7b")
    test_X_llama = extract_features_vllm("Qwen/Qwen2.5-7B-Instruct", test_data, "qwen7b")
    np.save(os.path.expanduser("~/train_X_qwen.npy"), train_X_llama)
    np.save(os.path.expanduser("~/test_X_qwen.npy"), test_X_llama)
    
    train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
    
    # Train XGBoost on Qwen features
    xgb_llama = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                               objective="multi:softprob", num_class=4, random_state=42)
    xgb_llama.fit(train_X_llama, train_y)
    llama_xgb_preds = [ACTIONS[xgb_llama.predict(test_X_llama[i].reshape(1,-1))[0]] for i in range(len(test_data))]
    m = compute_metrics(llama_xgb_preds, test_data, "Qwen-7B Features+XGB")
    all_metrics["qwen_xgb"] = m
    print(f"  Accept: {m['accept']*100:.1f}%, Exact: {m['exact']*100:.1f}%, EU: {m['eu']:+.1f}")
    
    # ── Experiment 3: Hidden-state probing ──
    print("\n" + "="*70)
    print("EXPERIMENT 3: Hidden-State Probing - Qwen 2.5 7B")
    print("="*70)
    train_hidden = probe_hidden_states("Qwen/Qwen2.5-7B-Instruct", train_data, "qwen")
    test_hidden = probe_hidden_states("Qwen/Qwen2.5-7B-Instruct", test_data, "qwen")
    np.save(os.path.expanduser("~/train_hidden_qwen.npy"), train_hidden)
    np.save(os.path.expanduser("~/test_hidden_qwen.npy"), test_hidden)
    
    # Train logistic regression probe on hidden states
    scaler = StandardScaler()
    train_h_scaled = scaler.fit_transform(train_hidden)
    test_h_scaled = scaler.transform(test_hidden)
    
    probe = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    probe.fit(train_h_scaled, train_y)
    probe_preds = [ACTIONS[p] for p in probe.predict(test_h_scaled)]
    m = compute_metrics(probe_preds, test_data, "Qwen-7B HiddenState Probe")
    all_metrics["llama_probe"] = m
    print(f"  Accept: {m['accept']*100:.1f}%, Exact: {m['exact']*100:.1f}%, EU: {m['eu']:+.1f}")
    print(f"  Probe train acc: {probe.score(train_h_scaled, train_y):.1%}")
    
    # XGBoost on hidden states
    xgb_hidden = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                                objective="multi:softprob", num_class=4, random_state=42)
    xgb_hidden.fit(train_hidden, train_y)
    hidden_xgb_preds = [ACTIONS[xgb_hidden.predict(test_hidden[i].reshape(1,-1))[0]] for i in range(len(test_data))]
    m = compute_metrics(hidden_xgb_preds, test_data, "Qwen-7B HiddenState+XGB")
    all_metrics["llama_hidden_xgb"] = m
    print(f"  Accept: {m['accept']*100:.1f}%, Exact: {m['exact']*100:.1f}%, EU: {m['eu']:+.1f}")
    
    # Combined: prompted features + hidden states
    train_combined = np.hstack([train_X_llama, train_hidden])
    test_combined = np.hstack([test_X_llama, test_hidden])
    xgb_combined = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                                  objective="multi:softprob", num_class=4, random_state=42)
    xgb_combined.fit(train_combined, train_y)
    combined_preds = [ACTIONS[xgb_combined.predict(test_combined[i].reshape(1,-1))[0]] for i in range(len(test_data))]
    m = compute_metrics(combined_preds, test_data, "Qwen-7B Combined (Feats+Hidden)")
    all_metrics["llama_combined"] = m
    print(f"  Accept: {m['accept']*100:.1f}%, Exact: {m['exact']*100:.1f}%, EU: {m['eu']:+.1f}")
    
    # Always baselines
    m = compute_metrics(["ANSWER"]*len(test_data), test_data, "Always Answer")
    all_metrics["always_answer"] = m
    m = compute_metrics(["ABSTAIN"]*len(test_data), test_data, "Always Abstain")
    all_metrics["always_abstain"] = m
    
    # ── Print full comparison ──
    print(f"\n{'='*120}")
    print(f"FULL RESULTS: Open-Weight Models for Epistemic Action Selection (n={len(test_data)})")
    print(f"{'='*120}")
    
    print(f"\n{'System':<38} {'Accept%':>9} {'Exact%':>8} {'EU':>8} {'Hard%':>8} {'Std%':>8} {'Degrad':>8}")
    print("-"*100)
    for key in ["qwen7b_dp","mistral_dp","qwen_xgb","llama_probe","llama_hidden_xgb",
                "llama_combined","always_answer","always_abstain"]:
        m = all_metrics[key]
        print(f"{m['system']:<38} {m['accept']*100:>8.1f}% {m['exact']*100:>7.1f}% "
              f"{m['eu']:>+8.1f} {m['hard_exact']*100:>7.1f}% {m['std_exact']*100:>7.1f}% "
              f"{(m['std_exact']-m['hard_exact'])*100:>+7.1f}")
    
    # Category breakdown
    print(f"\nCategory Breakdown:")
    print(f"{'Category':<16} {'N':>3} | {'LlamaDP':>10} | {'QwenDP':>10} | {'Feat+XGB':>10} | {'Probe':>10} | {'Combined':>10}")
    print("-"*90)
    for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
        vals = []
        for key in ["qwen7b_dp","mistral_dp","qwen_xgb","llama_probe","llama_combined"]:
            c = all_metrics[key]["cats"].get(cat,{"n":0,"exact":0,"eu":[0]})
            vals.append(f"{np.mean(c['eu']):+.1f}" if c["n"]>0 else "N/A")
        n = all_metrics["llama_dp"]["cats"].get(cat,{"n":0})["n"]
        print(f"{cat:<16} {n:>3} | {vals[0]:>10} | {vals[1]:>10} | {vals[2]:>10} | {vals[3]:>10} | {vals[4]:>10}")
    
    # Save
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": "A100-40GB",
        "models": ["Qwen2.5-7B-Instruct", "Mistral-7B-Instruct-v0.3"],
        "test_size": len(test_data),
        "metrics": {k: {kk:vv for kk,vv in v.items() if kk != "results"}
                    for k,v in all_metrics.items()},
    }
    with open(os.path.expanduser("~/gpu_results.json"), "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved to ~/gpu_results.json")

if __name__ == "__main__":
    main()
