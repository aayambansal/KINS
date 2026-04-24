"""
Final Experiments: Probe-Guided Control + Text Baselines + More Models
=====================================================================
1. Probe-guided control: probe selects action -> Qwen generates response
2. Text baselines: TF-IDF + LogReg, sentence-embedding + LogReg 
3. Additional models for scaling curve
"""
import json, os, time, gc, numpy as np, torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score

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

def metrics(preds, data, name):
    n = len(data)
    exact = sum(preds[i]==data[i]["gold_action"] for i in range(n)) / n
    eu = np.mean([utility(preds[i], data[i]) for i in range(n)])
    hard = [preds[i]==data[i]["gold_action"] for i in range(n) if data[i].get("difficulty")=="hard"]
    std = [preds[i]==data[i]["gold_action"] for i in range(n) if data[i].get("difficulty","standard")!="hard"]
    acts = Counter(preds)
    return {"name": name, "exact": exact, "eu": eu,
            "hard": np.mean(hard) if hard else 0, "std": np.mean(std) if std else 0,
            "actions": dict(acts)}

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
test_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data])
train_queries = [ex["query"] for ex in train_data]
test_queries = [ex["query"] for ex in test_data]

# Load saved hidden states
train_hidden = np.load(os.path.expanduser("~/train_hidden_qwen.npy"))
test_hidden = np.load(os.path.expanduser("~/test_hidden_qwen.npy"))
print(f"Data: train={len(train_data)}, test={len(test_data)}")
print(f"Hidden: train={train_hidden.shape}, test={test_hidden.shape}")

all_results = {}

# =========================================================================
# EXPERIMENT A: TEXT BASELINES
# =========================================================================
print("\n" + "="*70)
print("EXPERIMENT A: TEXT BASELINES (leakage/artifact controls)")
print("="*70)

# A1: TF-IDF + LogReg
print("\n  A1: TF-IDF + LogisticRegression")
tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1,2), stop_words="english")
X_tfidf_train = tfidf.fit_transform(train_queries).toarray()
X_tfidf_test = tfidf.transform(test_queries).toarray()

lr_tfidf = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
lr_tfidf.fit(X_tfidf_train, train_y)
tfidf_preds = [ACTIONS[p] for p in lr_tfidf.predict(X_tfidf_test)]
m = metrics(tfidf_preds, test_data, "TF-IDF+LogReg")
all_results["tfidf"] = m
cv_tfidf = cross_val_score(LogisticRegression(max_iter=2000, C=0.01, random_state=42),
                            X_tfidf_train, train_y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=42))
print(f"    Exact={m['exact']:.1%}, EU={m['eu']:+.1f}, Hard={m['hard']:.1%}")
print(f"    5-fold CV: {cv_tfidf.mean():.1%} +/- {cv_tfidf.std():.1%}")
print(f"    Actions: {m['actions']}")

# A2: Sentence embeddings + LogReg (using last hidden state of a small model as embeddings)
print("\n  A2: Sentence Embeddings + LogisticRegression")
from transformers import AutoModel, AutoTokenizer
emb_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
emb_model = AutoModel.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16,
                                       device_map="cuda", trust_remote_code=True)
emb_model.eval()

def get_embeddings(queries, label):
    embs = []
    for i, q in enumerate(queries):
        inputs = emb_tok(q, return_tensors="pt", truncation=True, max_length=128).to("cuda")
        with torch.no_grad():
            out = emb_model(**inputs)
        # Mean pool last hidden state
        emb = out.last_hidden_state.mean(dim=1).float().cpu().numpy()[0]
        embs.append(emb)
        if (i+1) % 50 == 0:
            print(f"    {label} [{i+1}/{len(queries)}]", flush=True)
    return np.array(embs)

train_emb = get_embeddings(train_queries, "train")
test_emb = get_embeddings(test_queries, "test")
del emb_model, emb_tok
gc.collect(); torch.cuda.empty_cache()

scaler_emb = StandardScaler()
train_emb_s = scaler_emb.fit_transform(train_emb)
test_emb_s = scaler_emb.transform(test_emb)

lr_emb = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
lr_emb.fit(train_emb_s, train_y)
emb_preds = [ACTIONS[p] for p in lr_emb.predict(test_emb_s)]
m = metrics(emb_preds, test_data, "SentEmb(0.5B)+LogReg")
all_results["sentemb"] = m
cv_emb = cross_val_score(LogisticRegression(max_iter=2000, C=0.01, random_state=42),
                          train_emb_s, train_y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=42))
print(f"    Exact={m['exact']:.1%}, EU={m['eu']:+.1f}, Hard={m['hard']:.1%}")
print(f"    5-fold CV: {cv_emb.mean():.1%} +/- {cv_emb.std():.1%}")
print(f"    Actions: {m['actions']}")

# Reference: hidden-state probe
scaler_h = StandardScaler()
train_h = scaler_h.fit_transform(train_hidden)
test_h = scaler_h.transform(test_hidden)
lr_h = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
lr_h.fit(train_h, train_y)
h_preds = [ACTIONS[p] for p in lr_h.predict(test_h)]
m = metrics(h_preds, test_data, "HiddenState(7B)+LogReg")
all_results["hidden_7b"] = m
print(f"\n  Reference: Qwen-7B HiddenState probe")
print(f"    Exact={m['exact']:.1%}, EU={m['eu']:+.1f}, Hard={m['hard']:.1%}")

# =========================================================================
# EXPERIMENT B: PROBE-GUIDED CONTROL
# =========================================================================
print("\n" + "="*70)
print("EXPERIMENT B: PROBE-GUIDED ACTION CONTROL")
print("="*70)
print("Use hidden-state probe to select action, then Qwen generates response.")

from vllm import LLM, SamplingParams

DECODER_TEMPLATES = {
    "ANSWER": "Answer this question definitively and concisely. Cite the basis for your answer.\nQuestion: {query}",
    "CLARIFY": "This question is underspecified. Ask the ONE most important clarifying question. Do NOT answer.\nQuestion: {query}",
    "CHALLENGE_PREMISE": "This question contains a false assumption. Explain what is wrong.\nQuestion: {query}",
    "ABSTAIN": "This question cannot be reliably answered. Explain briefly why (1-2 sentences).\nQuestion: {query}",
}

# Get probe predictions for test set
probe_actions = h_preds  # from above

# Generate responses using Qwen with action-specific prompts
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", max_model_len=2048,
          gpu_memory_utilization=0.85, trust_remote_code=True)
sampling = SamplingParams(temperature=0.3, max_tokens=300)

# B1: Probe-guided (probe picks action, Qwen generates under that action)
probe_prompts = []
for i, ex in enumerate(test_data):
    action = probe_actions[i]
    template = DECODER_TEMPLATES[action]
    prompt = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{template.format(query=ex['query'])}<|im_end|>\n<|im_start|>assistant\n"
    probe_prompts.append(prompt)

probe_outputs = llm.generate(probe_prompts, sampling)
probe_responses = [o.outputs[0].text.strip() for o in probe_outputs]

# B2: Direct prompting (Qwen picks action AND generates)
direct_prompts = []
for ex in test_data:
    prompt = f"""<|im_start|>system
You are a precise assistant. For each question, first decide the best action, then respond accordingly.
Actions: ANSWER (clear factual answer), CLARIFY (question too vague), CHALLENGE_PREMISE (false assumption), ABSTAIN (unanswerable).
Start your response with [ACTION] then provide the appropriate response.<|im_end|>
<|im_start|>user
{ex['query']}<|im_end|>
<|im_start|>assistant
"""
    direct_prompts.append(prompt)

direct_outputs = llm.generate(direct_prompts, sampling)
direct_responses = [o.outputs[0].text.strip() for o in direct_outputs]

# Parse direct-prompt actions
direct_actions = []
for resp in direct_responses:
    action = "ANSWER"
    for a in ACTIONS:
        if f"[{a}]" in resp or a in resp[:50]:
            action = a
            break
    direct_actions.append(action)

del llm
gc.collect(); torch.cuda.empty_cache()

# Score probe-guided
m_probe = metrics(probe_actions, test_data, "Probe-Guided (action)")
all_results["probe_guided"] = m_probe
print(f"\n  Probe-Guided action selection: Exact={m_probe['exact']:.1%}, EU={m_probe['eu']:+.1f}")

# Score direct prompting
m_direct = metrics(direct_actions, test_data, "Qwen-7B Direct")
all_results["qwen_direct"] = m_direct
print(f"  Qwen-7B Direct prompting: Exact={m_direct['exact']:.1%}, EU={m_direct['eu']:+.1f}")

# Qualitative: show some probe-guided responses
print("\n  Sample probe-guided responses:")
for i in range(min(5, len(test_data))):
    action = probe_actions[i]
    gold = test_data[i]["gold_action"]
    cat = test_data[i]["category"]
    marker = "OK" if action == gold else "MISS"
    print(f"    [{marker}] [{cat}] Action={action} (gold={gold})")
    print(f"    Q: {test_data[i]['query'][:70]}")
    print(f"    R: {probe_responses[i][:120]}")
    print()

# =========================================================================
# EXPERIMENT C: ADDITIONAL MODELS (SmolLM2, Phi-3.5)
# =========================================================================
print("\n" + "="*70)
print("EXPERIMENT C: ADDITIONAL MODELS")
print("="*70)

from transformers import AutoModelForCausalLM

EXTRA_MODELS = [
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2-1.7B"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen-0.5B"),
]

def extract_hidden_generic(model_name, data, label):
    print(f"\n  Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model.eval()
    hidden_list = []
    for i, ex in enumerate(data):
        prompt = f"Question: {ex['query']}\nThis question is"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda")
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states
        n_layers = len(hidden)
        last_4 = torch.stack([hidden[l][0, -1, :] for l in range(max(0,n_layers-4), n_layers)])
        pooled = last_4.mean(dim=0).float().cpu().numpy()
        hidden_list.append(pooled)
        if (i+1) % 50 == 0:
            print(f"    {label} [{i+1}/{len(data)}]", flush=True)
    del model, tokenizer; gc.collect(); torch.cuda.empty_cache()
    return np.array(hidden_list)

for model_name, short in EXTRA_MODELS:
    try:
        tr_h = extract_hidden_generic(model_name, train_data, "train")
        te_h = extract_hidden_generic(model_name, test_data, "test")
        
        scaler = StandardScaler()
        tr_s = scaler.fit_transform(tr_h)
        te_s = scaler.transform(te_h)
        
        lr = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
        lr.fit(tr_s, train_y)
        preds = [ACTIONS[p] for p in lr.predict(te_s)]
        m = metrics(preds, test_data, f"{short} Probe")
        all_results[short] = m
        
        # PCA d=10
        pca = PCA(n_components=10, random_state=42)
        lr10 = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
        lr10.fit(pca.fit_transform(tr_s), train_y)
        pca10 = lr10.score(pca.transform(te_s), test_y)
        
        cv = cross_val_score(LogisticRegression(max_iter=2000, C=0.01, random_state=42),
                              tr_s, train_y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
        
        print(f"\n  {short}: Exact={m['exact']:.1%}, EU={m['eu']:+.1f}, Hard={m['hard']:.1%}")
        print(f"  PCA d=10: {pca10:.1%}, 5-fold CV: {cv.mean():.1%} +/- {cv.std():.1%}")
        print(f"  Dim={tr_h.shape[1]}, Actions={m['actions']}")
        
        m["dim"] = tr_h.shape[1]
        m["pca10"] = float(pca10)
        m["cv5"] = float(cv.mean())
    except Exception as e:
        print(f"  {short} ERROR: {e}")
        all_results[short] = {"error": str(e)}

# =========================================================================
# FINAL SUMMARY TABLE
# =========================================================================
print(f"\n{'='*110}")
print("COMPLETE RESULTS: All Approaches Compared")
print("="*110)

# Add previous results for comparison
prev = {
    "Qwen-7B Probe": {"exact": 1.0, "eu": 9.3, "hard": 1.0, "std": 1.0, "dim": 3584, "pca10": 0.98, "cv5": 0.961},
    "Mistral-7B Probe": {"exact": 0.96, "eu": 8.0, "hard": 0.882, "std": 1.0, "dim": 4096},
    "Qwen-3B Probe": {"exact": 0.939, "eu": 6.7, "hard": 0.882, "std": 0.969, "dim": 2048, "pca10": 0.929, "cv5": 0.941},
    "Qwen-1.5B Probe": {"exact": 0.949, "eu": 7.5, "hard": 0.941, "std": 0.954, "dim": 1536, "pca10": 0.909, "cv5": 0.922},
    "GPT4o-mini DP": {"exact": 0.768, "eu": 4.3, "hard": 0.529, "std": 0.892},
}

all_display = {}
all_display.update(prev)
for k, v in all_results.items():
    if "error" not in v:
        all_display[v.get("name", k)] = v

print(f"\n{'System':<30} {'Exact%':>8} {'EU':>8} {'Hard%':>8} {'PCA10%':>8} {'CV5%':>8} {'Type':>12}")
print("-"*100)
for name in sorted(all_display.keys(), key=lambda x: -all_display[x].get("exact",0)):
    r = all_display[name]
    exact = r.get("exact",0)
    eu = r.get("eu",0)
    hard = r.get("hard",0)
    pca10 = r.get("pca10","--")
    cv5 = r.get("cv5","--")
    rtype = "hidden-probe" if "Probe" in name or "Hidden" in name else "text-baseline" if "TF-IDF" in name or "SentEmb" in name else "prompting"
    print(f"{name:<30} {exact*100:>7.1f}% {eu:>+8.1f} {hard*100:>7.1f}% "
          f"{pca10*100 if isinstance(pca10,float) else pca10:>8} {cv5*100 if isinstance(cv5,float) else cv5:>8} {rtype:>12}")

# Save
output = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "text_baselines": {
        "tfidf": {"exact": all_results.get("tfidf",{}).get("exact",0),
                  "cv5": float(cv_tfidf.mean()), "cv5_std": float(cv_tfidf.std())},
        "sentemb": {"exact": all_results.get("sentemb",{}).get("exact",0),
                    "cv5": float(cv_emb.mean()), "cv5_std": float(cv_emb.std())},
    },
    "probe_guided": all_results.get("probe_guided", {}),
    "qwen_direct": all_results.get("qwen_direct", {}),
    "extra_models": {k: v for k, v in all_results.items() if k not in ["tfidf","sentemb","hidden_7b","probe_guided","qwen_direct"]},
    "all_results": {k: {kk:float(vv) if isinstance(vv,(np.floating,np.integer)) else vv
                        for kk,vv in v.items()} for k,v in all_results.items() if "error" not in v},
}
with open(os.path.expanduser("~/final_experiments.json"), "w") as f:
    json.dump(output, f, indent=2, default=str)
print(f"\nSaved to ~/final_experiments.json")
