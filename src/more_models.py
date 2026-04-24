"""
Test hidden-state probes across MORE open-weight models.
Models: Phi-3-mini-4k, Gemma-2-2B, Qwen2.5-3B, Qwen2.5-1.5B
Tests: Does probe accuracy scale with model size? Do smaller models still encode epistemic action?
"""
import json, os, time, gc, numpy as np, torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from transformers import AutoModelForCausalLM, AutoTokenizer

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

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
test_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data])
print(f"Data: train={len(train_data)}, test={len(test_data)}")

MODELS = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen-1.5B"),
    ("Qwen/Qwen2.5-3B-Instruct", "Qwen-3B"),
    ("microsoft/Phi-3-mini-4k-instruct", "Phi-3-mini"),
    ("google/gemma-2-2b-it", "Gemma-2-2B"),
]

def extract_hidden(model_name, data, label):
    print(f"\n  Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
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
            print(f"    {label} [{i+1}/{len(data)}] dim={pooled.shape[0]}", flush=True)
    
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return np.array(hidden_list)


all_results = {}

# Also load existing Qwen-7B and Mistral-7B results for comparison
existing_models = {}
for fname, name in [("train_hidden_qwen.npy", "Qwen-7B"), ("train_hidden_mistral.npy", "Mistral-7B")]:
    path = os.path.expanduser(f"~/{fname}")
    if os.path.exists(path):
        existing_models[name] = {
            "train": np.load(path),
            "test": np.load(os.path.expanduser(f"~/test_hidden_{fname.split('_')[-1]}"))
        }

# Process existing models first
for name, data in existing_models.items():
    scaler = StandardScaler()
    tr = scaler.fit_transform(data["train"])
    te = scaler.transform(data["test"])
    lr = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
    lr.fit(tr, train_y)
    preds = [ACTIONS[p] for p in lr.predict(te)]
    exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
    eu = np.mean([utility(preds[i], test_data[i]) for i in range(len(test_data))])
    hard = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty")=="hard"]
    std = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty","standard")!="hard"]
    
    # PCA d=10
    pca = PCA(n_components=10, random_state=42)
    tr10 = pca.fit_transform(tr)
    te10 = pca.transform(te)
    lr10 = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
    lr10.fit(tr10, train_y)
    pca10_acc = lr10.score(te10, test_y)
    
    # 5-fold CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(LogisticRegression(max_iter=2000, C=0.01, random_state=42),
                                 tr, train_y, cv=cv, scoring='accuracy')
    
    all_results[name] = {
        "dim": data["train"].shape[1], "params": name,
        "exact": exact, "eu": eu, "hard": np.mean(hard), "std": np.mean(std),
        "pca10": pca10_acc, "cv5": np.mean(cv_scores), "cv5_std": np.std(cv_scores),
    }
    print(f"{name}: exact={exact:.1%}, EU={eu:+.1f}, PCA10={pca10_acc:.1%}, CV5={np.mean(cv_scores):.1%}")

# Process new models
for model_name, short_name in MODELS:
    print(f"\n{'='*60}")
    print(f"MODEL: {short_name} ({model_name})")
    print(f"{'='*60}")
    
    try:
        train_h = extract_hidden(model_name, train_data, "train")
        test_h = extract_hidden(model_name, test_data, "test")
        
        np.save(os.path.expanduser(f"~/train_hidden_{short_name.lower().replace('-','_')}.npy"), train_h)
        np.save(os.path.expanduser(f"~/test_hidden_{short_name.lower().replace('-','_')}.npy"), test_h)
        
        scaler = StandardScaler()
        tr = scaler.fit_transform(train_h)
        te = scaler.transform(test_h)
        
        # Best probe (C=0.01 based on Qwen validation)
        lr = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
        lr.fit(tr, train_y)
        preds = [ACTIONS[p] for p in lr.predict(te)]
        exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
        eu = np.mean([utility(preds[i], test_data[i]) for i in range(len(test_data))])
        hard = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty")=="hard"]
        std = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty","standard")!="hard"]
        
        # PCA d=10
        pca = PCA(n_components=10, random_state=42)
        tr10 = pca.fit_transform(tr)
        te10 = pca.transform(te)
        lr10 = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
        lr10.fit(tr10, train_y)
        pca10_acc = lr10.score(te10, test_y)
        
        # 5-fold CV
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(LogisticRegression(max_iter=2000, C=0.01, random_state=42),
                                     tr, train_y, cv=cv, scoring='accuracy')
        
        all_results[short_name] = {
            "dim": train_h.shape[1], "params": short_name,
            "exact": exact, "eu": eu, "hard": np.mean(hard), "std": np.mean(std),
            "pca10": pca10_acc, "cv5": np.mean(cv_scores), "cv5_std": np.std(cv_scores),
        }
        
        print(f"\n  {short_name}: exact={exact:.1%}, EU={eu:+.1f}, hard={np.mean(hard):.1%}")
        print(f"  PCA d=10: {pca10_acc:.1%}, 5-fold CV: {np.mean(cv_scores):.1%} +/- {np.std(cv_scores):.1%}")
        
        # Category breakdown
        for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
            cat_exact = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i]["category"]==cat]
            print(f"    {cat:<16s}: {np.mean(cat_exact)*100:.1f}%")
            
    except Exception as e:
        print(f"  ERROR: {e}")
        all_results[short_name] = {"error": str(e)}

# ── Final comparison table ──
print(f"\n{'='*110}")
print(f"HIDDEN-STATE PROBE SCALING: Model Size vs Epistemic Action Accuracy")
print(f"{'='*110}")

print(f"\n{'Model':<20} {'Params':>8} {'Dim':>6} {'Exact%':>8} {'EU':>8} {'PCA10%':>8} {'CV5%':>8} {'Hard%':>8} {'Std%':>8}")
print("-"*100)
# Sort by exact match
sorted_results = sorted(all_results.items(), key=lambda x: x[1].get("exact",0), reverse=True)
for name, r in sorted_results:
    if "error" in r:
        print(f"{name:<20} ERROR: {r['error'][:60]}")
        continue
    print(f"{name:<20} {r['params']:>8} {r['dim']:>6} {r['exact']*100:>7.1f}% {r['eu']:>+8.1f} "
          f"{r['pca10']*100:>7.1f}% {r['cv5']*100:>7.1f}% {r['hard']*100:>7.1f}% {r['std']*100:>7.1f}%")

# Save
with open(os.path.expanduser("~/multi_model_results.json"), "w") as f:
    json.dump({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
               "results": {k: {kk:float(vv) if isinstance(vv,np.floating) else vv 
                               for kk,vv in v.items()} for k,v in all_results.items()}},
              f, indent=2, default=str)
print(f"\nSaved to ~/multi_model_results.json")
