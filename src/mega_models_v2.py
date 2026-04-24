"""
MEGA MODEL ZOO V2: Test every available open-source model
==========================================================
Run on GH200 (97GB). Tests models we missed in v1 + new families.
Already tested: Qwen2.5 (0.5-32B), Qwen3 (0.6-8B), Mistral-7B, SmolLM2 (0.36-1.7B), OLMo-2-1B
"""
import json, os, sys, time, gc, warnings, traceback
import numpy as np
import torch
from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import confusion_matrix
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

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

def compute_metrics(preds, data):
    n = len(data)
    exact = sum(preds[i]==data[i]["gold_action"] for i in range(n)) / n
    eu = np.mean([utility(preds[i], data[i]) for i in range(n)])
    hard = [preds[i]==data[i]["gold_action"] for i in range(n) if data[i].get("difficulty")=="hard"]
    return {"exact": float(exact), "eu": float(eu), "hard": float(np.mean(hard)) if hard else 0.0}

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
test_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data])
print(f"Data: train={len(train_data)}, test={len(test_data)}")

from transformers import AutoModelForCausalLM, AutoTokenizer

# Models to test — organized by family
MODELS = [
    # Qwen3 larger models (we had 0.6-8B, add 14B, 32B, 30B-A3B MoE)
    ("Qwen/Qwen3-14B", "Qwen3-14B", "qwen3"),
    ("Qwen/Qwen3-32B", "Qwen3-32B", "qwen3"),
    ("Qwen/Qwen3-30B-A3B", "Qwen3-30B-A3B", "qwen3-moe"),
    
    # Llama 3.x family
    ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B", "llama"),
    ("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B", "llama"),
    ("meta-llama/Llama-3.2-1B-Instruct", "Llama-3.2-1B", "llama"),
    ("meta-llama/Llama-3.3-70B-Instruct", "Llama-3.3-70B", "llama"),
    
    # Gemma-2 family (errored in v1, should work now)
    ("google/gemma-2-2b-it", "Gemma-2-2B", "gemma"),
    ("google/gemma-2-9b-it", "Gemma-2-9B", "gemma"),
    ("google/gemma-3-270m-it", "Gemma-3-270M", "gemma"),
    
    # Phi family
    ("microsoft/Phi-3.5-mini-instruct", "Phi-3.5-mini", "phi"),
    ("microsoft/Phi-4-mini-instruct", "Phi-4-mini", "phi"),
    
    # DeepSeek family
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "DS-R1-Qwen-1.5B", "deepseek"),
    ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "DS-R1-Llama-8B", "deepseek"),
    ("deepseek-ai/DeepSeek-V2-Lite-Chat", "DeepSeek-V2-Lite", "deepseek"),
    
    # Yi family  
    ("01-ai/Yi-1.5-9B-Chat", "Yi-1.5-9B", "yi"),
    
    # InternLM family
    ("internlm/internlm3-8b-instruct", "InternLM3-8B", "internlm"),
    ("internlm/internlm2_5-7b-chat", "InternLM2.5-7B", "internlm"),
    
    # Falcon family
    ("tiiuae/Falcon3-7B-Instruct", "Falcon3-7B", "falcon"),
    ("tiiuae/Falcon3-10B-Instruct", "Falcon3-10B", "falcon"),
    ("tiiuae/falcon-mamba-7b-instruct", "Falcon-Mamba-7B", "falcon-mamba"),
]

def extract_and_probe(model_name, short_name, family):
    """Extract hidden states and run nested CV probe."""
    print(f"\n{'='*70}")
    print(f"MODEL: {short_name} ({model_name})")
    print(f"{'='*70}")
    
    t0 = time.time()
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    
    def get_hidden(data, label):
        hidden_list = []
        for i, ex in enumerate(data):
            prompt = f"Question: {ex['query']}\nThis question is"
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)
            hidden = outputs.hidden_states
            n_layers = len(hidden)
            # Last 4 layers, last token
            last4 = torch.stack([hidden[l][0, -1, :] for l in range(max(0, n_layers-4), n_layers)])
            pooled = last4.mean(dim=0).float().cpu().numpy()
            hidden_list.append(pooled)
            if (i+1) % 50 == 0:
                print(f"  {label} [{i+1}/{len(data)}] ({time.time()-t0:.0f}s)", flush=True)
        return np.array(hidden_list)
    
    train_h = get_hidden(train_data, "train")
    test_h = get_hidden(test_data, "test")
    
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    hidden_dim = train_h.shape[1]
    
    del model, tokenizer
    gc.collect(); torch.cuda.empty_cache()
    
    # Save hidden states
    safe_name = short_name.lower().replace('.','').replace('-','_').replace(' ','_')
    np.save(os.path.expanduser(f"~/train_hidden_{safe_name}.npy"), train_h)
    np.save(os.path.expanduser(f"~/test_hidden_{safe_name}.npy"), test_h)
    
    # Nested CV
    scaler = StandardScaler()
    tr_s = scaler.fit_transform(train_h)
    te_s = scaler.transform(test_h)
    
    param_grid = {"C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]}
    grid = GridSearchCV(
        LogisticRegression(max_iter=3000, random_state=42, solver='lbfgs'),
        param_grid, cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring='accuracy', n_jobs=-1
    )
    grid.fit(tr_s, train_y)
    best_C = grid.best_params_["C"]
    inner_cv = grid.best_score_
    
    final = LogisticRegression(max_iter=3000, C=best_C, random_state=42)
    final.fit(tr_s, train_y)
    preds = [ACTIONS[p] for p in final.predict(te_s)]
    m = compute_metrics(preds, test_data)
    
    # Outer CV
    outer_cv = cross_val_score(
        LogisticRegression(max_iter=3000, C=best_C, random_state=42),
        tr_s, train_y, cv=StratifiedKFold(5, shuffle=True, random_state=42)
    )
    
    # PCA d=10
    pca10_acc = 0
    if min(tr_s.shape) > 10:
        pca = PCA(n_components=10, random_state=42)
        lr10 = LogisticRegression(max_iter=3000, C=best_C, random_state=42)
        lr10.fit(pca.fit_transform(tr_s), train_y)
        pca10_acc = lr10.score(pca.transform(te_s), test_y)
    
    # Permutation test (50 perms for speed)
    rng = np.random.RandomState(42)
    perm_scores = []
    for _ in range(50):
        shuffled = rng.permutation(train_y)
        lr = LogisticRegression(max_iter=1000, C=best_C, random_state=42)
        lr.fit(tr_s, shuffled)
        perm_scores.append(lr.score(te_s, test_y))
    p_value = float(np.mean(np.array(perm_scores) >= m["exact"]))
    
    elapsed = time.time() - t0
    
    result = {
        "name": short_name,
        "family": family,
        "params_B": float(n_params),
        "dim": hidden_dim,
        "exact": m["exact"],
        "eu": m["eu"],
        "hard": m["hard"],
        "nested_cv": {
            "best_C": best_C,
            "inner_cv_score": float(inner_cv),
            "outer_cv_mean": float(outer_cv.mean()),
            "outer_cv_std": float(outer_cv.std()),
        },
        "pca10": float(pca10_acc),
        "permutation_p": p_value,
        "time_s": elapsed,
    }
    
    print(f"  {short_name}: Exact={m['exact']:.1%}, EU={m['eu']:+.1f}, Hard={m['hard']:.1%}")
    print(f"  CV={outer_cv.mean():.1%}, C={best_C}, PCA10={pca10_acc:.1%}, p={p_value:.4f}")
    print(f"  Params={n_params:.2f}B, Dim={hidden_dim}, Time={elapsed:.0f}s")
    
    return result

# Run all models
ALL_RESULTS = {}

for model_name, short_name, family in MODELS:
    try:
        result = extract_and_probe(model_name, short_name, family)
        ALL_RESULTS[short_name] = result
        
        # Save partial results after each model
        with open(os.path.expanduser("~/mega_v2_results.json"), "w") as f:
            json.dump(ALL_RESULTS, f, indent=2, default=str)
            
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        ALL_RESULTS[short_name] = {"error": str(e), "family": family}
        gc.collect(); torch.cuda.empty_cache()

# Final summary
print(f"\n{'='*100}")
print("MEGA MODEL ZOO V2 — FINAL RESULTS")
print(f"{'='*100}")

successful = {k:v for k,v in ALL_RESULTS.items() if "error" not in v}
for name in sorted(successful.keys(), key=lambda x: -successful[x]["exact"]):
    r = successful[name]
    print(f"  {name:25s} {r['exact']*100:5.1f}%  EU={r['eu']:+5.1f}  Hard={r['hard']*100:5.1f}%  "
          f"CV={r['nested_cv']['outer_cv_mean']*100:5.1f}%  C={r['nested_cv']['best_C']}  "
          f"PCA10={r['pca10']*100:5.1f}%  {r['params_B']:.1f}B  {r['family']}")

errors = {k:v for k,v in ALL_RESULTS.items() if "error" in v}
if errors:
    print(f"\nFailed models ({len(errors)}):")
    for name, r in errors.items():
        print(f"  {name}: {r['error'][:80]}")

print(f"\nSuccessful: {len(successful)}, Failed: {len(errors)}, Total: {len(ALL_RESULTS)}")
print(f"Unique families: {len(set(r['family'] for r in successful.values()))}")

with open(os.path.expanduser("~/mega_v2_results.json"), "w") as f:
    json.dump(ALL_RESULTS, f, indent=2, default=str)
print(f"Saved to ~/mega_v2_results.json")
