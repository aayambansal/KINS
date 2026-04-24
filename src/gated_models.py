"""Test gated models (Llama, Gemma) that need explicit token auth."""
import json, os, time, gc, warnings, traceback
import numpy as np
import torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

# Get token from stored credentials
from huggingface_hub import HfApi
token = HfApi().token
print(f"Token available: {bool(token)}")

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

from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = [
    # Llama family
    ("meta-llama/Llama-3.2-1B-Instruct", "Llama-3.2-1B", "llama"),
    ("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B", "llama"),
    ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B", "llama"),
    ("meta-llama/Llama-3.3-70B-Instruct", "Llama-3.3-70B", "llama"),
    # Gemma family
    ("google/gemma-2-2b-it", "Gemma-2-2B", "gemma"),
    ("google/gemma-2-9b-it", "Gemma-2-9B", "gemma"),
]

ALL_RESULTS = {}

for model_name, short_name, family in MODELS:
    print(f"\n{'='*70}")
    print(f"MODEL: {short_name} ({model_name})")
    print(f"{'='*70}")
    
    try:
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map="auto", 
            trust_remote_code=True, token=token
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
        
        # Save
        safe_name = short_name.lower().replace('.','').replace('-','_')
        np.save(os.path.expanduser(f"~/train_hidden_{safe_name}.npy"), train_h)
        np.save(os.path.expanduser(f"~/test_hidden_{safe_name}.npy"), test_h)
        
        # Nested CV
        scaler = StandardScaler()
        tr_s = scaler.fit_transform(train_h)
        te_s = scaler.transform(test_h)
        
        grid = GridSearchCV(
            LogisticRegression(max_iter=3000, random_state=42),
            {"C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]},
            cv=StratifiedKFold(5, shuffle=True, random_state=42),
            scoring='accuracy', n_jobs=-1
        )
        grid.fit(tr_s, train_y)
        best_C = grid.best_params_["C"]
        
        final = LogisticRegression(max_iter=3000, C=best_C, random_state=42)
        final.fit(tr_s, train_y)
        preds = [ACTIONS[p] for p in final.predict(te_s)]
        
        exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
        eu = np.mean([utility(preds[i], test_data[i]) for i in range(len(test_data))])
        hard = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty")=="hard"]
        
        outer_cv = cross_val_score(
            LogisticRegression(max_iter=3000, C=best_C, random_state=42),
            tr_s, train_y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
        
        # PCA d=10
        pca = PCA(n_components=10, random_state=42)
        lr10 = LogisticRegression(max_iter=3000, C=best_C, random_state=42)
        lr10.fit(pca.fit_transform(tr_s), train_y)
        pca10 = lr10.score(pca.transform(te_s), test_y)
        
        # Permutation
        rng = np.random.RandomState(42)
        perm_scores = [LogisticRegression(max_iter=1000, C=best_C, random_state=i).fit(tr_s, rng.permutation(train_y)).score(te_s, test_y) for i in range(50)]
        p_val = float(np.mean(np.array(perm_scores) >= exact))
        
        elapsed = time.time() - t0
        
        ALL_RESULTS[short_name] = {
            "name": short_name, "family": family, "params_B": float(n_params),
            "dim": hidden_dim, "exact": float(exact), "eu": float(eu),
            "hard": float(np.mean(hard)) if hard else 0.0,
            "nested_cv": {"best_C": best_C, "outer_cv_mean": float(outer_cv.mean()),
                          "outer_cv_std": float(outer_cv.std())},
            "pca10": float(pca10), "permutation_p": p_val, "time_s": elapsed,
        }
        
        print(f"  {short_name}: Exact={exact:.1%}, EU={eu:+.1f}, Hard={np.mean(hard):.1%}")
        print(f"  CV={outer_cv.mean():.1%}, C={best_C}, PCA10={pca10:.1%}, p={p_val:.4f}")
        print(f"  Params={n_params:.2f}B, Dim={hidden_dim}, Time={elapsed:.0f}s")
        
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        ALL_RESULTS[short_name] = {"error": str(e), "family": family}
        gc.collect(); torch.cuda.empty_cache()
    
    # Save partial
    with open(os.path.expanduser("~/gated_results.json"), "w") as f:
        json.dump(ALL_RESULTS, f, indent=2, default=str)

# Summary
print(f"\n{'='*80}")
print("GATED MODELS RESULTS")
print(f"{'='*80}")
for name in sorted(ALL_RESULTS.keys(), key=lambda x: -ALL_RESULTS[x].get("exact",0)):
    r = ALL_RESULTS[name]
    if "error" in r:
        print(f"  {name:25s} ERROR: {r['error'][:60]}")
    else:
        print(f"  {name:25s} {r['exact']*100:5.1f}%  EU={r['eu']:+5.1f}  {r['params_B']:.1f}B  {r['family']}")
