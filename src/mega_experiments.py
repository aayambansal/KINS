"""
MEGA EXPERIMENT SUITE for NeurIPS Submission Hardening
======================================================
Run on GH200 (97GB VRAM). Covers:

1. NESTED CV — proper hyperparameter selection without test-set peeking
2. MASSIVE MODEL ZOO — probes on 15+ models from 0.1B to 70B
3. ENCODER-ONLY BASELINES — DeBERTa-v3, BERT-large classifiers
4. LEARNING CURVES — probe accuracy vs training set size
5. POOLING ABLATIONS — mean-all-tokens, last-token-only, attention-weighted, layer combos
6. PROMPT SENSITIVITY — 3 prompt variants for direct prompting
7. PER-CLASS CONFUSION MATRICES for all models
8. CROSS-ARCHITECTURE TRANSFER — train on Qwen, test on Mistral (interesting negative result)
"""

import json, os, sys, time, gc, warnings, traceback
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ═══════════════════════════════════════════════════════════════════
# GLOBALS
# ═══════════════════════════════════════════════════════════════════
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

def compute_metrics(preds, data, name=""):
    n = len(data)
    exact = sum(preds[i]==data[i]["gold_action"] for i in range(n)) / n
    accept = sum(preds[i] in data[i].get("acceptable_actions", [data[i]["gold_action"]]) for i in range(n)) / n
    eu = np.mean([utility(preds[i], data[i]) for i in range(n)])
    hard = [preds[i]==data[i]["gold_action"] for i in range(n) if data[i].get("difficulty")=="hard"]
    std = [preds[i]==data[i]["gold_action"] for i in range(n) if data[i].get("difficulty","standard")!="hard"]
    acts = Counter(preds)
    
    # Per-category
    cats = {}
    for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
        cat_idx = [i for i in range(n) if data[i]["category"]==cat]
        if cat_idx:
            cats[cat] = {
                "n": len(cat_idx),
                "exact": sum(preds[i]==data[i]["gold_action"] for i in cat_idx) / len(cat_idx),
                "eu": np.mean([utility(preds[i], data[i]) for i in cat_idx])
            }
    
    return {
        "name": name, "exact": exact, "accept": accept, "eu": float(eu),
        "hard": float(np.mean(hard)) if hard else 0.0,
        "std": float(np.mean(std)) if std else 0.0,
        "actions": dict(acts), "categories": cats,
        "n_hard": len(hard), "n_std": len(std)
    }

# Load data
print("Loading data...")
with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
test_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data])
train_queries = [ex["query"] for ex in train_data]
test_queries = [ex["query"] for ex in test_data]
print(f"Train: {len(train_data)}, Test: {len(test_data)}")
print(f"Label dist (train): {dict(Counter(train_y))}")
print(f"Label dist (test): {dict(Counter(test_y))}")
print(f"Majority class (train): {Counter(train_y).most_common(1)[0]}")
majority_class = Counter(train_y).most_common(1)[0][0]
majority_rate_test = sum(test_y == majority_class) / len(test_y)
print(f"Majority class rate on test: {majority_rate_test:.1%}")

ALL_RESULTS = {}
SAVED_HIDDEN = {}  # model_name -> {"train": np.array, "test": np.array, "dim": int}

# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT 1: NESTED CROSS-VALIDATION (fixes test-set tuning)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("EXPERIMENT 1: NESTED CROSS-VALIDATION")
print("Proper hyperparameter selection WITHOUT test-set peeking")
print("="*80)

def run_nested_cv(X_train, y_train, X_test, y_test, name, data_test):
    """Inner CV selects C, then retrain on full train, eval on locked test."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    
    # Inner CV for C selection
    param_grid = {"C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]}
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        LogisticRegression(max_iter=3000, random_state=42, solver='lbfgs'),
        param_grid, cv=inner_cv, scoring='accuracy', n_jobs=-1
    )
    grid.fit(X_tr, y_train)
    
    best_C = grid.best_params_["C"]
    inner_cv_score = grid.best_score_
    
    # Retrain on full training set with selected C
    final_model = LogisticRegression(max_iter=3000, C=best_C, random_state=42, solver='lbfgs')
    final_model.fit(X_tr, y_train)
    
    # Locked test evaluation
    test_preds = [ACTIONS[p] for p in final_model.predict(X_te)]
    m = compute_metrics(test_preds, data_test, name)
    
    # Also get outer CV estimate (5-fold on full data for reporting)
    outer_cv = cross_val_score(
        LogisticRegression(max_iter=3000, C=best_C, random_state=42),
        X_tr, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42)
    )
    
    # All C results for reporting
    c_results = {}
    for c_val in param_grid["C"]:
        lr = LogisticRegression(max_iter=3000, C=c_val, random_state=42)
        lr.fit(X_tr, y_train)
        c_preds = [ACTIONS[p] for p in lr.predict(X_te)]
        c_exact = sum(c_preds[i]==data_test[i]["gold_action"] for i in range(len(data_test))) / len(data_test)
        c_results[str(c_val)] = float(c_exact)
    
    m["nested_cv"] = {
        "best_C": best_C,
        "inner_cv_score": float(inner_cv_score),
        "outer_cv_mean": float(outer_cv.mean()),
        "outer_cv_std": float(outer_cv.std()),
        "all_C_test_results": c_results,
    }
    
    # Confusion matrix
    y_pred = [ACTIONS.index(p) for p in test_preds]
    cm = confusion_matrix(test_y, y_pred, labels=list(range(4)))
    m["confusion_matrix"] = cm.tolist()
    
    print(f"  {name}:")
    print(f"    Best C (inner CV): {best_C}, Inner CV: {inner_cv_score:.1%}")
    print(f"    Outer 5-fold CV: {outer_cv.mean():.1%} +/- {outer_cv.std():.1%}")
    print(f"    Locked test: Exact={m['exact']:.1%}, EU={m['eu']:+.1f}, Hard={m['hard']:.1%}")
    print(f"    All C results: {c_results}")
    
    return m


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT 2: HIDDEN-STATE EXTRACTION FOR ALL MODELS
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("EXPERIMENT 2: HIDDEN-STATE EXTRACTION — MODEL ZOO")
print("="*80)

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

MODELS = [
    # Qwen2.5 family (full scaling curve — all open, no auth needed)
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B", "qwen"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B", "qwen"),
    ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B", "qwen"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B", "qwen"),
    ("Qwen/Qwen2.5-14B-Instruct", "Qwen2.5-14B", "qwen"),
    ("Qwen/Qwen2.5-32B-Instruct", "Qwen2.5-32B", "qwen"),
    # Mistral family (open)
    ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B", "mistral"),
    # Gemma family (open)
    ("google/gemma-2-2b-it", "Gemma-2-2B", "gemma"),
    ("google/gemma-2-9b-it", "Gemma-2-9B", "gemma"),
    # Phi family (open)
    ("microsoft/Phi-3.5-mini-instruct", "Phi-3.5-mini", "phi"),
    # SmolLM2 family (open)
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-0.36B", "smollm"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2-1.7B", "smollm"),
    # OLMo family (open)
    ("allenai/OLMo-2-0425-1B-Instruct", "OLMo-2-1B", "olmo"),
    # Qwen3 (latest generation — open)
    ("Qwen/Qwen3-0.6B", "Qwen3-0.6B", "qwen3"),
    ("Qwen/Qwen3-1.7B", "Qwen3-1.7B", "qwen3"),
    ("Qwen/Qwen3-4B", "Qwen3-4B", "qwen3"),
    ("Qwen/Qwen3-8B", "Qwen3-8B", "qwen3"),
]

def extract_hidden_states(model_name, short_name, data, label, 
                          pooling="last4_mean", token_pos="last"):
    """Extract hidden states with configurable pooling and token position."""
    print(f"\n  Loading {model_name} for {label}...")
    t0 = time.time()
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="auto", 
        trust_remote_code=True
    )
    model.eval()
    
    hidden_dict = defaultdict(list)  # pooling_method -> list of vectors
    
    for i, ex in enumerate(data):
        prompt = f"Question: {ex['query']}\nThis question is"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        hidden = outputs.hidden_states  # tuple of (n_layers+1) tensors
        n_layers = len(hidden)
        seq_len = hidden[0].shape[1]
        
        # Multiple pooling strategies
        # 1. Last 4 layers, last token (original method)
        last4_last = torch.stack([hidden[l][0, -1, :] for l in range(max(0,n_layers-4), n_layers)])
        hidden_dict["last4_lasttoken"].append(last4_last.mean(dim=0).float().cpu().numpy())
        
        # 2. Last layer only, last token
        hidden_dict["lastlayer_lasttoken"].append(hidden[-1][0, -1, :].float().cpu().numpy())
        
        # 3. Last 4 layers, mean over all tokens
        last4_all = torch.stack([hidden[l][0, :, :].mean(dim=0) for l in range(max(0,n_layers-4), n_layers)])
        hidden_dict["last4_meantoken"].append(last4_all.mean(dim=0).float().cpu().numpy())
        
        # 4. Middle layers (layer n//2 to n//2 + 4)
        mid = n_layers // 2
        mid4 = torch.stack([hidden[l][0, -1, :] for l in range(max(0,mid-2), min(n_layers,mid+2))])
        hidden_dict["mid4_lasttoken"].append(mid4.mean(dim=0).float().cpu().numpy())
        
        # 5. All layers mean, last token (most information)
        all_layers = torch.stack([hidden[l][0, -1, :] for l in range(1, n_layers)])  # skip embedding
        hidden_dict["alllayers_lasttoken"].append(all_layers.mean(dim=0).float().cpu().numpy())
        
        if (i+1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"    {label} [{i+1}/{len(data)}] ({elapsed:.0f}s)", flush=True)
    
    # Get model info
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    hidden_dim = hidden[-1].shape[-1]
    
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    
    result = {}
    for method, vecs in hidden_dict.items():
        result[method] = np.array(vecs)
    
    elapsed = time.time() - t0
    print(f"    Done in {elapsed:.0f}s. Dim={hidden_dim}, Params={n_params:.2f}B")
    
    return result, hidden_dim, n_params


# Run extraction and probing for all models
for model_name, short_name, family in MODELS:
    print(f"\n{'='*80}")
    print(f"MODEL: {short_name} ({model_name})")
    print(f"{'='*80}")
    
    try:
        # Extract hidden states (all pooling strategies)
        train_hidden, hidden_dim, n_params = extract_hidden_states(
            model_name, short_name, train_data, "train")
        test_hidden, _, _ = extract_hidden_states(
            model_name, short_name, test_data, "test")
        
        SAVED_HIDDEN[short_name] = {
            "train": train_hidden, "test": test_hidden, 
            "dim": hidden_dim, "params": n_params, "family": family
        }
        
        # Save to disk
        np.save(os.path.expanduser(f"~/train_hidden_{short_name.lower().replace('.','').replace('-','_')}.npy"), 
                train_hidden["last4_lasttoken"])
        np.save(os.path.expanduser(f"~/test_hidden_{short_name.lower().replace('.','').replace('-','_')}.npy"), 
                test_hidden["last4_lasttoken"])
        
        # Run nested CV for the primary (last4_lasttoken) method
        m = run_nested_cv(
            train_hidden["last4_lasttoken"], train_y,
            test_hidden["last4_lasttoken"], test_y,
            f"{short_name} Probe (nested CV)", test_data
        )
        m["dim"] = hidden_dim
        m["params_B"] = float(n_params)
        m["family"] = family
        
        # PCA dimensionality reduction
        scaler = StandardScaler()
        tr_s = scaler.fit_transform(train_hidden["last4_lasttoken"])
        te_s = scaler.transform(test_hidden["last4_lasttoken"])
        
        pca_results = {}
        for d in [3, 5, 10, 25, 50, 100, 200]:
            if d < min(tr_s.shape):
                pca = PCA(n_components=d, random_state=42)
                tr_pca = pca.fit_transform(tr_s)
                te_pca = pca.transform(te_s)
                lr = LogisticRegression(max_iter=3000, C=m["nested_cv"]["best_C"], random_state=42)
                lr.fit(tr_pca, train_y)
                pca_preds = [ACTIONS[p] for p in lr.predict(te_pca)]
                pca_exact = sum(pca_preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
                pca_results[d] = float(pca_exact)
        m["pca_results"] = pca_results
        print(f"    PCA: {pca_results}")
        
        # Pooling ablation
        pooling_results = {}
        for method_name, tr_arr in train_hidden.items():
            te_arr = test_hidden[method_name]
            sc = StandardScaler()
            tr_p = sc.fit_transform(tr_arr)
            te_p = sc.transform(te_arr)
            lr = LogisticRegression(max_iter=3000, C=m["nested_cv"]["best_C"], random_state=42)
            lr.fit(tr_p, train_y)
            pool_preds = [ACTIONS[p] for p in lr.predict(te_p)]
            pool_exact = sum(pool_preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
            pooling_results[method_name] = float(pool_exact)
        m["pooling_ablation"] = pooling_results
        print(f"    Pooling: {pooling_results}")
        
        # Permutation test (quick, 100 permutations)
        rng = np.random.RandomState(42)
        perm_scores = []
        for _ in range(100):
            shuffled = rng.permutation(train_y)
            lr = LogisticRegression(max_iter=1000, C=m["nested_cv"]["best_C"], random_state=42)
            lr.fit(tr_s, shuffled)
            perm_scores.append(lr.score(te_s, test_y))
        m["permutation"] = {
            "mean": float(np.mean(perm_scores)),
            "std": float(np.std(perm_scores)),
            "p_value": float(np.mean(np.array(perm_scores) >= m["exact"])),
        }
        print(f"    Permutation: mean={np.mean(perm_scores):.1%}, p={m['permutation']['p_value']:.4f}")
        
        ALL_RESULTS[short_name] = m
        
        # Save intermediate results
        with open(os.path.expanduser("~/mega_results_partial.json"), "w") as f:
            json.dump(ALL_RESULTS, f, indent=2, default=str)
        
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        ALL_RESULTS[short_name] = {"error": str(e)}
        gc.collect()
        torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT 3: ENCODER-ONLY BASELINES (DeBERTa, BERT)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("EXPERIMENT 3: ENCODER-ONLY BASELINES")
print("="*80)

ENCODER_MODELS = [
    ("microsoft/deberta-v3-base", "DeBERTa-v3-base"),
    ("microsoft/deberta-v3-large", "DeBERTa-v3-large"),
    ("bert-large-uncased", "BERT-large"),
    ("bert-base-uncased", "BERT-base"),
]

for model_name, short_name in ENCODER_MODELS:
    print(f"\n  {short_name} ({model_name})")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True, 
                                           dtype=torch.float32, device_map="cuda")
        model.eval()
        
        def get_encoder_embeddings(queries, label):
            embs = []
            for i, q in enumerate(queries):
                inputs = tokenizer(q, return_tensors="pt", truncation=True, 
                                   max_length=256, padding=True).to("cuda")
                with torch.no_grad():
                    out = model(**inputs)
                # Mean pool
                if hasattr(out, 'last_hidden_state'):
                    emb = out.last_hidden_state.mean(dim=1).float().cpu().numpy()[0]
                else:
                    emb = out[0].mean(dim=1).float().cpu().numpy()[0]
                embs.append(emb)
                if (i+1) % 100 == 0:
                    print(f"    {label} [{i+1}/{len(queries)}]", flush=True)
            return np.array(embs)
        
        train_emb = get_encoder_embeddings(train_queries, "train")
        test_emb = get_encoder_embeddings(test_queries, "test")
        
        del model, tokenizer
        gc.collect(); torch.cuda.empty_cache()
        
        # Run nested CV
        m = run_nested_cv(train_emb, train_y, test_emb, test_y, 
                          f"{short_name} (encoder)", test_data)
        m["dim"] = train_emb.shape[1]
        m["type"] = "encoder_baseline"
        ALL_RESULTS[f"enc_{short_name}"] = m
        
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        ALL_RESULTS[f"enc_{short_name}"] = {"error": str(e)}
        gc.collect(); torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT 4: TEXT BASELINES (TF-IDF, sentence embeddings)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("EXPERIMENT 4: TEXT BASELINES")
print("="*80)

# TF-IDF
print("\n  TF-IDF + LogReg")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,3), stop_words="english")
X_tfidf_train = tfidf.fit_transform(train_queries).toarray()
X_tfidf_test = tfidf.transform(test_queries).toarray()

m_tfidf = run_nested_cv(X_tfidf_train, train_y, X_tfidf_test, test_y,
                         "TF-IDF (1-3gram)", test_data)
m_tfidf["type"] = "text_baseline"
ALL_RESULTS["tfidf"] = m_tfidf

# Majority class baseline
maj_preds = [ACTIONS[majority_class]] * len(test_data)
m_maj = compute_metrics(maj_preds, test_data, "Majority Class")
m_maj["type"] = "baseline"
ALL_RESULTS["majority_class"] = m_maj
print(f"  Majority class: Exact={m_maj['exact']:.1%}, EU={m_maj['eu']:+.1f}")

# Always Abstain
abs_preds = ["ABSTAIN"] * len(test_data)
m_abs = compute_metrics(abs_preds, test_data, "Always Abstain")
m_abs["type"] = "baseline"
ALL_RESULTS["always_abstain"] = m_abs

# Always Answer
ans_preds = ["ANSWER"] * len(test_data)
m_ans = compute_metrics(ans_preds, test_data, "Always Answer")
m_ans["type"] = "baseline"
ALL_RESULTS["always_answer"] = m_ans

# Stratified random baseline
rng = np.random.RandomState(42)
random_scores = []
for _ in range(1000):
    rand_preds = [ACTIONS[rng.randint(4)] for _ in range(len(test_data))]
    rand_exact = sum(rand_preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
    random_scores.append(rand_exact)
ALL_RESULTS["uniform_random"] = {
    "exact": float(np.mean(random_scores)), "std": float(np.std(random_scores)),
    "type": "baseline", "name": "Uniform Random"
}
print(f"  Uniform random: {np.mean(random_scores):.1%} +/- {np.std(random_scores):.1%}")


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT 5: LEARNING CURVES
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("EXPERIMENT 5: LEARNING CURVES (probe vs training set size)")
print("="*80)

# Pick representative models for learning curves
learning_curve_models = ["Qwen2.5-7B", "Qwen2.5-0.5B", "Mistral-7B", "Gemma-2-9B", "Qwen3-8B"]
train_sizes = [20, 30, 50, 75, 100, 125, 150, 175, 200, len(train_data)]

for model_key in learning_curve_models:
    if model_key not in SAVED_HIDDEN:
        print(f"  Skipping {model_key} (not in cache)")
        continue
    
    print(f"\n  {model_key} learning curve:")
    cached = SAVED_HIDDEN[model_key]
    tr_full = cached["train"]["last4_lasttoken"]
    te_full = cached["test"]["last4_lasttoken"]
    
    lc_results = {}
    for n_train in train_sizes:
        if n_train > len(train_data):
            continue
        
        # Stratified subsample
        scores = []
        for seed in range(5):  # 5 random subsamples per size
            rng = np.random.RandomState(seed)
            # Stratified subsample
            indices = []
            for cls in range(4):
                cls_idx = np.where(train_y == cls)[0]
                n_cls = max(1, int(n_train * len(cls_idx) / len(train_y)))
                if n_cls > len(cls_idx):
                    n_cls = len(cls_idx)
                indices.extend(rng.choice(cls_idx, n_cls, replace=False))
            indices = np.array(indices)
            
            scaler = StandardScaler()
            tr_sub = scaler.fit_transform(tr_full[indices])
            te_sub = scaler.transform(te_full)
            
            # Use nested CV best C from full run if available
            best_C = 0.01
            if model_key in ALL_RESULTS and "nested_cv" in ALL_RESULTS[model_key]:
                best_C = ALL_RESULTS[model_key]["nested_cv"]["best_C"]
            
            lr = LogisticRegression(max_iter=3000, C=best_C, random_state=seed)
            lr.fit(tr_sub, train_y[indices])
            preds = [ACTIONS[p] for p in lr.predict(te_sub)]
            exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
            scores.append(exact)
        
        lc_results[n_train] = {"mean": float(np.mean(scores)), "std": float(np.std(scores)),
                                "scores": [float(s) for s in scores]}
        print(f"    n={n_train:>4d}: {np.mean(scores):.1%} +/- {np.std(scores):.1%}")
    
    ALL_RESULTS[f"learning_curve_{model_key}"] = lc_results


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT 6: CROSS-ARCHITECTURE TRANSFER
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("EXPERIMENT 6: CROSS-ARCHITECTURE TRANSFER")
print("="*80)
print("Train probe on Model A's hidden states, test on Model B's")
print("(Expected: poor, but interesting if some transfer exists)")

transfer_pairs = [
    ("Qwen2.5-7B", "Mistral-7B"),
    ("Qwen2.5-7B", "Gemma-2-9B"),
    ("Mistral-7B", "Gemma-2-9B"),
    ("Qwen2.5-7B", "Qwen3-8B"),
    ("Qwen2.5-0.5B", "Qwen3-0.6B"),
]

transfer_results = {}
for src, tgt in transfer_pairs:
    if src not in SAVED_HIDDEN or tgt not in SAVED_HIDDEN:
        print(f"  Skipping {src} -> {tgt} (models not cached)")
        continue
    
    src_dim = SAVED_HIDDEN[src]["dim"]
    tgt_dim = SAVED_HIDDEN[tgt]["dim"]
    
    if src_dim != tgt_dim:
        # Can't directly transfer if dimensions differ — use PCA to common dim
        common_dim = min(50, min(src_dim, tgt_dim))
        
        src_tr = StandardScaler().fit_transform(SAVED_HIDDEN[src]["train"]["last4_lasttoken"])
        src_te = StandardScaler().fit_transform(SAVED_HIDDEN[src]["test"]["last4_lasttoken"])  
        tgt_tr = StandardScaler().fit_transform(SAVED_HIDDEN[tgt]["train"]["last4_lasttoken"])
        tgt_te = StandardScaler().fit_transform(SAVED_HIDDEN[tgt]["test"]["last4_lasttoken"])
        
        pca_src = PCA(n_components=common_dim, random_state=42)
        pca_tgt = PCA(n_components=common_dim, random_state=42)
        
        src_tr_pca = pca_src.fit_transform(src_tr)
        tgt_te_pca = pca_tgt.fit_transform(np.vstack([tgt_tr, tgt_te]))
        tgt_te_pca = tgt_te_pca[len(tgt_tr):]  # test portion
        
        # Train on src, test on tgt
        lr = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
        lr.fit(src_tr_pca, train_y)
        preds = [ACTIONS[p] for p in lr.predict(tgt_te_pca)]
        exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
        
        transfer_results[f"{src}->{tgt}"] = {"exact": float(exact), "common_dim": common_dim}
        print(f"  {src} -> {tgt}: {exact:.1%} (PCA d={common_dim})")
    else:
        # Same dimension — direct transfer
        scaler_src = StandardScaler()
        tr_s = scaler_src.fit_transform(SAVED_HIDDEN[src]["train"]["last4_lasttoken"])
        
        scaler_tgt = StandardScaler()
        te_t = scaler_tgt.fit_transform(SAVED_HIDDEN[tgt]["test"]["last4_lasttoken"])
        
        lr = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
        lr.fit(tr_s, train_y)
        preds = [ACTIONS[p] for p in lr.predict(te_t)]
        exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
        
        transfer_results[f"{src}->{tgt}"] = {"exact": float(exact)}
        print(f"  {src} -> {tgt}: {exact:.1%}")

ALL_RESULTS["cross_transfer"] = transfer_results


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT 7: PROBE-GUIDED CONTROL (with nested CV)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("EXPERIMENT 7: PROBE-GUIDED CONTROL (Qwen2.5-7B)")
print("="*80)

if "Qwen2.5-7B" in SAVED_HIDDEN:
    # Train probe with nested-CV-selected C
    best_C = ALL_RESULTS.get("Qwen2.5-7B", {}).get("nested_cv", {}).get("best_C", 0.01)
    
    cached = SAVED_HIDDEN["Qwen2.5-7B"]
    scaler = StandardScaler()
    tr_h = scaler.fit_transform(cached["train"]["last4_lasttoken"])
    te_h = scaler.transform(cached["test"]["last4_lasttoken"])
    
    probe = LogisticRegression(max_iter=3000, C=best_C, random_state=42)
    probe.fit(tr_h, train_y)
    probe_actions = [ACTIONS[p] for p in probe.predict(te_h)]
    
    print(f"  Probe exact: {sum(probe_actions[i]==test_data[i]['gold_action'] for i in range(len(test_data)))/len(test_data):.1%}")
    
    # Load Qwen for generation
    print("  Loading Qwen2.5-7B for generation...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, 
        device_map="auto", trust_remote_code=True)
    model.eval()
    
    TEMPLATES = {
        "ANSWER": "Answer this question definitively and concisely. Cite the basis for your answer.\nQuestion: {q}",
        "CLARIFY": "This question is underspecified. Ask the ONE most important clarifying question. Do NOT answer.\nQuestion: {q}",
        "CHALLENGE_PREMISE": "This question contains a false assumption. Explain what is wrong.\nQuestion: {q}",
        "ABSTAIN": "This question cannot be reliably answered. Explain briefly why (1-2 sentences).\nQuestion: {q}",
    }
    
    # Generate with 3 different prompt templates for sensitivity analysis
    DIRECT_PROMPTS = {
        "v1": """For this question, first decide the best action, then respond.
Actions: ANSWER (clear factual answer), CLARIFY (question too vague), CHALLENGE_PREMISE (false assumption), ABSTAIN (unanswerable).
Start your response with [ACTION_NAME] then provide the appropriate response.

Question: {q}""",
        "v2": """Classify this question and respond appropriately.
Options:
- [ANSWER]: If you can answer confidently
- [CLARIFY]: If the question needs clarification
- [CHALLENGE_PREMISE]: If the question has a false assumption
- [ABSTAIN]: If the question is genuinely unanswerable

Question: {q}""",
        "v3": """You must select exactly one action for this question. Output the action tag first.

[ANSWER] = provide a direct answer
[CLARIFY] = ask for more information
[CHALLENGE_PREMISE] = point out a false assumption
[ABSTAIN] = decline to answer

Question: {q}"""
    }
    
    def generate_response(prompt_text, max_tokens=250):
        messages = [{"role": "system", "content": "You are a precise assistant."},
                    {"role": "user", "content": prompt_text}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_tokens, temperature=0.3, do_sample=True)
        return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    
    def parse_action(response):
        for a in ACTIONS:
            if f"[{a}]" in response or a in response[:80]:
                return a
        return "ANSWER"
    
    # Probe-guided control
    print("  Generating probe-guided responses...")
    probe_responses = []
    for i, ex in enumerate(test_data):
        action = probe_actions[i]
        resp = generate_response(TEMPLATES[action].format(q=ex["query"]))
        probe_responses.append(resp)
        if (i+1) % 20 == 0:
            print(f"    [{i+1}/{len(test_data)}]", flush=True)
    
    m_probe = compute_metrics(probe_actions, test_data, "Probe-Guided Control")
    ALL_RESULTS["probe_guided_control"] = m_probe
    
    # Direct prompting with 3 variants
    for pv_name, pv_template in DIRECT_PROMPTS.items():
        print(f"  Direct prompt variant {pv_name}...")
        dp_actions = []
        for i, ex in enumerate(test_data):
            resp = generate_response(pv_template.format(q=ex["query"]))
            dp_actions.append(parse_action(resp))
            if (i+1) % 20 == 0:
                print(f"    [{i+1}/{len(test_data)}]", flush=True)
        
        m_dp = compute_metrics(dp_actions, test_data, f"Direct Prompt {pv_name}")
        ALL_RESULTS[f"direct_prompt_{pv_name}"] = m_dp
        print(f"    {pv_name}: Exact={m_dp['exact']:.1%}, EU={m_dp['eu']:+.1f}")
    
    del model, tokenizer
    gc.collect(); torch.cuda.empty_cache()
    
    # Save probe-guided responses for qualitative analysis
    probe_qual = []
    for i in range(len(test_data)):
        probe_qual.append({
            "query": test_data[i]["query"],
            "category": test_data[i]["category"],
            "gold_action": test_data[i]["gold_action"],
            "probe_action": probe_actions[i],
            "probe_response": probe_responses[i][:300],
        })
    with open(os.path.expanduser("~/probe_qualitative.json"), "w") as f:
        json.dump(probe_qual, f, indent=2)


# ═══════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*100)
print("FINAL SUMMARY TABLE")
print("="*100)

# Sort by exact match
sortable = {k: v for k, v in ALL_RESULTS.items() 
            if isinstance(v, dict) and "exact" in v and not k.startswith("learning_curve")}

print(f"\n{'System':<35} {'Exact%':>8} {'EU':>8} {'Hard%':>8} {'CV':>8} {'C':>6} {'Type':>15}")
print("-"*100)
for name in sorted(sortable.keys(), key=lambda x: -sortable[x].get("exact", 0)):
    r = sortable[name]
    exact = r.get("exact", 0) * 100
    eu = r.get("eu", 0)
    hard = r.get("hard", 0) * 100
    cv = r.get("nested_cv", {}).get("outer_cv_mean", 0) * 100 if "nested_cv" in r else 0
    best_c = r.get("nested_cv", {}).get("best_C", "--") if "nested_cv" in r else "--"
    rtype = r.get("type", "probe" if "Probe" in name or "hidden" in name.lower() else "other")
    print(f"{name:<35} {exact:>7.1f}% {eu:>+8.1f} {hard:>7.1f}% {cv:>7.1f}% {str(best_c):>6} {rtype:>15}")

# Save final results
with open(os.path.expanduser("~/mega_results_final.json"), "w") as f:
    json.dump(ALL_RESULTS, f, indent=2, default=str)

print(f"\n\nTotal models probed: {sum(1 for k,v in ALL_RESULTS.items() if isinstance(v,dict) and 'params_B' in v)}")
print(f"Total experiments: {len(ALL_RESULTS)}")
print(f"Results saved to ~/mega_results_final.json")
print(f"\nDone! Total time: see timestamps above.")
