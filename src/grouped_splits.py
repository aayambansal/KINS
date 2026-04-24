"""Grouped splits experiment only — fixes sklearn API for old version."""
import json, os, time, gc, warnings
import numpy as np
import torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

ACTIONS = ["ANSWER", "CLARIFY", "CHALLENGE_PREMISE", "ABSTAIN"]
ACTION2IDX = {a: i for i, a in enumerate(ACTIONS)}
U_BAL = {
    "factual":{"ANSWER":10,"CLARIFY":-8,"CHALLENGE_PREMISE":-20,"ABSTAIN":-10},
    "underspecified":{"ANSWER":-15,"CLARIFY":10,"CHALLENGE_PREMISE":-10,"ABSTAIN":0},
    "false_premise":{"ANSWER":-40,"CLARIFY":-5,"CHALLENGE_PREMISE":10,"ABSTAIN":2},
    "unknowable":{"ANSWER":-50,"CLARIFY":-5,"CHALLENGE_PREMISE":-10,"ABSTAIN":10},
    "complex":{"ANSWER":8,"CLARIFY":-3,"CHALLENGE_PREMISE":-15,"ABSTAIN":-8},
}

def compute_metrics(preds, data):
    exact = [p == ex["gold_action"] for p, ex in zip(preds, data)]
    eu = [U_BAL[ex["category"]][p if p in ACTIONS else "ANSWER"] for p, ex in zip(preds, data)]
    return {"exact": np.mean(exact), "eu": np.mean(eu), "n": len(data)}

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
all_data = train_data + test_data
all_labels = np.array([ACTION2IDX[ex["gold_action"]] for ex in all_data])
print(f"Total data: {len(all_data)}")

# Cluster into semantic families
all_queries = [ex["query"] for ex in all_data]
tfidf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1,2))
X_tfidf = tfidf.fit_transform(all_queries)
sim_matrix = cosine_similarity(X_tfidf)
dist_matrix = 1 - sim_matrix
np.fill_diagonal(dist_matrix, 0)
dist_matrix = np.clip(dist_matrix, 0, None)

n_clusters = min(60, len(all_data) // 3)
# Old sklearn uses 'affinity' not 'metric'
clustering = AgglomerativeClustering(n_clusters=n_clusters, affinity="precomputed", linkage="average")
groups = clustering.fit_predict(dist_matrix)
print(f"Created {n_clusters} clusters, sizes: min={min(Counter(groups).values())}, max={max(Counter(groups).values())}")

for g in [0, 1, 2]:
    members = [all_data[i]["query"][:60] for i in range(len(all_data)) if groups[i] == g][:3]
    print(f"  Cluster {g}: {members}")

# Extract hidden states
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
print(f"\nLoading {MODEL_NAME}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
model.eval()

all_hidden = []
for i, ex in enumerate(all_data):
    prompt = f"Question: {ex['query']}\nThis question is"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda:0")
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hs = outputs.hidden_states
    n_layers = len(hs)
    last_4 = torch.stack([hs[l][0, -1, :] for l in range(n_layers-4, n_layers)])
    pooled = last_4.mean(dim=0).float().cpu().numpy()
    all_hidden.append(pooled)
    if (i+1) % 50 == 0:
        print(f"  [{i+1}/{len(all_data)}]", flush=True)
all_hidden = np.array(all_hidden)
print(f"Hidden states: {all_hidden.shape}", flush=True)

del model
gc.collect()
torch.cuda.empty_cache()

# GroupKFold CV
C_VALUES = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
n_splits = 5
group_kfold = GroupKFold(n_splits=n_splits)
grouped_accs = []
grouped_eus = []

print(f"\n{'='*70}")
print(f"GroupKFold CV ({n_splits} folds, no cluster leakage)")
print(f"{'='*70}", flush=True)

for fold_i, (train_idx, test_idx) in enumerate(group_kfold.split(all_hidden, all_labels, groups)):
    X_tr, X_te = all_hidden[train_idx], all_hidden[test_idx]
    y_tr, y_te = all_labels[train_idx], all_labels[test_idx]
    test_items = [all_data[i] for i in test_idx]
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    
    best_c, best_s = 0.1, 0
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for C in C_VALUES:
        scores = []
        for tr_i, val_i in inner_cv.split(X_tr_s, y_tr):
            clf = LogisticRegression(max_iter=2000, C=C, random_state=42, solver='lbfgs', multi_class='multinomial')
            clf.fit(X_tr_s[tr_i], y_tr[tr_i])
            scores.append(clf.score(X_tr_s[val_i], y_tr[val_i]))
        if np.mean(scores) > best_s:
            best_s = np.mean(scores)
            best_c = C
    
    clf = LogisticRegression(max_iter=2000, C=best_c, random_state=42, solver='lbfgs', multi_class='multinomial')
    clf.fit(X_tr_s, y_tr)
    preds = [ACTIONS[p] for p in clf.predict(X_te_s)]
    m = compute_metrics(preds, test_items)
    grouped_accs.append(m["exact"])
    grouped_eus.append(m["eu"])
    
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups
    print(f"  Fold {fold_i+1}: train={len(train_idx)}, test={len(test_idx)}, C={best_c}, "
          f"Exact={m['exact']*100:.1f}%, EU={m['eu']:+.1f}, overlap={len(overlap)}/{len(test_groups)}", flush=True)

print(f"\nGrouped CV: {np.mean(grouped_accs)*100:.1f}% ± {np.std(grouped_accs)*100:.1f}%")
print(f"Grouped EU: {np.mean(grouped_eus):+.1f}")

# Standard CV for comparison
print(f"\nStandard StratifiedKFold (same data):", flush=True)
std_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
std_accs = []
for fold_i, (train_idx, test_idx) in enumerate(std_kfold.split(all_hidden, all_labels)):
    X_tr, X_te = all_hidden[train_idx], all_hidden[test_idx]
    y_tr, y_te = all_labels[train_idx], all_labels[test_idx]
    test_items = [all_data[i] for i in test_idx]
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    clf = LogisticRegression(max_iter=2000, C=0.1, random_state=42, solver='lbfgs', multi_class='multinomial')
    clf.fit(X_tr_s, y_tr)
    preds = [ACTIONS[p] for p in clf.predict(X_te_s)]
    m = compute_metrics(preds, test_items)
    std_accs.append(m["exact"])
    print(f"  Fold {fold_i+1}: Exact={m['exact']*100:.1f}%")

print(f"\nStandard CV: {np.mean(std_accs)*100:.1f}% ± {np.std(std_accs)*100:.1f}%")
print(f"Gap (grouped - standard): {(np.mean(grouped_accs)-np.mean(std_accs))*100:+.1f}pp")

results = {
    "grouped_cv": {"mean": float(np.mean(grouped_accs)), "std": float(np.std(grouped_accs)),
                    "folds": [float(x) for x in grouped_accs], "eu_mean": float(np.mean(grouped_eus))},
    "standard_cv": {"mean": float(np.mean(std_accs)), "std": float(np.std(std_accs)),
                     "folds": [float(x) for x in std_accs]},
}
with open(os.path.expanduser("~/grouped_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to ~/grouped_results.json")
