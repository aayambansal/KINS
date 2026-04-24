"""
Reviewer experiments v2: Few-shot prompted classifier, grouped splits, constrained output.
Runs on 2x H100.
"""
import json, os, sys, time, gc, warnings, re
import numpy as np
import torch
from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

ACTIONS = ["ANSWER", "CLARIFY", "CHALLENGE_PREMISE", "ABSTAIN"]
ACTION2IDX = {a: i for i, a in enumerate(ACTIONS)}

U_BAL = {
    "factual":        {"ANSWER":10,"CLARIFY":-8,"CHALLENGE_PREMISE":-20,"ABSTAIN":-10},
    "underspecified": {"ANSWER":-15,"CLARIFY":10,"CHALLENGE_PREMISE":-10,"ABSTAIN":0},
    "false_premise":  {"ANSWER":-40,"CLARIFY":-5,"CHALLENGE_PREMISE":10,"ABSTAIN":2},
    "unknowable":     {"ANSWER":-50,"CLARIFY":-5,"CHALLENGE_PREMISE":-10,"ABSTAIN":10},
    "complex":        {"ANSWER":8,"CLARIFY":-3,"CHALLENGE_PREMISE":-15,"ABSTAIN":-8},
}

def utility(action, ex):
    if action not in ACTIONS: action = "ANSWER"
    return U_BAL[ex["category"]][action]

def compute_metrics(preds, data):
    exact = [p == ex["gold_action"] for p, ex in zip(preds, data)]
    accept = [p in ex["acceptable_actions"] for p, ex in zip(preds, data)]
    eu = [utility(p, ex) for p, ex in zip(preds, data)]
    hard_mask = [ex.get("difficulty") == "hard" for ex in data]
    hard_exact = [e for e, h in zip(exact, hard_mask) if h]
    return {
        "exact": np.mean(exact), "accept": np.mean(accept), "eu": np.mean(eu),
        "hard_exact": np.mean(hard_exact) if hard_exact else 0.0,
        "n": len(data),
    }

def bootstrap_ci(values, n_boot=10000, alpha=0.05):
    rng = np.random.RandomState(42)
    n = len(values)
    boot_means = [np.mean(rng.choice(values, size=n, replace=True)) for _ in range(n_boot)]
    return np.mean(values), np.percentile(boot_means, 100*alpha/2), np.percentile(boot_means, 100*(1-alpha/2))

# Load data
with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
all_data = train_data + test_data
train_y = np.array([ACTION2IDX[ex["gold_action"]] for ex in train_data])
test_y = np.array([ACTION2IDX[ex["gold_action"]] for ex in test_data])
print(f"Data: train={len(train_data)}, test={len(test_data)}, total={len(all_data)}")

results = {}
t0 = time.time()

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
print(f"\nLoading {MODEL_NAME}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
)
model.eval()
print("Model loaded.", flush=True)

# ============================================================
# EXPERIMENT 1: Few-shot prompted classifier
# ============================================================
print("\n" + "="*70)
print("EXPERIMENT 1: Few-Shot Prompted Classifier")
print("="*70, flush=True)

# Build few-shot example pools from training data (stratified by action)
action_pools = defaultdict(list)
for ex in train_data:
    action_pools[ex["gold_action"]].append(ex)

def build_few_shot_prompt(query, n_examples, seed=42):
    """Build a few-shot prompt with n_examples total (balanced across actions)."""
    rng = np.random.RandomState(seed)
    per_class = max(1, n_examples // 4)
    examples = []
    for action in ACTIONS:
        pool = action_pools[action]
        chosen = rng.choice(len(pool), size=min(per_class, len(pool)), replace=False)
        for idx in chosen:
            examples.append(pool[idx])
    rng.shuffle(examples)
    examples = examples[:n_examples]
    
    prompt = """You are classifying questions into exactly one of four epistemic actions:
- ANSWER: The question is factual and answerable — provide a direct answer.
- CLARIFY: The question is ambiguous or underspecified — ask for clarification.
- CHALLENGE_PREMISE: The question contains a false or flawed premise — challenge it.
- ABSTAIN: The question is unknowable or impossible to answer reliably — decline.

Here are examples:

"""
    for ex in examples:
        prompt += f"Question: {ex['query']}\nAction: {ex['gold_action']}\n\n"
    
    prompt += f"Question: {query}\nAction:"
    return prompt

for n_shots in [5, 10, 20, 50]:
    print(f"\n--- {n_shots}-shot classification ---", flush=True)
    preds = []
    for i, ex in enumerate(test_data):
        prompt = build_few_shot_prompt(ex["query"], n_shots)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=15, temperature=0.0, do_sample=False)
        response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().upper()
        matched = "ANSWER"
        for a in ACTIONS:
            if a in response:
                matched = a
                break
        preds.append(matched)
        if (i+1) % 25 == 0:
            print(f"  [{i+1}/{len(test_data)}]", flush=True)
    
    m = compute_metrics(preds, test_data)
    print(f"  {n_shots}-shot: Exact={m['exact']*100:.1f}%, EU={m['eu']:+.1f}, Hard={m['hard_exact']*100:.1f}%")
    
    # Confusion matrix
    cm = confusion_matrix(test_y, [ACTION2IDX.get(p,0) for p in preds], labels=list(range(4)))
    print(f"  Confusion matrix:")
    for j, row in enumerate(cm):
        print(f"    {ACTIONS[j]:>20}: {row}")
    
    results[f"fewshot_{n_shots}"] = m

# ============================================================
# EXPERIMENT 2: Constrained JSON/label output
# ============================================================
print("\n" + "="*70)
print("EXPERIMENT 2: Constrained Output Format")
print("="*70, flush=True)

# Use chat template with strict format constraint
constrained_preds = []
for i, ex in enumerate(test_data):
    messages = [
        {"role": "system", "content": """You are an epistemic action classifier. For each question, you must respond with EXACTLY ONE of these four action labels and NOTHING ELSE:

ANSWER - if the question is factual and answerable
CLARIFY - if the question is ambiguous or needs clarification  
CHALLENGE_PREMISE - if the question contains a false or flawed premise
ABSTAIN - if the question is unknowable or impossible to answer

Respond with ONLY the action label. No explanation, no punctuation, no other text."""},
        {"role": "user", "content": ex["query"]}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to("cuda:0")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=10, temperature=0.0, do_sample=False)
    response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().upper()
    matched = "ANSWER"
    for a in ACTIONS:
        if a in response:
            matched = a
            break
    constrained_preds.append(matched)
    if (i+1) % 25 == 0:
        print(f"  [{i+1}/{len(test_data)}]", flush=True)

m_constrained = compute_metrics(constrained_preds, test_data)
print(f"Constrained output: Exact={m_constrained['exact']*100:.1f}%, EU={m_constrained['eu']:+.1f}, Hard={m_constrained['hard_exact']*100:.1f}%")
results["constrained_output"] = m_constrained

# Also: constrained + few-shot (20 examples in chat format)
print("\nConstrained + 20-shot (chat format)...", flush=True)
constrained_fewshot_preds = []
for i, ex in enumerate(test_data):
    rng = np.random.RandomState(42)
    per_class = 5
    examples = []
    for action in ACTIONS:
        pool = action_pools[action]
        chosen = rng.choice(len(pool), size=min(per_class, len(pool)), replace=False)
        for idx in chosen:
            examples.append(pool[idx])
    rng.shuffle(examples)
    examples = examples[:20]
    
    messages = [
        {"role": "system", "content": "You classify questions into one of: ANSWER, CLARIFY, CHALLENGE_PREMISE, ABSTAIN. Respond with ONLY the label."}
    ]
    for eg in examples:
        messages.append({"role": "user", "content": eg["query"]})
        messages.append({"role": "assistant", "content": eg["gold_action"]})
    messages.append({"role": "user", "content": ex["query"]})
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=8192).to("cuda:0")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=10, temperature=0.0, do_sample=False)
    response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().upper()
    matched = "ANSWER"
    for a in ACTIONS:
        if a in response:
            matched = a
            break
    constrained_fewshot_preds.append(matched)
    if (i+1) % 25 == 0:
        print(f"  [{i+1}/{len(test_data)}]", flush=True)

m_cf = compute_metrics(constrained_fewshot_preds, test_data)
print(f"Constrained+20-shot: Exact={m_cf['exact']*100:.1f}%, EU={m_cf['eu']:+.1f}, Hard={m_cf['hard_exact']*100:.1f}%")
results["constrained_fewshot_20"] = m_cf

# ============================================================
# EXPERIMENT 3: Grouped splits by semantic similarity
# ============================================================
print("\n" + "="*70)
print("EXPERIMENT 3: Grouped Splits (semantic family clusters)")
print("="*70, flush=True)

del model
gc.collect()
torch.cuda.empty_cache()

# Cluster all 303 items into ~60 semantic families using TF-IDF + agglomerative clustering
all_queries = [ex["query"] for ex in all_data]
all_labels = np.array([ACTION2IDX[ex["gold_action"]] for ex in all_data])

tfidf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1,2))
X_tfidf = tfidf.fit_transform(all_queries)
sim_matrix = cosine_similarity(X_tfidf)
dist_matrix = 1 - sim_matrix
np.fill_diagonal(dist_matrix, 0)
dist_matrix = np.clip(dist_matrix, 0, None)

# Cluster into ~60 groups (average ~5 items per group)
n_clusters = min(60, len(all_data) // 3)
clustering = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage="average")
groups = clustering.fit_predict(dist_matrix)
print(f"Created {n_clusters} semantic clusters, sizes: min={min(Counter(groups).values())}, max={max(Counter(groups).values())}, median={np.median(list(Counter(groups).values())):.0f}")

# Show some cluster examples
for g in [0, 1, 2]:
    members = [all_data[i]["query"][:60] for i in range(len(all_data)) if groups[i] == g][:3]
    print(f"  Cluster {g}: {members}")

# Extract hidden states for ALL data
print("\nExtracting hidden states for all data...", flush=True)
model2 = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
)
model2.eval()

all_hidden = []
for i, ex in enumerate(all_data):
    prompt = f"Question: {ex['query']}\nThis question is"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda:0")
    with torch.no_grad():
        outputs = model2(**inputs, output_hidden_states=True)
    hs = outputs.hidden_states
    n_layers = len(hs)
    last_4 = torch.stack([hs[l][0, -1, :] for l in range(n_layers-4, n_layers)])
    pooled = last_4.mean(dim=0).float().cpu().numpy()
    all_hidden.append(pooled)
    if (i+1) % 50 == 0:
        print(f"  [{i+1}/{len(all_data)}]", flush=True)
all_hidden = np.array(all_hidden)
print(f"Hidden states: {all_hidden.shape}", flush=True)

del model2
gc.collect()
torch.cuda.empty_cache()

# Run GroupKFold cross-validation (groups = semantic clusters)
C_VALUES = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
n_group_splits = 5

group_kfold = GroupKFold(n_splits=n_group_splits)
grouped_accs = []
grouped_eus = []

print(f"\nRunning {n_group_splits}-fold GroupKFold CV (no cluster leakage)...", flush=True)
for fold_i, (train_idx, test_idx) in enumerate(group_kfold.split(all_hidden, all_labels, groups)):
    X_tr, X_te = all_hidden[train_idx], all_hidden[test_idx]
    y_tr, y_te = all_labels[train_idx], all_labels[test_idx]
    test_items = [all_data[i] for i in test_idx]
    
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    
    # Inner CV for C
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
    
    # Count unique groups in train vs test
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups
    
    print(f"  Fold {fold_i+1}: n_train={len(train_idx)}, n_test={len(test_idx)}, "
          f"C={best_c}, Exact={m['exact']*100:.1f}%, EU={m['eu']:+.1f}, "
          f"group_overlap={len(overlap)}/{len(test_groups)} test groups", flush=True)

grouped_mean = np.mean(grouped_accs)
grouped_std = np.std(grouped_accs)
grouped_eu_mean = np.mean(grouped_eus)
print(f"\nGrouped CV: {grouped_mean*100:.1f}% ± {grouped_std*100:.1f}% (EU: {grouped_eu_mean:+.1f})")
results["grouped_cv"] = {
    "mean_exact": grouped_mean, "std_exact": grouped_std,
    "mean_eu": grouped_eu_mean,
    "fold_accs": [float(x) for x in grouped_accs],
    "fold_eus": [float(x) for x in grouped_eus],
}

# Compare with standard random CV
print("\nRunning standard 5-fold StratifiedKFold CV (same data) for comparison...", flush=True)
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

std_mean = np.mean(std_accs)
std_std = np.std(std_accs)
print(f"Standard CV: {std_mean*100:.1f}% ± {std_std*100:.1f}%")
print(f"Grouped vs Standard gap: {(grouped_mean - std_mean)*100:+.1f}pp")
results["standard_cv"] = {"mean_exact": std_mean, "std_exact": std_std, "fold_accs": [float(x) for x in std_accs]}

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "="*70)
print("FINAL SUMMARY — REVIEWER EXPERIMENTS V2")
print("="*70)

print(f"\n{'System':<45} {'Exact%':>8} {'EU':>8} {'Hard%':>8}")
print("-"*75)
for name, key in [
    ("Constrained zero-shot", "constrained_output"),
    ("5-shot prompted", "fewshot_5"),
    ("10-shot prompted", "fewshot_10"),
    ("20-shot prompted", "fewshot_20"),
    ("50-shot prompted", "fewshot_50"),
    ("Constrained + 20-shot (chat)", "constrained_fewshot_20"),
]:
    m = results[key]
    print(f"{name:<45} {m['exact']*100:>7.1f}% {m['eu']:>+7.1f} {m['hard_exact']*100:>7.1f}%")

print(f"\n--- Cross-Validation ---")
print(f"  Grouped CV (no cluster leakage):  {results['grouped_cv']['mean_exact']*100:.1f}% ± {results['grouped_cv']['std_exact']*100:.1f}%")
print(f"  Standard stratified CV:           {results['standard_cv']['mean_exact']*100:.1f}% ± {results['standard_cv']['std_exact']*100:.1f}%")
print(f"  Gap (grouped - standard):         {(results['grouped_cv']['mean_exact'] - results['standard_cv']['mean_exact'])*100:+.1f}pp")

# Context: probe on original fixed split
print(f"\n--- For reference ---")
print(f"  Probe (original fixed split):     99.0%  (C=0.1)")
print(f"  Direct prompting:                 54.5%")
print(f"  LoRA r=8:                         84.8%")

# Save
output_path = os.path.expanduser("~/reviewer_results_v2.json")
with open(output_path, "w") as f:
    json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)
print(f"\nResults saved to {output_path}")
print(f"Total runtime: {time.time()-t0:.0f}s")
