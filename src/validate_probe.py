"""
Validate the hidden-state probe result.
========================================
The 98% exact match with 100% train accuracy is suspicious.
3584 dimensions >> 204 training examples = classic overfitting risk.

Tests:
1. K-fold cross-validation on training set
2. Random label baseline (are hidden states truly informative?)
3. PCA dimension reduction (how many dimensions needed?)
4. Regularization sweep (L2 penalty)
5. Replicate with Mistral-7B hidden states
6. Permutation test (statistical significance)
"""
import json, os, sys, time, gc, numpy as np, torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.decomposition import PCA
from xgboost import XGBClassifier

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

# Load data
with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
test_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data])

# Load Qwen hidden states
train_hidden = np.load(os.path.expanduser("~/train_hidden_qwen.npy"))
test_hidden = np.load(os.path.expanduser("~/test_hidden_qwen.npy"))
print(f"Hidden states: train={train_hidden.shape}, test={test_hidden.shape}")
print(f"Label distribution (train): {dict(Counter(train_y))}")
print(f"Label distribution (test): {dict(Counter(test_y))}")

scaler = StandardScaler()
train_h = scaler.fit_transform(train_hidden)
test_h = scaler.transform(test_hidden)

# ── Test 1: Stratified K-Fold Cross-Validation ──
print("\n" + "="*70)
print("TEST 1: Stratified K-Fold Cross-Validation")
print("="*70)

for k in [3, 5, 10]:
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    # LogReg
    lr_scores = cross_val_score(
        LogisticRegression(max_iter=2000, C=1.0, random_state=42),
        train_h, train_y, cv=cv, scoring='accuracy'
    )
    # XGBoost
    xgb_scores = cross_val_score(
        XGBClassifier(n_estimators=50, max_depth=3, random_state=42),
        train_hidden, train_y, cv=cv, scoring='accuracy'
    )
    print(f"  {k}-fold CV: LogReg={lr_scores.mean():.1%} +/- {lr_scores.std():.1%} | "
          f"XGB={xgb_scores.mean():.1%} +/- {xgb_scores.std():.1%}")
    print(f"    Folds: LR={[f'{s:.0%}' for s in lr_scores]} | XGB={[f'{s:.0%}' for s in xgb_scores]}")

# ── Test 2: Random Label Baseline ──
print("\n" + "="*70)
print("TEST 2: Random Label Baseline (hidden states with shuffled labels)")
print("="*70)

rng = np.random.RandomState(42)
random_scores = []
for i in range(20):
    shuffled_y = rng.permutation(train_y)
    lr = LogisticRegression(max_iter=2000, C=1.0, random_state=i)
    lr.fit(train_h, shuffled_y)
    random_scores.append(lr.score(test_h, test_y))

print(f"  Random label test accuracy: {np.mean(random_scores):.1%} +/- {np.std(random_scores):.1%}")
print(f"  Range: [{np.min(random_scores):.1%}, {np.max(random_scores):.1%}]")
print(f"  Real label test accuracy: ", end="")
lr_real = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
lr_real.fit(train_h, train_y)
real_acc = lr_real.score(test_h, test_y)
print(f"{real_acc:.1%}")
print(f"  Chance level (4 classes): 25%")
print(f"  -> Hidden states ARE informative" if real_acc > np.mean(random_scores) + 3*np.std(random_scores)
      else f"  -> WARNING: may not be informative")

# ── Test 3: PCA Dimension Reduction ──
print("\n" + "="*70)
print("TEST 3: PCA Dimension Reduction")
print("="*70)

dims_to_test = [10, 25, 50, 100, 200, 500, 1000, 3584]
for d in dims_to_test:
    if d >= train_h.shape[1]:
        h_train_pca = train_h
        h_test_pca = test_h
    else:
        pca = PCA(n_components=d, random_state=42)
        h_train_pca = pca.fit_transform(train_h)
        h_test_pca = pca.transform(test_h)
    
    lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    lr.fit(h_train_pca, train_y)
    train_acc = lr.score(h_train_pca, train_y)
    test_acc = lr.score(h_test_pca, test_y)
    
    # Also check exact match on test
    preds = [ACTIONS[p] for p in lr.predict(h_test_pca)]
    exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
    eu = np.mean([utility(preds[i], test_data[i]) for i in range(len(test_data))])
    
    gap = train_acc - test_acc
    print(f"  d={d:>4d}: train={train_acc:.1%} test={test_acc:.1%} gap={gap:+.1%} | exact={exact:.1%} EU={eu:+.1f}")

# ── Test 4: Regularization Sweep ──
print("\n" + "="*70)
print("TEST 4: Regularization Sweep (L2 penalty)")
print("="*70)

for C in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
    lr = LogisticRegression(max_iter=2000, C=C, random_state=42)
    lr.fit(train_h, train_y)
    train_acc = lr.score(train_h, train_y)
    test_acc = lr.score(test_h, test_y)
    
    preds = [ACTIONS[p] for p in lr.predict(test_h)]
    exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
    eu = np.mean([utility(preds[i], test_data[i]) for i in range(len(test_data))])
    
    print(f"  C={C:<6.3f}: train={train_acc:.1%} test={test_acc:.1%} | exact={exact:.1%} EU={eu:+.1f}")

# ── Test 5: Permutation Test ──
print("\n" + "="*70)
print("TEST 5: Permutation Test (p-value for hidden-state probe)")
print("="*70)

n_perms = 200
perm_scores = []
for i in range(n_perms):
    shuffled_y = rng.permutation(train_y)
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=i)
    lr.fit(train_h, shuffled_y)
    perm_scores.append(lr.score(test_h, test_y))

p_value = np.mean(np.array(perm_scores) >= real_acc)
print(f"  Real test accuracy: {real_acc:.1%}")
print(f"  Permutation mean: {np.mean(perm_scores):.1%} +/- {np.std(perm_scores):.1%}")
print(f"  p-value: {p_value:.4f} ({'significant' if p_value < 0.001 else 'NOT significant'})")

# ── Test 6: Replicate with Mistral-7B ──
print("\n" + "="*70)
print("TEST 6: Replicate with Mistral-7B")
print("="*70)

from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.3", dtype=torch.bfloat16, device_map="cuda"
)
model.eval()

def get_hidden_mistral(data, label):
    hidden_list = []
    for i, ex in enumerate(data):
        prompt = f"Question: {ex['query']}\nThis question is"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda")
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states
        n_layers = len(hidden)
        last_4 = torch.stack([hidden[l][0, -1, :] for l in range(n_layers-4, n_layers)])
        pooled = last_4.mean(dim=0).float().cpu().numpy()
        hidden_list.append(pooled)
        if (i+1) % 40 == 0:
            print(f"  {label} [{i+1}/{len(data)}]", flush=True)
    return np.array(hidden_list)

train_hidden_m = get_hidden_mistral(train_data, "train")
test_hidden_m = get_hidden_mistral(test_data, "test")

del model, tokenizer
gc.collect()
torch.cuda.empty_cache()

scaler_m = StandardScaler()
train_hm = scaler_m.fit_transform(train_hidden_m)
test_hm = scaler_m.transform(test_hidden_m)

lr_m = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
lr_m.fit(train_hm, train_y)
mistral_train = lr_m.score(train_hm, train_y)
mistral_test = lr_m.score(test_hm, test_y)

preds_m = [ACTIONS[p] for p in lr_m.predict(test_hm)]
exact_m = sum(preds_m[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
eu_m = np.mean([utility(preds_m[i], test_data[i]) for i in range(len(test_data))])

hard_m = [preds_m[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty")=="hard"]
std_m = [preds_m[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty","standard")!="hard"]

print(f"\n  Mistral-7B probe: train={mistral_train:.1%} test={mistral_test:.1%}")
print(f"  Exact match: {exact_m:.1%}, EU: {eu_m:+.1f}")
print(f"  Hard exact: {np.mean(hard_m)*100:.1f}%, Std exact: {np.mean(std_m)*100:.1f}%")
print(f"  Replication {'CONFIRMED' if exact_m > 0.85 else 'PARTIAL' if exact_m > 0.7 else 'FAILED'}")

# ── Summary ──
print(f"\n{'='*70}")
print("VALIDATION SUMMARY")
print("="*70)
print(f"""
  Qwen-7B hidden-state probe:
    Test accuracy: {real_acc:.1%}
    5-fold CV: (see above)
    Random baseline: {np.mean(random_scores):.1%}
    Permutation p-value: {p_value:.4f}
    
  Mistral-7B replication:
    Test accuracy: {mistral_test:.1%}
    Exact match: {exact_m:.1%}
    
  Verdict: {'VALIDATED' if real_acc > 0.9 and p_value < 0.01 and exact_m > 0.8 
            else 'PARTIALLY VALIDATED' if real_acc > 0.8 and p_value < 0.05
            else 'NEEDS MORE INVESTIGATION'}
""")

# Save
output = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "qwen_test_acc": float(real_acc),
    "qwen_cv_5fold": "see log",
    "random_baseline": float(np.mean(random_scores)),
    "permutation_pvalue": float(p_value),
    "mistral_test_acc": float(mistral_test),
    "mistral_exact": float(exact_m),
    "mistral_eu": float(eu_m),
}
with open(os.path.expanduser("~/validation_results.json"), "w") as f:
    json.dump(output, f, indent=2)
print("Saved to ~/validation_results.json")
