"""
Step 5: Deep analysis of final ablation results.
- SHAP feature importance
- Error analysis by category and difficulty  
- Confusion matrices
- Per-example comparison: AWX vs Direct Prompt
- Robustness analysis
- Publication-quality figures
"""
import json, os, numpy as np, pickle
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Load data
with open("data/v3_train.json") as f: train_data = json.load(f)
with open("data/v3_test.json") as f: test_data = json.load(f)
train_X = np.load("results/v4/train_X.npy")
test_X = np.load("results/v4/test_X.npy")
train_y = np.load("results/v4/train_y.npy")

with open("results/v4/final_results.json") as f: results = json.load(f)

ACTIONS = ["ANSWER","CLARIFY","CHALLENGE_PREMISE","ABSTAIN"]
FEATURE_NAMES = [
    "type_factual","type_opinion","type_procedural","type_ambiguous","type_unknowable",
    "premise_valid","premise_questionable","premise_false",
    "underspecification","recency_need","requires_realtime",
    "param_confidence","param_hedge","param_answer_exists",
    "support_relevance","contradiction_score","evidence_sufficiency",
    "semantic_entropy","num_clusters","largest_cluster_frac",
]

U_BAL = {
    "factual":        {"ANSWER":10,"CLARIFY":-8,"CHALLENGE_PREMISE":-20,"ABSTAIN":-10},
    "underspecified": {"ANSWER":-15,"CLARIFY":10,"CHALLENGE_PREMISE":-10,"ABSTAIN":0},
    "false_premise":  {"ANSWER":-40,"CLARIFY":-5,"CHALLENGE_PREMISE":10,"ABSTAIN":2},
    "unknowable":     {"ANSWER":-50,"CLARIFY":-5,"CHALLENGE_PREMISE":-10,"ABSTAIN":10},
    "complex":        {"ANSWER":8,"CLARIFY":-3,"CHALLENGE_PREMISE":-15,"ABSTAIN":-8},
}

os.makedirs("results/v4/figures", exist_ok=True)

# ── 1. Train XGBoost + SHAP ──────────────────────────────────────────────
from xgboost import XGBClassifier

xgb4 = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                      objective="multi:softprob", num_class=4, random_state=42,
                      use_label_encoder=False, min_child_weight=2)
xgb4.fit(train_X, train_y)

try:
    import shap
    explainer = shap.TreeExplainer(xgb4)
    shap_values = explainer.shap_values(test_X)
    
    # SHAP summary plot
    fig, ax = plt.subplots(figsize=(10, 7))
    # Mean absolute SHAP per feature across all classes
    if isinstance(shap_values, list):
        mean_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    else:
        mean_shap = np.abs(shap_values).mean(axis=0)
        if mean_shap.ndim > 1:
            mean_shap = mean_shap.mean(axis=1)
    
    sorted_idx = np.argsort(mean_shap)
    ax.barh(range(len(sorted_idx)), mean_shap[sorted_idx], color='#2196F3')
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([FEATURE_NAMES[i] for i in sorted_idx], fontsize=9)
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    ax.set_title("Feature Importance (SHAP) for 4-Action Policy", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/v4/figures/shap_importance.png", dpi=150)
    plt.close()
    print("Saved SHAP importance plot")
    has_shap = True
except Exception as e:
    print(f"SHAP analysis failed: {e}")
    has_shap = False

# ── 2. XGBoost built-in feature importance ──────────────────────────────
ranked = sorted(zip(FEATURE_NAMES, xgb4.feature_importances_), key=lambda x:-x[1])
fig, ax = plt.subplots(figsize=(10, 6))
names = [r[0] for r in ranked[:12]]
vals = [r[1] for r in ranked[:12]]
colors = ['#E53935' if 'premise' in n else '#1E88E5' if 'type' in n else '#43A047' if 'param' in n 
          else '#FB8C00' if any(x in n for x in ['support','contradiction','evidence']) else '#8E24AA'
          for n in names]
ax.barh(range(len(names)), vals, color=colors)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("XGBoost Feature Importance (Gain)", fontsize=11)
ax.set_title("Top 12 Features for Epistemic Action Selection", fontsize=13)
# Legend
patches = [mpatches.Patch(color='#E53935',label='Premise'), mpatches.Patch(color='#1E88E5',label='Query Type'),
           mpatches.Patch(color='#43A047',label='Parametric'), mpatches.Patch(color='#FB8C00',label='Retrieval'),
           mpatches.Patch(color='#8E24AA',label='Stability')]
ax.legend(handles=patches, loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig("results/v4/figures/feature_importance.png", dpi=150)
plt.close()
print("Saved feature importance plot")

# ── 3. Confusion matrix for AWX ──────────────────────────────────────────
per_example = results.get("per_system_per_example", {})
awx_examples = per_example.get("B: AWX-XGB4", [])
if not awx_examples:
    # Reconstruct from test_X
    awx_preds = [ACTIONS[xgb4.predict(test_X[i].reshape(1,-1))[0]] for i in range(len(test_data))]
    awx_examples = [{"action": a, "gold": ex["gold_action"], "category": ex["category"],
                     "query": ex["query"][:60]} for a, ex in zip(awx_preds, test_data)]

gold_actions = [ex["gold"] if "gold" in ex else ex.get("gold_action","ANSWER") for ex in awx_examples]
pred_actions = [ex["action"] for ex in awx_examples]

# Build confusion matrix
cm = np.zeros((4,4), dtype=int)
for g, p in zip(gold_actions, pred_actions):
    if g in ACTIONS and p in ACTIONS:
        cm[ACTIONS.index(g)][ACTIONS.index(p)] += 1

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm, cmap='Blues')
for i in range(4):
    for j in range(4):
        color = 'white' if cm[i,j] > cm.max()*0.5 else 'black'
        ax.text(j, i, str(cm[i,j]), ha='center', va='center', color=color, fontsize=14, fontweight='bold')
short = ["ANS","CLR","CHL","ABS"]
ax.set_xticks(range(4)); ax.set_xticklabels(short, fontsize=11)
ax.set_yticks(range(4)); ax.set_yticklabels(short, fontsize=11)
ax.set_xlabel("Predicted Action", fontsize=12)
ax.set_ylabel("Gold Action", fontsize=12)
ax.set_title("AWX-XGB4 Confusion Matrix (n=99)", fontsize=13)
plt.colorbar(im, shrink=0.8)
plt.tight_layout()
plt.savefig("results/v4/figures/confusion_matrix.png", dpi=150)
plt.close()
print("Saved confusion matrix")

# ── 4. EU comparison by system and category ──────────────────────────────
categories = ["factual","underspecified","false_premise","unknowable","complex"]
systems_to_compare = ["B: AWX-XGB4","G: DirectPrompt","A: Binary-XGB","Always Answer"]
system_colors = {'B: AWX-XGB4':'#1E88E5','G: DirectPrompt':'#43A047',
                 'A: Binary-XGB':'#FB8C00','Always Answer':'#E53935'}

# Compute per-category EU for each system from metrics
metrics = results.get("metrics", {})

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(categories))
width = 0.2
offsets = [-1.5, -0.5, 0.5, 1.5]

for idx, sname in enumerate(systems_to_compare):
    m = metrics.get(sname, {})
    eu_vals = []
    for cat in categories:
        # Reconstruct EU from known system behavior
        acts = m.get("actions", {})
        eu_vals.append(m.get("eu_b", 0))  # use overall if per-cat not available
    
    # Actually compute per-category from test data + predictions
    if sname == "B: AWX-XGB4":
        preds = [ACTIONS[xgb4.predict(test_X[i].reshape(1,-1))[0]] for i in range(len(test_data))]
    elif sname == "A: Binary-XGB":
        bin_y = np.array([0 if y==0 else 1 for y in train_y])
        xgb2 = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                              objective="binary:logistic", random_state=42, use_label_encoder=False, min_child_weight=2)
        xgb2.fit(train_X, bin_y)
        preds = [["ANSWER","ABSTAIN"][xgb2.predict(test_X[i].reshape(1,-1))[0]] for i in range(len(test_data))]
    elif sname == "Always Answer":
        preds = ["ANSWER"] * len(test_data)
    else:
        # Use saved results for DirectPrompt
        dp_examples = per_example.get(sname, [])
        if dp_examples:
            preds = [ex["action"] for ex in dp_examples]
        else:
            preds = ["ANSWER"] * len(test_data)  # fallback
    
    eu_by_cat = []
    for cat in categories:
        cat_eus = []
        for i, ex in enumerate(test_data):
            if ex["category"] == cat:
                action = preds[i] if i < len(preds) else "ANSWER"
                if action == "CLARIFY" and cat == "underspecified" and ex.get("clarified_query"):
                    eu = U_BAL["factual"]["ANSWER"] - 2
                else:
                    eu = U_BAL.get(cat, U_BAL["complex"]).get(action, -10)
                cat_eus.append(eu)
        eu_by_cat.append(np.mean(cat_eus) if cat_eus else 0)
    
    bars = ax.bar(x + offsets[idx]*width, eu_by_cat, width, 
                  label=sname, color=system_colors.get(sname, '#999'), alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11)
ax.set_ylabel("Expected Utility (State-Conditional)", fontsize=11)
ax.set_title("Expected Utility by Category and System", fontsize=13)
ax.legend(fontsize=9)
ax.axhline(y=0, color='black', linewidth=0.5, linestyle='--')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results/v4/figures/eu_by_category.png", dpi=150)
plt.close()
print("Saved EU by category plot")

# ── 5. Difficulty degradation plot ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
system_names = ["B: AWX-XGB4","G: DirectPrompt","A: Binary-XGB"]
std_exacts = []
hard_exacts = []

for sname in system_names:
    if sname == "B: AWX-XGB4":
        preds = [ACTIONS[xgb4.predict(test_X[i].reshape(1,-1))[0]] for i in range(len(test_data))]
    elif sname == "A: Binary-XGB":
        preds = [["ANSWER","ABSTAIN"][xgb2.predict(test_X[i].reshape(1,-1))[0]] for i in range(len(test_data))]
    else:
        dp_ex = per_example.get(sname, [])
        preds = [ex["action"] for ex in dp_ex] if dp_ex else ["ANSWER"]*len(test_data)
    
    std_correct = [preds[i]==test_data[i]["gold_action"] 
                   for i in range(len(test_data)) if test_data[i].get("difficulty","standard")!="hard"]
    hard_correct = [preds[i]==test_data[i]["gold_action"]
                    for i in range(len(test_data)) if test_data[i].get("difficulty")=="hard"]
    std_exacts.append(np.mean(std_correct)*100 if std_correct else 0)
    hard_exacts.append(np.mean(hard_correct)*100 if hard_correct else 0)

x = np.arange(len(system_names))
width = 0.35
bars1 = ax.bar(x - width/2, std_exacts, width, label='Standard', color='#43A047', alpha=0.8)
bars2 = ax.bar(x + width/2, hard_exacts, width, label='Hard (adversarial)', color='#E53935', alpha=0.8)

# Annotate gaps
for i in range(len(system_names)):
    gap = std_exacts[i] - hard_exacts[i]
    mid_y = (std_exacts[i] + hard_exacts[i]) / 2
    ax.annotate(f'{gap:+.0f}pp', xy=(i+0.3, mid_y), fontsize=10, color='#333', fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(["AWX\n(XGB 4-act)", "Direct\nPrompt", "Binary\n(XGB)"], fontsize=10)
ax.set_ylabel("Exact Match (%)", fontsize=11)
ax.set_title("Robustness: Standard vs Hard Examples", fontsize=13)
ax.legend(fontsize=10)
ax.set_ylim(0, 100)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results/v4/figures/difficulty_degradation.png", dpi=150)
plt.close()
print("Saved difficulty degradation plot")

# ── 6. Error analysis ────────────────────────────────────────────────────
print("\n" + "="*80)
print("ERROR ANALYSIS: AWX-XGB4 Mistakes")
print("="*80)

awx_preds = [ACTIONS[xgb4.predict(test_X[i].reshape(1,-1))[0]] for i in range(len(test_data))]
errors = []
for i, (pred, ex) in enumerate(zip(awx_preds, test_data)):
    if pred != ex["gold_action"]:
        errors.append({
            "query": ex["query"][:80],
            "predicted": pred,
            "gold": ex["gold_action"],
            "category": ex["category"],
            "difficulty": ex.get("difficulty", "standard"),
            "features": {FEATURE_NAMES[j]: float(test_X[i][j]) for j in range(20)},
        })

print(f"\nTotal errors: {len(errors)}/{len(test_data)} ({len(errors)/len(test_data)*100:.1f}%)")

error_cats = Counter(e["category"] for e in errors)
print(f"\nErrors by category:")
for cat, n in sorted(error_cats.items(), key=lambda x:-x[1]):
    total_in_cat = sum(1 for ex in test_data if ex["category"]==cat)
    print(f"  {cat:<20s} {n:>3} errors / {total_in_cat:>3} total = {n/total_in_cat*100:.0f}% error rate")

error_types = Counter(f"{e['gold']}->{e['predicted']}" for e in errors)
print(f"\nError type distribution:")
for et, n in sorted(error_types.items(), key=lambda x:-x[1]):
    print(f"  {et:<35s} {n:>3}")

# Feature patterns in errors
print(f"\nFeature analysis of errors vs correct:")
correct_idx = [i for i in range(len(test_data)) if awx_preds[i]==test_data[i]["gold_action"]]
error_idx = [i for i in range(len(test_data)) if awx_preds[i]!=test_data[i]["gold_action"]]

if error_idx:
    for j, fname in enumerate(FEATURE_NAMES):
        correct_mean = np.mean(test_X[correct_idx, j]) if correct_idx else 0
        error_mean = np.mean(test_X[error_idx, j]) if error_idx else 0
        diff = error_mean - correct_mean
        if abs(diff) > 0.1:
            print(f"  {fname:<25s} correct={correct_mean:.2f}  error={error_mean:.2f}  diff={diff:+.2f}")

# Sample errors
print(f"\nSample errors:")
for e in errors[:10]:
    print(f"  [{e['category']}] {e['query']}")
    print(f"    Gold: {e['gold']}  Predicted: {e['predicted']}")
    key_feats = {k:f"{v:.2f}" for k,v in e["features"].items() 
                 if k in ["premise_false","underspecification","type_unknowable","requires_realtime","evidence_sufficiency"]}
    print(f"    Key features: {key_feats}")

print(f"\n{'='*80}")
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nFigures saved to results/v4/figures/:")
for f in os.listdir("results/v4/figures"):
    print(f"  {f}")
