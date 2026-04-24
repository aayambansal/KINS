"""Run only the hidden-state probing experiment (Exp 3) + combined analysis."""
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
    return {"system": system_name, "n": n, "accept": ok/n, "exact": exact/n,
            "eu": eu, "actions": dict(acts), "cats": cats,
            "hard_exact": hard_exact, "std_exact": std_exact}

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])

print(f"Data: train={len(train_data)}, test={len(test_data)}")

# Load previously extracted features
train_X_qwen = np.load(os.path.expanduser("~/train_X_qwen.npy"))
test_X_qwen = np.load(os.path.expanduser("~/test_X_qwen.npy"))
print(f"Loaded Qwen features: train={train_X_qwen.shape}, test={test_X_qwen.shape}")

# ── Hidden-state probing ──
from transformers import AutoModelForCausalLM, AutoTokenizer

print("\n" + "="*70)
print("EXPERIMENT 3: Hidden-State Probing - Qwen 2.5 7B")
print("="*70)

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda",
    trust_remote_code=True
)
model.eval()

def get_hidden(data, label):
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
        if (i+1) % 20 == 0:
            print(f"  {label} [{i+1}/{len(data)}] dim={pooled.shape[0]}", flush=True)
    return np.array(hidden_list)

train_hidden = get_hidden(train_data, "train")
test_hidden = get_hidden(test_data, "test")
np.save(os.path.expanduser("~/train_hidden_qwen.npy"), train_hidden)
np.save(os.path.expanduser("~/test_hidden_qwen.npy"), test_hidden)
print(f"Hidden states: train={train_hidden.shape}, test={test_hidden.shape}")

del model, tokenizer
gc.collect()
torch.cuda.empty_cache()

# ── Train probes ──
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Linear probe on hidden states
scaler = StandardScaler()
train_h_scaled = scaler.fit_transform(train_hidden)
test_h_scaled = scaler.transform(test_hidden)

probe = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
probe.fit(train_h_scaled, train_y)
probe_preds = [ACTIONS[p] for p in probe.predict(test_h_scaled)]
m = compute_metrics(probe_preds, test_data, "Qwen-7B HiddenState Probe (Linear)")
print(f"\n  Probe train acc: {probe.score(train_h_scaled, train_y):.1%}")
print(f"  Accept: {m['accept']*100:.1f}%, Exact: {m['exact']*100:.1f}%, EU: {m['eu']:+.1f}")
print(f"  Actions: {m['actions']}")

# XGBoost on hidden states
xgb_h = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                       objective="multi:softprob", num_class=4, random_state=42)
xgb_h.fit(train_hidden, train_y)
xgb_h_preds = [ACTIONS[xgb_h.predict(test_hidden[i].reshape(1,-1))[0]] for i in range(len(test_data))]
m2 = compute_metrics(xgb_h_preds, test_data, "Qwen-7B HiddenState+XGB")
print(f"\n  XGB train acc: {xgb_h.score(train_hidden, train_y):.1%}")
print(f"  Accept: {m2['accept']*100:.1f}%, Exact: {m2['exact']*100:.1f}%, EU: {m2['eu']:+.1f}")
print(f"  Actions: {m2['actions']}")

# Combined: prompted features + hidden states
train_combined = np.hstack([train_X_qwen, train_hidden])
test_combined = np.hstack([test_X_qwen, test_hidden])
xgb_c = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                       objective="multi:softprob", num_class=4, random_state=42)
xgb_c.fit(train_combined, train_y)
combined_preds = [ACTIONS[xgb_c.predict(test_combined[i].reshape(1,-1))[0]] for i in range(len(test_data))]
m3 = compute_metrics(combined_preds, test_data, "Qwen-7B Combined (Feats+Hidden)")
print(f"\n  Combined train acc: {xgb_c.score(train_combined, train_y):.1%}")
print(f"  Accept: {m3['accept']*100:.1f}%, Exact: {m3['exact']*100:.1f}%, EU: {m3['eu']:+.1f}")
print(f"  Actions: {m3['actions']}")

# Difficulty breakdown
for sname, preds in [("HiddenProbe", probe_preds), ("HiddenXGB", xgb_h_preds), ("Combined", combined_preds)]:
    hard_ex = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty")=="hard"]
    std_ex = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty","standard")!="hard"]
    print(f"  {sname}: std={np.mean(std_ex)*100:.1f}%, hard={np.mean(hard_ex)*100:.1f}%, gap={((np.mean(std_ex)-np.mean(hard_ex))*100):+.1f}pp")

# ── Full comparison table ──
print(f"\n{'='*100}")
print(f"FULL RESULTS: Open-Weight + Hidden State Experiments")
print(f"{'='*100}")

# Recompute feature-based XGBoost
xgb_f = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                       objective="multi:softprob", num_class=4, random_state=42)
xgb_f.fit(train_X_qwen, train_y)
feat_preds = [ACTIONS[xgb_f.predict(test_X_qwen[i].reshape(1,-1))[0]] for i in range(len(test_data))]
m_feat = compute_metrics(feat_preds, test_data, "Qwen-7B Features+XGB")

all_systems = [
    ("Qwen-7B HiddenState Probe", probe_preds),
    ("Qwen-7B HiddenState+XGB", xgb_h_preds),
    ("Qwen-7B Features+XGB", feat_preds),
    ("Qwen-7B Combined", combined_preds),
    ("Always Answer", ["ANSWER"]*len(test_data)),
    ("Always Abstain", ["ABSTAIN"]*len(test_data)),
]

print(f"\n{'System':<35} {'Accept%':>9} {'Exact%':>8} {'EU':>8} {'Hard%':>8} {'Std%':>8}")
print("-"*90)
for sname, preds in all_systems:
    m = compute_metrics(preds, test_data, sname)
    print(f"{m['system']:<35} {m['accept']*100:>8.1f}% {m['exact']*100:>7.1f}% "
          f"{m['eu']:>+8.1f} {m['hard_exact']*100:>7.1f}% {m['std_exact']*100:>7.1f}%")

# Save
output = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "hidden_dim": int(train_hidden.shape[1]),
    "metrics": {
        "probe_linear": {"accept": m['accept'], "exact": m['exact'], "eu": m['eu']},
        "hidden_xgb": {"accept": m2['accept'], "exact": m2['exact'], "eu": m2['eu']},
        "combined": {"accept": m3['accept'], "exact": m3['exact'], "eu": m3['eu']},
        "features_xgb": {"accept": m_feat['accept'], "exact": m_feat['exact'], "eu": m_feat['eu']},
    },
}
with open(os.path.expanduser("~/probe_results.json"), "w") as f:
    json.dump(output, f, indent=2, default=str)
print(f"\nSaved to ~/probe_results.json")
