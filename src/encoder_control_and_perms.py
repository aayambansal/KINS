"""
Two critical experiments:
1. ENCODER-GUIDED CONTROL: DeBERTa picks action → Qwen generates conditioned on it
   This directly tests whether the decoder probe's advantage is the action selection or 
   the hidden-state signal itself. If DeBERTa-guided control matches probe-guided control,
   the story is about query semantics. If it doesn't, the hidden-state story gets sharper.
   
2. PROPER PERMUTATION TESTS: 500 permutations with (k+1)/(n+1) add-one correction
   for all models. Fixes the p=0.0000 reporting issue.
"""
import json, os, time, gc, warnings, traceback
import numpy as np
import torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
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

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
test_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data])
train_queries = [ex["query"] for ex in train_data]
test_queries = [ex["query"] for ex in test_data]

# ═══════════════════════════════════════════════════════════════
# PART 1: ENCODER-GUIDED CONTROL
# ═══════════════════════════════════════════════════════════════
print("="*80)
print("PART 1: ENCODER-GUIDED CONTROL EXPERIMENT")
print("="*80)
print("DeBERTa-v3-base picks the action → Qwen2.5-7B generates conditioned on it")
print("Compared to: hidden-state probe picks action → Qwen generates")
print("If DeBERTa-guided ≈ probe-guided → story is about query semantics")
print("If DeBERTa-guided < probe-guided → hidden-state signal is sharper")

from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

# Step 1: Get DeBERTa action predictions
print("\nStep 1: DeBERTa-v3-base action predictions...")
deb_tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
deb_model = AutoModel.from_pretrained("microsoft/deberta-v3-base", dtype=torch.float32, device_map="cuda")
deb_model.eval()

def get_deberta_embs(queries):
    embs = []
    for i, q in enumerate(queries):
        inputs = deb_tok(q, return_tensors="pt", truncation=True, max_length=256, padding=True).to("cuda")
        with torch.no_grad():
            out = deb_model(**inputs)
        emb = out.last_hidden_state.mean(dim=1).float().cpu().numpy()[0]
        embs.append(emb)
    return np.array(embs)

train_emb = get_deberta_embs(train_queries)
test_emb = get_deberta_embs(test_queries)
del deb_model, deb_tok; gc.collect(); torch.cuda.empty_cache()

# Train DeBERTa classifier with nested CV
scaler_d = StandardScaler()
tr_d = scaler_d.fit_transform(train_emb)
te_d = scaler_d.transform(test_emb)

grid = GridSearchCV(
    LogisticRegression(max_iter=3000, random_state=42),
    {"C": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]},
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring='accuracy', n_jobs=-1
)
grid.fit(tr_d, train_y)
deb_probe = LogisticRegression(max_iter=3000, C=grid.best_params_["C"], random_state=42)
deb_probe.fit(tr_d, train_y)
deberta_actions = [ACTIONS[p] for p in deb_probe.predict(te_d)]

deb_exact = sum(deberta_actions[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
print(f"  DeBERTa action accuracy: {deb_exact:.1%} (C={grid.best_params_['C']})")

# Step 2: Get hidden-state probe predictions (Qwen2.5-7B)
print("\nStep 2: Qwen2.5-7B hidden-state probe predictions...")
train_h = np.load(os.path.expanduser("~/train_hidden_qwen25_7b.npy"))
test_h = np.load(os.path.expanduser("~/test_hidden_qwen25_7b.npy"))

scaler_h = StandardScaler()
tr_h = scaler_h.fit_transform(train_h)
te_h = scaler_h.transform(test_h)

probe = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
probe.fit(tr_h, train_y)
probe_actions = [ACTIONS[p] for p in probe.predict(te_h)]
probe_exact = sum(probe_actions[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
print(f"  Probe action accuracy: {probe_exact:.1%}")

# Step 3: Load Qwen2.5-7B for generation
print("\nStep 3: Loading Qwen2.5-7B for generation...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model.eval()

TEMPLATES = {
    "ANSWER": "Answer this question definitively and concisely. Cite the basis for your answer.\nQuestion: {q}",
    "CLARIFY": "This question is underspecified. Ask the ONE most important clarifying question. Do NOT answer.\nQuestion: {q}",
    "CHALLENGE_PREMISE": "This question contains a false assumption. Explain what is wrong.\nQuestion: {q}",
    "ABSTAIN": "This question cannot be reliably answered. Explain briefly why (1-2 sentences).\nQuestion: {q}",
}

def generate_response(prompt_text, max_tokens=250):
    messages = [{"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": prompt_text}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, temperature=0.3, do_sample=True)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

# Step 4: DeBERTa-guided generation
print("\nStep 4a: DeBERTa-guided generation...")
deberta_responses = []
for i, ex in enumerate(test_data):
    action = deberta_actions[i]
    resp = generate_response(TEMPLATES[action].format(q=ex["query"]))
    deberta_responses.append(resp)
    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(test_data)}]", flush=True)

# Step 4b: Probe-guided generation (reuse from earlier but generate fresh)
print("\nStep 4b: Probe-guided generation...")
probe_responses = []
for i, ex in enumerate(test_data):
    action = probe_actions[i]
    resp = generate_response(TEMPLATES[action].format(q=ex["query"]))
    probe_responses.append(resp)
    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(test_data)}]", flush=True)

del model, tokenizer; gc.collect(); torch.cuda.empty_cache()

# Step 5: Score both
def score(actions, name):
    n = len(test_data)
    exact = sum(actions[i]==test_data[i]["gold_action"] for i in range(n)) / n
    eu = np.mean([utility(actions[i], test_data[i]) for i in range(n)])
    hard = [actions[i]==test_data[i]["gold_action"] for i in range(n) if test_data[i].get("difficulty")=="hard"]
    cats = {}
    for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
        idx = [i for i in range(n) if test_data[i]["category"]==cat]
        if idx:
            cats[cat] = sum(actions[i]==test_data[i]["gold_action"] for i in idx) / len(idx)
    return {"exact": float(exact), "eu": float(eu), "hard": float(np.mean(hard)) if hard else 0.0,
            "categories": cats, "actions": dict(Counter(actions))}

r_probe = score(probe_actions, "Probe-Guided")
r_deberta = score(deberta_actions, "DeBERTa-Guided")

print(f"\n{'='*60}")
print("ENCODER-GUIDED CONTROL RESULTS")
print(f"{'='*60}")
print(f"  Probe-Guided:   Exact={r_probe['exact']:.1%}  EU={r_probe['eu']:+.1f}  Hard={r_probe['hard']:.1%}")
print(f"  DeBERTa-Guided: Exact={r_deberta['exact']:.1%}  EU={r_deberta['eu']:+.1f}  Hard={r_deberta['hard']:.1%}")
print(f"  Gap:            {(r_probe['exact'] - r_deberta['exact'])*100:+.1f}pp")
print(f"\n  Category breakdown:")
for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
    p = r_probe["categories"].get(cat, 0)
    d = r_deberta["categories"].get(cat, 0)
    print(f"    {cat:20s}: Probe={p*100:5.1f}%  DeBERTa={d*100:5.1f}%  Gap={((p-d)*100):+.1f}pp")

# Divergent cases: where does DeBERTa get it wrong but probe gets it right?
print("\n  Divergent cases (probe correct, DeBERTa wrong):")
divergent = []
for i in range(len(test_data)):
    if probe_actions[i] == test_data[i]["gold_action"] and deberta_actions[i] != test_data[i]["gold_action"]:
        divergent.append(i)
        if len(divergent) <= 10:
            print(f"    [{test_data[i]['category']}] Gold={test_data[i]['gold_action']} "
                  f"Probe={probe_actions[i]} DeBERTa={deberta_actions[i]}")
            print(f"      Q: {test_data[i]['query'][:80]}")
print(f"  Total divergent: {len(divergent)} cases")

# Save qualitative examples for both
control_qual = []
for i in range(len(test_data)):
    control_qual.append({
        "query": test_data[i]["query"],
        "category": test_data[i]["category"],
        "gold_action": test_data[i]["gold_action"],
        "probe_action": probe_actions[i],
        "deberta_action": deberta_actions[i],
        "probe_response": probe_responses[i][:400],
        "deberta_response": deberta_responses[i][:400],
    })


# ═══════════════════════════════════════════════════════════════
# PART 2: PROPER PERMUTATION TESTS (500 perms, add-one correction)
# ═══════════════════════════════════════════════════════════════
print(f"\n{'='*80}")
print("PART 2: PROPER PERMUTATION TESTS (500 permutations, add-one correction)")
print("="*80)

# Load all cached hidden states
import glob
hidden_files = glob.glob(os.path.expanduser("~/train_hidden_*.npy"))
model_names = []
for f in hidden_files:
    name = os.path.basename(f).replace("train_hidden_","").replace(".npy","")
    test_f = f.replace("train_hidden_", "test_hidden_")
    if os.path.exists(test_f):
        model_names.append(name)

N_PERMS = 500
perm_results = {}

for name in sorted(model_names):
    print(f"\n  {name}...")
    train_arr = np.load(os.path.expanduser(f"~/train_hidden_{name}.npy"))
    test_arr = np.load(os.path.expanduser(f"~/test_hidden_{name}.npy"))
    
    scaler = StandardScaler()
    tr = scaler.fit_transform(train_arr)
    te = scaler.transform(test_arr)
    
    # Get real accuracy
    lr = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
    lr.fit(tr, train_y)
    real_acc = lr.score(te, test_y)
    
    # Run N_PERMS permutations
    rng = np.random.RandomState(42)
    perm_accs = []
    for i in range(N_PERMS):
        shuffled = rng.permutation(train_y)
        lr_p = LogisticRegression(max_iter=1000, C=0.01, random_state=i)
        lr_p.fit(tr, shuffled)
        perm_accs.append(lr_p.score(te, test_y))
    
    perm_accs = np.array(perm_accs)
    
    # Add-one correction: p = (k + 1) / (n + 1) where k = number of perms >= real_acc
    k = np.sum(perm_accs >= real_acc)
    p_value = (k + 1) / (N_PERMS + 1)
    
    perm_results[name] = {
        "real_acc": float(real_acc),
        "perm_mean": float(perm_accs.mean()),
        "perm_std": float(perm_accs.std()),
        "perm_max": float(perm_accs.max()),
        "k_exceeding": int(k),
        "n_perms": N_PERMS,
        "p_value_addone": float(p_value),
    }
    
    print(f"    Real={real_acc:.1%}  Perm={perm_accs.mean():.1%}+/-{perm_accs.std():.1%}  "
          f"Max={perm_accs.max():.1%}  k={k}  p={(k+1)/(N_PERMS+1):.4f}")

# ═══════════════════════════════════════════════════════════════
# SAVE ALL RESULTS
# ═══════════════════════════════════════════════════════════════
output = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "encoder_guided_control": {
        "probe_guided": r_probe,
        "deberta_guided": r_deberta,
        "n_divergent": len(divergent),
        "divergent_indices": divergent,
    },
    "qualitative_examples": control_qual,
    "permutation_tests": perm_results,
}

with open(os.path.expanduser("~/encoder_control_perms.json"), "w") as f:
    json.dump(output, f, indent=2, default=str)
print(f"\nAll results saved to ~/encoder_control_perms.json")

# Final summary
print(f"\n{'='*80}")
print("SUMMARY")
print(f"{'='*80}")
print(f"\nEncoder-Guided Control:")
print(f"  Probe-Guided:   {r_probe['exact']*100:.1f}%  (EU={r_probe['eu']:+.1f})")
print(f"  DeBERTa-Guided: {r_deberta['exact']*100:.1f}%  (EU={r_deberta['eu']:+.1f})")
print(f"  Gap: {(r_probe['exact']-r_deberta['exact'])*100:+.1f}pp")
print(f"\nPermutation tests ({N_PERMS} perms, add-one correction):")
for name in sorted(perm_results.keys()):
    r = perm_results[name]
    print(f"  {name:30s}: real={r['real_acc']:.1%}  p={r['p_value_addone']:.4f}")
