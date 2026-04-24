"""Probe-guided control + extra models. Uses transformers generate() instead of vLLM."""
import json, os, time, gc, numpy as np, torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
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

train_hidden = np.load(os.path.expanduser("~/train_hidden_qwen.npy"))
test_hidden = np.load(os.path.expanduser("~/test_hidden_qwen.npy"))

# Train probe
scaler = StandardScaler()
train_h = scaler.fit_transform(train_hidden)
test_h = scaler.transform(test_hidden)
probe = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
probe.fit(train_h, train_y)
probe_actions = [ACTIONS[p] for p in probe.predict(test_h)]
print(f"Probe exact: {sum(probe_actions[i]==test_data[i]['gold_action'] for i in range(len(test_data)))/len(test_data):.1%}")

TEMPLATES = {
    "ANSWER": "Answer this question definitively and concisely.\nQuestion: {q}",
    "CLARIFY": "This question is underspecified. Ask ONE clarifying question. Do NOT answer.\nQuestion: {q}",
    "CHALLENGE_PREMISE": "This question has a false assumption. Explain what is wrong.\nQuestion: {q}",
    "ABSTAIN": "This question cannot be reliably answered. Explain briefly why.\nQuestion: {q}",
}

# Load model for generation
print("\nLoading Qwen-7B for generation...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
model.eval()

# B1: Probe-guided responses
print("\nGenerating probe-guided responses...")
probe_responses = []
for i, ex in enumerate(test_data):
    action = probe_actions[i]
    prompt = TEMPLATES[action].format(q=ex["query"])
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, temperature=0.3, do_sample=True)
    response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    probe_responses.append(response.strip())
    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(test_data)}]", flush=True)

# B2: Direct prompting
print("\nGenerating direct-prompt responses...")
direct_actions = []
direct_responses = []
for i, ex in enumerate(test_data):
    prompt = f"""For this question, first decide the best action, then respond.
Actions: ANSWER (factual answer), CLARIFY (question too vague), CHALLENGE_PREMISE (false assumption), ABSTAIN (unanswerable).
Start with [ACTION_NAME] then respond.

Question: {ex['query']}"""
    messages = [{"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=250, temperature=0.3, do_sample=True)
    response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    # Parse action
    action = "ANSWER"
    for a in ACTIONS:
        if f"[{a}]" in response or a in response[:60]:
            action = a
            break
    direct_actions.append(action)
    direct_responses.append(response.strip())
    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(test_data)}]", flush=True)

del model, tokenizer; gc.collect(); torch.cuda.empty_cache()

# Score
def score(preds, name):
    n = len(test_data)
    exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(n)) / n
    eu = np.mean([utility(preds[i], test_data[i]) for i in range(n)])
    hard = [preds[i]==test_data[i]["gold_action"] for i in range(n) if test_data[i].get("difficulty")=="hard"]
    std = [preds[i]==test_data[i]["gold_action"] for i in range(n) if test_data[i].get("difficulty","standard")!="hard"]
    acts = Counter(preds)
    print(f"  {name}: Exact={exact:.1%}, EU={eu:+.1f}, Hard={np.mean(hard):.1%}, Std={np.mean(std):.1%}")
    print(f"    Actions: {dict(acts)}")
    return {"exact": exact, "eu": eu, "hard": float(np.mean(hard)), "std": float(np.mean(std)), "actions": dict(acts)}

print(f"\n{'='*70}")
print("PROBE-GUIDED CONTROL RESULTS")
print("="*70)
r_probe = score(probe_actions, "Probe-Guided (action only)")
r_direct = score(direct_actions, "Qwen-7B Direct Prompt")

# Compare category-level
print(f"\n{'Category':<16} {'N':>3} | {'Probe':>8} | {'Direct':>8}")
print("-"*45)
for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
    p = [probe_actions[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i]["category"]==cat]
    d = [direct_actions[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i]["category"]==cat]
    n = len(p)
    print(f"{cat:<16} {n:>3} | {np.mean(p)*100:>7.1f}% | {np.mean(d)*100:>7.1f}%")

# Sample responses
print(f"\nSample probe-guided vs direct responses:")
for i in [0, 10, 20, 30, 40]:
    if i >= len(test_data): break
    print(f"\n  Q: {test_data[i]['query'][:70]}")
    print(f"  Gold: {test_data[i]['gold_action']}, Cat: {test_data[i]['category']}")
    print(f"  Probe action: {probe_actions[i]} -> {probe_responses[i][:100]}")
    print(f"  Direct action: {direct_actions[i]} -> {direct_responses[i][:100]}")

# Extra models
print(f"\n{'='*70}")
print("EXTRA MODELS: SmolLM2-1.7B, Qwen-0.5B")
print("="*70)

EXTRA = [("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2-1.7B"),
         ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen-0.5B")]

from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score

for mname, short in EXTRA:
    try:
        print(f"\n  Loading {mname}...")
        tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
        mdl = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
        mdl.eval()
        
        def get_h(data, label):
            hs = []
            for i, ex in enumerate(data):
                inputs = tok(f"Question: {ex['query']}\nThis question is", return_tensors="pt",
                            truncation=True, max_length=256).to("cuda")
                with torch.no_grad():
                    out = mdl(**inputs, output_hidden_states=True)
                hidden = out.hidden_states
                nl = len(hidden)
                p = torch.stack([hidden[l][0,-1,:] for l in range(max(0,nl-4),nl)]).mean(0).float().cpu().numpy()
                hs.append(p)
                if (i+1)%50==0: print(f"    {label} [{i+1}/{len(data)}]", flush=True)
            return np.array(hs)
        
        tr = get_h(train_data, "train"); te = get_h(test_data, "test")
        del mdl, tok; gc.collect(); torch.cuda.empty_cache()
        
        sc = StandardScaler(); trs = sc.fit_transform(tr); tes = sc.transform(te)
        lr = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
        lr.fit(trs, train_y)
        preds = [ACTIONS[p] for p in lr.predict(tes)]
        
        exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)))/len(test_data)
        eu = np.mean([utility(preds[i], test_data[i]) for i in range(len(test_data))])
        hard = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty")=="hard"]
        
        pca = PCA(n_components=10, random_state=42)
        lr10 = LogisticRegression(max_iter=2000, C=0.01, random_state=42)
        lr10.fit(pca.fit_transform(trs), train_y)
        pca10 = lr10.score(pca.transform(tes), np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data]))
        
        cv = cross_val_score(LogisticRegression(max_iter=2000, C=0.01, random_state=42),
                              trs, train_y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
        
        print(f"  {short}: Exact={exact:.1%}, EU={eu:+.1f}, Hard={np.mean(hard):.1%}")
        print(f"  PCA d=10: {pca10:.1%}, CV5: {cv.mean():.1%}+/-{cv.std():.1%}, Dim={tr.shape[1]}")
        
    except Exception as e:
        print(f"  {short} ERROR: {e}")

# Save
output = {"probe_guided": r_probe, "direct_prompt": r_direct,
          "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
with open(os.path.expanduser("~/probe_control_results.json"), "w") as f:
    json.dump(output, f, indent=2, default=str)
print(f"\nSaved to ~/probe_control_results.json")
