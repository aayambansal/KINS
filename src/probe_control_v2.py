"""Probe-guided control + prompt sensitivity. Quick follow-up."""
import json, os, time, gc, numpy as np, torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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

# Load cached Qwen-7B hidden states
train_hidden = np.load(os.path.expanduser("~/train_hidden_qwen25_05b.npy"))
test_hidden = np.load(os.path.expanduser("~/test_hidden_qwen25_05b.npy"))
# Actually load Qwen-7B
train_hidden_7b = np.load(os.path.expanduser("~/train_hidden_qwen25_7b.npy"))
test_hidden_7b = np.load(os.path.expanduser("~/test_hidden_qwen25_7b.npy"))

# Train probe (nested CV already selected C=0.01 for 7B)
scaler = StandardScaler()
tr_h = scaler.fit_transform(train_hidden_7b)
te_h = scaler.transform(test_hidden_7b)
probe = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
probe.fit(tr_h, train_y)
probe_actions = [ACTIONS[p] for p in probe.predict(te_h)]
print(f"Probe exact: {sum(probe_actions[i]==test_data[i]['gold_action'] for i in range(len(test_data)))/len(test_data):.1%}")

from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading Qwen2.5-7B for generation...")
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

def score(preds, name):
    n = len(test_data)
    exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(n)) / n
    eu = np.mean([utility(preds[i], test_data[i]) for i in range(n)])
    hard = [preds[i]==test_data[i]["gold_action"] for i in range(n) if test_data[i].get("difficulty")=="hard"]
    std = [preds[i]==test_data[i]["gold_action"] for i in range(n) if test_data[i].get("difficulty","standard")!="hard"]
    cats = {}
    for cat in ["factual","underspecified","false_premise","unknowable","complex"]:
        cat_idx = [i for i in range(n) if test_data[i]["category"]==cat]
        if cat_idx:
            cats[cat] = sum(preds[i]==test_data[i]["gold_action"] for i in cat_idx) / len(cat_idx)
    return {"name": name, "exact": exact, "eu": float(eu),
            "hard": float(np.mean(hard)) if hard else 0,
            "std": float(np.mean(std)) if std else 0,
            "actions": dict(Counter(preds)), "categories": cats}

results = {}

# Probe-guided control
print("\nGenerating probe-guided responses...")
probe_responses = []
for i, ex in enumerate(test_data):
    action = probe_actions[i]
    resp = generate_response(TEMPLATES[action].format(q=ex["query"]))
    probe_responses.append(resp)
    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(test_data)}]", flush=True)

results["probe_guided"] = score(probe_actions, "Probe-Guided Control")
print(f"  Probe-Guided: Exact={results['probe_guided']['exact']:.1%}, EU={results['probe_guided']['eu']:+.1f}")

# Direct prompting — 3 variants
for pv_name, pv_template in DIRECT_PROMPTS.items():
    print(f"\nDirect prompt variant {pv_name}...")
    dp_actions = []
    dp_responses = []
    for i, ex in enumerate(test_data):
        resp = generate_response(pv_template.format(q=ex["query"]))
        dp_actions.append(parse_action(resp))
        dp_responses.append(resp)
        if (i+1) % 20 == 0:
            print(f"  [{i+1}/{len(test_data)}]", flush=True)
    
    results[f"direct_{pv_name}"] = score(dp_actions, f"Direct Prompt {pv_name}")
    print(f"  {pv_name}: Exact={results[f'direct_{pv_name}']['exact']:.1%}, EU={results[f'direct_{pv_name}']['eu']:+.1f}")

# Also run direct prompting at different temperatures
for temp in [0.0, 0.7, 1.0]:
    print(f"\nDirect prompt v1 at temp={temp}...")
    dp_actions = []
    for i, ex in enumerate(test_data):
        messages = [{"role": "system", "content": "You are a precise assistant."},
                    {"role": "user", "content": DIRECT_PROMPTS["v1"].format(q=ex["query"])}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            if temp == 0.0:
                out = model.generate(**inputs, max_new_tokens=250, do_sample=False)
            else:
                out = model.generate(**inputs, max_new_tokens=250, temperature=temp, do_sample=True)
        resp = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        dp_actions.append(parse_action(resp))
        if (i+1) % 20 == 0:
            print(f"  [{i+1}/{len(test_data)}]", flush=True)
    
    results[f"direct_v1_t{temp}"] = score(dp_actions, f"Direct v1 temp={temp}")
    print(f"  temp={temp}: Exact={results[f'direct_v1_t{temp}']['exact']:.1%}")

del model, tokenizer
gc.collect(); torch.cuda.empty_cache()

# Save probe qualitative examples
probe_qual = []
for i in range(len(test_data)):
    probe_qual.append({
        "query": test_data[i]["query"],
        "category": test_data[i]["category"],
        "gold_action": test_data[i]["gold_action"],
        "probe_action": probe_actions[i],
        "probe_response": probe_responses[i][:500],
    })

# Summary
print("\n" + "="*80)
print("PROBE-GUIDED CONTROL + PROMPT SENSITIVITY RESULTS")
print("="*80)
for name, r in sorted(results.items(), key=lambda x: -x[1]["exact"]):
    print(f"  {r['name']:<30} Exact={r['exact']:.1%}  EU={r['eu']:+.1f}  Hard={r['hard']:.1%}")
    print(f"    Categories: {r['categories']}")

output = {"results": results, "probe_qualitative": probe_qual,
          "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
with open(os.path.expanduser("~/probe_control_v2_results.json"), "w") as f:
    json.dump(output, f, indent=2, default=str)
print(f"\nSaved to ~/probe_control_v2_results.json")
