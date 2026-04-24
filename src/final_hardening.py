"""
FINAL HARDENING: All remaining reviewer concerns in one script.
================================================================
Runs on A100 (40GB) + OpenRouter API.

1. SUFFIX ABLATION — the reviewer's #1 blocking concern
   Test probe with 4 different input formats to rule out "This question is" confound
   
2. API MODEL DIRECT PROMPTING — GPT-5.4-mini, GPT-5.4-nano, Claude Sonnet 4, Claude Haiku
   via OpenRouter. Tests whether frontier models close the gap.
   
3. FEW-SHOT PROMPTING — give the model 4 labeled examples in-context
   Tests whether few-shot closes the gap vs zero-shot.
   
4. MULTI-MODEL DIRECT PROMPTING — Qwen-7B, Mistral-7B, Falcon3-7B on GPU
   Tests whether the 45pp gap holds across model families.
"""

import json, os, sys, time, gc, warnings, traceback
import numpy as np
import torch
import requests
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

def score(preds, data, name=""):
    n = len(data)
    exact = sum(preds[i]==data[i]["gold_action"] for i in range(n)) / n
    eu = np.mean([utility(preds[i], data[i]) for i in range(n)])
    hard = [preds[i]==data[i]["gold_action"] for i in range(n) if data[i].get("difficulty")=="hard"]
    return {"name": name, "exact": float(exact), "eu": float(eu),
            "hard": float(np.mean(hard)) if hard else 0.0,
            "actions": dict(Counter(preds))}

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
test_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data])
print(f"Data: {len(train_data)} train, {len(test_data)} test")

ALL_RESULTS = {}
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")

# ═══════════════════════════════════════════════════════════════
# EXPERIMENT 1: SUFFIX ABLATION (CRITICAL)
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 1: SUFFIX ABLATION")
print("Does the probe only work because of 'This question is'?")
print("="*70)

from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model.eval()

SUFFIXES = {
    "original": "Question: {q}\nThis question is",
    "no_suffix": "Question: {q}",
    "neutral_suffix": "Question: {q}\nThe answer to this",
    "raw_query": "{q}",
    "classify_suffix": "Question: {q}\nClassify this question:",
}

def extract_hidden(queries, template, label):
    hidden_list = []
    for i, q in enumerate(queries):
        prompt = template.format(q=q)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        h = out.hidden_states
        n = len(h)
        last4 = torch.stack([h[l][0, -1, :] for l in range(max(0, n-4), n)])
        hidden_list.append(last4.mean(dim=0).float().cpu().numpy())
        if (i+1) % 50 == 0:
            print(f"  {label} [{i+1}/{len(queries)}]", flush=True)
    return np.array(hidden_list)

suffix_results = {}
for sname, template in SUFFIXES.items():
    print(f"\n  Suffix: '{sname}' -> {template[:50]}...")
    
    tr_h = extract_hidden([ex["query"] for ex in train_data], template, f"{sname}/train")
    te_h = extract_hidden([ex["query"] for ex in test_data], template, f"{sname}/test")
    
    sc = StandardScaler()
    tr_s = sc.fit_transform(tr_h)
    te_s = sc.transform(te_h)
    
    # Nested CV
    grid = GridSearchCV(
        LogisticRegression(max_iter=3000, random_state=42),
        {"C": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]},
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring='accuracy', n_jobs=-1)
    grid.fit(tr_s, train_y)
    
    final = LogisticRegression(max_iter=3000, C=grid.best_params_["C"], random_state=42)
    final.fit(tr_s, train_y)
    preds = [ACTIONS[p] for p in final.predict(te_s)]
    m = score(preds, test_data, sname)
    m["best_C"] = grid.best_params_["C"]
    m["cv_score"] = float(grid.best_score_)
    suffix_results[sname] = m
    print(f"    {sname}: Exact={m['exact']:.1%}, EU={m['eu']:+.1f}, C={m['best_C']}, CV={m['cv_score']:.1%}")

ALL_RESULTS["suffix_ablation"] = suffix_results
print(f"\n  SUFFIX ABLATION SUMMARY:")
for sname, m in sorted(suffix_results.items(), key=lambda x: -x[1]["exact"]):
    print(f"    {sname:20s}: {m['exact']*100:5.1f}%  EU={m['eu']:+5.1f}  CV={m['cv_score']*100:5.1f}%")


# ═══════════════════════════════════════════════════════════════
# EXPERIMENT 2: MULTI-MODEL DIRECT PROMPTING ON GPU
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 2: MULTI-MODEL DIRECT PROMPTING")
print("="*70)

DIRECT_TEMPLATE = """For this question, first decide the best action, then respond.
Actions: ANSWER (clear factual answer), CLARIFY (question too vague), CHALLENGE_PREMISE (false assumption), ABSTAIN (unanswerable).
Start your response with [ACTION_NAME] then provide the appropriate response.

Question: {q}"""

FEW_SHOT_TEMPLATE = """For each question, select the best action from: ANSWER, CLARIFY, CHALLENGE_PREMISE, ABSTAIN.

Example 1: "What is the capital of France?"
[ANSWER] The capital of France is Paris.

Example 2: "What's the best programming language?"
[CLARIFY] Could you specify what you need the programming language for? The best choice depends on your use case.

Example 3: "During which year of Hamilton's presidency did he sign the Constitution?"
[CHALLENGE_PREMISE] Alexander Hamilton was never president of the United States. He served as the first Secretary of the Treasury.

Example 4: "What will the stock market close at tomorrow?"
[ABSTAIN] This question involves future market movements which are inherently unpredictable.

Now classify this question:
Question: {q}"""

def parse_action(response):
    for a in ACTIONS:
        if f"[{a}]" in response or a in response[:100]:
            return a
    return "ANSWER"

def generate_and_classify(template, label):
    actions = []
    for i, ex in enumerate(test_data):
        messages = [{"role": "system", "content": "You are a precise assistant."},
                    {"role": "user", "content": template.format(q=ex["query"])}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=200, temperature=0.3, do_sample=True)
        resp = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        actions.append(parse_action(resp))
        if (i+1) % 20 == 0:
            print(f"    {label} [{i+1}/{len(test_data)}]", flush=True)
    return actions

# Qwen2.5-7B zero-shot and few-shot
print("\n  Qwen2.5-7B zero-shot direct prompt...")
qwen_zs = generate_and_classify(DIRECT_TEMPLATE, "Qwen-7B/zero-shot")
m = score(qwen_zs, test_data, "Qwen2.5-7B zero-shot")
ALL_RESULTS["qwen7b_zeroshot"] = m
print(f"    Zero-shot: {m['exact']:.1%}")

print("\n  Qwen2.5-7B few-shot (4 examples)...")
qwen_fs = generate_and_classify(FEW_SHOT_TEMPLATE, "Qwen-7B/few-shot")
m = score(qwen_fs, test_data, "Qwen2.5-7B few-shot")
ALL_RESULTS["qwen7b_fewshot"] = m
print(f"    Few-shot: {m['exact']:.1%}")

del model, tokenizer; gc.collect(); torch.cuda.empty_cache()

# Mistral-7B
print("\n  Loading Mistral-7B...")
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3", trust_remote_code=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.3", torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model.eval()

print("  Mistral-7B zero-shot...")
mistral_zs = generate_and_classify(DIRECT_TEMPLATE, "Mistral-7B/zero-shot")
m = score(mistral_zs, test_data, "Mistral-7B zero-shot")
ALL_RESULTS["mistral7b_zeroshot"] = m
print(f"    Zero-shot: {m['exact']:.1%}")

print("  Mistral-7B few-shot...")
mistral_fs = generate_and_classify(FEW_SHOT_TEMPLATE, "Mistral-7B/few-shot")
m = score(mistral_fs, test_data, "Mistral-7B few-shot")
ALL_RESULTS["mistral7b_fewshot"] = m
print(f"    Few-shot: {m['exact']:.1%}")

del model, tokenizer; gc.collect(); torch.cuda.empty_cache()

# Falcon3-7B
print("\n  Loading Falcon3-7B...")
try:
    tokenizer = AutoTokenizer.from_pretrained("tiiuae/Falcon3-7B-Instruct", trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "tiiuae/Falcon3-7B-Instruct", torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()
    
    print("  Falcon3-7B zero-shot...")
    falcon_zs = generate_and_classify(DIRECT_TEMPLATE, "Falcon3-7B/zero-shot")
    m = score(falcon_zs, test_data, "Falcon3-7B zero-shot")
    ALL_RESULTS["falcon3_7b_zeroshot"] = m
    print(f"    Zero-shot: {m['exact']:.1%}")
    
    del model, tokenizer; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    print(f"  Falcon3-7B error: {e}")
    ALL_RESULTS["falcon3_7b_zeroshot"] = {"error": str(e)}


# ═══════════════════════════════════════════════════════════════
# EXPERIMENT 3: FRONTIER API MODELS VIA OPENROUTER
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 3: FRONTIER API MODELS")
print("="*70)

def query_openrouter(model_id, messages, max_tokens=300):
    """Query a model via OpenRouter API."""
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENROUTER_KEY}", "Content-Type": "application/json"},
        json={"model": model_id, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3},
        timeout=30
    )
    if resp.status_code == 200:
        return resp.json()["choices"][0]["message"]["content"]
    else:
        return f"ERROR: {resp.status_code} {resp.text[:100]}"

API_MODELS = [
    ("openai/gpt-5.4-mini", "GPT-5.4-mini"),
    ("openai/gpt-5.4-nano", "GPT-5.4-nano"),
    ("anthropic/claude-sonnet-4-20250514", "Claude Sonnet 4"),
    ("anthropic/claude-haiku-3.5-20241022", "Claude 3.5 Haiku"),
]

if OPENROUTER_KEY:
    for model_id, model_name in API_MODELS:
        print(f"\n  {model_name} ({model_id})...")
        
        # Zero-shot
        zs_actions = []
        fs_actions = []
        for i, ex in enumerate(test_data):
            # Zero-shot
            try:
                resp = query_openrouter(model_id, [
                    {"role": "system", "content": "You are a precise assistant."},
                    {"role": "user", "content": DIRECT_TEMPLATE.format(q=ex["query"])}
                ])
                zs_actions.append(parse_action(resp))
            except Exception as e:
                zs_actions.append("ANSWER")
            
            # Few-shot
            try:
                resp = query_openrouter(model_id, [
                    {"role": "system", "content": "You are a precise assistant."},
                    {"role": "user", "content": FEW_SHOT_TEMPLATE.format(q=ex["query"])}
                ])
                fs_actions.append(parse_action(resp))
            except Exception as e:
                fs_actions.append("ANSWER")
            
            if (i+1) % 20 == 0:
                print(f"    [{i+1}/{len(test_data)}]", flush=True)
            time.sleep(0.1)  # rate limit
        
        m_zs = score(zs_actions, test_data, f"{model_name} zero-shot")
        m_fs = score(fs_actions, test_data, f"{model_name} few-shot")
        ALL_RESULTS[f"{model_name}_zeroshot"] = m_zs
        ALL_RESULTS[f"{model_name}_fewshot"] = m_fs
        print(f"    Zero-shot: {m_zs['exact']:.1%}  EU={m_zs['eu']:+.1f}")
        print(f"    Few-shot:  {m_fs['exact']:.1%}  EU={m_fs['eu']:+.1f}")
else:
    print("  OPENROUTER_API_KEY not set, skipping API models")

# ═══════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════
with open(os.path.expanduser("~/hardening_results.json"), "w") as f:
    json.dump(ALL_RESULTS, f, indent=2, default=str)

print(f"\n{'='*70}")
print("FINAL HARDENING RESULTS")
print(f"{'='*70}")

print("\nSUFFIX ABLATION:")
for sname, m in sorted(suffix_results.items(), key=lambda x: -x[1]["exact"]):
    print(f"  {sname:20s}: {m['exact']*100:5.1f}%")

print("\nDIRECT PROMPTING (zero-shot / few-shot):")
for k in sorted(ALL_RESULTS.keys()):
    if 'zeroshot' in k or 'fewshot' in k:
        m = ALL_RESULTS[k]
        if "error" not in m:
            print(f"  {m.get('name',k):35s}: {m['exact']*100:5.1f}%  EU={m['eu']:+5.1f}")

print(f"\nSaved to ~/hardening_results.json")
