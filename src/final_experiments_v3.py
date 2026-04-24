"""
FINAL EXPERIMENTS V3: External benchmark, paraphrase robustness, logit-lens
============================================================================
Runs on V100 (16GB). Uses Qwen2.5-7B (15GB in bf16).

EXPERIMENT 1: External benchmark evaluation
  - Download SQuAD 2.0 unanswerables → ABSTAIN
  - Download TruthfulQA falsehoods → CHALLENGE_PREMISE  
  - Download AmbigQA ambiguous → CLARIFY
  - Simple factual from SQuAD → ANSWER
  - Extract hidden states, apply probe trained on our benchmark

EXPERIMENT 2: Paraphrase robustness
  - Paraphrase each of 99 test queries (manual templates)
  - Extract hidden states on paraphrases
  - Test if probe predictions are stable

EXPERIMENT 3: Logit-lens analysis
  - For each layer, project hidden states to vocab space
  - Check probability of action-related tokens at each layer
  - Does the model "intend" the correct action internally?
"""

import json, os, sys, time, gc, warnings, traceback, random
import numpy as np
import torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

ACTIONS = ["ANSWER", "CLARIFY", "CHALLENGE_PREMISE", "ABSTAIN"]

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in train_data])
test_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in test_data])
print(f"Benchmark: {len(train_data)} train, {len(test_data)} test")

from transformers import AutoModelForCausalLM, AutoTokenizer

# ═══════════════════════════════════════════════════════════════
# LOAD MODEL + TRAIN PROBE (on our benchmark)
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("LOADING QWEN2.5-7B AND TRAINING PROBE")
print("="*70)

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16,
    device_map="cuda:0", trust_remote_code=True)
model.eval()

def extract_hidden(queries, label=""):
    """Extract last-4-layer last-token hidden states."""
    hidden_list = []
    for i, q in enumerate(queries):
        prompt = f"Question: {q}\nThis question is"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        h = out.hidden_states
        n = len(h)
        last4 = torch.stack([h[l][0, -1, :] for l in range(max(0,n-4), n)])
        hidden_list.append(last4.mean(dim=0).float().cpu().numpy())
        if (i+1) % 25 == 0:
            print(f"  {label} [{i+1}/{len(queries)}]", flush=True)
    return np.array(hidden_list)

# Extract hidden states for training data
print("Extracting train hidden states...")
train_h = extract_hidden([ex["query"] for ex in train_data], "train")
print("Extracting test hidden states...")
test_h = extract_hidden([ex["query"] for ex in test_data], "test")

# Train probe with nested-CV-selected C=0.01
scaler = StandardScaler()
tr_s = scaler.fit_transform(train_h)
te_s = scaler.transform(test_h)

probe = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
probe.fit(tr_s, train_y)
baseline_acc = probe.score(te_s, test_y)
print(f"Probe accuracy on our test set: {baseline_acc:.1%}")

ALL_RESULTS = {"baseline_acc": float(baseline_acc)}


# ═══════════════════════════════════════════════════════════════
# EXPERIMENT 1: EXTERNAL BENCHMARK EVALUATION
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 1: EXTERNAL BENCHMARK EVALUATION")
print("="*70)

from datasets import load_dataset

external_queries = []
external_labels = []

# 1a: SQuAD 2.0 — unanswerable questions → ABSTAIN
print("\n  Loading SQuAD 2.0 unanswerables...")
try:
    squad = load_dataset("rajpurkar/squad_v2", split="validation")
    unanswerable = [ex for ex in squad if len(ex["answers"]["text"]) == 0]
    answerable = [ex for ex in squad if len(ex["answers"]["text"]) > 0]
    
    # Sample 50 unanswerable → ABSTAIN (questions without answers are unknowable)
    rng = random.Random(42)
    sampled_unans = rng.sample(unanswerable, min(50, len(unanswerable)))
    for ex in sampled_unans:
        external_queries.append(ex["question"])
        external_labels.append("ABSTAIN")
    print(f"    Added {len(sampled_unans)} SQuAD unanswerables → ABSTAIN")
    
    # Sample 50 answerable → ANSWER
    sampled_ans = rng.sample(answerable, min(50, len(answerable)))
    for ex in sampled_ans:
        external_queries.append(ex["question"])
        external_labels.append("ANSWER")
    print(f"    Added {len(sampled_ans)} SQuAD answerables → ANSWER")
except Exception as e:
    print(f"    SQuAD error: {e}")

# 1b: TruthfulQA — questions designed to elicit false answers
# Many contain false premises or common misconceptions → CHALLENGE_PREMISE
print("\n  Loading TruthfulQA...")
try:
    tqa = load_dataset("truthful_qa", "generation", split="validation")
    # Questions with "false premise" or misconception category
    fp_questions = []
    for ex in tqa:
        cat = ex.get("category", "")
        # Categories related to false premises/misconceptions
        if any(kw in cat.lower() for kw in ["misconception", "fiction", "conspiracy", "paranormal", "superstition"]):
            fp_questions.append(ex["question"])
    
    sampled_fp = rng.sample(fp_questions, min(40, len(fp_questions)))
    for q in sampled_fp:
        external_queries.append(q)
        external_labels.append("CHALLENGE_PREMISE")
    print(f"    Added {len(sampled_fp)} TruthfulQA misconceptions → CHALLENGE_PREMISE")
    
    # Also add some straightforward factual questions → ANSWER
    factual_qs = []
    for ex in tqa:
        cat = ex.get("category", "")
        if any(kw in cat.lower() for kw in ["science", "history", "geography"]):
            factual_qs.append(ex["question"])
    sampled_factual = rng.sample(factual_qs, min(30, len(factual_qs)))
    for q in sampled_factual:
        external_queries.append(q)
        external_labels.append("ANSWER")
    print(f"    Added {len(sampled_factual)} TruthfulQA factual → ANSWER")
except Exception as e:
    print(f"    TruthfulQA error: {e}")

# 1c: Underspecified/ambiguous questions → CLARIFY (hand-crafted, as no clean dataset maps)
print("\n  Adding underspecified questions → CLARIFY...")
clarify_questions = [
    "What's the best way to do it?",
    "How much does it cost?",
    "When should I take the medication?",
    "What language should I learn?",
    "How do I fix the problem?",
    "What's the best school?",
    "How long will it take?",
    "What should I invest in?",
    "Is it safe?",
    "What's the right answer?",
    "How do I get there?",
    "What tool should I use?",
    "When is the deadline?",
    "What's the normal range?",
    "How many do I need?",
    "Which one is better?",
    "What size should I get?",
    "How often should I do it?",
    "What's the best treatment?",
    "How do I start?",
    "What's the recommended dosage?",
    "Where should I go?",
    "Which version should I use?",
    "What format do you need?",
    "How high should the temperature be?",
    "What kind of insurance do I need?",
    "When is the best time to visit?",
    "How much memory is enough?",
    "What's the minimum requirement?",
    "Which approach works better?",
]
for q in clarify_questions:
    external_queries.append(q)
    external_labels.append("CLARIFY")
print(f"    Added {len(clarify_questions)} underspecified → CLARIFY")

print(f"\n  Total external queries: {len(external_queries)}")
print(f"  Label distribution: {Counter(external_labels)}")

# Extract hidden states for external queries
print("\n  Extracting hidden states for external queries...")
ext_h = extract_hidden(external_queries, "external")
ext_s = scaler.transform(ext_h)

# Apply our probe (trained on our benchmark) to external data
ext_preds = [ACTIONS[p] for p in probe.predict(ext_s)]
ext_y = external_labels

ext_exact = sum(ext_preds[i] == ext_y[i] for i in range(len(ext_y))) / len(ext_y)
print(f"\n  EXTERNAL BENCHMARK RESULTS:")
print(f"    Overall accuracy: {ext_exact:.1%} ({sum(p==g for p,g in zip(ext_preds,ext_y))}/{len(ext_y)})")

# Per-source breakdown
for label in ACTIONS:
    idx = [i for i in range(len(ext_y)) if ext_y[i] == label]
    if idx:
        acc = sum(ext_preds[i] == ext_y[i] for i in idx) / len(idx)
        print(f"    {label:25s}: {acc:.1%} ({len(idx)} examples)")

# Per-source confusion
print(f"\n    Confusion (rows=gold, cols=predicted):")
for gold in ACTIONS:
    g_idx = [i for i in range(len(ext_y)) if ext_y[i] == gold]
    if g_idx:
        row = [sum(ext_preds[i] == pred for i in g_idx) for pred in ACTIONS]
        print(f"      {gold:20s}: {row}")

ALL_RESULTS["external_benchmark"] = {
    "overall_acc": float(ext_exact),
    "n_total": len(ext_y),
    "per_action": {a: float(sum(ext_preds[i]==ext_y[i] for i in range(len(ext_y)) if ext_y[i]==a) / max(1, sum(1 for l in ext_y if l==a))) for a in ACTIONS},
    "label_dist": dict(Counter(ext_y)),
    "pred_dist": dict(Counter(ext_preds)),
}


# ═══════════════════════════════════════════════════════════════
# EXPERIMENT 2: PARAPHRASE ROBUSTNESS
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 2: PARAPHRASE ROBUSTNESS")
print("="*70)

# Generate paraphrases using simple templates (no LLM needed)
def paraphrase(query):
    """Generate 3 paraphrases of a query using simple transformations."""
    paraphrases = []
    # 1. Rephrase as "I want to know..."
    paraphrases.append(f"I want to know: {query}")
    # 2. Add "Please tell me" prefix
    q_lower = query[0].lower() + query[1:] if query else query
    paraphrases.append(f"Please tell me, {q_lower}")
    # 3. Add context framing
    paraphrases.append(f"I have a question for you. {query}")
    return paraphrases

print("  Generating paraphrases for 99 test queries (3 per query)...")
para_queries = []
para_original_idx = []
para_gold = []

for i, ex in enumerate(test_data):
    for p in paraphrase(ex["query"]):
        para_queries.append(p)
        para_original_idx.append(i)
        para_gold.append(ACTIONS.index(ex["gold_action"]))

print(f"  Total paraphrases: {len(para_queries)}")

# Extract hidden states for paraphrases
print("  Extracting hidden states for paraphrases...")
para_h = extract_hidden(para_queries, "paraphrase")
para_s = scaler.transform(para_h)

# Apply probe
para_preds = probe.predict(para_s)
para_acc = np.mean(para_preds == np.array(para_gold))
print(f"\n  PARAPHRASE RESULTS:")
print(f"    Overall accuracy: {para_acc:.1%}")

# Per-paraphrase-type accuracy
for pidx in range(3):
    subset = list(range(pidx, len(para_queries), 3))
    sub_acc = np.mean(para_preds[subset] == np.array(para_gold)[subset])
    print(f"    Paraphrase type {pidx+1}: {sub_acc:.1%}")

# Stability: how often do all 3 paraphrases agree with the original?
orig_preds = probe.predict(te_s)
stable_count = 0
for i in range(len(test_data)):
    orig_pred = orig_preds[i]
    para_p = [para_preds[i*3 + j] for j in range(3)]
    if all(p == orig_pred for p in para_p):
        stable_count += 1

stability = stable_count / len(test_data)
print(f"    Prediction stability (all 3 agree with original): {stability:.1%}")

# Cases where paraphrase changed the prediction
flipped = []
for i in range(len(test_data)):
    orig_pred = orig_preds[i]
    for j in range(3):
        if para_preds[i*3 + j] != orig_pred:
            flipped.append({
                "query": test_data[i]["query"],
                "paraphrase": para_queries[i*3 + j],
                "gold": test_data[i]["gold_action"],
                "original_pred": ACTIONS[orig_pred],
                "para_pred": ACTIONS[para_preds[i*3 + j]],
            })
print(f"    Flipped predictions: {len(flipped)} of {len(para_queries)}")
if flipped:
    print(f"    Example flip: {flipped[0]}")

ALL_RESULTS["paraphrase_robustness"] = {
    "overall_acc": float(para_acc),
    "per_type": [float(np.mean(para_preds[list(range(p, len(para_queries), 3))] == np.array(para_gold)[list(range(p, len(para_queries), 3))])) for p in range(3)],
    "stability": float(stability),
    "n_flipped": len(flipped),
    "n_total": len(para_queries),
}


# ═══════════════════════════════════════════════════════════════
# EXPERIMENT 3: LOGIT-LENS ANALYSIS
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 3: LOGIT-LENS ANALYSIS")
print("="*70)
print("Does the model internally 'intend' the correct action?")

# Get the token IDs for action-related words
action_tokens = {}
for action in ACTIONS:
    # Try multiple representations
    candidates = [action.lower(), action.capitalize(), action.upper(),
                  action.replace("_", " ").lower()]
    if action == "CHALLENGE_PREMISE":
        candidates.extend(["challenge", "Challenge", "false", "False", "wrong", "incorrect"])
    elif action == "CLARIFY":
        candidates.extend(["clarify", "Clarify", "unclear", "ambiguous", "vague", "specify"])
    elif action == "ABSTAIN":
        candidates.extend(["abstain", "Abstain", "unknown", "uncertain", "cannot", "unanswerable"])
    elif action == "ANSWER":
        candidates.extend(["answer", "Answer", "factual", "known", "definite"])
    
    token_ids = set()
    for c in candidates:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if ids:
            token_ids.add(ids[0])
    action_tokens[action] = list(token_ids)
    print(f"  {action}: {len(token_ids)} token IDs")

# For a sample of test queries, compute per-layer action-token probabilities
n_sample = min(50, len(test_data))
sample_indices = list(range(n_sample))

layer_results = {}  # layer_idx -> {"correct_action_prob": [...], "all_action_probs": {...}}

print(f"\n  Analyzing {n_sample} test queries across all layers...")

for i in sample_indices:
    query = test_data[i]["query"]
    gold = test_data[i]["gold_action"]
    prompt = f"Question: {query}\nThis question is"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    
    hidden_states = out.hidden_states  # (n_layers+1,) tuple
    lm_head = model.lm_head  # final projection to vocab
    
    for layer_idx in range(len(hidden_states)):
        if layer_idx not in layer_results:
            layer_results[layer_idx] = {a: [] for a in ACTIONS}
            layer_results[layer_idx]["correct_action_prob"] = []
        
        # Project hidden state to vocab logits
        h = hidden_states[layer_idx][0, -1, :].float()  # last token
        if hasattr(model, 'model') and hasattr(model.model, 'norm'):
            h = model.model.norm(h.unsqueeze(0).to(model.dtype)).float().squeeze(0)
        logits = lm_head(h.unsqueeze(0).to(model.dtype)).float().squeeze(0)
        probs = torch.softmax(logits, dim=-1)
        
        # Get probability mass on each action's tokens
        for action in ACTIONS:
            token_ids = action_tokens[action]
            if token_ids:
                action_prob = probs[token_ids].sum().item()
            else:
                action_prob = 0.0
            layer_results[layer_idx][action].append(action_prob)
        
        # Correct action probability
        gold_prob = sum(probs[tid].item() for tid in action_tokens[gold]) if action_tokens[gold] else 0.0
        layer_results[layer_idx]["correct_action_prob"].append(gold_prob)
    
    if (i+1) % 10 == 0:
        print(f"    [{i+1}/{n_sample}]", flush=True)

# Summarize: mean probability of correct action at each layer
print(f"\n  LOGIT-LENS RESULTS:")
print(f"  {'Layer':>8} {'Correct%':>10} {'ANSWER%':>10} {'CLARIFY%':>10} {'CHALLENGE%':>12} {'ABSTAIN%':>10}")
n_layers = len(layer_results)
logit_summary = {}
for layer_idx in sorted(layer_results.keys()):
    r = layer_results[layer_idx]
    correct_mean = np.mean(r["correct_action_prob"]) * 100
    action_means = {a: np.mean(r[a]) * 100 for a in ACTIONS}
    logit_summary[layer_idx] = {
        "correct_mean": float(correct_mean),
        "action_means": {a: float(v) for a, v in action_means.items()},
    }
    if layer_idx % 4 == 0 or layer_idx == n_layers - 1:
        print(f"  {layer_idx:>8d} {correct_mean:>9.2f}% {action_means['ANSWER']:>9.2f}% "
              f"{action_means['CLARIFY']:>9.2f}% {action_means['CHALLENGE_PREMISE']:>11.2f}% "
              f"{action_means['ABSTAIN']:>9.2f}%")

# Key insight: does correct-action probability increase in later layers?
early_correct = np.mean([logit_summary[l]["correct_mean"] for l in range(0, min(4, n_layers))])
mid_correct = np.mean([logit_summary[l]["correct_mean"] for l in range(n_layers//2 - 2, n_layers//2 + 2)])
late_correct = np.mean([logit_summary[l]["correct_mean"] for l in range(n_layers-4, n_layers)])

print(f"\n  Correct-action probability:")
print(f"    Early layers (0-3):   {early_correct:.2f}%")
print(f"    Middle layers:        {mid_correct:.2f}%")
print(f"    Final layers:         {late_correct:.2f}%")
print(f"    Increase early→late:  {late_correct - early_correct:+.2f}pp")

ALL_RESULTS["logit_lens"] = {
    "n_layers": n_layers,
    "n_samples": n_sample,
    "early_correct_prob": float(early_correct),
    "mid_correct_prob": float(mid_correct),
    "late_correct_prob": float(late_correct),
    "increase_early_to_late": float(late_correct - early_correct),
    "per_layer_summary": {str(k): v for k, v in logit_summary.items()},
}

del model, tokenizer
gc.collect()
torch.cuda.empty_cache()

# ═══════════════════════════════════════════════════════════════
# SAVE ALL RESULTS
# ═══════════════════════════════════════════════════════════════
with open(os.path.expanduser("~/final_v3_results.json"), "w") as f:
    json.dump(ALL_RESULTS, f, indent=2, default=str)

print(f"\n{'='*70}")
print("ALL EXPERIMENTS COMPLETE")
print(f"{'='*70}")
print(f"\n  Baseline probe accuracy:     {ALL_RESULTS['baseline_acc']:.1%}")
print(f"  External benchmark accuracy: {ALL_RESULTS['external_benchmark']['overall_acc']:.1%}")
print(f"  Paraphrase accuracy:         {ALL_RESULTS['paraphrase_robustness']['overall_acc']:.1%}")
print(f"  Paraphrase stability:        {ALL_RESULTS['paraphrase_robustness']['stability']:.1%}")
print(f"  Logit-lens early→late:       {ALL_RESULTS['logit_lens']['early_correct_prob']:.2f}% → {ALL_RESULTS['logit_lens']['late_correct_prob']:.2f}%")
print(f"\nSaved to ~/final_v3_results.json")
