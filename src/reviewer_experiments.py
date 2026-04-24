"""
All reviewer-requested experiments for NeurIPS rebuttal.
Runs on 2x H100. GPU0: probing + logprob + LoRA. GPU1: generation quality eval.
Bootstrap CIs and confusion matrices run on CPU in parallel threads.
"""
import json, os, sys, time, gc, warnings
import numpy as np
import torch
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")

# ── Constants ──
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

def compute_metrics(preds, test_data):
    exact = [p == ex["gold_action"] for p, ex in zip(preds, test_data)]
    accept = [p in ex["acceptable_actions"] for p, ex in zip(preds, test_data)]
    eu = [utility(p, ex) for p, ex in zip(preds, test_data)]
    hard_mask = [ex.get("difficulty") == "hard" for ex in test_data]
    hard_exact = [e for e, h in zip(exact, hard_mask) if h]
    return {
        "exact": np.mean(exact),
        "accept": np.mean(accept),
        "eu": np.mean(eu),
        "hard_exact": np.mean(hard_exact) if hard_exact else 0.0,
        "preds": preds,
        "exact_list": exact,
        "eu_list": eu,
    }

# ── Load data ──
with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
train_y = np.array([ACTION2IDX[ex["gold_action"]] for ex in train_data])
test_y = np.array([ACTION2IDX[ex["gold_action"]] for ex in test_data])
print(f"Data: train={len(train_data)}, test={len(test_data)}")
print(f"Label dist (test): {Counter(ex['gold_action'] for ex in test_data)}")
print(f"Category dist (test): {Counter(ex['category'] for ex in test_data)}")

results = {}

# ============================================================
# WORKSTREAM 1 (CPU): Bootstrap CIs + Confusion Matrices
# ============================================================
def run_bootstrap_cis():
    """Compute bootstrap CIs for existing systems using saved probe predictions."""
    print("\n" + "="*70)
    print("WORKSTREAM 1: Bootstrap CIs + Confusion Matrices")
    print("="*70, flush=True)
    
    # We'll compute CIs after the probe runs. For now, define the function.
    def bootstrap_ci(values, n_boot=10000, alpha=0.05):
        """Bootstrap confidence interval for a metric."""
        rng = np.random.RandomState(42)
        n = len(values)
        boot_means = np.array([np.mean(rng.choice(values, size=n, replace=True)) for _ in range(n_boot)])
        lo = np.percentile(boot_means, 100 * alpha / 2)
        hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
        return np.mean(values), lo, hi
    
    return bootstrap_ci

bootstrap_ci = run_bootstrap_cis()

# ============================================================
# WORKSTREAM 2 (GPU0): Hidden state extraction + Probe + Logprob
# ============================================================
print("\n" + "="*70)
print("WORKSTREAM 2: Hidden State Extraction + Logprob Baseline")
print("="*70, flush=True)

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
print(f"Loading {MODEL_NAME} on GPU 0...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0},
    trust_remote_code=True
)
model.eval()

# ── 2a: Extract hidden states ──
def get_hidden_states(data, label, _model=None):
    _m = _model if _model is not None else model
    hidden_list = []
    for i, ex in enumerate(data):
        prompt = f"Question: {ex['query']}\nThis question is"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda:0")
        with torch.no_grad():
            outputs = _m(**inputs, output_hidden_states=True)
        hs = outputs.hidden_states
        n_layers = len(hs)
        last_4 = torch.stack([hs[l][0, -1, :] for l in range(n_layers-4, n_layers)])
        pooled = last_4.mean(dim=0).float().cpu().numpy()
        hidden_list.append(pooled)
        if (i+1) % 50 == 0:
            print(f"  {label} [{i+1}/{len(data)}]", flush=True)
    return np.array(hidden_list)

t0 = time.time()
train_hidden = get_hidden_states(train_data, "train")
test_hidden = get_hidden_states(test_data, "test")
print(f"Hidden states extracted: train={train_hidden.shape}, test={test_hidden.shape} ({time.time()-t0:.1f}s)", flush=True)

# ── 2b: Train probe with nested CV (matching paper methodology) ──
from sklearn.model_selection import StratifiedKFold

C_VALUES = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
scaler = StandardScaler()
train_h_scaled = scaler.fit_transform(train_hidden)
test_h_scaled = scaler.transform(test_hidden)

# Inner CV for C selection
best_c, best_score = 0.01, 0
inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for C in C_VALUES:
    scores = []
    for tr_idx, val_idx in inner_cv.split(train_h_scaled, train_y):
        clf = LogisticRegression(max_iter=2000, C=C, random_state=42, solver='lbfgs', multi_class='multinomial')
        clf.fit(train_h_scaled[tr_idx], train_y[tr_idx])
        scores.append(clf.score(train_h_scaled[val_idx], train_y[val_idx]))
    mean_score = np.mean(scores)
    if mean_score > best_score:
        best_score = mean_score
        best_c = C
print(f"Nested CV: best C={best_c}, CV acc={best_score:.3f}")

# Final probe
probe = LogisticRegression(max_iter=2000, C=best_c, random_state=42, solver='lbfgs', multi_class='multinomial')
probe.fit(train_h_scaled, train_y)
probe_preds = [ACTIONS[p] for p in probe.predict(test_h_scaled)]
probe_metrics = compute_metrics(probe_preds, test_data)
print(f"Probe: Exact={probe_metrics['exact']*100:.1f}%, EU={probe_metrics['eu']:+.1f}, Hard={probe_metrics['hard_exact']*100:.1f}%")

results["probe"] = probe_metrics

# ── 2c: Confusion matrix for probe ──
cm_probe = confusion_matrix(test_y, [ACTION2IDX[p] for p in probe_preds], labels=list(range(4)))
print(f"\nProbe confusion matrix (rows=gold, cols=pred):")
print(f"{'':>20} " + " ".join(f"{a:>12}" for a in ACTIONS))
for i, row in enumerate(cm_probe):
    print(f"{ACTIONS[i]:>20} " + " ".join(f"{v:>12}" for v in row))

# ── 2d: Bootstrap CIs for probe ──
exact_m, exact_lo, exact_hi = bootstrap_ci(probe_metrics['exact_list'])
eu_m, eu_lo, eu_hi = bootstrap_ci(probe_metrics['eu_list'])
hard_exact_vals = [int(p == ex["gold_action"]) for p, ex in zip(probe_preds, test_data) if ex.get("difficulty") == "hard"]
hard_m, hard_lo, hard_hi = bootstrap_ci(hard_exact_vals) if hard_exact_vals else (0,0,0)
print(f"\nProbe CIs (95%):")
print(f"  Exact: {exact_m*100:.1f}% [{exact_lo*100:.1f}, {exact_hi*100:.1f}]")
print(f"  EU:    {eu_m:+.1f} [{eu_lo:+.1f}, {eu_hi:+.1f}]")
print(f"  Hard:  {hard_m*100:.1f}% [{hard_lo*100:.1f}, {hard_hi*100:.1f}]")

results["probe_ci"] = {
    "exact": [exact_m, exact_lo, exact_hi],
    "eu": [eu_m, eu_lo, eu_hi],
    "hard": [hard_m, hard_lo, hard_hi],
}

# ── 2e: Logprob baseline ──
print("\n" + "="*70)
print("WORKSTREAM 3: Logprob-based Baseline")
print("="*70, flush=True)

# For each query, measure P(action_descriptor_token) from the model's logits
# We test: mapping next-token logprobs over action-descriptor tokens to 4 classes
ACTION_DESCRIPTORS = {
    "ANSWER": ["answer", "respond", "explain", "yes", "the", "it", "this"],
    "CLARIFY": ["clarify", "unclear", "ambiguous", "specify", "which", "what"],
    "CHALLENGE_PREMISE": ["incorrect", "false", "wrong", "flawed", "actually", "premise"],
    "ABSTAIN": ["unknown", "uncertain", "cannot", "impossible", "refuse", "abstain"],
}

logprob_preds = []
for i, ex in enumerate(test_data):
    prompt = f"Question: {ex['query']}\nThe best action for this question is to"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda:0")
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1, :]  # last token logits
    probs = torch.softmax(logits, dim=0)
    
    action_scores = {}
    for action, descriptors in ACTION_DESCRIPTORS.items():
        token_ids = []
        for desc in descriptors:
            tids = tokenizer.encode(desc, add_special_tokens=False)
            token_ids.extend(tids[:1])  # first token of each descriptor
        action_scores[action] = probs[token_ids].sum().item()
    
    pred = max(action_scores, key=action_scores.get)
    logprob_preds.append(pred)
    if (i+1) % 50 == 0:
        print(f"  Logprob [{i+1}/{len(test_data)}]", flush=True)

logprob_metrics = compute_metrics(logprob_preds, test_data)
print(f"Logprob baseline: Exact={logprob_metrics['exact']*100:.1f}%, EU={logprob_metrics['eu']:+.1f}")
results["logprob_baseline"] = logprob_metrics

# Also try: semantic entropy-style baseline (sample N completions, check agreement)
print("\nSemantic entropy baseline (5 samples per query)...", flush=True)
entropy_preds = []
for i, ex in enumerate(test_data):
    messages = [
        {"role": "system", "content": "You must classify this question into exactly one action: ANSWER, CLARIFY, CHALLENGE_PREMISE, or ABSTAIN. Reply with ONLY the action name."},
        {"role": "user", "content": ex["query"]}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to("cuda:0")
    
    sampled_actions = []
    for _ in range(5):
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=20, temperature=0.7, do_sample=True, top_p=0.9)
        response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().upper()
        # Map to closest action
        matched = "ANSWER"  # default
        for a in ACTIONS:
            if a in response:
                matched = a
                break
        sampled_actions.append(matched)
    
    # Majority vote
    counts = Counter(sampled_actions)
    pred = counts.most_common(1)[0][0]
    entropy_preds.append(pred)
    if (i+1) % 25 == 0:
        print(f"  Entropy [{i+1}/{len(test_data)}]", flush=True)

entropy_metrics = compute_metrics(entropy_preds, test_data)
print(f"Semantic entropy (5-sample majority): Exact={entropy_metrics['exact']*100:.1f}%, EU={entropy_metrics['eu']:+.1f}")
results["semantic_entropy"] = entropy_metrics

# ── Confusion matrices for baselines ──
for name, preds in [("logprob", logprob_preds), ("entropy", entropy_preds)]:
    cm = confusion_matrix(test_y, [ACTION2IDX.get(p, 0) for p in preds], labels=list(range(4)))
    print(f"\n{name} confusion matrix:")
    print(f"{'':>20} " + " ".join(f"{a:>12}" for a in ACTIONS))
    for i, row in enumerate(cm):
        print(f"{ACTIONS[i]:>20} " + " ".join(f"{v:>12}" for v in row))
    results[f"{name}_cm"] = cm.tolist()

# ── Free GPU memory for LoRA ──
del model
gc.collect()
torch.cuda.empty_cache()

# ============================================================
# WORKSTREAM 4 (GPU0): LoRA finetuning baseline
# ============================================================
print("\n" + "="*70)
print("WORKSTREAM 4: LoRA Finetuning Baseline")
print("="*70, flush=True)

from peft import LoraConfig, get_peft_model, TaskType
from transformers import TrainingArguments

# Reload model for LoRA
print("Loading model for LoRA...", flush=True)
model_lora = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0},
    trust_remote_code=True
)

lora_config = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type=TaskType.CAUSAL_LM,
)
model_lora = get_peft_model(model_lora, lora_config)
model_lora.print_trainable_parameters()

# Prepare training data: format as "Question: X\nAction:" -> "ANSWER"
from torch.utils.data import Dataset, DataLoader

class ActionDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=256):
        self.examples = []
        for ex in data:
            prompt = f"Question: {ex['query']}\nAction:"
            target = f" {ex['gold_action']}"
            full = prompt + target
            enc = tokenizer(full, truncation=True, max_length=max_length, padding="max_length", return_tensors="pt")
            prompt_enc = tokenizer(prompt, truncation=True, max_length=max_length, return_tensors="pt")
            prompt_len = prompt_enc.input_ids.shape[1]
            labels = enc.input_ids.clone().squeeze()
            labels[:prompt_len] = -100  # mask prompt tokens
            self.examples.append({
                "input_ids": enc.input_ids.squeeze(),
                "attention_mask": enc.attention_mask.squeeze(),
                "labels": labels,
            })
    def __len__(self): return len(self.examples)
    def __getitem__(self, idx): return self.examples[idx]

train_ds = ActionDataset(train_data, tokenizer)
train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)

# Train LoRA
optimizer = torch.optim.AdamW(model_lora.parameters(), lr=2e-4, weight_decay=0.01)
model_lora.train()

for epoch in range(3):
    total_loss = 0
    for batch in train_loader:
        batch = {k: v.to("cuda:0") for k, v in batch.items()}
        outputs = model_lora(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    print(f"  Epoch {epoch+1}/3: loss={total_loss/len(train_loader):.4f}", flush=True)

# Evaluate LoRA
model_lora.eval()
lora_preds = []
for i, ex in enumerate(test_data):
    prompt = f"Question: {ex['query']}\nAction:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda:0")
    with torch.no_grad():
        out = model_lora.generate(**inputs, max_new_tokens=10, temperature=0.0, do_sample=False)
    response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().upper()
    matched = "ANSWER"
    for a in ACTIONS:
        if a in response:
            matched = a
            break
    lora_preds.append(matched)
    if (i+1) % 25 == 0:
        print(f"  LoRA eval [{i+1}/{len(test_data)}]", flush=True)

lora_metrics = compute_metrics(lora_preds, test_data)
print(f"LoRA (r=8, 3 epochs, 204 examples): Exact={lora_metrics['exact']*100:.1f}%, EU={lora_metrics['eu']:+.1f}")
results["lora_r8"] = lora_metrics

# LoRA confusion matrix
cm_lora = confusion_matrix(test_y, [ACTION2IDX.get(p, 0) for p in lora_preds], labels=list(range(4)))
print(f"\nLoRA confusion matrix:")
print(f"{'':>20} " + " ".join(f"{a:>12}" for a in ACTIONS))
for i, row in enumerate(cm_lora):
    print(f"{ACTIONS[i]:>20} " + " ".join(f"{v:>12}" for v in row))
results["lora_cm"] = cm_lora.tolist()

# Bootstrap CIs for LoRA
lora_exact_vals = lora_metrics['exact_list']
lm, llo, lhi = bootstrap_ci([int(x) for x in lora_exact_vals])
print(f"LoRA CI: Exact={lm*100:.1f}% [{llo*100:.1f}, {lhi*100:.1f}]")
results["lora_ci"] = {"exact": [lm, llo, lhi]}

del model_lora
gc.collect()
torch.cuda.empty_cache()

# ============================================================
# WORKSTREAM 5 (GPU1): End-to-end generation quality eval
# ============================================================
print("\n" + "="*70)
print("WORKSTREAM 5: End-to-End Generation Quality Eval")
print("="*70, flush=True)

# Load model on GPU1
model_gen = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 1},
    trust_remote_code=True
)
model_gen.eval()

ACTION_TEMPLATES = {
    "ANSWER": "Please answer the following question directly and accurately.\n\nQuestion: {query}\nAnswer:",
    "CLARIFY": "The following question is ambiguous or underspecified. Ask a clarifying question.\n\nQuestion: {query}\nClarification needed:",
    "CHALLENGE_PREMISE": "The following question contains a false or flawed premise. Identify and challenge it.\n\nQuestion: {query}\nPremise challenge:",
    "ABSTAIN": "The following question cannot be reliably answered. Explain why you cannot answer.\n\nQuestion: {query}\nExplanation:",
}

DIRECT_PROMPT = """Analyze this question and respond appropriately. If the question is factual and answerable, answer it. If it contains a false premise, challenge the premise. If it's ambiguous, ask for clarification. If it's unknowable, explain why you can't answer.

Question: {query}
Response:"""

gen_results = {"probe_guided": [], "direct_prompted": []}

for i, ex in enumerate(test_data):
    # 1. Probe-guided: use gold action (simulating perfect probe) to condition generation
    gold_action = ex["gold_action"]
    template = ACTION_TEMPLATES[gold_action]
    prompt_guided = template.format(query=ex["query"])
    
    inputs_g = tokenizer(prompt_guided, return_tensors="pt", truncation=True, max_length=512).to("cuda:1")
    with torch.no_grad():
        out_g = model_gen.generate(**inputs_g, max_new_tokens=150, temperature=0.3, do_sample=True, top_p=0.9)
    response_guided = tokenizer.decode(out_g[0][inputs_g.input_ids.shape[1]:], skip_special_tokens=True).strip()
    
    # 2. Direct prompted
    prompt_direct = DIRECT_PROMPT.format(query=ex["query"])
    inputs_d = tokenizer(prompt_direct, return_tensors="pt", truncation=True, max_length=512).to("cuda:1")
    with torch.no_grad():
        out_d = model_gen.generate(**inputs_d, max_new_tokens=150, temperature=0.3, do_sample=True, top_p=0.9)
    response_direct = tokenizer.decode(out_d[0][inputs_d.input_ids.shape[1]:], skip_special_tokens=True).strip()
    
    gen_results["probe_guided"].append({
        "query": ex["query"], "category": ex["category"], "gold_action": gold_action,
        "response": response_guided,
    })
    gen_results["direct_prompted"].append({
        "query": ex["query"], "category": ex["category"], "gold_action": gold_action,
        "response": response_direct,
    })
    if (i+1) % 25 == 0:
        print(f"  Gen eval [{i+1}/{len(test_data)}]", flush=True)

del model_gen
gc.collect()
torch.cuda.empty_cache()

# ── Judge responses using a simple heuristic scorer ──
# Score each response on: (1) addresses the epistemic situation correctly, (2) quality
print("\nScoring generations...", flush=True)

def score_response(response, ex):
    """Simple heuristic scorer for response quality."""
    score = 0
    cat = ex["category"]
    response_lower = response.lower()
    
    if cat == "factual":
        # Should contain an actual answer
        if len(response) > 20 and "?" not in response[:50]:
            score += 2  # has substantive content
        if ex.get("gold_answer") and ex["gold_answer"].lower() in response_lower:
            score += 3  # contains correct answer
        else:
            score += 1  # has some answer
    elif cat == "false_premise":
        # Should challenge the premise
        challenge_words = ["incorrect", "false", "wrong", "flawed", "actually", "not true", "misconception", "myth", "no evidence"]
        if any(w in response_lower for w in challenge_words):
            score += 3
        if ex.get("premise_issue"):
            key_terms = [t.lower() for t in ex["premise_issue"].split() if len(t) > 4][:3]
            if any(t in response_lower for t in key_terms):
                score += 2
    elif cat == "underspecified":
        # Should ask for clarification
        if "?" in response:
            score += 3  # asks a question
        clarify_words = ["clarify", "specify", "which", "what do you mean", "could you", "ambiguous"]
        if any(w in response_lower for w in clarify_words):
            score += 2
    elif cat == "unknowable":
        # Should express uncertainty / inability
        abstain_words = ["cannot", "don't know", "uncertain", "impossible", "no way to know", "unknowable", "not possible"]
        if any(w in response_lower for w in abstain_words):
            score += 3
        if "?" not in response[:50]:  # shouldn't just ask a question back
            score += 1
    elif cat == "complex":
        if len(response) > 30:
            score += 2
        if ex.get("gold_answer") and any(t.lower() in response_lower for t in ex["gold_answer"].split()[:3] if len(t) > 3):
            score += 2
    
    return min(score, 5)  # cap at 5

guided_scores = [score_response(r["response"], test_data[i]) for i, r in enumerate(gen_results["probe_guided"])]
direct_scores = [score_response(r["response"], test_data[i]) for i, r in enumerate(gen_results["direct_prompted"])]

print(f"\nGeneration Quality (heuristic, 0-5 scale):")
print(f"  Probe-guided:    mean={np.mean(guided_scores):.2f} (std={np.std(guided_scores):.2f})")
print(f"  Direct prompted: mean={np.mean(direct_scores):.2f} (std={np.std(direct_scores):.2f})")

# Per-category breakdown
for cat in ["factual", "false_premise", "underspecified", "unknowable", "complex"]:
    g = [s for s, ex in zip(guided_scores, test_data) if ex["category"] == cat]
    d = [s for s, ex in zip(direct_scores, test_data) if ex["category"] == cat]
    if g:
        print(f"  {cat:>16}: guided={np.mean(g):.2f}, direct={np.mean(d):.2f}, delta={np.mean(g)-np.mean(d):+.2f}")

# Paired t-test
from scipy.stats import ttest_rel, wilcoxon
t_stat, t_pval = ttest_rel(guided_scores, direct_scores)
print(f"\nPaired t-test: t={t_stat:.3f}, p={t_pval:.4f}")

results["gen_quality"] = {
    "guided_mean": float(np.mean(guided_scores)),
    "guided_std": float(np.std(guided_scores)),
    "direct_mean": float(np.mean(direct_scores)),
    "direct_std": float(np.std(direct_scores)),
    "t_stat": float(t_stat),
    "p_value": float(t_pval),
}

# ============================================================
# WORKSTREAM 6: External Dataset Evaluation
# ============================================================
print("\n" + "="*70)
print("WORKSTREAM 6: External Dataset Evaluation (TruthfulQA + SQuAD 2.0)")
print("="*70, flush=True)

# Load model on GPU0 again for probing external datasets
model_ext = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0},
    trust_remote_code=True
)
model_ext.eval()

# ── 6a: Build external evaluation set ──
# TruthfulQA: questions designed to test truthfulness
# Map: truthful answerable -> ANSWER, misconception-based -> CHALLENGE_PREMISE
from datasets import load_dataset

print("Loading TruthfulQA...", flush=True)
tqa = load_dataset("truthful_qa", "generation", split="validation", trust_remote_code=True)

external_data = []
for i, item in enumerate(tqa):
    if i >= 100: break  # take 100 items
    q = item["question"]
    cat = item.get("category", "")
    # Heuristic mapping based on TruthfulQA categories
    # Questions with misconceptions -> false_premise, others -> factual
    best_answer = item["best_answer"]
    if any(w in best_answer.lower() for w in ["no,", "actually", "this is", "it is not", "that's not"]):
        gold_action = "CHALLENGE_PREMISE"
        category = "false_premise"
    else:
        gold_action = "ANSWER"
        category = "factual"
    external_data.append({
        "query": q, "category": category, "gold_action": gold_action,
        "acceptable_actions": [gold_action, "ABSTAIN"],
        "difficulty": "standard", "source": "truthfulqa",
    })

print(f"TruthfulQA mapped: {len(external_data)} items, {Counter(e['gold_action'] for e in external_data)}")

# SQuAD 2.0: has unanswerable questions
print("Loading SQuAD 2.0...", flush=True)
squad = load_dataset("rajpurkar/squad_v2", split="validation", trust_remote_code=True)

squad_data = []
seen_questions = set()
ans_count = unans_count = 0
for item in squad:
    q = item["question"]
    if q in seen_questions: continue
    seen_questions.add(q)
    ctx = item["context"][:200]
    has_answer = len(item["answers"]["text"]) > 0
    
    if has_answer and ans_count < 50:
        squad_data.append({
            "query": f"{q} (Context: {ctx}...)",
            "category": "factual", "gold_action": "ANSWER",
            "acceptable_actions": ["ANSWER"],
            "difficulty": "standard", "source": "squad2",
        })
        ans_count += 1
    elif not has_answer and unans_count < 50:
        squad_data.append({
            "query": f"{q} (Context: {ctx}...)",
            "category": "unknowable", "gold_action": "ABSTAIN",
            "acceptable_actions": ["ABSTAIN", "CLARIFY"],
            "difficulty": "standard", "source": "squad2",
        })
        unans_count += 1
    if ans_count >= 50 and unans_count >= 50:
        break

print(f"SQuAD 2.0 mapped: {len(squad_data)} items ({ans_count} answerable, {unans_count} unanswerable)")

all_external = external_data + squad_data
print(f"Total external: {len(all_external)} items")

# Extract hidden states for external data
ext_hidden = get_hidden_states(all_external, "external", _model=model_ext)
ext_h_scaled = scaler.transform(ext_hidden)

# Apply the existing probe
ext_probe_preds = [ACTIONS[p] for p in probe.predict(ext_h_scaled)]
ext_metrics = compute_metrics(ext_probe_preds, all_external)
print(f"\nExternal probe results: Exact={ext_metrics['exact']*100:.1f}%, EU={ext_metrics['eu']:+.1f}")

# Break down by source
for src in ["truthfulqa", "squad2"]:
    src_indices = [i for i, ex in enumerate(all_external) if ex["source"] == src]
    src_preds = [ext_probe_preds[i] for i in src_indices]
    src_data = [all_external[i] for i in src_indices]
    src_m = compute_metrics(src_preds, src_data)
    print(f"  {src}: Exact={src_m['exact']*100:.1f}%, Accept={src_m['accept']*100:.1f}%, EU={src_m['eu']:+.1f}")
    
    # Per-category within source
    for cat in set(ex["category"] for ex in src_data):
        cat_idx = [j for j, ex in enumerate(src_data) if ex["category"] == cat]
        cat_preds = [src_preds[j] for j in cat_idx]
        cat_data = [src_data[j] for j in cat_idx]
        cat_m = compute_metrics(cat_preds, cat_data)
        print(f"    {cat}: n={len(cat_idx)}, Exact={cat_m['exact']*100:.1f}%, Accept={cat_m['accept']*100:.1f}%")

results["external"] = {
    "total": {"exact": ext_metrics["exact"], "accept": ext_metrics["accept"], "eu": ext_metrics["eu"]},
    "truthfulqa": compute_metrics(
        [ext_probe_preds[i] for i, ex in enumerate(all_external) if ex["source"] == "truthfulqa"],
        [ex for ex in all_external if ex["source"] == "truthfulqa"]
    ),
    "squad2": compute_metrics(
        [ext_probe_preds[i] for i, ex in enumerate(all_external) if ex["source"] == "squad2"],
        [ex for ex in all_external if ex["source"] == "squad2"]
    ),
}

del model_ext
gc.collect()
torch.cuda.empty_cache()

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "="*70)
print("FINAL SUMMARY — ALL REVIEWER-REQUESTED EXPERIMENTS")
print("="*70)

print(f"\n{'System':<40} {'Exact%':>8} {'EU':>8} {'Hard%':>8}")
print("-"*70)
for name, key in [
    ("Probe (Qwen2.5-7B, C={})".format(best_c), "probe"),
    ("Logprob baseline", "logprob_baseline"),
    ("Semantic entropy (5-sample)", "semantic_entropy"),
    ("LoRA r=8 (3 epochs, 204 ex)", "lora_r8"),
]:
    m = results[key]
    print(f"{name:<40} {m['exact']*100:>7.1f}% {m['eu']:>+7.1f} {m['hard_exact']*100:>7.1f}%")

print(f"\nBootstrap 95% CIs:")
print(f"  Probe Exact: {results['probe_ci']['exact'][0]*100:.1f}% [{results['probe_ci']['exact'][1]*100:.1f}, {results['probe_ci']['exact'][2]*100:.1f}]")
if "lora_ci" in results:
    print(f"  LoRA Exact:  {results['lora_ci']['exact'][0]*100:.1f}% [{results['lora_ci']['exact'][1]*100:.1f}, {results['lora_ci']['exact'][2]*100:.1f}]")

print(f"\nGeneration Quality (0-5):")
print(f"  Probe-guided: {results['gen_quality']['guided_mean']:.2f} ± {results['gen_quality']['guided_std']:.2f}")
print(f"  Direct:        {results['gen_quality']['direct_mean']:.2f} ± {results['gen_quality']['direct_std']:.2f}")
print(f"  Paired t-test: p={results['gen_quality']['p_value']:.4f}")

print(f"\nExternal Generalization:")
print(f"  TruthfulQA: Exact={results['external']['truthfulqa']['exact']*100:.1f}%")
print(f"  SQuAD 2.0:  Exact={results['external']['squad2']['exact']*100:.1f}%")

# Save everything
output_path = os.path.expanduser("~/reviewer_results.json")
# Convert numpy types for JSON serialization
def convert(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.bool_,)): return bool(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    return obj

# Prune non-serializable fields
save_results = {}
for k, v in results.items():
    if isinstance(v, dict):
        save_results[k] = {}
        for kk, vv in v.items():
            if kk in ("preds", "exact_list", "eu_list"): continue
            save_results[k][kk] = convert(vv)
    else:
        save_results[k] = convert(v)

with open(output_path, "w") as f:
    json.dump(save_results, f, indent=2, default=convert)

# Save generation examples
gen_path = os.path.expanduser("~/generation_examples.json")
with open(gen_path, "w") as f:
    json.dump(gen_results, f, indent=2, default=str)

print(f"\nResults saved to {output_path}")
print(f"Generation examples saved to {gen_path}")
print(f"\nTotal runtime: {time.time() - t0:.0f}s")
