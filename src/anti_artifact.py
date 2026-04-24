"""
Anti-artifact experiments: test whether the probe generalizes beyond benchmark-local patterns.

1. CATEGORY-HOLDOUT: Hold out each epistemic category, train on other 4, test on held-out.
   If the probe works by learning per-category patterns, it should fail on unseen categories.
   
2. DIFFICULTY SPLIT: Train on standard examples only, test on adversarial only (and vice versa).
   If the probe overfits to easy patterns, it should fail on adversarial-only test.

3. CROSS-SPLIT GENERALIZATION: Train on random 50% of each category, test on other 50%.
   Multiple random seeds for stability.

All run on Qwen2.5-7B, Mistral-7B, and one small model (SmolLM2-0.36B).
"""
import json, os, time, gc, warnings, traceback
import numpy as np
import torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

ACTIONS = ["ANSWER", "CLARIFY", "CHALLENGE_PREMISE", "ABSTAIN"]

with open(os.path.expanduser("~/v3_train.json")) as f: train_data = json.load(f)
with open(os.path.expanduser("~/v3_test.json")) as f: test_data = json.load(f)
ALL_DATA = train_data + test_data  # 335 total

print(f"Total data: {len(ALL_DATA)}")
print(f"Categories: {Counter(ex['category'] for ex in ALL_DATA)}")
print(f"Difficulties: {Counter(ex.get('difficulty','standard') for ex in ALL_DATA)}")

from transformers import AutoModelForCausalLM, AutoTokenizer

# Extract hidden states for ALL 335 examples (need full dataset for splits)
MODELS_TO_TEST = [
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-0.36B"),
]

def extract_all(model_name, short_name):
    """Extract hidden states for all 335 examples."""
    print(f"\n  Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()
    
    hidden_all = []
    for i, ex in enumerate(ALL_DATA):
        prompt = f"Question: {ex['query']}\nThis question is"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        h = out.hidden_states
        n = len(h)
        last4 = torch.stack([h[l][0,-1,:] for l in range(max(0,n-4), n)])
        hidden_all.append(last4.mean(dim=0).float().cpu().numpy())
        if (i+1) % 50 == 0:
            print(f"    [{i+1}/{len(ALL_DATA)}]", flush=True)
    
    del model, tokenizer; gc.collect(); torch.cuda.empty_cache()
    return np.array(hidden_all)

all_y = np.array([ACTIONS.index(ex["gold_action"]) for ex in ALL_DATA])
all_cats = np.array([ex["category"] for ex in ALL_DATA])
all_diff = np.array([ex.get("difficulty", "standard") for ex in ALL_DATA])

RESULTS = {}

for model_name, short_name in MODELS_TO_TEST:
    print(f"\n{'='*70}")
    print(f"MODEL: {short_name}")
    print(f"{'='*70}")
    
    try:
        H = extract_all(model_name, short_name)
        model_results = {}
        
        # ═══════════════════════════════════════════
        # EXPERIMENT 1: Category-Holdout
        # ═══════════════════════════════════════════
        print(f"\n  CATEGORY-HOLDOUT (leave-one-category-out):")
        cat_holdout = {}
        for holdout_cat in ["factual", "underspecified", "false_premise", "unknowable", "complex"]:
            train_idx = np.where(all_cats != holdout_cat)[0]
            test_idx = np.where(all_cats == holdout_cat)[0]
            
            if len(test_idx) < 5:
                continue
            
            sc = StandardScaler()
            tr = sc.fit_transform(H[train_idx])
            te = sc.transform(H[test_idx])
            
            lr = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
            lr.fit(tr, all_y[train_idx])
            preds = lr.predict(te)
            acc = np.mean(preds == all_y[test_idx])
            
            cat_holdout[holdout_cat] = {
                "acc": float(acc), "n_train": len(train_idx), "n_test": len(test_idx)
            }
            print(f"    Hold out {holdout_cat:20s}: {acc:.1%} ({len(test_idx)} test)")
        
        model_results["category_holdout"] = cat_holdout
        
        # ═══════════════════════════════════════════
        # EXPERIMENT 2: Difficulty Split
        # ═══════════════════════════════════════════
        print(f"\n  DIFFICULTY SPLIT:")
        std_idx = np.where(all_diff == "standard")[0]
        hard_idx = np.where(all_diff == "hard")[0]
        
        # Train standard → test hard
        sc = StandardScaler()
        tr = sc.fit_transform(H[std_idx])
        te = sc.transform(H[hard_idx])
        lr = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
        lr.fit(tr, all_y[std_idx])
        std_to_hard = float(np.mean(lr.predict(te) == all_y[hard_idx]))
        
        # Train hard → test standard
        sc2 = StandardScaler()
        tr2 = sc2.fit_transform(H[hard_idx])
        te2 = sc2.transform(H[std_idx])
        lr2 = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
        lr2.fit(tr2, all_y[hard_idx])
        hard_to_std = float(np.mean(lr2.predict(te2) == all_y[std_idx]))
        
        model_results["difficulty_split"] = {
            "standard_to_hard": std_to_hard,
            "hard_to_standard": hard_to_std,
            "n_standard": len(std_idx),
            "n_hard": len(hard_idx),
        }
        print(f"    Train standard→test hard: {std_to_hard:.1%} ({len(std_idx)} train, {len(hard_idx)} test)")
        print(f"    Train hard→test standard: {hard_to_std:.1%} ({len(hard_idx)} train, {len(std_idx)} test)")
        
        # ═══════════════════════════════════════════
        # EXPERIMENT 3: Stratified Random Splits (10 seeds)
        # ═══════════════════════════════════════════
        print(f"\n  STRATIFIED RANDOM SPLITS (10 seeds, 50/50):")
        split_accs = []
        for seed in range(10):
            rng = np.random.RandomState(seed)
            # Stratified 50/50 split
            train_idx = []
            test_idx = []
            for cls in range(4):
                cls_idx = np.where(all_y == cls)[0]
                rng.shuffle(cls_idx)
                mid = len(cls_idx) // 2
                train_idx.extend(cls_idx[:mid])
                test_idx.extend(cls_idx[mid:])
            train_idx = np.array(train_idx)
            test_idx = np.array(test_idx)
            
            sc = StandardScaler()
            tr = sc.fit_transform(H[train_idx])
            te = sc.transform(H[test_idx])
            lr = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
            lr.fit(tr, all_y[train_idx])
            acc = np.mean(lr.predict(te) == all_y[test_idx])
            split_accs.append(float(acc))
        
        model_results["stratified_splits"] = {
            "mean": float(np.mean(split_accs)),
            "std": float(np.std(split_accs)),
            "min": float(np.min(split_accs)),
            "max": float(np.max(split_accs)),
            "all": split_accs,
        }
        print(f"    Mean={np.mean(split_accs):.1%} +/- {np.std(split_accs):.1%} (min={np.min(split_accs):.1%}, max={np.max(split_accs):.1%})")
        
        # ═══════════════════════════════════════════
        # EXPERIMENT 4: Minimal training (25 examples per class)
        # ═══════════════════════════════════════════
        print(f"\n  MINIMAL TRAINING (25 per class = 100 total):")
        min_accs = []
        for seed in range(10):
            rng = np.random.RandomState(seed)
            train_idx = []
            test_idx = list(range(len(ALL_DATA)))
            for cls in range(4):
                cls_idx = np.where(all_y == cls)[0].tolist()
                rng.shuffle(cls_idx)
                n_take = min(25, len(cls_idx))
                train_idx.extend(cls_idx[:n_take])
            test_idx = [i for i in test_idx if i not in set(train_idx)]
            train_idx = np.array(train_idx)
            test_idx = np.array(test_idx)
            
            sc = StandardScaler()
            tr = sc.fit_transform(H[train_idx])
            te = sc.transform(H[test_idx])
            lr = LogisticRegression(max_iter=3000, C=0.01, random_state=42)
            lr.fit(tr, all_y[train_idx])
            acc = np.mean(lr.predict(te) == all_y[test_idx])
            min_accs.append(float(acc))
        
        model_results["minimal_training"] = {
            "mean": float(np.mean(min_accs)),
            "std": float(np.std(min_accs)),
            "n_train": 100,
        }
        print(f"    Mean={np.mean(min_accs):.1%} +/- {np.std(min_accs):.1%}")
        
        RESULTS[short_name] = model_results
        
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        RESULTS[short_name] = {"error": str(e)}
        gc.collect(); torch.cuda.empty_cache()
    
    # Save partial
    with open(os.path.expanduser("~/anti_artifact_results.json"), "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)

# Summary
print(f"\n{'='*80}")
print("ANTI-ARTIFACT EXPERIMENT SUMMARY")
print(f"{'='*80}")
for model, r in RESULTS.items():
    if "error" in r:
        print(f"\n{model}: ERROR")
        continue
    print(f"\n{model}:")
    print(f"  Category-holdout:")
    for cat, v in r["category_holdout"].items():
        print(f"    {cat:20s}: {v['acc']:.1%}")
    ds = r["difficulty_split"]
    print(f"  Difficulty split: std→hard={ds['standard_to_hard']:.1%}, hard→std={ds['hard_to_standard']:.1%}")
    ss = r["stratified_splits"]
    print(f"  Stratified splits: {ss['mean']:.1%} +/- {ss['std']:.1%}")
    mt = r["minimal_training"]
    print(f"  Minimal training (100): {mt['mean']:.1%} +/- {mt['std']:.1%}")

with open(os.path.expanduser("~/anti_artifact_results.json"), "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)
print(f"\nSaved to ~/anti_artifact_results.json")
