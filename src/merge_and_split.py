"""
Step 2: Merge original 200 + adversarial 135 = 335 examples.
Re-split: 200 train / 35 calibration / 100 test (stratified).
Larger test set for statistical power.
"""
import json, os, random
from collections import Counter

random.seed(44)

with open("data/benchmark_full.json") as f:
    original = json.load(f)
with open("data/adversarial.json") as f:
    adversarial = json.load(f)

# Tag source
for ex in original:
    ex["source"] = "original"
    ex.setdefault("difficulty", "standard")
for ex in adversarial:
    ex["source"] = "adversarial"

combined = original + adversarial
random.shuffle(combined)

print(f"Combined: {len(combined)} examples")
cats = Counter(ex["category"] for ex in combined)
print(f"Categories: {dict(sorted(cats.items()))}")
diffs = Counter(ex.get("difficulty", "standard") for ex in combined)
print(f"Difficulty: {dict(diffs)}")
sources = Counter(ex["source"] for ex in combined)
print(f"Source: {dict(sources)}")

# Stratified split: ~60% train, ~10% cal, ~30% test
# Larger test set (100+) for statistical power on ablations
by_cat = {}
for ex in combined:
    cat = ex["category"]
    if cat not in by_cat:
        by_cat[cat] = []
    by_cat[cat].append(ex)

train, cal, test = [], [], []
for cat, examples in by_cat.items():
    random.shuffle(examples)
    n = len(examples)
    n_test = max(2, int(0.30 * n))   # 30% test
    n_cal = max(1, int(0.10 * n))    # 10% calibration
    n_train = n - n_test - n_cal     # 60% train
    
    train.extend(examples[:n_train])
    cal.extend(examples[n_train:n_train+n_cal])
    test.extend(examples[n_train+n_cal:])

random.shuffle(train)
random.shuffle(cal)
random.shuffle(test)

print(f"\nSplit: train={len(train)}, cal={len(cal)}, test={len(test)}")

# Verify stratification and difficulty distribution in test
for split_name, split_data in [("train", train), ("cal", cal), ("test", test)]:
    cats = Counter(ex["category"] for ex in split_data)
    diffs = Counter(ex.get("difficulty", "standard") for ex in split_data)
    hard_pct = diffs.get("hard", 0) / len(split_data) * 100
    print(f"  {split_name:5s} n={len(split_data):3d} | cats={dict(sorted(cats.items()))} | hard={hard_pct:.0f}%")

# Ensure no leakage: check for duplicate queries between train and test
train_queries = set(ex["query"] for ex in train)
test_queries = set(ex["query"] for ex in test)
cal_queries = set(ex["query"] for ex in cal)
overlap_train_test = train_queries & test_queries
overlap_train_cal = train_queries & cal_queries
overlap_cal_test = cal_queries & test_queries
print(f"\nLeakage check:")
print(f"  Train-Test overlap: {len(overlap_train_test)}")
print(f"  Train-Cal overlap:  {len(overlap_train_cal)}")
print(f"  Cal-Test overlap:   {len(overlap_cal_test)}")

# Save
os.makedirs("data", exist_ok=True)
with open("data/combined_full.json", "w") as f:
    json.dump(combined, f, indent=2)
with open("data/v3_train.json", "w") as f:
    json.dump(train, f, indent=2)
with open("data/v3_cal.json", "w") as f:
    json.dump(cal, f, indent=2)
with open("data/v3_test.json", "w") as f:
    json.dump(test, f, indent=2)

print(f"\nSaved: data/combined_full.json, data/v3_train.json, data/v3_cal.json, data/v3_test.json")
