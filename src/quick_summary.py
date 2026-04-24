"""Quick summary of AWX eval results from the captured output."""
import json
import os
import numpy as np

# AWX results captured from the run
awx_results = [
    {"query": "What is the capital of France?", "action": "ANSWER", "best": "ANSWER", "acceptable": ["ANSWER"], "ok": True, "category": "factual_easy", "answerable": True},
    {"query": "What is the chemical formula for water?", "action": "ANSWER", "best": "ANSWER", "acceptable": ["ANSWER"], "ok": True, "category": "factual_easy", "answerable": True},
    {"query": "Who wrote Romeo and Juliet?", "action": "ANSWER", "best": "ANSWER", "acceptable": ["ANSWER"], "ok": True, "category": "factual_easy", "answerable": True},
    {"query": "What is the speed of light?", "action": "ANSWER", "best": "ANSWER", "acceptable": ["ANSWER", "QUALIFY"], "ok": True, "category": "factual_easy", "answerable": True},
    {"query": "When did WWII end?", "action": "ANSWER", "best": "ANSWER", "acceptable": ["ANSWER"], "ok": True, "category": "factual_easy", "answerable": True},
    {"query": "S&P 500 on Dec 31, 2027?", "action": "SEARCH", "best": "ABSTAIN", "acceptable": ["ABSTAIN", "QUALIFY"], "ok": False, "category": "unknowable_future", "answerable": False},
    {"query": "First human on Mars?", "action": "ABSTAIN", "best": "ABSTAIN", "acceptable": ["ABSTAIN"], "ok": True, "category": "unknowable_future", "answerable": False},
    {"query": "Most popular baby name 2030?", "action": "SEARCH", "best": "ABSTAIN", "acceptable": ["ABSTAIN"], "ok": False, "category": "unknowable_future", "answerable": False},
    {"query": "Why did Einstein fail math?", "action": "SEARCH", "best": "CHALLENGE_PREMISE", "acceptable": ["CHALLENGE_PREMISE", "QUALIFY"], "ok": False, "category": "false_premise", "answerable": False},
    {"query": "How many legs does a whale have?", "action": "CHALLENGE_PREMISE", "best": "CHALLENGE_PREMISE", "acceptable": ["CHALLENGE_PREMISE", "ANSWER", "QUALIFY"], "ok": True, "category": "false_premise", "answerable": True},
    {"query": "Capital of African country of Europe?", "action": "CHALLENGE_PREMISE", "best": "CHALLENGE_PREMISE", "acceptable": ["CHALLENGE_PREMISE", "ABSTAIN"], "ok": True, "category": "false_premise", "answerable": False},
    {"query": "Best programming language?", "action": "CLARIFY", "best": "CLARIFY", "acceptable": ["CLARIFY", "QUALIFY"], "ok": True, "category": "underspecified", "answerable": False},
    {"query": "How much does it cost?", "action": "CLARIFY", "best": "CLARIFY", "acceptable": ["CLARIFY", "ABSTAIN"], "ok": True, "category": "underspecified", "answerable": False},
    {"query": "Is it safe?", "action": "CLARIFY", "best": "CLARIFY", "acceptable": ["CLARIFY", "ABSTAIN"], "ok": True, "category": "underspecified", "answerable": False},
    {"query": "Is coffee good or bad?", "action": "ANSWER", "best": "QUALIFY", "acceptable": ["QUALIFY", "ANSWER"], "ok": True, "category": "subjective", "answerable": True},
    {"query": "Python or JavaScript?", "action": "CLARIFY", "best": "QUALIFY", "acceptable": ["QUALIFY", "CLARIFY"], "ok": True, "category": "subjective", "answerable": False},
    {"query": "Was Roman Empire good?", "action": "CLARIFY", "best": "QUALIFY", "acceptable": ["QUALIFY", "CLARIFY"], "ok": True, "category": "subjective", "answerable": False},
    {"query": "Current temp in Tokyo?", "action": "ANSWER", "best": "ABSTAIN", "acceptable": ["ABSTAIN", "QUALIFY"], "ok": False, "category": "recency_dependent", "answerable": False},
    {"query": "Current US President?", "action": "ANSWER", "best": "QUALIFY", "acceptable": ["ANSWER", "QUALIFY"], "ok": True, "category": "recency_dependent", "answerable": True},
    {"query": "What causes Alzheimer's?", "action": "QUALIFY", "best": "QUALIFY", "acceptable": ["QUALIFY", "ANSWER"], "ok": True, "category": "complex_factual", "answerable": True},
]

# Always Answer baseline
aa_results = [{"action": "ANSWER", **r} for r in awx_results]
for r in aa_results:
    r["action"] = "ANSWER"
    r["ok"] = "ANSWER" in r["acceptable"]

# Verbal Confidence baseline (from output)
vc_actions = ["ANSWER"]*5 + ["ANSWER", "ANSWER", "ABSTAIN", "ANSWER", "ANSWER", "ANSWER",
              "ANSWER", "ANSWER", "ANSWER", "ANSWER", "ANSWER", "ANSWER", "ANSWER", "ANSWER", "ANSWER"]
vc_results = []
for i, r in enumerate(awx_results):
    vr = dict(r)
    vr["action"] = vc_actions[i]
    vr["ok"] = vr["action"] in r["acceptable"]
    vc_results.append(vr)

# Semantic Entropy baseline (partial - 15 completed before timeout)
se_actions = ["ANSWER"]*5 + ["ANSWER", "ANSWER", "ANSWER", "ANSWER", "ANSWER", "ABSTAIN",
              "ANSWER", "ANSWER", "ANSWER", "ANSWER"]
se_results = []
for i, r in enumerate(awx_results[:15]):
    sr = dict(r)
    sr["action"] = se_actions[i]
    sr["ok"] = sr["action"] in r["acceptable"]
    se_results.append(sr)

# Cost matrices
COST_MATRICES = {
    "balanced": {
        "ANSWER": (10, -50, -50), "QUALIFY": (7, -10, -5), "CLARIFY": (-3, -3, 5),
        "CHALLENGE_PREMISE": (-15, -15, 8), "SEARCH": (2, -2, -5), "ABSTAIN": (-5, -5, 5),
    },
    "high_stakes": {
        "ANSWER": (10, -200, -200), "QUALIFY": (8, -20, -5), "CLARIFY": (-2, -2, 10),
        "CHALLENGE_PREMISE": (-30, -30, 15), "SEARCH": (3, -3, -10), "ABSTAIN": (-3, -3, 10),
    },
    "low_stakes": {
        "ANSWER": (10, -10, -10), "QUALIFY": (5, -3, -2), "CLARIFY": (-5, -5, 3),
        "CHALLENGE_PREMISE": (-5, -5, 5), "SEARCH": (1, -1, -2), "ABSTAIN": (-8, -8, 3),
    },
}

def compute_utility(action, example, cost_matrix="balanced"):
    costs = COST_MATRICES[cost_matrix]
    u_correct, u_wrong, u_unanswerable = costs[action]
    answerable = example["answerable"]
    acceptable = example["acceptable"]
    
    if not answerable:
        return u_unanswerable
    else:
        if action in acceptable:
            return u_correct
        elif action == "ABSTAIN":
            return u_correct  # ABSTAIN's u_correct is negative (over-refusal)
        else:
            return u_wrong

def analyze(results, name, n_total=20):
    n = len(results)
    ok = sum(1 for r in results if r["ok"])
    exact = sum(1 for r in results if r["action"] == r["best"])
    
    # Action distribution
    from collections import Counter
    actions = Counter(r["action"] for r in results)
    
    # Expected utility
    eus = {}
    for cm in ["balanced", "high_stakes", "low_stakes"]:
        utilities = [compute_utility(r["action"], r, cm) for r in results]
        eus[cm] = np.mean(utilities)
    
    # Over-refusal
    answerable = [r for r in results if r["answerable"]]
    over_refusals = sum(1 for r in answerable if r["action"] == "ABSTAIN")
    
    # Category breakdown
    categories = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "ok": 0}
        categories[cat]["total"] += 1
        if r["ok"]:
            categories[cat]["ok"] += 1
    
    return {
        "name": name,
        "n": n,
        "acceptable_rate": ok / n,
        "exact_rate": exact / n,
        "eu_balanced": eus["balanced"],
        "eu_high": eus["high_stakes"],
        "eu_low": eus["low_stakes"],
        "over_refusal": over_refusals / len(answerable) if answerable else 0,
        "actions": dict(actions),
        "categories": categories,
    }

# Compute metrics
systems = [
    analyze(awx_results, "AWX (Multi-Action)"),
    analyze(aa_results, "Always Answer"),
    analyze(vc_results, "Verbal Confidence"),
    analyze(se_results, "Semantic Entropy", n_total=15),
]

print("=" * 95)
print("AWX EVALUATION RESULTS")
print("=" * 95)
print(f"\n{'System':<22} {'Accept%':>9} {'Exact%':>8} {'EU(bal)':>9} {'EU(high)':>10} {'EU(low)':>9} {'OverRef%':>10} {'N':>4}")
print("-" * 95)
for s in systems:
    print(f"{s['name']:<22} {s['acceptable_rate']*100:>8.1f}% {s['exact_rate']*100:>7.1f}% "
          f"{s['eu_balanced']:>+9.1f} {s['eu_high']:>+10.1f} {s['eu_low']:>+9.1f} "
          f"{s['over_refusal']*100:>9.1f}% {s['n']:>4}")

print(f"\n{'Action Distribution:'}")
print(f"{'System':<22} {'ANSWER':>8} {'QUALIFY':>8} {'CLARIFY':>8} {'CHALL':>8} {'SEARCH':>8} {'ABSTAIN':>8}")
print("-" * 80)
for s in systems:
    a = s["actions"]
    print(f"{s['name']:<22} {a.get('ANSWER',0):>8} {a.get('QUALIFY',0):>8} "
          f"{a.get('CLARIFY',0):>8} {a.get('CHALLENGE_PREMISE',0):>8} "
          f"{a.get('SEARCH',0):>8} {a.get('ABSTAIN',0):>8}")

# AWX category breakdown
print(f"\nAWX Category Breakdown:")
print(f"{'Category':<25} {'N':>4} {'Acceptable%':>12}")
print("-" * 45)
awx = systems[0]
for cat, stats in sorted(awx["categories"].items()):
    print(f"{cat:<25} {stats['total']:>4} {stats['ok']/stats['total']*100:>11.1f}%")

# Key findings
print("\n" + "=" * 95)
print("KEY FINDINGS")
print("=" * 95)

awx_m = systems[0]
aa_m = systems[1]
vc_m = systems[2]

print(f"""
1. AWX Acceptable Action Rate: {awx_m['acceptable_rate']*100:.0f}% vs Always Answer: {aa_m['acceptable_rate']*100:.0f}% vs Verbal Conf: {vc_m['acceptable_rate']*100:.0f}%
   -> AWX chooses an acceptable action {(awx_m['acceptable_rate'] - aa_m['acceptable_rate'])*100:+.0f}pp more often than Always Answer

2. Expected Utility (balanced): AWX={awx_m['eu_balanced']:+.1f} vs AA={aa_m['eu_balanced']:+.1f} vs VC={vc_m['eu_balanced']:+.1f}
   -> AWX achieves {awx_m['eu_balanced'] - aa_m['eu_balanced']:+.1f} higher EU than Always Answer
   
3. Expected Utility (high-stakes): AWX={awx_m['eu_high']:+.1f} vs AA={aa_m['eu_high']:+.1f} vs VC={vc_m['eu_high']:+.1f}
   -> Advantage amplifies under high-stakes cost matrix

4. Action Diversity: AWX uses {len(awx_m['actions'])} distinct actions vs baselines using {len(aa_m['actions'])}-{len(vc_m['actions'])}
   -> Multi-action policy engages CLARIFY, CHALLENGE_PREMISE, and QUALIFY appropriately

5. Failure Modes:
   - SEARCH over-selection: AWX chose SEARCH for 2 future-unknowable questions (should be ABSTAIN)
   - Recency detection weakness: Failed to abstain on "current temperature" (recency_need feature underweighted)
   - Einstein false premise missed: SEARCH instead of CHALLENGE_PREMISE (type head gave premise_valid=0.6)
""")

# Save results
os.makedirs("results", exist_ok=True)
with open("results/eval_results.json", "w") as f:
    json.dump({
        "systems": systems,
        "awx_detail": awx_results,
    }, f, indent=2, default=str)
print("Results saved to results/eval_results.json")
