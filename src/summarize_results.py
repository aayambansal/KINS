import json

with open("/home/ubuntu/mega_results_partial.json") as f:
    r = json.load(f)

print("=== HIDDEN-STATE PROBES (sorted by exact match) ===")
models = [(k,v) for k,v in r.items() if isinstance(v,dict) and "params_B" in v]
models.sort(key=lambda x: -x[1]["exact"])
for k,v in models:
    nc = v["nested_cv"]
    pca10 = v.get("pca_results",{}).get("10",0)
    p10 = pca10*100 if isinstance(pca10,(int,float)) else 0
    ex = v["exact"]*100
    eu = v["eu"]
    hd = v["hard"]*100
    cv = nc["outer_cv_mean"]*100
    bc = nc["best_C"]
    pb = v["params_B"]
    fm = v["family"]
    pool = v.get("pooling_ablation",{})
    best_pool = max(pool.items(), key=lambda x: x[1])[0] if pool else "?"
    best_pool_val = max(pool.values())*100 if pool else 0
    print(f"  {k:20s}  {ex:5.1f}%  EU={eu:+5.1f}  Hard={hd:5.1f}%  CV={cv:5.1f}%  C={bc}  PCA10={p10:5.1f}%  {pb:.2f}B  {fm}  BestPool={best_pool}({best_pool_val:.0f}%)")

print()
print("=== ENCODER BASELINES ===")
for k,v in sorted(r.items()):
    if isinstance(v,dict) and v.get("type")=="encoder_baseline":
        ex = v["exact"]*100
        eu = v["eu"]
        hd = v["hard"]*100
        nc = v.get("nested_cv",{})
        cv = nc.get("outer_cv_mean",0)*100
        bc = nc.get("best_C","?")
        print(f"  {k:25s}  {ex:5.1f}%  EU={eu:+5.1f}  Hard={hd:5.1f}%  CV={cv:5.1f}%  C={bc}")

print()
print("=== TEXT/OTHER BASELINES ===")
for k in ["tfidf","majority_class","always_answer","always_abstain","uniform_random"]:
    if k in r:
        v = r[k]
        ex = v.get("exact",0)*100
        eu = v.get("eu",0)
        print(f"  {k:25s}  {ex:5.1f}%  EU={eu:+5.1f}")

print()
print("=== LEARNING CURVES ===")
for k in sorted(r.keys()):
    if not k.startswith("learning_curve_"):
        continue
    model = k.replace("learning_curve_","")
    lc = r[k]
    pts = sorted(lc.items(), key=lambda x: int(x[0]))
    print(f"  {model}:")
    for n, v in pts:
        print(f"    n={int(n):4d}: {v['mean']*100:5.1f}% +/- {v['std']*100:4.1f}%")

print()
print("=== CROSS-ARCHITECTURE TRANSFER ===")
if "cross_transfer" in r:
    for k, v in r["cross_transfer"].items():
        print(f"  {k}: {v['exact']*100:.1f}%")

# Count unique model families
families = set()
for k,v in r.items():
    if isinstance(v,dict) and "family" in v:
        families.add(v["family"])
print(f"\nTotal architectures: {len(families)} ({', '.join(sorted(families))})")
print(f"Total models probed: {len(models)}")
