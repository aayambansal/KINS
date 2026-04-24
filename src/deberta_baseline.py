"""DeBERTa encoder baselines - run after sentencepiece/tiktoken installed."""
import json, os, numpy as np, torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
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
train_queries = [ex["query"] for ex in train_data]
test_queries = [ex["query"] for ex in test_data]

from transformers import AutoModel, AutoTokenizer
import gc

MODELS = [
    ("microsoft/deberta-v3-base", "DeBERTa-v3-base"),
    ("microsoft/deberta-v3-large", "DeBERTa-v3-large"),
]

results = {}
for model_name, short_name in MODELS:
    print(f"\n{short_name} ({model_name})")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name, dtype=torch.float32, device_map="cuda")
        model.eval()

        def get_embs(queries, label):
            embs = []
            for i, q in enumerate(queries):
                inputs = tokenizer(q, return_tensors="pt", truncation=True,
                                   max_length=256, padding=True).to("cuda")
                with torch.no_grad():
                    out = model(**inputs)
                emb = out.last_hidden_state.mean(dim=1).float().cpu().numpy()[0]
                embs.append(emb)
                if (i+1) % 100 == 0:
                    print(f"  {label} [{i+1}/{len(queries)}]", flush=True)
            return np.array(embs)

        train_emb = get_embs(train_queries, "train")
        test_emb = get_embs(test_queries, "test")
        del model, tokenizer; gc.collect(); torch.cuda.empty_cache()

        # Nested CV
        scaler = StandardScaler()
        tr = scaler.fit_transform(train_emb)
        te = scaler.transform(test_emb)

        param_grid = {"C": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]}
        grid = GridSearchCV(
            LogisticRegression(max_iter=3000, random_state=42),
            param_grid, cv=StratifiedKFold(5, shuffle=True, random_state=42),
            scoring='accuracy', n_jobs=-1
        )
        grid.fit(tr, train_y)
        best_C = grid.best_params_["C"]
        inner_cv = grid.best_score_

        final = LogisticRegression(max_iter=3000, C=best_C, random_state=42)
        final.fit(tr, train_y)
        preds = [ACTIONS[p] for p in final.predict(te)]

        exact = sum(preds[i]==test_data[i]["gold_action"] for i in range(len(test_data))) / len(test_data)
        eu = np.mean([utility(preds[i], test_data[i]) for i in range(len(test_data))])
        hard = [preds[i]==test_data[i]["gold_action"] for i in range(len(test_data)) if test_data[i].get("difficulty")=="hard"]

        # Outer CV
        outer_cv = cross_val_score(
            LogisticRegression(max_iter=3000, C=best_C, random_state=42),
            tr, train_y, cv=StratifiedKFold(5, shuffle=True, random_state=42)
        )

        results[short_name] = {
            "exact": exact, "eu": float(eu), "hard": float(np.mean(hard)),
            "inner_cv": float(inner_cv), "outer_cv": float(outer_cv.mean()),
            "outer_cv_std": float(outer_cv.std()), "best_C": best_C,
            "dim": train_emb.shape[1]
        }
        print(f"  Exact={exact:.1%}, EU={eu:+.1f}, Hard={np.mean(hard):.1%}")
        print(f"  Inner CV={inner_cv:.1%}, Outer CV={outer_cv.mean():.1%}+/-{outer_cv.std():.1%}")
        print(f"  Best C={best_C}, dim={train_emb.shape[1]}")

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        results[short_name] = {"error": str(e)}
        gc.collect(); torch.cuda.empty_cache()

with open(os.path.expanduser("~/deberta_results.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nSaved to ~/deberta_results.json")
