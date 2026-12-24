"""Reconcile counts and tabulated metrics. Requires only Python 3.11+."""
from pathlib import Path
from math import isclose, sqrt, comb
import json

data = json.loads(Path(__file__).with_name("aggregate_results.json").read_text(encoding="utf8"))
runs = data["runs"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_scores(name, m):
    tn, fp, fn, tp = (m[k] for k in ("tn", "fp", "fn", "tp"))
    n = tn + fp + fn + tp
    pos = tp + fn
    neg = tn + fp
    mcc_denom = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    expected = {
        "n": n, "positive": pos, "negative": neg, "correct": tn + tp,
        "accuracy": (tn + tp) / n,
        "balanced_accuracy": (tp / pos + tn / neg) / 2,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / pos, "specificity": tn / neg,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "mcc": (tp * tn - fp * fn) / mcc_denom if mcc_denom else None,
    }
    for field, value in expected.items():
        actual = m[field]
        ok = actual is None if value is None else isclose(actual, value, abs_tol=1e-8)
        check(ok, f"{name} {field} expected {value}, obtained {actual}")


for key, run in runs.items():
    check(run["split"] == ("val" if key == "sa_xg" else "test"), key + " split")
    metrics = run["metrics"]
    check_scores(key, metrics)
    for seed, scores in run["seed_metrics"].items():
        check_scores(key + "/" + seed, scores)
    for field in ("n", "negative", "positive"):
        counts = run["counts"]
        check(counts["all"][field] == sum(counts[k][field] for k in ("train", "val", "test")), key + " counts")
        check(counts[run["split"]][field] == metrics[field], key + " scored partition")
    print(f'{key:6} {run["split"]:4}  {metrics["correct"]}/{metrics["n"]}  {metrics["accuracy"]:.2%}')

p = data["paired"]
a, b = p["left_only"], p["right_only"]
n = a + b
check(n == p["discordant"], "Discordant count")
check(p["both_correct"] + n + p["both_wrong"] == runs["ec_j"]["metrics"]["n"], "Matched n")
for k, x in [("ec_j", a), ("ec_m", b)]:
    check(p["both_correct"] + x == runs[k]["metrics"]["correct"], k + " paired correctness")
prob = min(1, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2**n)
check(isclose(prob, p["mcnemar_exact"]), "Conditional reference")
s = data["overlap"]["sa_s"]
test = runs["sa_s"]["metrics"]
check(s["exact_train_match_n"] + s["no_exact_train_match_n"] == test["n"], "Profile groups")
check(s["exact_train_match_correct"] + s["no_exact_train_match_correct"] == test["correct"], "Profile accuracy")
print(f'Matched discordances: {a} versus {b}. Two-sided conditional reference = {prob:.4f}.')
print('All aggregate consistency checks passed. Score-based quantities require original predictions for independent recalculation.')
