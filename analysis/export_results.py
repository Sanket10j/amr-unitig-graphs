"""Export the eight archived runs as a transparent, machine-readable table."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("n", "correct", "tn", "fp", "fn", "tp", "accuracy", "balanced_accuracy",
           "precision", "recall", "specificity", "f1", "mcc", "auroc", "auprc", "brier")


def rows():
    data = json.loads((ROOT / "analysis/aggregate_results.json").read_text(encoding="utf8"))
    for key, run in data["runs"].items():
        row = dict(run=key, cohort="E. coli" if key.startswith("ec_") else "Salmonella",
                   model=run["name"], split=run["split"], pilot=key in ("ec_w", "ec_p"))
        for field in METRICS:
            val = run["metrics"][field]
            row["average_precision" if field == "auprc" else field] = (
                round(val, 8) if isinstance(val, float) else val
            )
        for field in ("auroc", "auprc"):
            name = "average_precision" if field == "auprc" else field
            low, high = run["intervals"][field]
            row[name + "_low95"] = round(low, 8)
            row[name + "_high95"] = round(high, 8)
        yield row


if __name__ == "__main__":
    path = ROOT / "results/performance.csv"
    path.parent.mkdir(exist_ok=True)
    records = list(rows())
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
