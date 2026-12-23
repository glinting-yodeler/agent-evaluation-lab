"""Compute INVALID-positive audit metrics from a human-completed CSV."""
import csv
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "outputs/judge_audit_sheet.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
if len(rows) < 30 or sum(r["judge_verdict"] == "INVALID" for r in rows) < 10:
    raise ValueError("audit requires >=30 rows and >=10 judge-INVALID rows")
if any(r["human_label"] not in {"VALID", "INVALID"} for r in rows):
    raise ValueError("every human_label must be VALID or INVALID")
matrix = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
for row in rows:
    human_invalid = row["human_label"] == "INVALID"
    judge_invalid = row["judge_verdict"] == "INVALID"
    key = "TP" if human_invalid and judge_invalid else "FP" if judge_invalid else "FN" if human_invalid else "TN"
    matrix[key] += 1
precision = matrix["TP"] / (matrix["TP"] + matrix["FP"]) if matrix["TP"] + matrix["FP"] else None
recall = matrix["TP"] / (matrix["TP"] + matrix["FN"]) if matrix["TP"] + matrix["FN"] else None
print(json.dumps({"rows": len(rows), **matrix, "precision_invalid": precision, "recall_invalid": recall}, indent=2))
