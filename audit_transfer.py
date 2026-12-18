"""Recompute classification metrics without training. Run: python audit_transfer.py"""
import json
from pathlib import Path


def audit(data):
    labels = data["classes"]
    n = len(labels)
    if n != 12 or len(set(labels)) != n:
        raise ValueError("Expected twelve distinct color/piece labels")
    reference = None
    for model, record in data["models"].items():
        matrix = record["confusion"]
        if len(matrix) != n or any(len(row) != n for row in matrix):
            raise ValueError(f"{model}: invalid confusion matrix shape")
        if any(type(x) is not int or x < 0 for row in matrix for x in row):
            raise ValueError(f"{model}: invalid count")
        actual = list(map(sum, matrix))
        predicted = list(map(sum, zip(*matrix)))
        if sum(actual) != data["test"] or not all(actual):
            raise ValueError(f"{model}: missing class or incorrect test count")
        if reference is not None and actual != reference:
            raise ValueError(f"{model}: different class supports")
        reference = actual
        hits = [row[i] for i, row in enumerate(matrix)]
        f1 = [2 * hits[i] / (actual[i] + predicted[i]) for i in range(n)]
        macro = sum(f1) / n
        if sum(hits) != record["correct"] or abs(macro - record["macro_f1"]) > 0.000051:
            raise ValueError(f"{model}: saved metrics disagree with counts")
        print(f"\n{model}: {sum(hits)}/{sum(actual)} ({sum(hits)/sum(actual):.2%}), macro F1 {macro:.4f}")
        print("| Class | Correct / actual | Predicted | Recall | F1 |")
        print("|---|---:|---:|---:|---:|")
        for i, label in enumerate(labels):
            print(f"| {label} | {hits[i]}/{actual[i]} | {predicted[i]} | "
                  f"{hits[i]/actual[i]:.1%} | {f1[i]:.3f} |")


if __name__ == "__main__":
    audit(json.loads(Path(__file__).with_name("transfer_results.json").read_text()))
