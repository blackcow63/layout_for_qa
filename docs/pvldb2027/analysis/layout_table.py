import os
"""Reproduce the layout table using saved top-five retrieval outcomes and panel ratings."""
import csv
import json
from pathlib import Path
from statistics import mean

base = Path(os.getenv("EXCEL_CHUNKER_ROOT", Path(__file__).resolve().parents[3])) / "data" / "benchmark_all"
runs = base / "_openpanel" / "pvldb"
queries = {q["id"]: q for q in json.loads((base / "rag_eval_dataset.json").read_text(encoding="utf8"))["queries"]}
hits = json.loads((runs / "provenance.json").read_text(encoding="utf8"))["per_question_k5"]
with (runs / "ratings_long.csv").open(encoding="utf8", newline="") as stream:
    scores = {(r["pipeline"], r["query_id"]): float(r["panel_mean"]) for r in csv.DictReader(stream)}

tags = {"Simple": "simple", "Matrix": "matrix", "Multi-table": "multi_table", "Nested headers": "nested_header"}
methods = ["STC", "STC-multirow", "Rules roles", "GAT", "Oracle"]
assert len(hits["STC"]) == 480
for label in [*tags, "Untagged", "All"]:
    ids = []
    for q in hits["STC"]:
        layout = queries[q].get("structure") or {}
        selected = {name for name, tag in tags.items() if layout.get(tag)}
        if label == "All" or label in selected or (label == "Untagged" and not selected):
            ids.append(q)
    row = [label, str(len({queries[q]["sheet_id"] for q in ids})), str(len(ids))]
    for method in methods:
        recall = mean(hits[method][q] == "cell present" for q in ids)
        rating = mean(scores[method, q] for q in ids)
        row.extend([f"{recall:.3f}", f"{rating:.2f}"])
    print(" & ".join(row), r"\\")
