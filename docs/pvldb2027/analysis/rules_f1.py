"""Canonical pooled 13-class macro-F1 (level2) on the 80 answer sheets, against their gold roles.

Methods: rule roles (naive_baseline.predict_sheet_rules) and the deployed GAT checkpoint
(gat_seed42_fold3, the one behind every GAT number in the paper).
Same pooling as scripts/analyze_per_class.py: per-sheet level2 confusion matrices are summed,
per-class F1 over classes with gold support, macro over those classes.

Run from excel_chunker/:  py -3 docs/pvldb2027/analysis/rules_f1.py [rules|gat|both]
Writes data/benchmark_all/_openpanel/pvldb/role_f1_answer_sheets.json
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

sys.path.insert(0, os.path.join(C.ROOT, "scripts"))
from analyze_per_class import pooled_matrix, per_class_from_matrix  # noqa: E402
from role_eval import level2_sheet as evaluate_sheet  # noqa: E402  (level 2 only, same alignment)
from label_utils import CELL_LABELS  # noqa: E402
from naive_baseline import predict_sheet_rules  # noqa: E402

which = sys.argv[1] if len(sys.argv) > 1 else "both"
out_path = os.path.join(C.OUT, "role_f1_answer_sheets.json")
res = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}


def score(pred_fn, name):
    per_sheet, n_none = [], 0
    for sid in C.ANSWER_SHEETS:
        g = json.load(open(os.path.join(C.B, "rag_eval_labeled", sid + ".json"), encoding="utf-8"))
        preds = pred_fn(g)
        if not preds:
            n_none += 1
            continue
        r = evaluate_sheet(g, preds)
        if r:
            r["sheet_id"] = sid
            per_sheet.append(r)
    G, labels = pooled_matrix(per_sheet, "level2", list(CELL_LABELS))
    pc = per_class_from_matrix(G, labels)
    sup = {k: v for k, v in pc.items() if v["support"] > 0}
    macro = sum(v["f1"] for v in sup.values()) / len(sup)
    res[name] = {"pooled_macro_f1_level2": round(macro, 4), "n_sheets": len(per_sheet),
                 "n_no_prediction": n_none, "per_class": pc}
    print(f"{name}: pooled 13-class macro-F1 on {len(per_sheet)} answer sheets = {macro:.3f}")
    for k, v in sorted(sup.items(), key=lambda kv: -kv[1]["support"]):
        print(f"   {k:14s} F1 {v['f1']:.3f}  support {v['support']}")


if which in ("rules", "both"):
    score(predict_sheet_rules, "rules")
if which in ("gat", "both"):
    from predict import load_model_from_path, predict_sheet
    model = load_model_from_path(Path(C.ROOT) / "data" / "experiments" / "gat_seed42_fold3" / "best_model.pt")
    assert model, "GAT checkpoint did not load"
    score(lambda g: predict_sheet(g, model_override=model), "gat_seed42_fold3")

json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1)
print("wrote", out_path)
