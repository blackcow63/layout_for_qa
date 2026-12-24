"""Rule roles on the role-model training pool, on the canonical scale of the learned checkpoints.

Canonical metric (scripts/analyze_per_class.py): per run (arch, seed, fold), level2 (13-class) confusion
matrices of the fold's test sheets are pooled, per-class F1 over classes with gold support, macro over those.
Rules need no training, so for every GAT run (3 seeds x 5 folds) the rules are scored on exactly that run's
test sheets. Every architecture is re-scored from its results.json on the SAME sheets the rules could be run
on (labels downloaded from Drive: 374 of 379 pool sheets), so the two columns are directly comparable.

Run from excel_chunker/: py -3 docs/pvldb2027/analysis/rules_f1_pool.py
Writes data/benchmark_all/_openpanel/pvldb/role_f1_pool.json
"""
import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from analyze_per_class import pooled_matrix, per_class_from_matrix  # noqa: E402
from role_eval import level2_sheet as evaluate_sheet  # noqa: E402  (level 2 only, same alignment)
from label_utils import CELL_LABELS  # noqa: E402
from naive_baseline import predict_sheet_rules  # noqa: E402

LABELS = list(CELL_LABELS)
NAME_RE = re.compile(r"^(.+)_seed(\d+)_fold(\d+)$")
OUT = os.path.join(ROOT, "data", "benchmark_all", "_openpanel", "pvldb", "role_f1_pool.json")


def macro(per_sheet):
    G, labs = pooled_matrix(per_sheet, "level2", LABELS)
    if G is None:
        return None, None
    pc = per_class_from_matrix(G, labs)
    sup = {k: v for k, v in pc.items() if v["support"] > 0}
    return sum(v["f1"] for v in sup.values()) / len(sup), pc


# ---- locate downloaded label files (names were sanitised on download) ----
files = {os.path.basename(p)[:-5]: p for p in glob.glob(os.path.join(ROOT, "data", "labeled", "*.json"))}
norm = lambda s: re.sub(r"[^0-9a-z]", "", s.lower())  # noqa: E731
by_norm = {}
for k, p in files.items():
    by_norm.setdefault(norm(k), p)

runs = []
for p in sorted(glob.glob(os.path.join(ROOT, "_gcs_training_download", "*_seed*_fold*", "results.json"))):  # canonical root, data/experiments has stale runs
    m = NAME_RE.match(os.path.basename(os.path.dirname(p)))
    if not m:
        continue
    d = json.load(open(p, encoding="utf-8"))
    runs.append({"arch": m.group(1), "seed": int(m.group(2)), "fold": int(m.group(3)), "per_sheet": d.get("per_sheet") or []})

pool = {}
for r in runs:
    if r["arch"] == "gat":
        for s in r["per_sheet"]:
            pool[s["sheet_id"]] = files.get(s["sheet_id"]) or by_norm.get(norm(s["sheet_id"]))
avail = {k for k, v in pool.items() if v}
print(f"pool {len(pool)} sheets, labels available for {len(avail)}")

# ---- rules once per sheet ----
rule_sheet = {}
for i, sid in enumerate(sorted(avail)):
    g = json.load(open(pool[sid], encoding="utf-8"))
    try:
        preds = predict_sheet_rules(g)
    except Exception as e:  # noqa: BLE001
        print(f"  rules failed on {sid}: {e}")
        preds = None
    if preds:
        r = evaluate_sheet(g, preds)
        if r:
            r["sheet_id"] = sid
            rule_sheet[sid] = r
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(avail)}")
print(f"rules scored on {len(rule_sheet)} sheets")

# ---- per run: rules vs the run's own model, on the same sheets ----
res = {"n_pool": len(pool), "n_available": len(avail), "n_rules_scored": len(rule_sheet), "runs": [], "summary": {}}
by_arch = defaultdict(list)
rules_runs = []
for r in runs:
    same = [s for s in r["per_sheet"] if s["sheet_id"] in rule_sheet]
    if not same:
        continue
    m_model, _ = macro(same)
    m_full, _ = macro(r["per_sheet"])
    if m_model is None:
        continue
    by_arch[r["arch"]].append({"seed": r["seed"], "fold": r["fold"], "model": m_model, "model_full_fold": m_full})
    if r["arch"] == "gat":
        m_rules, _ = macro([rule_sheet[s["sheet_id"]] for s in same])
        rules_runs.append({"seed": r["seed"], "fold": r["fold"], "rules": m_rules, "n_sheets": len(same)})

for arch, lst in sorted(by_arch.items()):
    v = [x["model"] for x in lst]
    res["summary"][arch] = {"n_runs": len(v), "mean": statistics.mean(v), "sd": statistics.pstdev(v) if len(v) > 1 else 0.0,
                            "mean_full_fold": statistics.mean(x["model_full_fold"] for x in lst)}
v = [x["rules"] for x in rules_runs]
res["summary"]["rules"] = {"n_runs": len(v), "mean": statistics.mean(v), "sd": statistics.pstdev(v)}
m_all, pc_all = macro(list(rule_sheet.values()))
res["rules_pooled_all_sheets"] = {"macro": m_all, "per_class": pc_all}
res["rules_runs"] = rules_runs
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)

print("\npooled 13-class macro-F1, mean over runs, on the sheets rules could be scored on")
for arch, s in sorted(res["summary"].items(), key=lambda kv: -kv[1]["mean"]):
    extra = f"  (full fold {s['mean_full_fold']:.3f})" if "mean_full_fold" in s else ""
    print(f"  {arch:28s} {s['mean']:.3f} +- {s['sd']:.3f}  n={s['n_runs']}{extra}")
print(f"  rules pooled over all {len(rule_sheet)} sheets: {m_all:.3f}")
for k, v in sorted(pc_all.items(), key=lambda kv: -kv[1]["support"]):
    if v["support"]:
        print(f"     {k:14s} F1 {v['f1']:.3f}  support {v['support']}")
print("wrote", OUT)
