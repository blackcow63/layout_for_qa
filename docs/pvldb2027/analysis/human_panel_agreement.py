"""Human rating vs rounded panel rating over all answers of the 11 pipelines (9 of Table 1 + MLP + Dual).

Read-only on the data. Loading mirrors ladder_compare.py (same files, same panel_fill overlay).
Reports: all answers, real answers (no NOT FOUND), answers on which the five judges did NOT all give a 1 or
all give a 5, and how often the human rating differs from a unanimous 1 or 5.
  py -3 human_panel_agreement.py  -> data/benchmark_all/_openpanel/pvldb/human_panel_agreement.json
QWK CIs: 95% bootstrap over the 80 answer sheets, seed fixed.
"""
import ast
import collections
import json
import os
import re

import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
B = os.path.join(ROOT, "data", "benchmark_all")
PV = os.path.join(B, "_openpanel", "pvldb")

H = collections.defaultdict(dict)
D = collections.defaultdict(dict)
for d in ["_humaneval", "_humaneval_fullcorpus", "_humaneval_oracle", "_humaneval_pvldb"]:
    for v in json.load(open(os.path.join(B, d, "rag_eval_human_judgments.json"), encoding="utf-8"))["ratings"].values():
        H[v["detail_key"].split("/")[0]][v["query_id"]] = v["score"]
    for k, rows in json.load(open(os.path.join(B, d, "rag_eval_details.json"), encoding="utf-8")).items():
        for r in rows:
            D[k.split("/")[0]][r["query_id"]] = r
for tag in ["rules", "stc_multirow"]:
    for k, rows in json.load(open(os.path.join(PV, tag + "_details.json"), encoding="utf-8")).items():
        for r in rows:
            D[k.split("/")[0]][r["query_id"]] = r

Q = {q["id"]: q for q in json.load(open(os.path.join(B, "_humaneval_fullcorpus", "rag_eval_dataset.json"),
                                       encoding="utf-8"))["queries"]}
QIDS = sorted(Q)

M = {"BeautifulSoup": "beautifulsoup", "Unstructured": "unstructured", "SheetCompr+CoS": "sheetcompressor_cos",
     "STC": "stc", "STC+Docling": "stc_docling", "MultiRow": "stc_multirow", "RuleRoles": "rules",
     "MLP": "graph_row_compact_mlp_docling", "Dual": "graph_row_compact_dual_modality_gnn_docling",
     "GAT": "graph_row_compact_gat_docling", "Oracle": "graph_row_gold"}

FILL = {}
for key in M.values():
    p = os.path.join(PV, "panel_fill", key + ".json")
    FILL[key] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def verdict(key, q):
    v = D[key][q].get("judge_verdict")
    v = (ast.literal_eval(v) if isinstance(v, str) else v) or {}
    pm = dict(v.get("per_model", {}))
    pm.update(FILL[key].get(q, {}))
    pm = {j: float(s) for j, s in pm.items() if s is not None}
    score = float(np.mean(list(pm.values()))) if FILL[key].get(q) else v.get("score")
    return (float(score) if score is not None else np.nan), pm


def notfound(key, q):
    a = str(D[key][q].get("generated_answer") or "").strip()
    return bool(re.match(r"^\W*not found", a, re.I)) or a == ""


rows = []  # (pipeline, sheet, human, panel_mean, unanimous_extreme or None, notfound)
for name, key in M.items():
    for q in QIDS:
        h = H[key].get(q)
        if h is None:
            continue
        s, pm = verdict(key, q)
        if np.isnan(s):
            continue
        vals = list(pm.values())
        ue = vals[0] if (len(vals) == 5 and len(set(vals)) == 1 and vals[0] in (1.0, 5.0)) else None
        rows.append((name, Q[q]["sheet_id"], int(h), s, ue, notfound(key, q)))


def rnd(x):
    return np.floor(np.asarray(x) + 0.5).astype(int).clip(1, 5)


def agree(sub):
    h = np.array([r[2] for r in sub])
    p = rnd([r[3] for r in sub])
    return dict(n=len(sub), exact=float((h == p).mean()), within1=float((abs(h - p) <= 1).mean()),
                qwk=float(cohen_kappa_score(h, p, weights="quadratic", labels=[1, 2, 3, 4, 5])),
                kappa=float(cohen_kappa_score(h, p, labels=[1, 2, 3, 4, 5])),
                human_minus_panel=float(np.mean(h - np.array([r[3] for r in sub]))))


def boot_qwk(sub, nb=2000, seed=20261223):
    by = collections.defaultdict(list)
    for r in sub:
        by[r[1]].append(r)
    g = list(by.values())
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nb):
        pick = [r for i in rng.integers(0, len(g), len(g)) for r in g[i]]
        h = np.array([r[2] for r in pick])
        p = rnd([r[3] for r in pick])
        out.append(cohen_kappa_score(h, p, weights="quadratic", labels=[1, 2, 3, 4, 5]))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


res = {"pooled_all": agree(rows)}
res["pooled_all"]["qwk_ci"] = boot_qwk(rows)
real = [r for r in rows if not r[5]]
res["pooled_real_answers"] = agree(real)
res["pooled_real_answers"]["qwk_ci"] = boot_qwk(real)
res["per_pipeline_all"] = {m: agree([r for r in rows if r[0] == m]) for m in M}

# unanimous-extreme answers: how often the human rating differs from the panel's unanimous value
ue = [r for r in rows if r[4] is not None]
res["unanimous_extreme"] = {
    "n": len(ue),
    "human_equal": sum(r[2] == r[4] for r in ue),
    "human_differs": sum(r[2] != r[4] for r in ue),
    "by_value": {str(int(v)): dict(n=sum(r[4] == v for r in ue),
                                   differs=sum(r[4] == v and r[2] != v for r in ue),
                                   differs_real_answers=sum(r[4] == v and r[2] != v and not r[5] for r in ue),
                                   n_real_answers=sum(r[4] == v and not r[5] for r in ue))
                   for v in (1.0, 5.0)},
    "per_pipeline": {m: dict(n=sum(r[0] == m for r in ue), differs=sum(r[0] == m and r[2] != r[4] for r in ue))
                     for m in M},
}
rest = [r for r in rows if r[4] is None]
res["not_unanimous_extreme"] = agree(rest)
res["not_unanimous_extreme"]["qwk_ci"] = boot_qwk(rest)

out = os.path.join(PV, "human_panel_agreement.json")
json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1))
