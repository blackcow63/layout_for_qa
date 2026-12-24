"""Header-recovery ladder: the two new baselines (rules, stc_multirow) next to the paper's methods.

Read-only on all existing result files. Run from anywhere:  py -3 ladder_compare.py
Prints a report and writes data/benchmark_all/_openpanel/pvldb/ladder_compare.json

panel  = open 5-judge panel mean (NOT FOUND = 1), the only score every method has today
human  = author rating (unanimous-panel pre-screen + hand rating; new runs rated 20.12 in _humaneval_pvldb)
CI     = 95% bootstrap resampling the 80 answer sheets (clusters); p = cluster sign-flip permutation test
         of the mean (10k); W = Wilcoxon on per-sheet means (tests the typical sheet, not the mean)
"""
import ast
import collections
import json
import os
import re

import numpy as np
from scipy import stats

ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
B = os.path.join(ROOT, "data", "benchmark_all")
PV = os.path.join(B, "_openpanel", "pvldb")
RNG = np.random.default_rng(20261221)
NBOOT = 10000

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
assert len(QIDS) == 480

M = {  # ladder order
    "BeautifulSoup": "beautifulsoup", "Unstructured": "unstructured", "SheetCompr+CoS": "sheetcompressor_cos",
    "STC": "stc", "STC+Docling": "stc_docling",
    "STC-multirow (new)": "stc_multirow",
    "Rules roles (new)": "rules",
    "MLP": "graph_row_compact_mlp_docling", "Dual": "graph_row_compact_dual_modality_gnn_docling",
    "GAT": "graph_row_compact_gat_docling",
    "Oracle": "graph_row_gold",
}
for name, key in M.items():
    assert len(D[key]) == 480, (name, len(D[key]))


def rank(m, q, field="answer_hit_rank"):
    try:
        return int(float(D[M[m]][q].get(field)))
    except (TypeError, ValueError):
        return 0


def hits(m, k, field="answer_hit_rank"):
    return np.array([int(0 < rank(m, q, field) <= k) for q in QIDS], float)


FILL = {}  # overlay of re-requested judge verdicts (rejudge_missing.py), never edits a details file
for name, key in M.items():
    p = os.path.join(PV, "panel_fill", key + ".json")
    FILL[key] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def per_model(m, q):
    v = D[M[m]][q].get("judge_verdict")
    v = (ast.literal_eval(v) if isinstance(v, str) else v) or {}
    pm = dict(v.get("per_model", {}))
    pm.update(FILL[M[m]].get(q, {}))
    return v, pm


def panel(m):
    out = []
    for q in QIDS:
        try:
            v, pm = per_model(m, q)
            if FILL[M[m]].get(q):
                out.append(float(np.mean(list(pm.values()))))
            else:
                out.append(float(v["score"]))
        except Exception:
            out.append(np.nan)
    return np.array(out)


def n_judges(m):
    return np.array([len(per_model(m, q)[1]) for q in QIDS])


def notfound(m):
    out = []
    for q in QIDS:
        a = str(D[M[m]][q].get("generated_answer") or "").strip()
        out.append(int(bool(re.match(r"^\W*not found", a, re.I)) or a == ""))
    return np.array(out)


def human(m):
    return np.array([H[M[m]].get(q, np.nan) for q in QIDS], float)


def sheet_boot(diff, mask=None):
    mask = np.ones(len(QIDS), bool) if mask is None else mask
    by = collections.defaultdict(list)
    for q, x, keep in zip(QIDS, diff, mask):
        if keep and not np.isnan(x):
            by[Q[q]["sheet_id"]].append(x)
    g = [np.array(v) for v in by.values()]
    s = np.array([a.sum() for a in g])
    c = np.array([len(a) for a in g])
    rng = np.random.default_rng(20261221)  # fixed per call: results do not depend on call order
    idx = rng.integers(0, len(g), size=(NBOOT, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    sm = np.array([a.mean() for a in g])
    p = stats.wilcoxon(sm[sm != 0]).pvalue if np.any(sm != 0) else 1.0
    # cluster sign-flip permutation test of the MEAN per-question difference (sheets keep their questions)
    flips = rng.choice([-1.0, 1.0], size=(NBOOT, len(g)))
    t_obs = abs(s.sum() / c.sum())
    p_perm = float((np.abs((flips * s).sum(1) / c.sum()) >= t_obs - 1e-12).mean())
    return dict(mean=float(s.sum() / c.sum()), lo=float(lo), hi=float(hi), p=p_perm, p_wilcoxon=float(p),
                sheets=len(g), n=int(c.sum()))


def fmt(b):
    return f"{b['mean']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}] p={b['p']:.2g} (W {b['p_wilcoxon']:.2g}; {b['sheets']} sh, {b['n']} q)"


# ---- export-artifact split: first non-empty row of the answer sheet holds pandas "Unnamed: k" headers
ART = re.compile(r"^Unnamed:\s*\d+$")


def grid(sid):
    for d in ("rag_eval_labeled", "rag_eval_cache"):
        p = os.path.join(B, d, sid + ".json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))


artifact_sheet = {}
for sid in sorted({Q[q]["sheet_id"] for q in QIDS}):
    cells = [c for c in grid(sid)["cells"] if str(c.get("value") or "").strip()]
    r0 = min(c["row"] for c in cells)
    artifact_sheet[sid] = any(ART.match(str(c["value"]).strip()) for c in cells if c["row"] == r0)
ART_MASK = np.array([artifact_sheet[Q[q]["sheet_id"]] for q in QIDS])
# answer sheets over the 3000-cell limit: GAT, Dual, MLP, Oracle and Rules index them as naive chunks
FB_SHEETS = set(json.load(open(os.path.join(PV, "rules_summary.json"), encoding="utf-8"))["fallback_sheets"]) & set(artifact_sheet)
FB_MASK = np.array([Q[q]["sheet_id"] in FB_SHEETS for q in QIDS])
# the 4 answer sheets whose chunks were inspected while the two rule baselines were written
DEV_SHEETS = {"00c2615e-a72e-432d-9c9e-f73dfbb808e0_Sheet1", "03c7e1d6-227e-4a1a-9290-999c206ba01c_Sheet1",
              "04dd20b8-4a1a-4e3e-81eb-115589bc2fd4_Sheet1", "02e4b555-05a6-40f8-a00e-8401a50136eb_2"}
assert DEV_SHEETS <= set(artifact_sheet)
DEV_MASK = np.array([Q[q]["sheet_id"] in DEV_SHEETS for q in QIDS])

R = {"methods": {}, "contrasts": {}, "by_structure": {}, "artifact": {}}
pr = print
pr(f"\nrule-development sheets: {len(DEV_SHEETS)}, questions {DEV_MASK.sum()}")
pr(f"\nanswer sheets over the 3000-cell limit: {len(FB_SHEETS)}, questions {FB_MASK.sum()}")
pr(f"\nexport-artifact sheets: {sum(artifact_sheet.values())}/80, questions {ART_MASK.sum()}/480")

pr("\n=== Ladder (480 q, R@k = chunk with answer cells in top-k, panel NOT FOUND = 1) ===")
pr(f"{'method':20s} {'R@1':>6s} {'R@5':>6s} {'srcR@5':>7s} {'answered':>8s} {'panel':>6s} {'panel|ans':>9s} {'human':>6s}")
for name in M:
    p, f, h = panel(name), notfound(name), human(name)
    row = dict(R1=hits(name, 1).mean(), R5=hits(name, 5).mean(), srcR5=hits(name, 5, "source_hit_rank").mean(),
               answered=1 - f.mean(), panel=float(np.nanmean(p)), panel_answered=float(np.nanmean(p[f == 0])),
               human=float(np.nanmean(h)) if np.isfinite(h).any() else None,
               panel_art=float(np.nanmean(p[ART_MASK])), panel_clean=float(np.nanmean(p[~ART_MASK])))
    nj = n_judges(name)
    row["answers_with_5_judges"] = int(((nj == 5) | (f == 1)).sum())
    R["methods"][name] = row
    hs = f"{row['human']:.2f}" if row["human"] is not None else "  -  "
    pr(f"{name:20s} {row['R1']:6.3f} {row['R5']:6.3f} {row['srcR5']:7.3f} {row['answered']:8.3f} "
       f"{row['panel']:6.2f} {row['panel_answered']:9.2f} {hs:>6s}   5 judges: {row['answers_with_5_judges']}/480")

pr("\n=== Paired contrasts on PANEL score (sheet-clustered) ===")
PAIRS = [("GAT", "STC"), ("STC-multirow (new)", "STC"), ("Rules roles (new)", "STC"),
         ("GAT", "STC-multirow (new)"), ("GAT", "Rules roles (new)"), ("Dual", "STC-multirow (new)"),
         ("Oracle", "STC-multirow (new)"), ("STC-multirow (new)", "Rules roles (new)")]
for a, b in PAIRS:
    d = panel(a) - panel(b)
    res = dict(all=sheet_boot(d), clean=sheet_boot(d, ~ART_MASK), artifact=sheet_boot(d, ART_MASK),
               under_limit=sheet_boot(d, ~FB_MASK), without_dev=sheet_boot(d, ~DEV_MASK))
    dr = hits(a, 5) - hits(b, 5)
    res["R5"] = sheet_boot(dr)
    dn = (1 - notfound(a)) - (1 - notfound(b))
    res["answered"] = sheet_boot(dn)
    R["contrasts"][f"{a} - {b}"] = res
    pr(f"{a} - {b}")
    pr(f"   panel all     {fmt(res['all'])}")
    pr(f"   panel clean   {fmt(res['clean'])}")
    pr(f"   panel artifact{fmt(res['artifact'])}")
    pr(f"   panel <=3000 cells {fmt(res['under_limit'])}")
    pr(f"   panel w/o 4 dev sheets {fmt(res['without_dev'])}")
    pr(f"   R@5           {fmt(res['R5'])}")
    pr(f"   answered      {fmt(res['answered'])}")

pr("\n=== Panel by sheet structure (categories overlap) ===")
STRUCT = [("Nested headers", "nested_header"), ("Matrix / cross-tab", "matrix"), ("Multi-table", "multi_table"),
          ("Simple", "simple")]
names = ["STC", "STC-multirow (new)", "Rules roles (new)", "GAT", "Dual", "Oracle"]
pr(f"{'structure':20s} {'n':>4s} " + " ".join(f"{n[:12]:>12s}" for n in names))
for lab, key in STRUCT + [("untagged", None)]:
    if key is None:
        mask = np.array([not any((Q[q].get("structure") or {}).get(k) for _, k in STRUCT) for q in QIDS])
    else:
        mask = np.array([bool((Q[q].get("structure") or {}).get(key)) for q in QIDS])
    row = {n: float(np.nanmean(panel(n)[mask])) for n in names}
    row["n"] = int(mask.sum())
    row["GAT-multirow"] = sheet_boot(panel("GAT") - panel("STC-multirow (new)"), mask)
    R["by_structure"][lab] = row
    pr(f"{lab:20s} {mask.sum():4d} " + " ".join(f"{row[n]:12.2f}" for n in names)
       + f"   GAT-multirow {fmt(row['GAT-multirow'])}")

pr("\n=== Panel on export-artifact vs clean sheets ===")
for name in names:
    pr(f"{name:20s} artifact {R['methods'][name]['panel_art']:.2f}   clean {R['methods'][name]['panel_clean']:.2f}")

for tag in ["rules", "stc_multirow", "stc_retrieval"]:
    p = os.path.join(PV, tag + "_summary.json")
    if os.path.exists(p):
        s = json.load(open(p, encoding="utf-8"))
        R.setdefault("summaries", {})[tag] = {k: v for k, v in s.items() if k != "fallback_sheets"}
        R["summaries"][tag]["n_fallback"] = len(s.get("fallback_sheets", []))
        fb = set(s.get("fallback_sheets", []))
        R["summaries"][tag]["fallback_answer_sheets"] = sorted(fb & set(artifact_sheet))
pr("\nfallback answer sheets (rules):", R["summaries"]["rules"]["fallback_answer_sheets"])


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(jsonable(R), open(os.path.join(PV, "ladder_compare.json"), "w", encoding="utf-8"), indent=1)
