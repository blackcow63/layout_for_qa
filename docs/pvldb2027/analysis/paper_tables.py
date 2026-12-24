"""Numbers for the contrast table of the PVLDB paper (Table 3), from one place.

Every contrast on the judge panel (5 judges for every answer, gaps filled, see rejudge_missing.py), and on the
human rating where both pipelines have one. Robustness subsets: without the 4 sheets used while writing the rules,
sheets with at most 3000 cells, sheets without an export artifact in the first row. Holm over the 7 main contrasts
is computed twice, on the panel p-values and on the human p-values (the human rating of the two new pipelines was
completed on 20.12, _humaneval_pvldb).
Reuses the definitions of ladder_compare.py (first 163 lines, nothing written by them).
Output: data/benchmark_all/_openpanel/pvldb/paper_tables.json
"""
import json, os
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ladder_compare.py"), encoding="utf-8").read().split("\n")
exec("\n".join(src[:163]))

_rel = os.path.join(B, "_humaneval_relationship")
for v in json.load(open(os.path.join(_rel, "rag_eval_human_judgments.json"), encoding="utf-8"))["ratings"].values():
    H[v["detail_key"].split("/")[0]].setdefault(v["query_id"], v["score"])
for k, rows in json.load(open(os.path.join(_rel, "rag_eval_details.json"), encoding="utf-8")).items():
    for r in rows:
        D[k.split("/")[0]].setdefault(r["query_id"], r)

CK = [r["key"] for r in json.load(open(os.path.join(PV, "wp4.json"), encoding="utf-8"))["B_checkpoints"]["rows"]]
for k in CK:
    assert len(D[k]) == 480, k


def panel_key(key):
    """panel score per question for a details key (with the panel_fill overlay)."""
    fp = os.path.join(PV, "panel_fill", key + ".json")
    F = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else {}
    out = []
    for q in QIDS:
        v = D[key][q].get("judge_verdict")
        v = (ast.literal_eval(v) if isinstance(v, str) else v) or {}
        if F.get(q):
            pm = dict(v.get("per_model", {})); pm.update(F[q]); out.append(float(np.mean(list(pm.values()))))
        else:
            out.append(float(v.get("score", np.nan)))
    return np.array(out)


def human_key(key):
    return np.array([H[key].get(q, np.nan) for q in QIDS], float)


P = {n: panel(n) for n in M}
HU = {n: human(n) for n in M}
P["Mean of 16"] = np.mean([panel_key(k) for k in CK], axis=0)
HU["Mean of 16"] = np.mean([human_key(k) for k in CK], axis=0)

SUB = {"all": None, "without_dev": ~DEV_MASK, "under_limit": ~FB_MASK, "clean": ~ART_MASK, "artifact": ART_MASK}
MAIN = [("STC-multirow (new)", "STC"), ("GAT", "STC"), ("GAT", "STC-multirow (new)"), ("Oracle", "STC-multirow (new)"),
        ("Rules roles (new)", "STC"), ("GAT", "Rules roles (new)"), ("Mean of 16", "STC")]
EXTRA = [("Mean of 16", "STC-multirow (new)"), ("STC-multirow (new)", "Rules roles (new)"), ("STC+Docling", "STC"),
         ("Oracle", "GAT")]

R = {"contrasts": []}
for a, b in MAIN + EXTRA:
    row = dict(a=a, b=b, main=(a, b) in MAIN)
    for s, mask in SUB.items():
        row["panel_" + s] = sheet_boot(P[a] - P[b], mask)
    hh = HU[a] - HU[b]
    for s_, mask in SUB.items():
        row["human_" + s_] = sheet_boot(hh, mask) if not np.all(np.isnan(hh)) else None
    R["contrasts"].append(row)

# Holm over the 7 main contrasts, panel p-values
mains = [r for r in R["contrasts"] if r["main"]]
order = sorted(range(len(mains)), key=lambda i: mains[i]["panel_all"]["p"])
m, running = len(mains), 0.0
for rank, i in enumerate(order):
    adj = min(1.0, (m - rank) * mains[i]["panel_all"]["p"])
    running = max(running, adj)
    mains[i]["holm_panel"] = running
order = sorted(range(len(mains)), key=lambda i: mains[i]["human_all"]["p"])
running = 0.0
for rank, i in enumerate(order):
    adj = min(1.0, (m - rank) * mains[i]["human_all"]["p"])
    running = max(running, adj)
    mains[i]["holm_human"] = running

json.dump(R, open(os.path.join(PV, "paper_tables.json"), "w"), indent=1, default=float)
for r in R["contrasts"]:
    h = fmt(r["human_all"]) if r["human_all"] else "--"
    print(f"{r['a']} - {r['b']}  [main={r['main']}]  Holm panel={r.get('holm_panel', '')} human={r.get('holm_human', '')}")
    for s in SUB:
        print(f"    panel {s:12s} {fmt(r['panel_' + s])}")
        print(f"    human {s:12s} {fmt(r['human_' + s]) if r['human_' + s] else '--'}")
