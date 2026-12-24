"""Error table (WP4, R3 "4.2% -> 7.3% wrong answers", R4 error analysis), automatic categories.

outcome  = answered correctly (score >= 4) | answered wrongly (score <= 2) | partial (3) | NOT FOUND
retrieval (cell provenance, k=5) = cell present | right sheet, cell missing | wrong sheet
score    = human rating where it exists, else panel (stc_multirow and rules until rated; marked)

  py -3 error_table.py  -> prints, writes _openpanel/pvldb/error_table.json
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import provenance as P  # noqa: E402
import wp4_analyses as W  # noqa: E402  (loads human + panel with the fill overlay)

pq = json.load(open(os.path.join(P.PV, "provenance.json"), encoding="utf-8"))["per_question_k5"]
fb = set(json.load(open(os.path.join(P.PV, "rules_summary.json"), encoding="utf-8"))["fallback_sheets"])
HE_PV = os.path.join(P.B, "_humaneval_pvldb", "rag_eval_human_judgments.json")
HPV = collections.defaultdict(dict)
if os.path.exists(HE_PV):
    for v in json.load(open(HE_PV, encoding="utf-8"))["ratings"].values():
        HPV[v["detail_key"].split("/")[0]][v["query_id"]] = v["score"]

R = {}
print(f"{'method':14s} {'score':6s} {'correct':>8s} {'partial':>8s} {'wrong':>7s} {'NF':>6s} | wrong answers by retrieval | NF by retrieval")
for m, (key, _) in P.METHODS.items():
    hum = W.human(key)
    src = "human"
    if np.isnan(hum).all():
        rated = HPV.get(key, {})
        if len(rated) == 480:
            hum = np.array([rated[q] for q in P.QIDS], float)
        else:
            hum, src = W.panel(key), "panel"
    c = collections.Counter()
    for q, s in zip(P.QIDS, hum):
        nf = P.notfound(m, q)
        out = "NF" if nf else ("correct" if s >= 4 else ("wrong" if s <= 2 else "partial"))
        c[out] += 1
        c[(out, pq[m][q])] += 1
        if out == "NF" and pq[m][q] == "cell present":
            c["NF cell present on fallback sheet"] += P.Q[q]["sheet_id"] in fb
    n = 480
    row = dict(score=src, correct=c["correct"] / n, partial=c["partial"] / n, wrong=c["wrong"] / n, nf=c["NF"] / n,
               wrong_by_retrieval={r: c[("wrong", r)] for r in ("cell present", "cell missing", "wrong sheet")},
               nf_by_retrieval={r: c[("NF", r)] for r in ("cell present", "cell missing", "wrong sheet")},
               nf_cell_present_fallback=c["NF cell present on fallback sheet"],
               wrong_share_of_answered=c["wrong"] / max(1, n - c["NF"]))
    R[m] = row
    print(f"{m:14s} {src:6s} {row['correct']:8.3f} {row['partial']:8.3f} {row['wrong']:7.3f} {row['nf']:6.3f} | "
          f"{row['wrong_by_retrieval']} | {row['nf_by_retrieval']} (fallback {row['nf_cell_present_fallback']})"
          f" | wrong/answered {row['wrong_share_of_answered']:.3f}")
json.dump(R, open(os.path.join(P.PV, "error_table.json"), "w", encoding="utf-8"), indent=1)
