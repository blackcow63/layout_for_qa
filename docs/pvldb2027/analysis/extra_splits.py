"""Extra splits for §6.3: answer cells (1 vs >=2), overlap of untagged and export-artifact sheets, and Table 2
(annotated difficulty x number of answer cells).

Reuses the loaders and masks of ladder_compare.py (its first 163 lines: definitions only, no output written).
Output: data/benchmark_all/_openpanel/pvldb/extra_splits.json
"""
import json, os
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ladder_compare.py"), encoding="utf-8").read().split("\n")
exec("\n".join(src[:163]))

P = {n: panel(n) for n in ["STC", "STC-multirow (new)", "Rules roles (new)", "GAT", "Oracle"]}
HU = {n: human(n) for n in ["STC", "GAT", "Oracle"]}
ncell = np.array([len(Q[q].get("source_cells") or []) for q in QIDS])
diff = np.array([Q[q].get("query_difficulty") for q in QIDS], dtype=object)
STRUCT_KEYS = ["nested_header", "matrix", "multi_table", "simple"]
untagged = np.array([not any((Q[q].get("structure") or {}).get(k) for k in STRUCT_KEYS) for q in QIDS])

out = {}
for lab, mask in [("one_cell", ncell <= 1), ("multi_cell", ncell >= 2)]:
    row = dict(n=int(mask.sum()))
    for n, v in P.items():
        row[n] = float(np.nanmean(v[mask]))
    row["multirow-STC panel"] = sheet_boot(P["STC-multirow (new)"] - P["STC"], mask)
    row["GAT-STC panel"] = sheet_boot(P["GAT"] - P["STC"], mask)
    row["GAT-multirow panel"] = sheet_boot(P["GAT"] - P["STC-multirow (new)"], mask)
    row["GAT-STC human"] = sheet_boot(HU["GAT"] - HU["STC"], mask)
    out[lab] = row
out["untagged_x_artifact"] = dict(
    untagged_q=int(untagged.sum()), artifact_q=int(ART_MASK.sum()), both_q=int((untagged & ART_MASK).sum()),
    untagged_sheets=len({Q[q]["sheet_id"] for q, u in zip(QIDS, untagged) if u}),
    both_sheets=len({Q[q]["sheet_id"] for q, u, a in zip(QIDS, untagged, ART_MASK) if u and a}))
# Table 2: annotated difficulty (1 one-value lookup, 2 several values, 3 comparison or yes/no, None not graded)
# crossed with the number of answer cells
cb = np.where(ncell <= 1, "1", np.where(ncell <= 3, "2-3", "4+"))
out["questions_table"] = {str(d): {b: int(((diff == d) & (cb == b)).sum()) for b in ("1", "2-3", "4+")}
                          for d in (1, 2, 3, None)}
json.dump(out, open(os.path.join(PV, "extra_splits.json"), "w"), indent=1, default=float)
for k, v in out.items():
    print(k, {kk: (fmt(vv) if isinstance(vv, dict) and "lo" in vv else (round(vv, 2) if isinstance(vv, float) else vv)) for kk, vv in v.items()})
