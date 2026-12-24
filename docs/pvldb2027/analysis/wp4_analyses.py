"""WP4 analyses on existing result files (read-only). Run: py -3 wp4_analyses.py

A. Lexical overlap (R4): share of the question's content words that occur in the GOLD header cells of the answer
   cell (row headers in its row, column headers in its column, sheet-level headers). Gains per overlap tercile.
B. All 16 deployed role-model checkpoints (R4 "fragile significance"): mean gain over STC and over STC-multirow,
   sheet-clustered CI, per checkpoint and pooled; Spearman of canonical F1 (checkpoint name suffix) vs score.
C. Holm correction over the main contrasts of the paper (on the cluster permutation p of the mean).

Scores: human where it exists (all existing methods), panel (full 5 judges, panel_fill overlay) for everything.
Writes data/benchmark_all/_openpanel/pvldb/wp4.json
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
RNG = np.random.default_rng(20261222)
NBOOT = 10000

H = collections.defaultdict(dict)
D = collections.defaultdict(dict)
for d in ["_humaneval", "_humaneval_fullcorpus", "_humaneval_oracle", "_humaneval_relationship"]:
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

FILL = {}


def fill(key):
    if key not in FILL:
        p = os.path.join(PV, "panel_fill", key + ".json")
        FILL[key] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    return FILL[key]


def panel(key):
    out = []
    for q in QIDS:
        v = D[key][q].get("judge_verdict")
        v = (ast.literal_eval(v) if isinstance(v, str) else v) or {}
        f = fill(key).get(q)
        if f:
            pm = dict(v.get("per_model", {}))
            pm.update(f)
            out.append(float(np.mean(list(pm.values()))))
        else:
            out.append(float(v.get("score", np.nan)))
    return np.array(out)


def human(key):
    return np.array([H[key].get(q, np.nan) for q in QIDS], float)


def boot(diff, mask=None):
    mask = np.ones(len(QIDS), bool) if mask is None else mask
    by = collections.defaultdict(list)
    for q, x, k in zip(QIDS, diff, mask):
        if k and not np.isnan(x):
            by[Q[q]["sheet_id"]].append(x)
    g = [np.array(v) for v in by.values()]
    s = np.array([a.sum() for a in g])
    c = np.array([len(a) for a in g])
    rng = np.random.default_rng(20261222)  # fixed per call: results do not depend on call order
    idx = rng.integers(0, len(g), size=(NBOOT, len(g)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    sm = np.array([a.mean() for a in g])
    p = stats.wilcoxon(sm[sm != 0]).pvalue if np.any(sm != 0) else 1.0
    # cluster sign-flip permutation test of the MEAN per-question difference (sheets keep their questions)
    flips = rng.choice([-1.0, 1.0], size=(NBOOT, len(g)))
    t_obs = abs(s.sum() / c.sum())
    p_perm = float((np.abs((flips * s).sum(1) / c.sum()) >= t_obs - 1e-12).mean())
    return dict(mean=float(s.sum() / c.sum()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p=p_perm, p_wilcoxon=float(p), sheets=len(g), n=int(c.sum()))


def fmt(b):
    return f"{b['mean']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}] p={b['p']:.2g} (W {b['p_wilcoxon']:.2g})"


R = {}

# ================================================================ A. lexical overlap
STOP = set("""a an the of in on at for to from by with and or is are was were be been what which who whom whose how
many much does do did per as that this these those it its their there than then into over under total value
number amount give tell me show list find get year years""".split())
W = re.compile(r"[a-z][a-z0-9]+|\d{4}")
HEAD = {"row_header_1", "row_header_2", "row_header_3", "col_header_1", "col_header_2", "col_header_3", "header"}


def words(t):
    return {w for w in W.findall(str(t).lower()) if w not in STOP and len(w) > 2 or re.fullmatch(r"\d{4}", w)}


def header_words(q):
    p = os.path.join(B, "rag_eval_labeled", q["sheet_id"] + ".json")
    g = json.load(open(p, encoding="utf-8"))
    rows = {sc["row"] for sc in q.get("source_cells") or []}
    cols = {sc["col"] for sc in q.get("source_cells") or []}
    ws = set()
    for c in g["cells"]:
        lab = c.get("label")
        if lab not in HEAD or not str(c.get("value") or "").strip():
            continue
        if lab == "header" or (lab.startswith("row_header") and c["row"] in rows) or \
                (lab.startswith("col_header") and c["col"] in cols):
            ws |= words(c["value"])
    return ws


ov = []
for q in QIDS:
    qw = words(Q[q]["question"])
    hw = header_words(Q[q])
    ov.append(len(qw & hw) / len(qw) if qw else np.nan)
ov = np.array(ov)
ok = ~np.isnan(ov)
t1, t2 = np.nanpercentile(ov, [100 / 3, 200 / 3])
terc = np.where(ov <= t1, 0, np.where(ov <= t2, 1, 2))
R["A_overlap"] = dict(cuts=[float(t1), float(t2)], mean=float(np.nanmean(ov)), zero_share=float(np.nanmean(ov == 0)),
                      terciles={})
print(f"\n=== A. lexical overlap question -> gold header words of the answer cell ===")
print(f"mean {np.nanmean(ov):.2f}, share with zero overlap {np.nanmean(ov == 0):.2f}, tercile cuts {t1:.2f} / {t2:.2f}")
P = {"STC": "stc", "STC-multirow": "stc_multirow", "Rules roles": "rules", "GAT": "graph_row_compact_gat_docling",
     "Oracle": "graph_row_gold"}
PAN = {n: panel(k) for n, k in P.items()}
HUM = {n: human(k) for n, k in P.items()}
for t in range(3):
    m = ok & (terc == t)
    row = dict(n=int(m.sum()), panel={n: float(np.nanmean(PAN[n][m])) for n in P},
               human={n: float(np.nanmean(HUM[n][m])) for n in P if np.isfinite(HUM[n][m]).any()},
               GAT_STC_human=boot(HUM["GAT"] - HUM["STC"], m), GAT_STC_panel=boot(PAN["GAT"] - PAN["STC"], m),
               multirow_STC_panel=boot(PAN["STC-multirow"] - PAN["STC"], m),
               GAT_multirow_panel=boot(PAN["GAT"] - PAN["STC-multirow"], m))
    R["A_overlap"]["terciles"][["low", "mid", "high"][t]] = row
    print(f"tercile {['low', 'mid', 'high'][t]:4s} n={row['n']:3d}  panel " +
          " ".join(f"{n}={v:.2f}" for n, v in row["panel"].items()))
    print(f"      GAT-STC human {fmt(row['GAT_STC_human'])} | multirow-STC panel {fmt(row['multirow_STC_panel'])}"
          f" | GAT-multirow panel {fmt(row['GAT_multirow_panel'])}")

# ================================================================ B. 16 checkpoints
CK = {"graph_row_compact_gat_docling": ("GAT", .810), "graph_row_compact_dual_modality_gnn_docling": ("Dual", .787),
      "graph_row_compact_mlp_docling": ("MLP", .496)}
for k in H:
    m = re.fullmatch(r"(gat|gcn|mlp|dual_modality_gnn|adj_transformer|spatial_edge_transformer)_seed\d+_fold\d_f1(\d{3})", k)
    if m:
        CK[k] = (m.group(1), int(m.group(2)) / 1000)
assert len(CK) == 16, len(CK)
print(f"\n=== B. all 16 role-model checkpoints (Row chunker) ===")
rows = []
st_h, st_p, mr_p = human("stc"), panel("stc"), panel("stc_multirow")
for k, (arch, f1) in sorted(CK.items(), key=lambda x: x[1][1]):
    hh, pp = human(k), panel(k)
    r = dict(key=k, arch=arch, f1=f1, human=float(np.nanmean(hh)), panel=float(np.nanmean(pp)),
             vs_stc_human=boot(hh - st_h), vs_multirow_panel=boot(pp - mr_p))
    rows.append(r)
    print(f"{arch:26s} F1 {f1:.3f}  human {r['human']:.2f}  panel {r['panel']:.2f}  "
          f"vs STC (human) {fmt(r['vs_stc_human'])}  vs multirow (panel) {fmt(r['vs_multirow_panel'])}")
# pooled: mean over checkpoints, per question, then cluster bootstrap
avg_h = np.nanmean(np.vstack([human(k) for k in CK]), 0)
avg_p = np.nanmean(np.vstack([panel(k) for k in CK]), 0)
pooled = dict(mean_human=float(np.nanmean(avg_h)), mean_panel=float(np.nanmean(avg_p)),
              vs_stc_human=boot(avg_h - st_h), vs_stc_panel=boot(avg_p - st_p), vs_multirow_panel=boot(avg_p - mr_p),
              n_beat_stc_human=sum(r["vs_stc_human"]["mean"] > 0 for r in rows),
              n_sig_stc_human=sum(r["vs_stc_human"]["lo"] > 0 for r in rows),
              n_beat_multirow_panel=sum(r["vs_multirow_panel"]["mean"] > 0 for r in rows))
f1s = np.array([r["f1"] for r in rows])
pooled["spearman_f1_human"] = list(map(float, stats.spearmanr(f1s, [r["human"] for r in rows])))
pooled["spearman_f1_panel"] = list(map(float, stats.spearmanr(f1s, [r["panel"] for r in rows])))
R["B_checkpoints"] = dict(rows=rows, pooled=pooled)
print(f"mean of 16: human {pooled['mean_human']:.2f}, panel {pooled['mean_panel']:.2f}")
print(f"  vs STC human {fmt(pooled['vs_stc_human'])}; vs STC panel {fmt(pooled['vs_stc_panel'])}; "
      f"vs multirow panel {fmt(pooled['vs_multirow_panel'])}")
print(f"  beat STC (human): {pooled['n_beat_stc_human']}/16, CI above 0: {pooled['n_sig_stc_human']}/16; "
      f"beat multirow (panel): {pooled['n_beat_multirow_panel']}/16")
print(f"  Spearman F1 vs human rho={pooled['spearman_f1_human'][0]:.2f} p={pooled['spearman_f1_human'][1]:.2g}; "
      f"vs panel rho={pooled['spearman_f1_panel'][0]:.2f} p={pooled['spearman_f1_panel'][1]:.2g}")

# ================================================================ C. Holm over the main contrasts
FAM = [("STC-multirow - STC", "panel", PAN["STC-multirow"] - PAN["STC"]),
       ("GAT - STC", "human", HUM["GAT"] - HUM["STC"]),
       ("GAT - STC-multirow", "panel", PAN["GAT"] - PAN["STC-multirow"]),
       ("Oracle - STC-multirow", "panel", PAN["Oracle"] - PAN["STC-multirow"]),
       ("Rules roles - STC", "panel", PAN["Rules roles"] - PAN["STC"]),
       ("GAT - Rules roles", "panel", PAN["GAT"] - PAN["Rules roles"]),
       ("mean of 16 checkpoints - STC", "human", avg_h - st_h)]
res = [(n, s, boot(d)) for n, s, d in FAM]
order = np.argsort([b["p"] for _, _, b in res])
m = len(res)
adj, run = {}, 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * res[i][2]["p"]))
    adj[i] = run
print("\n=== C. main contrasts, Holm-adjusted (cluster permutation p of the mean) ===")
R["C_holm"] = []
for i, (n, s, b) in enumerate(res):
    R["C_holm"].append(dict(contrast=n, score=s, **b, p_holm=adj[i]))
    print(f"{n:30s} ({s:5s}) {fmt(b)}  Holm p={adj[i]:.2g}")


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(jsonable(R), open(os.path.join(PV, "wp4.json"), "w", encoding="utf-8"), indent=1)
