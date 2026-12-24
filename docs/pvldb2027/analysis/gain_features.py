"""Which property of the answer sheet explains where header recovery gains over STC (PVLDB 2027).

All features are declared below and computed only from the answer sheet's grid, its gold role labels
(data/benchmark_all/rag_eval_labeled/<sheet>.json) or the rule baseline's roles, and the question's answer
cells, never from results. Read-only on every existing file. Run (stdout only: importing torch prints a NumPy ABI
warning on stderr that does not change any number):
  py -3 gain_features.py > ../../../data/benchmark_all/_openpanel/pvldb/gain_features_report.txt
Writes data/benchmark_all/_openpanel/pvldb/gain_features.json and prints the report. Deterministic (fixed seed).

Sheet-level features (same value for every question of a sheet)
  artifact          first populated row holds pandas "Unnamed: k" names (definition of ladder_compare.py)
  stc_header        STC's own header rule fires: the first populated row has a value in every populated column
                    (rag_baselines._detect_header on the whole sheet, as chunk_with_stc does)
  first_row_header  >= 50% of the first populated row's cells carry a gold header label (header, col_header_*)
  stc_true_header   stc_header and first_row_header and not artifact
  multi_table       >= 2 gold tables
  deep_col_header   some col_header_2 / col_header_3 label
  row_hierarchy     some row_header_2 / row_header_3 label
  preamble          a gold title / metadata / junk / comment cell sits above the first column-header row
  large             populated cells above the median of the 80 answer sheets
  wide              populated columns above the median of the 80 answer sheets
Question-level features (a question is 1 when EVERY answer cell has the property)
  stc_names_answer  STC's key for the answer column is a gold column header of that column in the answer's own
                    table (STC header rule fires and the first-row cell of that column is such a header)
  answer_first_tab  the answer cell lies in the gold table that holds the first populated row
  path_in_row       the answer's gold header path (column headers above it in its table, row headers to its left,
                    parent row headers carried down from rows above) lies in the answer row or the first row
  one_cell          exactly one answer cell
Annotator tags (dataset 'structure' field, 101 questions untagged): nested_header, matrix, multi_table_tag, simple
Mechanism features (defined after the first pass showed that no single structural feature absorbs the gain:
exploratory, read with that in mind). STC's chunks are rebuilt from the grid with rag_baselines._stc_pack, the
same code chunk_with_stc runs (the rebuild is checked to be identical to the saved STC chunks).
  header_lost       some cell of the answer's gold header path does not occur in the STC chunk that holds the
                    answer row
  question_needs_lost  the question shares a content word with such a lost header cell
  lost_one_cell     header_lost and one_cell (within header_lost, multi-cell answers gain little: the
                    aggregation limit the paper already reports)
  needs_lost_one_cell  question_needs_lost and one_cell
  stc_drops_headers (sheet level, independent of the questions) the share of the sheet's gold value cells whose
                    header path is not fully in STC's chunk of that row is at least 0.5. The share itself
                    (sheet_lost_share) is reported as a continuous predictor, with its own R^2.
  stc_drops_headers_rules  the same with roles and tables from the rule baseline
                    (naive_baseline.predict_sheet_rules on the grid stripped of its gold labels): needs no annotation

Outcome: per-question difference method - STC on the panel mean (NOT FOUND = 1) and on the human rating, for
STC-multirow, Rules roles, GAT and Oracle. For each feature level: mean difference, 95% cluster bootstrap CI over
answer sheets (10k, fixed seed), and the gap between levels with a paired cluster bootstrap CI.
Explained share: weighted R^2 of per-sheet mean gain on the per-sheet share of questions with the feature.
Residual check (diagnostic, not for the paper text): the dataset's 'source' field splits the answer sheets in two
pools with very different gains. A feature that explains the gain should leave no pool gap within its levels.
Retrieval mediator: gain split by STC's cell provenance at k=5 (provenance.json).
"""
import collections
import json
import os
import re

import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ladder_compare.py"), encoding="utf-8").read().split("\n")
exec("\n".join(src[:163]))  # loaders, panel(), human(), sheet_boot(), ART_MASK, grid(); definitions only

SEED = 20261221
METHODS = ["STC-multirow (new)", "Rules roles (new)", "GAT", "Oracle"]
SHORT = {"STC-multirow (new)": "multirow", "Rules roles (new)": "rules", "GAT": "GAT", "Oracle": "Oracle"}
PAN = {m: panel(m) for m in METHODS + ["STC"]}
HUM = {m: human(m) for m in METHODS + ["STC"]}
DIFF = {}
for m in METHODS:
    DIFF[(SHORT[m], "panel")] = PAN[m] - PAN["STC"]
    DIFF[(SHORT[m], "human")] = HUM[m] - HUM["STC"]

SHEETS = sorted({Q[q]["sheet_id"] for q in QIDS})
SID = np.array([Q[q]["sheet_id"] for q in QIDS])
HEAD = re.compile(r"^(header|col_header_\d)$")


def populated(g):
    return [c for c in g["cells"] if str(c.get("value") or "").strip()]


# ---------------- sheet-level features
SF = collections.defaultdict(dict)
GINFO = {}
for sid in SHEETS:
    g = grid(sid)
    cells = populated(g)
    cm = {(c["row"], c["col"]): c for c in cells}
    rows = collections.defaultdict(dict)
    for c in cells:
        rows[c["row"]][c["col"]] = c
    r0 = min(rows)
    cols = sorted({c["col"] for c in cells})
    first = rows[r0]
    SF["artifact"][sid] = artifact_sheet[sid]
    SF["stc_header"][sid] = len(rows) >= 2 and all(col in first for col in cols)
    n_head = sum(bool(HEAD.match(str(c.get("label") or ""))) for c in first.values())
    SF["first_row_header"][sid] = n_head >= 0.5 * len(first)
    SF["stc_true_header"][sid] = SF["stc_header"][sid] and SF["first_row_header"][sid] and not artifact_sheet[sid]
    tables = {c.get("table") for c in cells if c.get("table") not in (None, 0)}
    SF["multi_table"][sid] = len(tables) >= 2
    labels = {str(c.get("label") or "") for c in cells}
    SF["deep_col_header"][sid] = bool(labels & {"col_header_2", "col_header_3"})
    SF["row_hierarchy"][sid] = bool(labels & {"row_header_2", "row_header_3"})
    ch_rows = [c["row"] for c in cells if str(c.get("label") or "").startswith("col_header")]
    top = min(ch_rows) if ch_rows else None
    SF["preamble"][sid] = top is not None and any(
        c["row"] < top and c.get("label") in ("header", "metadata", "junk", "comment") for c in cells)
    GINFO[sid] = dict(cells=cells, cm=cm, rows=rows, r0=r0, cols=cols, n=len(cells), ncol=len(cols))
med_n = float(np.median([GINFO[s]["n"] for s in SHEETS]))
med_c = float(np.median([GINFO[s]["ncol"] for s in SHEETS]))
for sid in SHEETS:
    SF["large"][sid] = GINFO[sid]["n"] > med_n
    SF["wide"][sid] = GINFO[sid]["ncol"] > med_c


# ---------------- question-level features
def col_headers(info, cell):
    """Gold column-header cells above `cell` in its own table that span its column."""
    t, r, c = cell.get("table"), cell["row"], cell["col"]
    out = []
    for x in info["cells"]:
        if x.get("table") != t or x["row"] >= r or not HEAD.match(str(x.get("label") or "")):
            continue
        if x["col"] <= c < x["col"] + int(x.get("colspan") or 1):
            out.append(x)
    return out


def row_headers(info, cell):
    """Gold row-header cells to the left of `cell` in its table: same row, or carried down from rows above."""
    t, r, c = cell.get("table"), cell["row"], cell["col"]
    by_col = collections.defaultdict(list)
    for x in info["cells"]:
        if x.get("table") == t and x["col"] < c and str(x.get("label") or "").startswith("row_header") and x["row"] <= r:
            by_col[x["col"]].append(x)
    return [max(v, key=lambda x: x["row"]) for v in by_col.values()]


QF = collections.defaultdict(dict)
for q in QIDS:
    sid = Q[q]["sheet_id"]
    info = GINFO[sid]
    acs = [info["cm"][(s["row"], s["col"])] for s in Q[q]["source_cells"]]
    first = info["rows"][info["r0"]]
    t0 = {x.get("table") for x in first.values()}
    names, first_tab, in_row = [], [], []
    for a in acs:
        ch = col_headers(info, a)
        key = first.get(a["col"]) if SF["stc_header"][sid] else None
        names.append(key is not None and not ART.match(str(key["value"]).strip())
                     and any(key is h for h in ch))
        first_tab.append(a.get("table") in t0)
        path = ch + row_headers(info, a)
        in_row.append(all(h["row"] in (a["row"], info["r0"]) for h in path))
    QF["stc_names_answer"][q] = all(names)
    QF["answer_first_tab"][q] = all(first_tab)
    QF["path_in_row"][q] = all(in_row)
    QF["one_cell"][q] = len(acs) == 1
    st = Q[q].get("structure") or {}
    for k, name in [("nested_header", "nested_header"), ("matrix", "matrix"), ("multi_table", "multi_table_tag"),
                    ("simple", "simple")]:
        QF[name][q] = bool(st.get(k)) if st else None

# ---------------- mechanism features: what STC's own chunk of the answer row keeps
import sys  # noqa: E402

sys.path.insert(0, ROOT)
import rag_baselines  # noqa: E402

STOP = set("""a an and are as at be by for from has have how in is it of on or per that the this to was were what
when where which who whom whose why with did does do total value number amount""".split())
TOK = re.compile(r"[a-z0-9]+")


def toks(s):
    return {t for t in TOK.findall(str(s).lower()) if t not in STOP and (len(t) > 1 or t.isdigit())}


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


stc_map = json.load(open(os.path.join(PV, "chunkmaps", "stc.json"), encoding="utf-8"))
STC_CH, rebuilt_same = {}, 0
for sid in SHEETS:
    # saved STC chunks use openpyxl's 1-based rows and columns, the labeled grid is 0-based
    cells = [{"row": c["row"] + 1, "col": c["col"] + 1, "value": str(c["value"]).strip()} for c in GINFO[sid]["cells"]]
    ch = rag_baselines._stc_pack(cells, "stc", 1, "")
    rebuilt_same += [c["text"] for c in ch] == stc_map[sid]
    starts = [c["row"] for c in ch]
    STC_CH[sid] = (starts, [norm(c["text"]) for c in ch])


def stc_chunk_of(sid, row0):
    starts, texts = STC_CH[sid]
    i = max([j for j, s in enumerate(starts) if s <= row0 + 1], default=0)
    return texts[i] if texts else ""


for q in QIDS:
    sid = Q[q]["sheet_id"]
    info = GINFO[sid]
    qt = toks(Q[q]["question"])
    lost, needs = False, False
    for s in Q[q]["source_cells"]:
        a = info["cm"][(s["row"], s["col"])]
        text = stc_chunk_of(sid, a["row"])
        for h in col_headers(info, a) + row_headers(info, a):
            v = norm(h["value"])
            if v and v not in text:
                lost = True
                needs = needs or bool(toks(v) & qt)
    QF["header_lost"][q] = lost
    QF["question_needs_lost"][q] = needs
    QF["lost_one_cell"][q] = lost and QF["one_cell"][q]
    QF["needs_lost_one_cell"][q] = needs and QF["one_cell"][q]


def sheet_lost_share(sid, cells=None):
    """Share of the sheet's value cells whose header path (as col_headers + row_headers) STC's chunk drops.
    Roles and tables come from `cells` (default: gold)."""
    cells = GINFO[sid]["cells"] if cells is None else cells
    heads, rowh = collections.defaultdict(list), collections.defaultdict(list)
    for x in cells:
        lab = str(x.get("label") or "")
        if HEAD.match(lab):
            heads[x.get("table")].append(x)
        elif lab.startswith("row_header"):
            rowh[x.get("table")].append(x)
    vals = [c for c in cells if c.get("label") == "value"]
    lost = 0
    for a in vals:
        t, r, c = a.get("table"), a["row"], a["col"]
        path = [x for x in heads[t] if x["row"] < r and x["col"] <= c < x["col"] + int(x.get("colspan") or 1)]
        carried = {}
        for x in rowh[t]:
            if x["col"] < c and x["row"] <= r and (x["col"] not in carried or x["row"] > carried[x["col"]]["row"]):
                carried[x["col"]] = x
        text = stc_chunk_of(sid, r)
        lost += any(norm(h["value"]) and norm(h["value"]) not in text for h in path + list(carried.values()))
    return lost / len(vals) if vals else 0.0


LOST_SHARE = {sid: sheet_lost_share(sid) for sid in SHEETS}
for sid in SHEETS:
    SF["stc_drops_headers"][sid] = LOST_SHARE[sid] >= 0.5

# the same share with roles and tables from the rule baseline (naive_baseline.predict_sheet_rules), which sees the
# grid without its gold labels: a diagnostic that needs no annotation
from naive_baseline import predict_sheet_rules  # noqa: E402


def rules_cells(sid):
    g = grid(sid)
    bare = dict(g, cells=[{k: v for k, v in c.items() if k not in ("label", "table")} for c in g["cells"]])
    pred = {(p["row"], p["col"]): p for p in (predict_sheet_rules(bare) or [])}
    out = []
    for c in GINFO[sid]["cells"]:
        p = pred.get((c["row"], c["col"]))
        out.append(dict(c, label=p["label"] if p else "unlabeled", table=p.get("table") if p else None))
    return out


LOST_SHARE_RULES = {sid: sheet_lost_share(sid, rules_cells(sid)) for sid in SHEETS}
for sid in SHEETS:
    SF["stc_drops_headers_rules"][sid] = LOST_SHARE_RULES[sid] >= 0.5

FEATURES = {}
for name, d in SF.items():
    FEATURES[name] = ("sheet", np.array([d[s] for s in SID], dtype=object))
for name, d in QF.items():
    FEATURES[name] = ("question", np.array([d[q] for q in QIDS], dtype=object))

# check the emulated STC header rule against STC's real chunks: no header -> keys are "col_<k>"
agree = sum(SF["stc_header"][s] == (not any(re.search(r"(^|\| )col_\d+: ", ch) for ch in stc_map[s])) for s in SHEETS)

POOL = np.array([Q[q].get("source") == "prod" for q in QIDS])  # diagnostic only


# ---------------- statistics
def boot_groups(diff, masks):
    """Paired cluster bootstrap over answer sheets: mean of `diff` inside each mask, per replicate."""
    sheets = sorted(set(SID))
    idx_of = {s: i for i, s in enumerate(sheets)}
    si = np.array([idx_of[s] for s in SID])
    ok = ~np.isnan(diff)
    S = np.zeros((len(masks), len(sheets)))
    C = np.zeros((len(masks), len(sheets)))
    for j, m in enumerate(masks):
        k = m & ok
        np.add.at(S[j], si[k], diff[k])
        np.add.at(C[j], si[k], 1)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(sheets), size=(NBOOT, len(sheets)))
    with np.errstate(invalid="ignore", divide="ignore"):
        est = S.sum(1) / C.sum(1)
        reps = S[:, idx].sum(2) / C[:, idx].sum(2)
    return est, reps, (C > 0).sum(1), C.sum(1)


def ci(x):
    x = x[~np.isnan(x)]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def r2_sheet(diff, feat):
    """Weighted R^2 of per-sheet mean gain on the per-sheet share of questions with the feature."""
    ys, xs, ws = [], [], []
    for s in sorted(set(SID)):
        m = (SID == s) & ~np.isnan(diff)
        f = feat[SID == s]
        if not m.any() or any(v is None for v in f):
            continue
        ys.append(diff[m].mean()); xs.append(np.mean([bool(v) for v in f])); ws.append(m.sum())
    y, x, w = map(np.array, (ys, xs, ws))
    X = np.c_[np.ones_like(x), x]
    W = np.diag(w)
    beta = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ y, rcond=None)[0]
    res = y - X @ beta
    ybar = np.average(y, weights=w)
    return float(1 - (w * res ** 2).sum() / (w * (y - ybar) ** 2).sum())


def analyse(diff, feat):
    known = np.array([v is not None for v in feat])
    on = known & np.array([bool(v) for v in feat])
    off = known & ~on
    masks = [on, off, on & POOL, on & ~POOL, off & POOL, off & ~POOL]
    est, reps, nsh, nq = boot_groups(diff, masks)
    gap = reps[0] - reps[1]
    tot = np.nansum(diff[known])
    out = dict(
        yes=dict(mean=float(est[0]), ci=ci(reps[0]), sheets=int(nsh[0]), q=int(nq[0])),
        no=dict(mean=float(est[1]), ci=ci(reps[1]), sheets=int(nsh[1]), q=int(nq[1])),
        gap=dict(mean=float(est[0] - est[1]), ci=ci(gap)),
        share_of_gain_on_yes=float(np.nansum(diff[on]) / tot) if tot else None,
        r2_sheet=r2_sheet(diff, feat),
        pool_gap_within_yes=dict(mean=float(est[2] - est[3]), ci=ci(reps[2] - reps[3]), q=(int(nq[2]), int(nq[3]))),
        pool_gap_within_no=dict(mean=float(est[4] - est[5]), ci=ci(reps[4] - reps[5]), q=(int(nq[4]), int(nq[5]))),
    )
    return out


R = dict(stc_rule_agreement=f"{agree}/{len(SHEETS)}", stc_rebuild_identical=f"{rebuilt_same}/{len(SHEETS)}",
         median_cells=med_n, median_cols=med_c,
         feature_counts={}, results={}, pool_only={}, mediator={}, crosstab={})
for name, (lvl, feat) in FEATURES.items():
    known = [v for v in feat if v is not None]
    R["feature_counts"][name] = dict(level=lvl, q_yes=int(sum(bool(v) for v in known)), q_known=len(known),
                                     sheets_yes=len({s for s, v in zip(SID, feat) if v}))
for key, diff in DIFF.items():
    tag = f"{key[0]}-STC {key[1]}"
    R["results"][tag] = {name: analyse(diff, feat) for name, (lvl, feat) in FEATURES.items()}
    est, reps, _, _ = boot_groups(diff, [POOL, ~POOL])
    R["pool_only"][tag] = dict(gap=float(est[0] - est[1]), ci=ci(reps[0] - reps[1]))

# retrieval mediator: gain where STC's top-5 holds the answer cell vs where it does not
prov = json.load(open(os.path.join(PV, "provenance.json"), encoding="utf-8"))["per_question_k5"]
stc_prov = np.array([prov["STC"][q] for q in QIDS])
for key, diff in DIFF.items():
    tag = f"{key[0]}-STC {key[1]}"
    ms = [stc_prov == c for c in ("cell present", "cell missing", "wrong sheet")]
    est, reps, nsh, nq = boot_groups(diff, ms)
    R["mediator"][tag] = {c: dict(mean=float(e), ci=ci(rp), q=int(n)) for c, e, rp, n in
                          zip(("cell present", "cell missing", "wrong sheet"), est, reps, nq)}
# how each feature relates to STC losing the answer cell
for name, (lvl, feat) in FEATURES.items():
    known = np.array([v is not None for v in feat])
    on = known & np.array([bool(v) for v in feat])
    R["crosstab"][name] = dict(stc_cell_present_yes=float((stc_prov[on] == "cell present").mean()) if on.any() else None,
                               stc_cell_present_no=float((stc_prov[known & ~on] == "cell present").mean()))

# residual inside the best mechanism feature (diagnostic): gains and top-5 cell provenance per pool
LOST1 = np.array([QF["lost_one_cell"][q] for q in QIDS])
R["residual_lost_one_cell"] = {}
for lab, m in [("lost_one_cell & pool A", LOST1 & POOL), ("lost_one_cell & pool B", LOST1 & ~POOL),
               ("not lost_one_cell", ~LOST1)]:
    R["residual_lost_one_cell"][lab] = dict(
        q=int(m.sum()), sheets=len(set(SID[m])),
        gain_panel={SHORT[x]: float(np.nanmean(DIFF[(SHORT[x], "panel")][m])) for x in METHODS},
        cell_at5={meth: float(np.mean([prov[meth][q] == "cell present" for q in np.array(QIDS)[m]]))
                  for meth in ("STC", "STC-multirow", "Rules roles", "GAT", "Oracle")})


# sheet-level, question-independent version of the mechanism: continuous share and three bands
def r2_cont(diff, xmap):
    ys, xs, ws = [], [], []
    for s in sorted(set(SID)):
        m = (SID == s) & ~np.isnan(diff)
        if m.any():
            ys.append(diff[m].mean()); xs.append(xmap[s]); ws.append(m.sum())
    y, x, w = map(np.array, (ys, xs, ws))
    X = np.c_[np.ones_like(x), x]
    W = np.diag(w)
    beta = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ y, rcond=None)[0]
    res = y - X @ beta
    ybar = np.average(y, weights=w)
    return float(1 - (w * res ** 2).sum() / (w * (y - ybar) ** 2).sum()), float(beta[1])


def share_block(lmap):
    ls = np.array([lmap[s] for s in SID])
    bands = [("share 0", ls == 0), ("share (0, 0.5)", (ls > 0) & (ls < 0.5)), ("share >= 0.5", ls >= 0.5)]
    sv = np.array([lmap[s] for s in SHEETS])
    out = dict(
        percentiles={str(p): float(v) for p, v in zip((0, 10, 25, 50, 75, 90, 100), np.percentile(sv, [0, 10, 25, 50, 75, 90, 100]))},
        sheets={lab: int(len(set(SID[m]))) for lab, m in bands}, questions={lab: int(m.sum()) for lab, m in bands},
        stc_cell_at5={lab: float((stc_prov[m] == "cell present").mean()) if m.any() else None for lab, m in bands},
        per_sheet={s: float(lmap[s]) for s in SHEETS}, r2={}, slope={}, bands={})
    for key, diff in DIFF.items():
        tag = f"{key[0]}-STC {key[1]}"
        out["r2"][tag], out["slope"][tag] = r2_cont(diff, lmap)
        est, reps, nsh, nq = boot_groups(diff, [m for _, m in bands])
        out["bands"][tag] = {lab: dict(mean=float(e), ci=ci(rp), sheets=int(n), q=int(k))
                             for (lab, _), e, rp, n, k in zip(bands, est, reps, nsh, nq)}
    return out


R["sheet_lost_share"] = share_block(LOST_SHARE)
R["sheet_lost_share_rules"] = share_block(LOST_SHARE_RULES)
g_ = np.array([LOST_SHARE[s] for s in SHEETS])
r_ = np.array([LOST_SHARE_RULES[s] for s in SHEETS])
R["rules_vs_gold_share"] = dict(
    pearson=float(np.corrcoef(g_, r_)[0, 1]),
    binary_agree=f"{int(((g_ >= .5) == (r_ >= .5)).sum())}/{len(SHEETS)}",
    gold_yes_rules_no=int(((g_ >= .5) & (r_ < .5)).sum()), gold_no_rules_yes=int(((g_ < .5) & (r_ >= .5)).sum()))

# the split reported in the paper: STC keeps / drops the header paths of the sheet's values, and among the sheets
# where it drops them, within / above the 3000-cell limit of rungs 3 to 5 (FB_MASK of ladder_compare.py).
# Estimates use ladder_compare.sheet_boot, the estimator of every other contrast in the paper.
CELL5 = ("STC", "STC-multirow", "Rules roles", "GAT", "Oracle")


def split_block(lmap, within=None):
    ls = np.array([lmap[s] for s in SID])
    w = np.ones(len(SID), bool) if within is None else within
    groups = [("keeps", (ls == 0) & w), ("drops_within_limit", (ls >= .5) & ~FB_MASK & w),
              ("drops_above_limit", (ls >= .5) & FB_MASK & w), ("between", (ls > 0) & (ls < .5) & w)]
    out = {}
    for lab, m in groups:
        if not m.any():
            out[lab] = dict(sheets=0, q=0)
            continue
        qs = np.array(QIDS)[m]
        sh = sorted(set(SID[m]))
        tags = collections.Counter()
        for sid in sh:  # a sheet carries a tag when any of its questions does
            st = [Q[q].get("structure") or {} for q in QIDS if Q[q]["sheet_id"] == sid]
            for t in ("nested_header", "matrix", "multi_table", "simple"):
                tags[t] += any(x.get(t) for x in st)
            tags["untagged"] += not any(st)
        e = dict(sheets=len(sh), q=int(m.sum()),
                 sheets_by_source={"set_aside": len(set(SID[m & POOL])), "selected": len(set(SID[m & ~POOL]))},
                 composition=dict(artifact=sum(artifact_sheet[x] for x in sh), stc_header_rule_fires=sum(SF["stc_header"][x] for x in sh),
                                  multi_table_gold=sum(SF["multi_table"][x] for x in sh), deep_col_header=sum(SF["deep_col_header"][x] for x in sh),
                                  tags=dict(tags)),
                 stc_panel=float(np.nanmean(PAN["STC"][m])), stc_human=float(np.nanmean(HUM["STC"][m])),
                 cell_at5={k: float(np.mean([prov[k][q] == "cell present" for q in qs])) for k in CELL5}, gain={})
        for key, diff in DIFF.items():
            e["gain"][f"{key[0]}_{key[1]}"] = sheet_boot(diff, m)
        # learned and annotated roles against the multi-row rules inside the group
        e["vs_multirow"] = {f"{x}_{sc}": sheet_boot(DIFF[(x, sc)] - DIFF[("multirow", sc)], m)
                            for x in ("GAT", "Oracle", "rules") for sc in ("panel", "human")}
        out[lab] = e
    return out


R["paper_split"] = split_block(LOST_SHARE)
R["paper_split_rules"] = split_block(LOST_SHARE_RULES)
# the same split on the 56 sheets whose first row holds no pandas "Unnamed: k" names (ART_MASK of ladder_compare.py)
R["paper_split_clean"] = split_block(LOST_SHARE, ~ART_MASK)
# the benchmark's two sources (dataset 'source' field: 'prod' = the 46 sheets set aside from the annotation pool,
# other = the 34 sheets selected from Sheetpedia for several tables or nested headers), inside the main group
_m = (np.array([LOST_SHARE[s] for s in SID]) >= .5) & ~FB_MASK
R["paper_split_by_source"] = {
    src: dict(sheets=len(set(SID[_m & pm])), q=int((_m & pm).sum()),
              gain={f"{k[0]}_{k[1]}": sheet_boot(d, _m & pm) for k, d in DIFF.items()},
              cell_at5={k: float(np.mean([prov[k][q] == "cell present" for q in np.array(QIDS)[_m & pm]])) for k in CELL5})
    for src, pm in (("set_aside", POOL), ("selected", ~POOL))}
R["sheets_by_source"] = {"set_aside": len(set(SID[POOL])), "selected": len(set(SID[~POOL]))}
R["gain_by_source"] = {src: {f"{k[0]}_{k[1]}": sheet_boot(d, pm) for k, d in DIFF.items()}
                       for src, pm in (("set_aside", POOL), ("selected", ~POOL))}

json.dump(R, open(os.path.join(PV, "gain_features.json"), "w"), indent=1, default=float)


# ---------------- report
def f(d):
    return f"{d['mean']:+.2f} [{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}]"


print(f"STC header rule emulated vs real STC chunks: {R['stc_rule_agreement']} sheets agree")
print(f"STC chunks rebuilt from the grid identical to the saved ones: {R['stc_rebuild_identical']} sheets")
print(f"median populated cells {med_n:.0f}, median columns {med_c:.0f}\n")
print("feature counts (questions yes/known, sheets yes):")
for n, c in R["feature_counts"].items():
    print(f"  {n:18s} {c['level']:8s} {c['q_yes']:3d}/{c['q_known']:3d}  sheets {c['sheets_yes']}")
for tag in R["results"]:
    print(f"\n=== {tag}   (pool-only gap {R['pool_only'][tag]['gap']:+.2f} "
          f"[{R['pool_only'][tag]['ci'][0]:+.2f},{R['pool_only'][tag]['ci'][1]:+.2f}])")
    print(f"  {'feature':18s} {'yes':>22s} {'no':>22s} {'gap':>22s} {'R2':>5s} {'share':>6s}  pool gap in yes / in no")
    rows = sorted(R["results"][tag].items(), key=lambda kv: -kv[1]["r2_sheet"])
    for name, r in rows:
        print(f"  {name:18s} {f(r['yes']):>22s} {f(r['no']):>22s} {f(r['gap']):>22s} {r['r2_sheet']:5.2f} "
              f"{r['share_of_gain_on_yes'] if r['share_of_gain_on_yes'] is not None else float('nan'):6.2f}  "
              f"{f(r['pool_gap_within_yes'])} / {f(r['pool_gap_within_no'])}")
print("\nmediator: gain by STC's top-5 cell provenance")
for tag, d in R["mediator"].items():
    print(f"  {tag:22s} " + "  ".join(f"{c}: {f(v)} (n={v['q']})" for c, v in d.items()))
print("\nshare of questions where STC's top-5 holds the answer cell, feature yes / no:")
for n, d in R["crosstab"].items():
    print(f"  {n:18s} {d['stc_cell_present_yes'] if d['stc_cell_present_yes'] is not None else float('nan'):.2f} / "
          f"{d['stc_cell_present_no']:.2f}")
print("\nresidual inside lost_one_cell (pool = dataset 'source' field, diagnostic only):")
for lab, d in R["residual_lost_one_cell"].items():
    print(f"  {lab:24s} q={d['q']:3d} sheets={d['sheets']:2d}  gain(panel) "
          + " ".join(f"{k} {v:+.2f}" for k, v in d["gain_panel"].items())
          + "   cell@5 " + " ".join(f"{k} {v:.2f}" for k, v in d["cell_at5"].items()))
print(f"\nrules vs gold share: Pearson {R['rules_vs_gold_share']['pearson']:.2f}, binary (>=0.5) agree "
      f"{R['rules_vs_gold_share']['binary_agree']}, gold yes/rules no {R['rules_vs_gold_share']['gold_yes_rules_no']}, "
      f"gold no/rules yes {R['rules_vs_gold_share']['gold_no_rules_yes']}")
for key, title in [("sheet_lost_share", "gold roles"), ("sheet_lost_share_rules", "rule roles, no annotation")]:
    print(f"\nsheet-level share of value cells whose header path STC's chunk drops ({title}, question-independent):")
    d = R[key]
    print("  percentiles " + " ".join(f"p{k}={v:.2f}" for k, v in d["percentiles"].items()))
    print("  sheets per band " + ", ".join(f"{k}: {v} sheets / {d['questions'][k]} q / STC cell@5 "
                                           f"{d['stc_cell_at5'][k] if d['stc_cell_at5'][k] is not None else float('nan'):.2f}"
                                           for k, v in d["sheets"].items()))
    for tag in d["bands"]:
        print(f"  {tag:22s} R2(continuous share) {d['r2'][tag]:.2f}  slope {d['slope'][tag]:+.2f}   "
              + "  ".join(f"{lab}: {f(v)}" for lab, v in d["bands"][tag].items()))

for key, title in [("paper_split", "gold roles"), ("paper_split_rules", "rule roles")]:
    print(f"\npaper split ({title}): group, sheets (set-aside/selected), q, STC panel, STC cell@5, gains (panel)")
    for lab, e in R[key].items():
        if not e["q"]:
            print(f"  {lab:20s} empty")
            continue
        print(f"  {lab:20s} {e['sheets']:2d} ({e['sheets_by_source']['set_aside']}/{e['sheets_by_source']['selected']}) "
              f"q={e['q']:3d} STC {e['stc_panel']:.2f} cell@5 {e['cell_at5']['STC']:.2f}  "
              + "  ".join(f"{k} {v['mean']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}] p={v['p']:.3f}"
                          for k, v in e["gain"].items() if k.endswith("panel")))
        print(f"  {'':20s} human: " + "  ".join(f"{k} {v['mean']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}]"
                                               for k, v in e["gain"].items() if k.endswith("human"))
              + "   cell@5 " + " ".join(f"{k} {v:.2f}" for k, v in e["cell_at5"].items()))
print("\nmain group (gold drops, within limit) by source:")
for src, e in R["paper_split_by_source"].items():
    print(f"  {src:10s} sheets {e['sheets']} q {e['q']}  " + "  ".join(
        f"{k} {v['mean']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}]" for k, v in e["gain"].items() if k.endswith("panel"))
          + "   cell@5 " + " ".join(f"{k} {v:.2f}" for k, v in e["cell_at5"].items()))
print("\nwithin the main group (gold drops, within limit), against the multi-row rules:")
for k, v in R["paper_split"]["drops_within_limit"]["vs_multirow"].items():
    print(f"  {k:14s} {v['mean']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}] p={v['p']:.3f}")
for key in ("paper_split", "paper_split_rules", "paper_split_clean"):
    print(f"\ncomposition {key}:")
    for lab, e in R[key].items():
        if e["q"]:
            print(f"  {lab:20s} sheets {e['sheets']:2d} {e['composition']}")
print("\npaper split on the 56 sheets without export names (panel / human):")
for lab, e in R["paper_split_clean"].items():
    if e["q"]:
        print(f"  {lab:20s} sheets {e['sheets']:2d} q {e['q']:3d} STC cell@5 {e['cell_at5']['STC']:.2f}  " + "  ".join(
            f"{k} {v['mean']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}]" for k, v in e["gain"].items()))
print("\ngain over STC by source (all sheets of each source):")
for src, d in R["gain_by_source"].items():
    print(f"  {src:10s} " + "  ".join(f"{k} {v['mean']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}]" for k, v in d.items()))
