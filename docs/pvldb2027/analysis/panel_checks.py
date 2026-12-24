"""Checks of the judge panel and of the GAT cell recall that the paper quotes in S5 and S6.

  py -3 panel_checks.py > ../../../data/benchmark_all/_openpanel/pvldb/panel_checks_report.txt
  -> writes data/benchmark_all/_openpanel/pvldb/panel_checks.json  (read-only on every other file, deterministic)

A. re-requested verdicts: answers of each pipeline with at least one verdict re-requested by rejudge_missing.py
   (panel_fill overlay), and how many verdicts per judge
B. panel mean of each pipeline: all five judges, first-pass verdicts only, and leaving out each judge in turn
C. the main contrasts under each of these panels, with the paper's estimator (ladder_compare.sheet_boot), on all
   480 questions and on the 32 sheets within the size limit where STC drops most header paths (gain_features.json)
D. same-developer check: gemma-3-27b-it (Google, like the generator) minus the mean of the other four judges,
   per pipeline, on answers that are not NOT FOUND and have all five verdicts
E. GAT cell recall@5 when the 179 chunks traced by word overlap count as absent (lower bound), and the cell-recall
   difference GAT - multi-row rules with sheet-clustered CIs, on all sheets and on the 56 without generated names
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "ladder_compare.py"), encoding="utf-8").read()
exec(src.split('R = {"methods"')[0])  # loaders, per_model(), panel(), notfound(), sheet_boot(), masks; no output

JUDGES = ["open/deepseek/deepseek-v4-flash-0731", "open/meta-llama/llama-3.3-70b-instruct", "open/qwen/qwen3.7-flash",
          "open/google/gemma-3-27b-it", "open/mistralai/mistral-small-24b-instruct-2501"]
SHORTJ = {j: j.split("/")[2] for j in JUDGES}
PIPES = ["BeautifulSoup", "Unstructured", "SheetCompr+CoS", "STC", "STC+Docling", "STC-multirow (new)",
         "Rules roles (new)", "MLP", "Dual", "GAT", "Oracle"]
R = {}


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def verdicts(m, q):
    """(first-pass per-model dict, filled per-model dict, stored score)."""
    v = D[M[m]][q].get("judge_verdict")
    v = (ast.literal_eval(v) if isinstance(v, str) else v) or {}
    first = dict(v.get("per_model", {}))
    full = dict(first)
    full.update(FILL[M[m]].get(q, {}))
    return first, full, v.get("score")


# ---------------------------------------------------------------- A. re-requested verdicts
R["refills"] = {}
for m in PIPES:
    n_ans = sum(1 for q in QIDS if FILL[M[m]].get(q))
    per_j = collections.Counter(j for q in QIDS for j in FILL[M[m]].get(q, {}))
    R["refills"][m] = {"answers": n_ans, "verdicts": sum(per_j.values()),
                       "by_judge": {SHORTJ.get(j, j): c for j, c in sorted(per_j.items())}}
print("=== A. answers with at least one re-requested verdict (of 480) ===")
for m, r in R["refills"].items():
    print(f"{m:20s} {r['answers']:4d}  verdicts {r['verdicts']:4d}  {r['by_judge']}")


# ---------------------------------------------------------------- B. panel variants
def panel_variant(m, drop=None, first_only=False):
    out = []
    for q in QIDS:
        first, full, score = verdicts(m, q)
        pm = first if first_only else full
        pm = {j: s for j, s in pm.items() if j != drop}
        if pm:
            out.append(float(np.mean(list(pm.values()))))
        elif score is not None:
            out.append(float(score))  # no per-model verdicts stored: keep the stored panel score
        else:
            out.append(np.nan)
    return np.array(out)


# sanity: the all-judge variant equals the paper's panel() for every pipeline
for m in PIPES:
    a, b = panel_variant(m), panel(m)
    assert np.allclose(a, b, equal_nan=True), m
# every answer has five verdicts, except empty answers, which are scored 1 without judges (one Dual answer)
R["fewer_than_five"] = {}
for m in PIPES:
    short = [q for q in QIDS if len(verdicts(m, q)[1]) != 5]
    assert all(not verdicts(m, q)[1] and verdicts(m, q)[2] == 1 and notfound(m)[QIDS.index(q)] for q in short), m
    R["fewer_than_five"][m] = short

VARIANTS = {"all five": {}, "first pass only": {"first_only": True}}
for j in JUDGES:
    VARIANTS["without " + SHORTJ[j]] = {"drop": j}
PV_ = {name: {m: panel_variant(m, **kw) for m in PIPES} for name, kw in VARIANTS.items()}
R["panel_means"] = {name: {m: float(np.nanmean(v)) for m, v in d.items()} for name, d in PV_.items()}
print("\n=== B. panel mean per pipeline ===")
print(f"{'variant':30s} " + " ".join(f"{m[:9]:>9s}" for m in PIPES))
for name, d in R["panel_means"].items():
    print(f"{name:30s} " + " ".join(f"{d[m]:9.2f}" for m in PIPES))

# ---------------------------------------------------------------- C. contrasts under each panel
G = json.load(open(os.path.join(PV, "gain_features.json"), encoding="utf-8"))
SHARE = G["sheet_lost_share"]["per_sheet"]
DROP_IN = np.array([SHARE[Q[q]["sheet_id"]] >= 0.5 for q in QIDS]) & ~FB_MASK
assert len({Q[q]["sheet_id"] for q in np.array(QIDS)[DROP_IN]}) == 32
CONTR = [("STC-multirow (new)", "STC"), ("GAT", "STC"), ("GAT", "STC-multirow (new)"),
         ("Oracle", "STC-multirow (new)"), ("Rules roles (new)", "STC"), ("GAT", "Rules roles (new)")]
R["contrasts"] = {}
print("\n=== C. contrasts (difference [95% CI], permutation p) ===")
for name, d in PV_.items():
    R["contrasts"][name] = {}
    for a, b in CONTR:
        key = f"{a} - {b}"
        R["contrasts"][name][key] = {"all": sheet_boot(d[a] - d[b]), "drop_within_limit": sheet_boot(d[a] - d[b], DROP_IN)}
    print(name)
    for key, r in R["contrasts"][name].items():
        print(f"   {key:42s} all {fmt(r['all'])}   drop32 {fmt(r['drop_within_limit'])}")

# range of each contrast over the seven panel variants (what the text quotes)
R["contrast_range"] = {}
for a, b in CONTR:
    key = f"{a} - {b}"
    for part in ("all", "drop_within_limit"):
        ds = [R["contrasts"][n][key][part]["mean"] for n in PV_]
        ps = [R["contrasts"][n][key][part]["p"] for n in PV_]
        R["contrast_range"][f"{key} | {part}"] = {"min": min(ds), "max": max(ds), "max_p": max(ps)}
# largest shift of any contrast from the all-five panel: leaving one judge out, and first-pass verdicts only
R["max_shift"] = {}
for label, names in (("leave_one_out", [n for n in PV_ if n.startswith("without")]), ("first_pass", ["first pass only"])):
    R["max_shift"][label] = max(abs(R["contrasts"][n][k][part]["mean"] - R["contrasts"]["all five"][k][part]["mean"])
                                for n in names for k in R["contrasts"][n] for part in ("all", "drop_within_limit"))
print("\nlargest shift from the all-five panel:", {k: round(v, 3) for k, v in R["max_shift"].items()})
print("\n=== C. range over the seven panels ===")
for k, r in R["contrast_range"].items():
    print(f"{k:60s} {r['min']:+.2f} to {r['max']:+.2f}  max p {r['max_p']:.3f}")

# ---------------------------------------------------------------- D. same-developer judge
GEM = "open/google/gemma-3-27b-it"
R["gemma_offset"] = {}
for m in PIPES:
    offs, nf = [], notfound(m)
    for i, q in enumerate(QIDS):
        if nf[i]:
            continue
        _, full, _ = verdicts(m, q)
        if len(full) == 5:
            offs.append(full[GEM] - np.mean([s for j, s in full.items() if j != GEM]))
    R["gemma_offset"][m] = {"n": len(offs), "mean": float(np.mean(offs))}
vals = [r["mean"] for r in R["gemma_offset"].values()]
R["gemma_offset_range"] = {"min": min(vals), "max": max(vals)}
print("\n=== D. gemma minus mean of the other four judges, answered questions ===")
for m, r in R["gemma_offset"].items():
    print(f"{m:20s} n={r['n']:3d}  {r['mean']:+.3f}")

# ---------------------------------------------------------------- E. GAT cell recall bounds
import provenance as P  # noqa: E402  (its main() is not run)

CELLS = {q: P.answer_cells(P.Q[q]) for q in P.QIDS}
assert P.QIDS == QIDS


def cell_present(method, fuzzy=True):
    sm = P.SheetMap(P.METHODS[method][1])
    sm.fuzzy_ok = sm.fuzzy_ok and fuzzy
    out = []
    for q in QIDS:
        sid = Q[q]["sheet_id"]
        t5 = [ch["text"] for i, ch in enumerate(P.retrieved(method, q)) if i < 5 and sid in sm.sheets(ch["text"])]
        out.append(float(bool(t5) and P.covered(CELLS[q], t5, strict=True)))
    return np.array(out), dict(sm.stats)


PROV = json.load(open(os.path.join(PV, "provenance.json"), encoding="utf-8"))["per_question_k5"]
gat_hi, st_hi = cell_present("GAT", fuzzy=True)
gat_lo, st_lo = cell_present("GAT", fuzzy=False)
mr = np.array([float(PROV["STC-multirow"][q] == "cell present") for q in QIDS])
assert np.array_equal(gat_hi, np.array([float(PROV["GAT"][q] == "cell present") for q in QIDS]))  # = provenance.json
CLEAN = ~ART_MASK
R["gat_cell_recall"] = {
    "as_traced": float(gat_hi.mean()), "fuzzy_as_absent": float(gat_lo.mean()), "multirow": float(mr.mean()),
    "match_stats_traced": st_hi, "match_stats_exact_only": st_lo,
    "gat_minus_multirow": {"as_traced": sheet_boot(gat_hi - mr), "fuzzy_as_absent": sheet_boot(gat_lo - mr)},
    "gat_minus_multirow_clean56": {"as_traced": sheet_boot(gat_hi - mr, CLEAN), "fuzzy_as_absent": sheet_boot(gat_lo - mr, CLEAN)},
}
print("\n=== E. GAT cell recall@5 ===")
g = R["gat_cell_recall"]
print(f"as traced {g['as_traced']:.3f}, fuzzy chunks as absent {g['fuzzy_as_absent']:.3f}, multi-row {g['multirow']:.3f}")
for part in ("gat_minus_multirow", "gat_minus_multirow_clean56"):
    for k, r in g[part].items():
        print(f"{part:28s} {k:16s} {fmt(r)}")

json.dump(jsonable(R), open(os.path.join(PV, "panel_checks.json"), "w", encoding="utf-8"), indent=1)
