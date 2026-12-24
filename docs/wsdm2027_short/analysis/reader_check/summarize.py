"""Summarise the reader check against the paper's chunk-based runs (panel vs panel, same 480 questions).

Writes data/benchmark_all/_reader_check/summary.json and prints a table.
"""
import ast
import collections
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sheetio  # noqa: E402

B = sheetio.ROOT
OUT = os.path.join(B, "_reader_check")
Q = {q["id"]: q for q in json.load(open(os.path.join(B, "_humaneval_fullcorpus", "rag_eval_dataset.json"), encoding="utf-8"))["queries"]}
QIDS = sorted(Q)
SHEET = {q: Q[q]["sheet_id"] for q in QIDS}
SHEETS = sorted(set(SHEET.values()))
NF = re.compile(r"^\W*not found", re.I)


def panel4(per_model):
    """Mean of the four non-Qwen judges (qwen3.7-flash often returns empty output; also avoids a Qwen
    judge scoring the Qwen reader). Needs >= 3 of the 4."""
    v = [x for k, x in (per_model or {}).items() if "qwen" not in k]
    return sum(v) / len(v) if len(v) >= 3 else None


def answered(a):
    a = str(a or "").strip()
    return int(bool(a) and not NF.match(a))


# ---- reference: the paper's chunk runs (stored details: panel score + generated answer; human ratings)
REF = {"GAT chunks": "graph_row_compact_gat_docling", "STC chunks": "stc"}
ref = {}
human = collections.defaultdict(dict)
for d in ["_humaneval", "_humaneval_fullcorpus"]:
    for v in json.load(open(os.path.join(B, d, "rag_eval_human_judgments.json"), encoding="utf-8"))["ratings"].values():
        human[v["detail_key"].split("/")[0]][v["query_id"]] = v["score"]
    for k, rows in json.load(open(os.path.join(B, d, "rag_eval_details.json"), encoding="utf-8")).items():
        for name, key in REF.items():
            if k.split("/")[0] == key:
                ref[name] = {r["query_id"]: r for r in rows}
# panel scores live in the open-panel files
panel_files = {"GAT chunks": os.path.join(B, "_openpanel", "rag_eval_details_openpanel_480.json"),
               "STC chunks": os.path.join(B, "_openpanel", "fullcorpus", "stc_details.json")}
COND = {}
for name, f in panel_files.items():
    d = json.load(open(f, encoding="utf-8"))
    rows = d.get("graph_row_compact_gat_docling/hybrid_rrf") if name == "GAT chunks" else list(d.values())[0]
    if isinstance(rows, dict):
        rows = list(rows.values())
    pm = {r["query_id"]: panel4((r.get("judge_verdict") or {}).get("per_model")) for r in rows}
    toks = {}
    for q, r in ref[name].items():
        c = r.get("retrieved_chunks") or []
        if isinstance(c, str):
            c = ast.literal_eval(c)
        toks[q] = sum(len(x["text"]) for x in c[:5]) / 3.5        # rough: ~3.5 chars per token
    COND[name] = {"panel": pm, "ans": {q: answered(ref[name][q].get("generated_answer")) for q in QIDS},
                  "human": human[REF[name]], "tok": toks, "right": {}}

# ---- reader-check conditions
for f in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
    name = os.path.basename(f)[:-6]
    recs = {}
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error") or r["qid"] not in recs:
            recs[r["qid"]] = r
    jp = os.path.join(OUT, name + ".judged.json")
    jd = json.load(open(jp, encoding="utf-8")) if os.path.exists(jp) else {}
    COND[name] = {"panel": {q: panel4(v.get("per_model")) for q, v in jd.items()},
                  "ans": {q: answered(r.get("answer")) for q, r in recs.items() if not r.get("error")},
                  "tok": {q: r.get("in_tokens") for q, r in recs.items() if r.get("in_tokens")},
                  "right": {q: r.get("right_sheet") for q, r in recs.items()},
                  "err": sum(bool(r.get("error")) for r in recs.values()), "n": len(recs), "human": {}}

# A "NOT FOUND" reply scores 1, as in the human rubric (the human gave 1 to all 265 NOT FOUND answers of the
# paper's GAT/STC runs). The judges gave Qwen3.5's explained refusals partial credit (mean ~2-2.8), which would
# inflate every Qwen condition with many refusals. Added 2026-11-18.
for _c in COND.values():
    _c["panel"] = {q: (1.0 if _c["ans"].get(q) == 0 else v) for q, v in _c["panel"].items()}

rng = np.random.default_rng(0)
BOOT = [rng.integers(0, len(SHEETS), len(SHEETS)) for _ in range(5000)]
by_sheet = collections.defaultdict(list)
for i, q in enumerate(QIDS):
    by_sheet[SHEET[q]].append(q)


def diff_ci(a, b, field="panel"):
    """Mean(a - b) over questions both have, with a sheet-clustered bootstrap CI."""
    qa, qb = COND[a][field], COND[b][field]
    common = [q for q in QIDS if qa.get(q) is not None and qb.get(q) is not None]
    if len(common) < 50:
        return None
    dq = {q: qa[q] - qb[q] for q in common}
    per = [[dq[q] for q in by_sheet[s] if q in dq] for s in SHEETS]
    est = np.mean(list(dq.values()))
    bs = []
    for idx in BOOT:
        v = [x for i in idx for x in per[i]]
        if v:
            bs.append(np.mean(v))
    return dict(n=len(common), diff=round(float(est), 3), lo=round(float(np.percentile(bs, 2.5)), 3),
                hi=round(float(np.percentile(bs, 97.5)), 3))


def mean(d):
    v = [x for x in d.values() if x is not None]
    return round(float(np.mean(v)), 3) if v else None


size = {s: len(sheetio.to_text(s)) / 3.5 for s in SHEETS}
BINS = [("<=2k tok", 0, 2000), ("2-10k", 2000, 10000), (">10k", 10000, 1e12)]
summary = {"conditions": {}, "contrasts": {}, "by_size": {}}
print(f"{'condition':26s} {'n':>4s} {'err':>3s} {'answered':>8s} {'panel':>6s} {'human':>6s} {'tok med':>7s} {'tok mean':>8s} {'right sheet':>11s}")
for name, c in COND.items():
    row = dict(n=c.get("n", 480), err=c.get("err", 0), answer_rate=mean(c["ans"]), panel=mean(c["panel"]),
               n_panel=len(c["panel"]), human=mean(c["human"]),
               tokens_median=float(np.median([t for t in c["tok"].values() if t])) if c["tok"] else None,
               tokens_mean=float(np.mean([t for t in c["tok"].values() if t])) if c["tok"] else None,
               right_sheet=mean({q: int(bool(v)) for q, v in c["right"].items()}) if c["right"] else None)
    summary["conditions"][name] = row
    print(f"{name:26s} {row['n']:4d} {row['err']:3d} {row['answer_rate'] or 0:8.3f} {row['panel'] or 0:6.3f} "
          f"{row['human'] or 0:6.3f} {row['tokens_median'] or 0:7.0f} {row['tokens_mean'] or 0:8.0f} {row['right_sheet'] if row['right_sheet'] is not None else '':>11}")
    summary["by_size"][name] = {lab: mean({q: v for q, v in c["panel"].items() if lo < size[SHEET[q]] <= hi})
                                for lab, lo, hi in BINS}

pairs = [(a, b) for a in COND for b in ("GAT chunks", "STC chunks") if a not in ("GAT chunks", "STC chunks")]
pairs += [("GAT chunks", "STC chunks")]
# Same reader on both sides. For flash the chunk conditions are the paper's own runs.
for m in ("flash", "pro", "qwen"):
    cg = "GAT chunks" if m == "flash" else f"C_gat__{m}"
    cs = "STC chunks" if m == "flash" else f"C_stc__{m}"
    pairs += [(cg, cs),                                   # does the chunk-format gap survive a stronger reader?
              (f"B_stc_text__{m}", cg), (f"B_stc_image__{m}", cg),   # STC finds sheet + whole sheet vs GAT chunks
              (f"B_gat_text__{m}", cg), (f"B_gat_image__{m}", cg),
              (f"B_gat_text__{m}", f"B_stc_text__{m}"), (f"B_gat_image__{m}", f"B_stc_image__{m}"),
              (f"A_image__{m}", f"A_text__{m}"), (f"A_text__{m}", cg)]
seen = set()
pairs = [p for p in pairs if not (p in seen or seen.add(p))]
print("\npanel difference (a - b), sheet-clustered 95% CI:")
for a, b in pairs:
    if a in COND and b in COND:
        r = diff_ci(a, b)
        if r:
            summary["contrasts"][f"{a} - {b}"] = r
            print(f"  {a:24s} - {b:24s} {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  n={r['n']}")
print("\npanel by answer-sheet size:", {lab: sum(1 for s in SHEETS if lo < size[s] <= hi) for lab, lo, hi in BINS}, "sheets")
for name, v in summary["by_size"].items():
    print(f"  {name:26s}", "  ".join(f"{k}: {x if x is not None else '-'}" for k, x in v.items()))

# STC's lost questions: chunk run said NOT FOUND -> what does STC-retrieval + whole-sheet reading do?
lost = [q for q in QIDS if not COND["STC chunks"]["ans"][q]]
summary["stc_lost"] = {"n": len(lost)}
for name in COND:
    if name.startswith("B_stc"):
        p = COND[name]["panel"]
        summary["stc_lost"][name] = dict(rescued_panel_ge4=sum(1 for q in lost if (p.get(q) or 0) >= 4),
                                         right_sheet=sum(1 for q in lost if COND[name]["right"].get(q)))
print("\nSTC chunk run said NOT FOUND on", len(lost), "questions; whole-sheet reading of STC's top sheet:",
      {k: v for k, v in summary["stc_lost"].items() if k != "n"})
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1)
