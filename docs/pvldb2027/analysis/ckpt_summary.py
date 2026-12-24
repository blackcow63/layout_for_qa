"""Summary of the 16 role checkpoints for the main table (range and mean of R@5, answer rate, panel, human).

Output: data/benchmark_all/_openpanel/pvldb/ckpt_summary.json
"""
import ast, collections, json, os
import numpy as np

ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
B = os.path.join(ROOT, "data", "benchmark_all")
PV = os.path.join(B, "_openpanel", "pvldb")
H = collections.defaultdict(dict); D = collections.defaultdict(dict)
for d in ["_humaneval", "_humaneval_fullcorpus", "_humaneval_oracle", "_humaneval_relationship"]:
    for v in json.load(open(os.path.join(B, d, "rag_eval_human_judgments.json"), encoding="utf-8"))["ratings"].values():
        H[v["detail_key"].split("/")[0]][v["query_id"]] = v["score"]
    for k, rows in json.load(open(os.path.join(B, d, "rag_eval_details.json"), encoding="utf-8")).items():
        for r in rows:
            D[k.split("/")[0]][r["query_id"]] = r
Q = {q["id"]: q for q in json.load(open(os.path.join(B, "_humaneval_fullcorpus", "rag_eval_dataset.json"), encoding="utf-8"))["queries"]}
QIDS = sorted(Q)

def fill(key):
    p = os.path.join(PV, "panel_fill", key + ".json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}

def panel(key):
    F = fill(key); out = []
    for q in QIDS:
        v = D[key][q].get("judge_verdict"); v = (ast.literal_eval(v) if isinstance(v, str) else v) or {}
        if F.get(q):
            pm = dict(v.get("per_model", {})); pm.update(F[q]); out.append(np.mean(list(pm.values())))
        else:
            out.append(float(v.get("score", np.nan)))
    return float(np.nanmean(out))

def r5(key):
    h = 0
    for q in QIDS:
        try: r = int(float(D[key][q].get("answer_hit_rank")))
        except (TypeError, ValueError): r = 0
        h += 0 < r <= 5
    return h / len(QIDS)

def answered(key):
    return float(np.mean(["NOT FOUND" not in str(D[key][q].get("generated_answer", "")).upper() for q in QIDS]))

def human(key):
    x = [H[key].get(q) for q in QIDS]
    return float(np.mean(x)) if all(v is not None for v in x) else None

rows = json.load(open(os.path.join(PV, "wp4.json"), encoding="utf-8"))["B_checkpoints"]["rows"]
out = []
for r in rows:
    k = r["key"]
    out.append(dict(key=k, arch=r["arch"], f1=r["f1"], r5=r5(k), answered=answered(k), panel=panel(k), human=human(k)))
summ = {m: dict(min=min(o[m] for o in out), max=max(o[m] for o in out), mean=float(np.mean([o[m] for o in out])))
        for m in ["f1", "r5", "answered", "panel", "human"]}
json.dump(dict(rows=out, summary=summ), open(os.path.join(PV, "ckpt_summary.json"), "w"), indent=1)
for o in sorted(out, key=lambda o: o["f1"]):
    print(f"{o['arch']:22s} F1 {o['f1']:.3f} R@5 {o['r5']:.3f} ans {o['answered']:.3f} panel {o['panel']:.2f} human {o['human']:.2f}")
for m, s in summ.items():
    print(m, {k: round(v, 3) for k, v in s.items()})
