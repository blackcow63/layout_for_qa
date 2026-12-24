"""Where the learned-role chunker spends its time, measured by stage on a sample of sheets, plus the encoder
workload over the whole 382-sheet corpus (no model needed for the counts).

Stages inside eval_rag._graph_row_compact_chunks (same path and checkpoint as gat_cost.py):
  embed    predict._generate_embeddings: e5-base on every non-numeric cell text
  features predict._cell_features_inference: hand-made structural features
  gat      the checkpoint's forward pass
  rest     graph construction, table clustering, chunk writing
Shares of wall time are reported because the laptop is shared, which inflates absolute times but hits all stages.

  py -3 gat_cost_stages.py [n_sample]   -> data/benchmark_all/_openpanel/pvldb/gat_cost_stages.json
"""
import hashlib
import json
import os
import sys
import time

ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
B = os.path.join(ROOT, "data", "benchmark_all")
PV = os.path.join(B, "_openpanel", "pvldb")
os.environ["EXCEL_CHUNKER_DATA_ROOT"] = B
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "docs", "wsdm2027_short", "analysis", "reader_check"))
import envfix  # noqa: E402,F401
import numpy as np  # noqa: E402

DS_FILE = os.path.join(B, "rag_eval_dataset.json")
h0 = hashlib.md5(open(DS_FILE, "rb").read()).hexdigest()
import rag_eval_storage  # noqa: E402

rag_eval_storage.drive_backend_enabled = lambda: False


def _blocked(*a, **k):
    raise RuntimeError("dataset load blocked (protects the local 480 file)")


rag_eval_storage.load_rag_eval_dataset = _blocked
import eval_rag  # noqa: E402
import predict  # noqa: E402
from pathlib import Path  # noqa: E402

NS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
ds = json.load(open(os.path.join(B, "_humaneval_fullcorpus", "rag_eval_dataset.json"), encoding="utf-8"))
corpus = [s for s in ds["held_out_sheets"]
          if os.path.exists(os.path.join(B, "rag_eval_labeled", s + ".json"))
          or os.path.exists(os.path.join(B, "rag_eval_cache", s + ".json"))]
assert len(corpus) == 382, len(corpus)


def grid(sid):
    for d in ("rag_eval_labeled", "rag_eval_cache"):
        p = os.path.join(B, d, sid + ".json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))


# 1. encoder workload over the corpus: cell texts the role model embeds vs sheets that fall back
work = []
for sid in corpus:
    cells = grid(sid).get("cells", [])
    n = len(cells)
    txt = sum(1 for c in cells if (c.get("value", "") or "").strip()
              and not predict._is_numeric_value((c.get("value", "") or "").strip()))
    work.append(dict(sheet=sid, cells=n, text_cells=txt, gnn=n <= eval_rag.GNN_CELL_LIMIT))
gw = [w for w in work if w["gnn"]]
print(f"corpus: {sum(w['cells'] for w in work)} cells, GNN sheets {len(gw)}: {sum(w['cells'] for w in gw)} cells, "
      f"{sum(w['text_cells'] for w in gw)} text cells to embed", flush=True)

# 2. stage timing on a size-spread sample of GNN sheets
T = {"embed": 0.0, "features": 0.0, "gat": 0.0}


def timed(name, fn):
    def wrap(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] += time.perf_counter() - t
    return wrap


predict._generate_embeddings = timed("embed", predict._generate_embeddings)
predict._cell_features_inference = timed("features", predict._cell_features_inference)
model = predict.load_model_from_path(Path(ROOT) / "data" / "experiments" / "gat_seed42_fold3" / "best_model.pt")
model.forward = timed("gat", model.forward)

srt = sorted(gw, key=lambda w: w["cells"])
pick = [srt[int(i)] for i in np.linspace(0, len(srt) - 1, NS + 1).round()][1:]  # skip the smallest, used to warm up
eval_rag._graph_row_compact_chunks(grid(srt[0]["sheet"]), model, srt[0]["sheet"], None)
rows = []
for w in pick:
    for k in T:
        T[k] = 0.0
    t = time.perf_counter()
    eval_rag._graph_row_compact_chunks(grid(w["sheet"]), model, w["sheet"], None)
    tot = time.perf_counter() - t
    r = dict(w, total=tot, **{k: T[k] for k in T}, rest=tot - sum(T.values()))
    rows.append(r)
    print(f"  {w['cells']:5d} cells {w['text_cells']:5d} text  total {tot:6.1f}s  embed {T['embed']:6.1f}  "
          f"feat {T['features']:5.1f}  gat {T['gat']:5.2f}", flush=True)

assert hashlib.md5(open(DS_FILE, "rb").read()).hexdigest() == h0, "dataset file changed!"
tot = sum(r["total"] for r in rows)
out = dict(
    corpus_cells=sum(w["cells"] for w in work), gnn_sheets=len(gw), gnn_cells=sum(w["cells"] for w in gw),
    gnn_text_cells=sum(w["text_cells"] for w in gw), fallback_sheets=len(work) - len(gw),
    sample_sheets=len(rows), sample_cells=sum(r["cells"] for r in rows),
    share={k: sum(r[k] for r in rows) / tot for k in ("embed", "features", "gat", "rest")},
    gat_ms_per_sheet_median=float(np.median([r["gat"] for r in rows]) * 1000),
    gat_ms_per_sheet_max=float(max(r["gat"] for r in rows) * 1000),
    note="laptop shared with other jobs during the run: absolute seconds are inflated, shares are the result",
    rows=rows, workload=work)
json.dump(out, open(os.path.join(PV, "gat_cost_stages.json"), "w", encoding="utf-8"), indent=1)
print({k: v for k, v in out.items() if k not in ("rows", "workload")})
