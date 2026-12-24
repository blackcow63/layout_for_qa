"""Cost of the learned-role chunker (rung 4, selected GAT checkpoint) on the 382-sheet corpus.

Same code path as the chunks of the paper's GAT run (docs/wsdm2027_short/analysis/reader_check/build_sheet_map.py):
eval_rag._graph_row_compact_chunks with data/experiments/gat_seed42_fold3/best_model.pt, naive fallback above
GNN_CELL_LIMIT. Per sheet: wall time, process peak RSS above the level before the sheet (sampled every 20 ms),
number of cells, fallback flag. Wall clock depends on whatever else runs on the laptop, so the process CPU time
(time.process_time, all threads of this process) is recorded too and is the number to report under load.

  py -3 gat_cost.py [n_sheets]     -> data/benchmark_all/_openpanel/pvldb/gat_cost.json (+ per-sheet rows)
Read-only on every input. Drive backend and dataset loading are blocked, as in build_sheet_map.py.
"""
import hashlib
import json
import os
import sys
import threading
import time

ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
B = os.path.join(ROOT, "data", "benchmark_all")
PV = os.path.join(B, "_openpanel", "pvldb")
os.environ["EXCEL_CHUNKER_DATA_ROOT"] = B
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "docs", "wsdm2027_short", "analysis", "reader_check"))
import envfix  # noqa: E402,F401  (process-local torch/numpy workaround)
import psutil  # noqa: E402

DS_FILE = os.path.join(B, "rag_eval_dataset.json")
h0 = hashlib.md5(open(DS_FILE, "rb").read()).hexdigest()
import rag_eval_storage  # noqa: E402

rag_eval_storage.drive_backend_enabled = lambda: False


def _blocked(*a, **k):
    raise RuntimeError("dataset load blocked in gat_cost (protects the local 480 file)")


rag_eval_storage.load_rag_eval_dataset = _blocked
import eval_rag  # noqa: E402
from predict import load_model_from_path  # noqa: E402
from pathlib import Path  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else None
ds = json.load(open(os.path.join(B, "_humaneval_fullcorpus", "rag_eval_dataset.json"), encoding="utf-8"))
corpus = [s for s in ds["held_out_sheets"]
          if os.path.exists(os.path.join(B, "rag_eval_labeled", s + ".json"))
          or os.path.exists(os.path.join(B, "rag_eval_cache", s + ".json"))]
assert len(corpus) == 382, len(corpus)
if N:
    corpus = corpus[:N]


def grid(sid):
    for d in ("rag_eval_labeled", "rag_eval_cache"):
        p = os.path.join(B, d, sid + ".json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))


proc = psutil.Process()


class Peak:
    def __enter__(self):
        self.base = proc.memory_info().rss
        self.peak = self.base
        self.stop = False
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()
        return self

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, proc.memory_info().rss)
            time.sleep(0.02)

    def __exit__(self, *a):
        self.stop = True
        self.t.join()
        self.peak = max(self.peak, proc.memory_info().rss)


t_load = time.time()
model = load_model_from_path(Path(ROOT) / "data" / "experiments" / "gat_seed42_fold3" / "best_model.pt")
assert model, "checkpoint did not load"
t_load = time.time() - t_load
# warm-up on the first sheet under the limit so that lazy model/encoder loading is not charged to one sheet
warm = next(s for s in corpus if len(grid(s).get("cells", [])) <= eval_rag.GNN_CELL_LIMIT)
t_warm = time.time()
eval_rag._graph_row_compact_chunks(grid(warm), model, warm, None)
t_warm = time.time() - t_warm
print(f"model load {t_load:.0f}s, warm-up sheet {warm} ({len(grid(warm)['cells'])} cells) {t_warm:.0f}s", flush=True)

rows = []
t0 = time.time()
for i, sid in enumerate(corpus):
    data = grid(sid)
    n = len(data.get("cells", []))
    fb, err = n > eval_rag.GNN_CELL_LIMIT, None
    with Peak() as pk:
        ts, cs = time.time(), time.process_time()
        if fb:
            ch = eval_rag._naive_chunks(data)
        else:
            try:
                ch = eval_rag._graph_row_compact_chunks(data, model, sid, None)
            except (RuntimeError, MemoryError) as e:
                err = str(e)[:120]
                ch = eval_rag._naive_chunks(data)
        dt, dc = time.time() - ts, time.process_time() - cs
    rows.append(dict(sheet=sid, cells=n, seconds=dt, cpu_seconds=dc, peak_mb=(pk.peak - pk.base) / 2 ** 20,
                     rss_mb=pk.peak / 2 ** 20, fallback=fb, error=err, chunks=len(ch)))
    if N:
        print(f"  {sid}: {n} cells, {dt:.1f}s wall, {dc:.1f}s cpu, +{rows[-1]['peak_mb']:.0f} MB, fallback={fb}", flush=True)
    if (i + 1) % 25 == 0:
        print(f"  {i + 1}/{len(corpus)} sheets, {time.time() - t0:.0f}s", flush=True)

assert hashlib.md5(open(DS_FILE, "rb").read()).hexdigest() == h0, "dataset file changed!"
gnn = [r for r in rows if not r["fallback"] and not r["error"]]
import numpy as np  # noqa: E402

sec = np.array([r["seconds"] for r in gnn])
cpu = np.array([r["cpu_seconds"] for r in gnn])
cells = np.array([r["cells"] for r in gnn])
slope, icpt = np.polyfit(cells, sec, 1) if len(gnn) > 2 else (float("nan"), float("nan"))
out = dict(
    sheets=len(rows), gnn_sheets=len(gnn), fallback=sum(r["fallback"] for r in rows),
    errors=sum(bool(r["error"]) for r in rows), model_load_seconds=t_load, warmup_seconds=t_warm,
    total_seconds=float(sum(r["seconds"] for r in rows)),
    total_cpu_seconds=float(sum(r["cpu_seconds"] for r in rows)),
    gnn_cpu_seconds_mean=float(cpu.mean()), gnn_cpu_seconds_median=float(np.median(cpu)),
    cpu_seconds_per_1000_cells=float(np.polyfit(cells, cpu, 1)[0] * 1000) if len(gnn) > 2 else float("nan"),
    gnn_seconds_mean=float(sec.mean()), gnn_seconds_median=float(np.median(sec)), gnn_seconds_max=float(sec.max()),
    seconds_per_1000_cells=float(slope * 1000), intercept_seconds=float(icpt),
    peak_mb_median=float(np.median([r["peak_mb"] for r in gnn])),
    peak_mb_max=float(max(r["peak_mb"] for r in gnn)), rss_mb_max=float(max(r["rss_mb"] for r in rows)),
    cpu=f"{psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads",
    ram_gb=psutil.virtual_memory().total / 2 ** 30, rows=rows)
name = "gat_cost.json" if not N else f"gat_cost_test{N}.json"
json.dump(out, open(os.path.join(PV, name), "w", encoding="utf-8"), indent=1)
print({k: v for k, v in out.items() if k != "rows"})
