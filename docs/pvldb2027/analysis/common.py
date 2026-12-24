"""Shared, SAFE environment for the PVLDB 2027 runs (import this first).

- data root = data/benchmark_all (480 questions, 80 answer sheets, 382-sheet corpus)
- torch/torchvision/numpy workaround (process-local) so GAT text embeddings load as in the paper
- Drive backend OFF and dataset loading BLOCKED: the 480 file is never rewritten
  (memory: rag-label-benchmark-all-driveoff). The MD5 of rag_eval_dataset.json is checked on exit.
- all new outputs go to data/benchmark_all/_openpanel/pvldb/ (nothing in the manifest is touched)
"""
import atexit
import hashlib
import json
import os
import sys

ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
B = os.path.join(ROOT, "data", "benchmark_all")
OUT = os.path.join(B, "_openpanel", "pvldb")
os.makedirs(OUT, exist_ok=True)
os.environ["EXCEL_CHUNKER_DATA_ROOT"] = B
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "docs", "wsdm2027_short", "analysis", "reader_check"))
import envfix  # noqa: E402,F401

DS_FILE = os.path.join(B, "rag_eval_dataset.json")
_H0 = hashlib.md5(open(DS_FILE, "rb").read()).hexdigest()


def _check_dataset():
    h = hashlib.md5(open(DS_FILE, "rb").read()).hexdigest()
    if h != _H0:
        print("!!! rag_eval_dataset.json CHANGED during this run", file=sys.stderr)


atexit.register(_check_dataset)

import rag_eval_storage  # noqa: E402

rag_eval_storage.drive_backend_enabled = lambda: False


def _blocked(*a, **k):
    raise RuntimeError("dataset load blocked (protects the local 480 file)")


rag_eval_storage.load_rag_eval_dataset = _blocked
import eval_rag  # noqa: E402

DS = json.load(open(os.path.join(B, "_humaneval_fullcorpus", "rag_eval_dataset.json"), encoding="utf-8"))
QUERIES = DS["queries"]
assert len(QUERIES) == 480


def grid_path(sid):
    for d in ("rag_eval_labeled", "rag_eval_cache"):
        p = os.path.join(B, d, sid + ".json")
        if os.path.exists(p):
            return p
    return None


CORPUS = [s for s in DS["held_out_sheets"] if grid_path(s)]
ANSWER_SHEETS = sorted({q["sheet_id"] for q in QUERIES})


def grid(sid):
    return json.load(open(grid_path(sid), encoding="utf-8"))


def corpus_grids():
    """sheet_id -> grid, in corpus order (382 sheets)."""
    return {sid: grid(sid) for sid in CORPUS}
