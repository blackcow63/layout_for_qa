"""Which sheet did each retrieved chunk come from?  (The saved run details keep chunk text, not sheet id.)

Rebuilds the chunks of all 382 corpus sheets with the paper's own builders, one sheet at a time, so each
chunk text is tied to its sheet; then looks up the saved top-ranked chunk texts of the paper's run.
Retrieval is NOT re-run. Drive is switched off and the 480-question dataset file is never written
(see memory rag-label-benchmark-all-driveoff).

Usage: py -3 build_sheet_map.py stc|gat
Writes data/benchmark_all/_reader_check/sheet_map_<m>.json  {qid: sheet_id of the top-1 chunk}
       and sheet_map_<m>_stats.json
"""
import ast
import collections
import hashlib
import json
import os
import sys
import time

ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
B = os.path.join(ROOT, "data", "benchmark_all")
os.environ["EXCEL_CHUNKER_DATA_ROOT"] = B
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import envfix  # noqa: E402,F401  (torch/torchvision/numpy workaround, process-local)
DS_FILE = os.path.join(B, "rag_eval_dataset.json")
h0 = hashlib.md5(open(DS_FILE, "rb").read()).hexdigest()

import rag_eval_storage  # noqa: E402

rag_eval_storage.drive_backend_enabled = lambda: False


def _blocked(*a, **k):
    raise RuntimeError("dataset load blocked in build_sheet_map (protects the local 480 file)")


rag_eval_storage.load_rag_eval_dataset = _blocked
import eval_rag  # noqa: E402

METHOD = sys.argv[1]
KEY = {"stc": "stc", "gat": "graph_row_compact_gat_docling"}[METHOD]
OUT = os.path.join(B, "_reader_check")
ds = json.load(open(os.path.join(B, "_humaneval_fullcorpus", "rag_eval_dataset.json"), encoding="utf-8"))
queries = ds["queries"]
corpus = [s for s in ds["held_out_sheets"]
          if os.path.exists(os.path.join(B, "rag_eval_labeled", s + ".json"))
          or os.path.exists(os.path.join(B, "rag_eval_cache", s + ".json"))]
print(METHOD, "corpus sheets:", len(corpus), flush=True)


def grid(sid):
    for d in ("rag_eval_labeled", "rag_eval_cache"):
        p = os.path.join(B, d, sid + ".json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))


log = lambda m: None  # noqa: E731
text2sheets = collections.defaultdict(set)
t0 = time.time()
if METHOD == "stc":
    from rag_baselines import ADAPTERS
    for i, sid in enumerate(corpus):
        ch = eval_rag._build_chunks_for_non_graph_method("stc", queries, {sid: grid(sid)}, log, ADAPTERS,
                                                         {"graph", "graph_kg", "naive", "single_cell"})
        for c in ch:
            text2sheets[c.get("text", "")].add(sid)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(corpus)} sheets, {time.time() - t0:.0f}s", flush=True)
else:
    from predict import load_model_from_path
    from pathlib import Path
    model = load_model_from_path(Path(ROOT) / "data" / "experiments" / "gat_seed42_fold3" / "best_model.pt")
    assert model, "checkpoint did not load"
    for i, sid in enumerate(corpus):
        data = grid(sid)
        if len(data.get("cells", [])) > eval_rag.GNN_CELL_LIMIT:
            ch = eval_rag._naive_chunks(data)
        else:
            try:
                ch = eval_rag._graph_row_compact_chunks(data, model, sid, None)
            except (RuntimeError, MemoryError) as e:
                # same fallback as the paper's pipeline, but counted and reported here
                n_fail = globals().get("n_fail", 0) + 1
                globals()["n_fail"] = n_fail
                if n_fail <= 3:
                    print("  GNN failed on", sid, "->", str(e)[:200], flush=True)
                ch = eval_rag._naive_chunks(data)
        for c in ch:
            text2sheets[c.get("text", "")].add(sid)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(corpus)} sheets, {time.time() - t0:.0f}s, GNN failures {globals().get('n_fail', 0)}",
                  flush=True)

assert hashlib.md5(open(DS_FILE, "rb").read()).hexdigest() == h0, "dataset file changed!"
json.dump([[t, sorted(s)] for t, s in text2sheets.items()],
          open(os.path.join(OUT, f"chunks_{METHOD}.json"), "w", encoding="utf-8"))

# ---- fuzzy pass for chunk texts that do not match exactly (GAT re-inference on another machine flips a
# few roles, which changes a header label in the text): nearest rebuilt chunk by token Jaccard.
import re  # noqa: E402

TOK = re.compile(r"[a-z0-9][a-z0-9.,%$-]*")


def toks(t):
    return set(TOK.findall(t.lower()))


CH = [(toks(t), s) for t, s in text2sheets.items()]
INV = collections.defaultdict(list)
for i, (ts, _) in enumerate(CH):
    for tk in ts:
        INV[tk].append(i)


def fuzzy(text, perturb=False):
    q = toks(text)
    if perturb:   # validation: drop ~1 in 6 tokens, like a flipped role changing a header label
        q = {t for k, t in enumerate(sorted(q)) if k % 6 != 3}
    cnt = collections.Counter()
    for tk in q:
        lst = INV.get(tk, [])
        if len(lst) <= 500:
            cnt.update(lst)
    best, bj, second = None, 0.0, 0.0
    for i, inter in cnt.most_common(200):
        ts, s = CH[i]
        j = inter / (len(q) + len(ts) - inter)
        if j > bj:
            best, bj, second = s, j, bj
        elif j > second:
            second = j
    return best, bj
FUZZY_MIN = 0.5

rows = {}
for d in ("_humaneval", "_humaneval_fullcorpus"):
    det = json.load(open(os.path.join(B, d, "rag_eval_details.json"), encoding="utf-8"))
    for k, rs in det.items():
        if k.split("/")[0] == KEY:
            rows = {r["query_id"]: r for r in rs}
assert len(rows) == 480, len(rows)

smap, st = {}, collections.Counter()
for qid, r in rows.items():
    c = r.get("retrieved_chunks") or []
    if isinstance(c, str):
        c = ast.literal_eval(c)
    for rank, ch in enumerate(c[:5]):
        sh = text2sheets.get(ch["text"])
        st["top5_matched" if sh else "top5_unmatched"] += 1
        if rank == 0:
            if sh and len(sh) == 1:
                # validation of the fuzzy pass on a perturbed copy of an exactly matched chunk
                fs, _ = fuzzy(ch["text"], perturb=True)
                st["fuzzy_check_n"] += 1
                st["fuzzy_check_agree"] += int(bool(fs) and next(iter(sh)) in fs)
            if not sh:
                fs, j = fuzzy(ch["text"])
                if fs and j >= FUZZY_MIN:
                    sh = set(fs)
                    st["top1_fuzzy"] += 1
                    st["top1_fuzzy_jaccard_sum"] += j
            if not sh:
                st["top1_unmatched"] += 1
                smap[qid] = None
            elif len(sh) == 1:
                st["top1_unique"] += 1
                smap[qid] = next(iter(sh))
            else:
                st["top1_ambiguous"] += 1
                true = next(q for q in queries if q["id"] == qid)["sheet_id"]
                # identical text in several sheets: prefer a sheet that is not the answer sheet,
                # so ambiguity can never inflate the right-sheet rate
                others = sorted(sh - {true})
                smap[qid] = others[0] if others else true
Q = {q["id"]: q for q in queries}
st["top1_right_sheet"] = sum(smap[q] == Q[q]["sheet_id"] for q in smap)
st["seconds"] = round(time.time() - t0)
json.dump(smap, open(os.path.join(OUT, f"sheet_map_{METHOD}.json"), "w", encoding="utf-8"), indent=1)
json.dump(dict(st), open(os.path.join(OUT, f"sheet_map_{METHOD}_stats.json"), "w", encoding="utf-8"), indent=1)
print(METHOD, dict(st), flush=True)
