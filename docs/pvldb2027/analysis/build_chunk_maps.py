"""Rebuild each method's chunks one sheet at a time, so every chunk text is tied to its sheet (WP3).

The saved run details keep chunk text only. This script rebuilds the index of the 382 corpus sheets with the
SAME builders as the runs (retrieval is not re-run) and stores {sheet_id: [chunk texts]} per method.
provenance.py then maps every saved top-k chunk back to its sheet and checks the answer cells.

  py -3 -u build_chunk_maps.py stc_multirow|rules|oracle|stc|stc_docling|beautifulsoup|unstructured|sheetcompressor
  py -3 -u build_chunk_maps.py gat        # converts the reader-check map (GAT re-inference, Nov 2026)

Writes data/benchmark_all/_openpanel/pvldb/chunkmaps/<method>.json and <method>_stats.json
(chunks, words, e5 tokens incl. the share over the 512-token window, build seconds, fallback sheets).
"""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import eval_rag  # noqa: E402

METHOD = sys.argv[1]
NON_GRAPH = ("stc", "stc_multirow", "stc_docling", "beautifulsoup", "unstructured", "sheetcompressor")
OUT = os.path.join(C.OUT, "chunkmaps")
os.makedirs(OUT, exist_ok=True)
log = lambda m: None  # noqa: E731
t0 = time.time()
per_sheet, fallback = {}, []

if METHOD == "gat":
    src = json.load(open(os.path.join(C.B, "_reader_check", "chunks_gat.json"), encoding="utf-8"))
    for text, sheets in src:
        for s in sheets:
            per_sheet.setdefault(s, []).append(text)
    note = "converted from _reader_check/chunks_gat.json (unique texts per sheet, GAT re-inference 2026-11)"
else:
    note = "rebuilt with the run's builder"
    if METHOD in NON_GRAPH:
        from rag_baselines import ADAPTERS
    if METHOD == "rules":
        from naive_baseline import predict_sheet_rules
    for i, sid in enumerate(C.CORPUS):
        data = C.grid(sid)
        if METHOD in NON_GRAPH:
            ch = eval_rag._build_chunks_for_non_graph_method(
                METHOD, C.QUERIES, {sid: data}, log, ADAPTERS, {"graph", "graph_kg", "naive", "single_cell"})
        elif len(data.get("cells", [])) > eval_rag.GNN_CELL_LIMIT:
            ch = eval_rag._naive_chunks(data)
            fallback.append(sid)
        elif METHOD == "oracle":
            ch = eval_rag._graph_row_chunks_gold(data)
        elif METHOD == "rules":
            preds = predict_sheet_rules(data)
            if preds:
                ch = eval_rag._graph_row_compact_chunks(data, None, sid, {sid: preds},
                                                        method_name="graph_row_compact_rules")
            else:
                ch = eval_rag._naive_chunks(data)
                fallback.append(sid)
        else:
            raise SystemExit(f"unknown method {METHOD}")
        per_sheet[sid] = [c.get("text", "") for c in ch if c.get("text")]
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(C.CORPUS)} sheets, {time.time() - t0:.0f}s", flush=True)

build_s = round(time.time() - t0)
texts = [t for v in per_sheet.values() for t in v]
words = [len(t.split()) for t in texts]
embed = eval_rag._load_embed_model()
tok = embed.tokenizer
ntok = [len(tok(t, add_special_tokens=True)["input_ids"]) for t in texts]
stats = dict(method=METHOD, note=note, sheets=len(per_sheet), chunks=len(texts),
             words_mean=statistics.mean(words), words_median=statistics.median(words),
             tokens_mean=statistics.mean(ntok), tokens_median=statistics.median(ntok),
             share_over_512=sum(n > 512 for n in ntok) / len(ntok), max_seq_length=getattr(embed, "max_seq_length", None),
             build_seconds=build_s, fallback_sheets=len(fallback))
json.dump(per_sheet, open(os.path.join(OUT, f"{METHOD}.json"), "w", encoding="utf-8"))
json.dump(stats, open(os.path.join(OUT, f"{METHOD}_stats.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(stats, indent=1), flush=True)
