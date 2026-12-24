"""RAG run for the PVLDB 2027 header-recovery baselines, on the paper's exact setting.

Same 382-sheet corpus, 480 questions, e5 + BM25 hybrid RRF retrieval, top-5 to gemini-2.5-flash
(temperature 0) and the 5-model open judge panel, as every row of the paper's main table.

  stc_multirow  STC inside Docling tables + multi-row header paths from rules (rag_baselines.py)
  rules         13-class roles from rules inside the same tables (naive_baseline.predict_sheet_rules),
                rendered by the SAME header-path chunker as GAT (eval_rag._graph_row_compact_chunks)
  stc, gat      regression checks only (use --no-judge): must reproduce the paper's R@k

Usage (from excel_chunker/):
  py -3 docs/pvldb2027/analysis/run_new_baselines.py rules [--no-judge]
Writes data/benchmark_all/_openpanel/pvldb/<method>[_retrieval]_details.json and _summary.json
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import eval_rag  # noqa: E402

METHOD = sys.argv[1]
JUDGE = "--no-judge" not in sys.argv
tag = METHOD if JUDGE else METHOD + "_retrieval"
log = lambda m: print(m, flush=True)  # noqa: E731
t0 = time.time()

sheet_data = C.corpus_grids()
log(f"{METHOD}: corpus {len(sheet_data)} sheets, {len(C.QUERIES)} questions, judge={JUDGE}")

fallback = []
if METHOD in ("stc", "stc_multirow", "stc_docling"):
    from rag_baselines import ADAPTERS
    chunks = eval_rag._build_chunks_for_non_graph_method(
        METHOD, C.QUERIES, sheet_data, log, ADAPTERS, {"graph", "graph_kg", "naive", "single_cell"})
elif METHOD in ("rules", "gat"):
    if METHOD == "rules":
        from naive_baseline import predict_sheet_rules as predict_fn
        model = None
    else:
        from predict import load_model_from_path, predict_sheet
        model = load_model_from_path(Path(C.ROOT) / "data" / "experiments" / "gat_seed42_fold3" / "best_model.pt")
        assert model
        predict_fn = lambda g: predict_sheet(g, model_override=model)  # noqa: E731
    chunks = []
    for i, (sid, data) in enumerate(sheet_data.items()):
        # identical size rule to the paper's pipeline: very large sheets get plain row chunks
        if len(data.get("cells", [])) > eval_rag.GNN_CELL_LIMIT:
            chunks.extend(eval_rag._naive_chunks(data))
            fallback.append(sid)
            continue
        try:
            preds = predict_fn(data)
        except (RuntimeError, MemoryError) as e:
            log(f"  prediction failed on {sid}: {str(e)[:120]}")
            preds = None
        if not preds:
            # never fall through to the grid's own (gold) labels
            chunks.extend(eval_rag._naive_chunks(data))
            fallback.append(sid)
            continue
        chunks.extend(eval_rag._graph_row_compact_chunks(data, model, sid, {sid: preds},
                                                         method_name=f"graph_row_compact_{METHOD}"))
        if (i + 1) % 50 == 0:
            log(f"  {i + 1}/{len(sheet_data)} sheets, {len(chunks)} chunks, {time.time() - t0:.0f}s")
else:
    raise SystemExit(f"unknown method {METHOD}")

texts = [c.get("text", "") for c in chunks]
words = [len(t.split()) for t in texts]
log(f"{len(chunks)} chunks, words/chunk mean {statistics.mean(words):.1f} median {statistics.median(words)}, "
    f"fallback sheets {len(fallback)}, build {time.time() - t0:.0f}s")

embed = eval_rag._load_embed_model()
r = eval_rag.evaluate_method_v2(chunks, C.QUERIES, embed, retrieval="hybrid_rrf",
                                use_llm_judge=JUDGE, save_details=True)
details = r.pop("_details")
summary = {k: v for k, v in r.items()}
summary.update({"method": METHOD, "n_chunks": len(chunks), "words_mean": statistics.mean(words),
                "words_median": statistics.median(words), "fallback_sheets": fallback,
                "elapsed_s": round(time.time() - t0)})
json.dump({f"{METHOD}/hybrid_rrf": details}, open(os.path.join(C.OUT, f"{tag}_details.json"), "w", encoding="utf-8"))
json.dump(summary, open(os.path.join(C.OUT, f"{tag}_summary.json"), "w", encoding="utf-8"), indent=1)
log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()
                if k != "fallback_sheets"}, indent=1))
