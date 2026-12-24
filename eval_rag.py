"""RAG evaluation: compare retrieval quality across chunking methods.

Chunking methods (internal):
  (a) Graph-based -- chunks from chunk_builder.extract_chunks
  (b) Naive row-based -- one chunk per spreadsheet row
  (c) Single-cell -- each non-empty cell = one chunk (no context)

  Oracle methods (no GNN; chunk from whatever labels exist in the per-sheet JSON):
  graph_gold, graph_row_gold, graph_kg_gold — same queries and metrics as model runs.

  **Drive + service account:** Structure JSONs live under ``rag_eval/labeled_structure/``.
  For batch eval, run ``python eval_rag.py --pull-drive`` first (or use the app) so files
  mirror to ``data/rag_eval_labeled/``. Share the ``rag_eval`` folder with the labeler
  service account email (read-only is enough for download).

  **When this is a true "human structure" upper bound:** sheet JSON must contain real
  table-structure labels (``header``, ``value``, ``metadata``, ``table`` ids, etc.). The
  usual ``rag_eval_cache`` from raw xlsx download is often **unlabeled**, so oracle
  then does *not* represent gold structure—only "chunk without running the GNN." To
  measure oracle vs models, use labeled exports for the same ``sheet_id`` keys as your
  RAG eval held-out sheets (replace or augment cache files, or use ``data/labeled/``).

External baseline methods (via rag_baselines.py):
  pandas, BeautifulSoup, lxml, unstructured, LlamaSheets, Calamari

Evaluation dimensions:
  1. Retrieval quality: Recall@K, MRR (answer value in retrieved chunks)
  2. Source cell accuracy: Source Recall@K, Source MRR (correct cell retrieved)
  3. LLM-as-a-judge: answer generation + correctness scoring
  4. (Learned graph methods) Structure vs human labels: levels 1–4 via ``evaluate_sheet``,
     saved to ``data/rag_eval_structure_metrics.json`` (see ``rag_structure_rag_analysis.py`` for joins).
  5. (Learned graph methods) ``predict_sheet`` wall time per held-out sheet; aggregates
     (mean/p95 ms per graph node, throughput) in ``inference_timing`` on the same JSON entry.
     First sheet may include one-off CPU/GPU warmup — interpret percentiles accordingly.
     When structure metrics are recomputed, the new entry is merged with the previous one so
     ``inference_timing_per_sheet`` (and other extra keys) are not dropped unless this run
     saves a fresh per-sheet list with ``--save-structure-details``.

Usage:
    python eval_rag.py                          # run on rag_eval_dataset.json
    python eval_rag.py --queries path/to.json   # custom query file
    python eval_rag.py --methods graph,pandas   # specific methods only
    python eval_rag.py --fill-missing-keys pandas/hybrid_rrf  # batched checkpoints + rate limits
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Set

import numpy as np

import config
import rag_eval_storage
from chunk_builder import extract_chunks, extract_row_chunks, chunk_to_text
from evaluate import evaluate_sheet, naive_flat_chunks
from label_utils import is_data_label

logger = logging.getLogger("eval_rag")


def _load_embed_model():
    from embed_text import _get_model
    return _get_model()


def _embed_texts(model, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Embed a list of texts using E5.  Returns (N, 768) float32 array."""
    prefixed = [f"query: {t}" if t else "" for t in texts]
    vecs = model.encode(
        prefixed, batch_size=batch_size,
        show_progress_bar=False, normalize_embeddings=True,
    )
    return np.array(vecs, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# Internal chunking methods (return chunks with positional metadata)
# ═══════════════════════════════════════════════════════════════════════════

# Sheets above this cell count use naive chunking directly (avoids OS OOM kill
# which cannot be caught by Python try/except).  Sheets below this threshold
# attempt GNN prediction with a fallback to naive on RuntimeError/MemoryError.
GNN_CELL_LIMIT = 3000


def _rag_grid_cell_counts(grid: dict) -> tuple[int, int]:
    """Return (n_json_cells, n_graph_nodes).

    ``n_graph_nodes`` matches ``predict_sheet`` nodes: cells with non-empty ``value``.
    ``n_json_cells`` is ``len(cells)`` on the grid dict.
    """
    cells = grid.get("cells") or []
    n_json = len(cells)
    n_graph = sum(1 for c in cells if (c.get("value") or "") != "")
    return n_json, n_graph


def _aggregate_predict_timing(
    per_sheet: list[dict[str, Any]],
    *,
    n_skipped_limit: int = 0,
    stats_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate wall-clock ``predict_sheet`` timings into JSON-serialisable metrics.

    ``per_sheet`` is the full list of attempts (for counts). ``stats_rows``, if set,
    is the subset used for mean / percentiles (e.g. exclude the first sheet for warmup).
    """
    rows_stats = stats_rows if stats_rows is not None else per_sheet
    ok_rows = [r for r in rows_stats if r.get("success")]
    n_failed = sum(1 for r in per_sheet if not r.get("skipped_limit") and not r.get("success"))

    def _ms_per_node(r: dict) -> float:
        n = max(int(r.get("n_graph_nodes") or 0), 1)
        return float(r["elapsed_s"]) * 1000.0 / n

    def _ms_per_json(r: dict) -> float:
        n = max(int(r.get("n_json_cells") or 0), 1)
        return float(r["elapsed_s"]) * 1000.0 / n

    ms_nodes = [_ms_per_node(r) for r in ok_rows]
    ms_json = [_ms_per_json(r) for r in ok_rows]
    total_s = sum(float(r["elapsed_s"]) for r in ok_rows)
    total_nodes = sum(int(r.get("n_graph_nodes") or 0) for r in ok_rows)

    def _pctl(arr: list[float], q: float) -> float | None:
        if not arr:
            return None
        return float(np.percentile(np.array(arr, dtype=np.float64), q))

    out: dict[str, Any] = {
        "n_sheets_attempted": len(per_sheet),
        "n_sheets_used_for_percentiles": len(rows_stats),
        "n_sheets_predict_ok": len(ok_rows),
        "n_sheets_predict_failed": n_failed,
        "n_sheets_skipped_gnn_cell_limit": int(n_skipped_limit),
        "predict_total_s": round(total_s, 4) if ok_rows else None,
        "total_graph_nodes": int(total_nodes) if ok_rows else None,
        "throughput_nodes_per_s": round(total_nodes / total_s, 2) if ok_rows and total_s > 0 else None,
        "mean_ms_per_graph_node": round(float(np.mean(ms_nodes)), 3) if ms_nodes else None,
        "p50_ms_per_graph_node": (round(v, 3) if (v := _pctl(ms_nodes, 50)) is not None else None),
        "p95_ms_per_graph_node": (round(v, 3) if (v := _pctl(ms_nodes, 95)) is not None else None),
        "mean_ms_per_json_cell": round(float(np.mean(ms_json)), 3) if ms_json else None,
        "p95_ms_per_json_cell": (round(v, 3) if (v := _pctl(ms_json, 95)) is not None else None),
    }
    return out


def _predict_and_label(
    grid_data: dict,
    model=None,
    *,
    sheet_id: str | None = None,
    pred_cache: dict[str, list[dict] | None] | None = None,
) -> dict:
    """Run GNN prediction on raw grid data and return a labeled copy.

    Merges predicted labels + table IDs back into the cell dicts so that
    extract_chunks() / build_knowledge_graph() can operate on them.
    Returns grid_data unchanged if prediction fails (OOM, etc.).

    If ``pred_cache`` is provided with ``sheet_id``, uses cached predictions from
    :func:`_fill_prediction_cache` (single inference per sheet per architecture).
    """
    n_cells = len(grid_data.get("cells", []))

    from predict import predict_sheet

    if pred_cache is not None and sheet_id is not None and sheet_id in pred_cache:
        predictions = pred_cache[sheet_id]
    else:
        try:
            predictions = predict_sheet(grid_data, model_override=model)
        except (RuntimeError, MemoryError) as e:
            logger.warning("GNN prediction failed on sheet with %d cells: %s", n_cells, e)
            import gc; gc.collect()
            return grid_data

    if not predictions:
        return grid_data

    pred_map = {(p["row"], p["col"]): p for p in predictions}
    labeled_cells = []
    for c in grid_data["cells"]:
        cell = dict(c)
        pred = pred_map.get((c["row"], c["col"]))
        if pred:
            cell["label"] = pred["label"]
            cell["table"] = pred.get("table", 1)
            cell["confidence"] = pred.get("confidence", 0.0)
        else:
            cell["label"] = "empty"
            cell["table"] = 0
        labeled_cells.append(cell)

    labeled = dict(grid_data)
    labeled["cells"] = labeled_cells
    return labeled


def _fill_prediction_cache(
    sheet_data: dict[str, dict],
    model,
    log: Callable[[str], None] | None = None,
    *,
    timing_exclude_first_sheet: bool = False,
) -> tuple[dict[str, list[dict] | None], dict[str, Any]]:
    """One ``predict_sheet`` per held-out sheet (under GNN_CELL_LIMIT).

    Returns ``(pred_cache, timing_bundle)`` where ``timing_bundle`` has keys
    ``aggregate`` (from :func:`_aggregate_predict_timing`) and ``per_sheet`` (list of
    per-attempt records for optional persistence / debugging).
    """
    from predict import predict_sheet

    cache: dict[str, list[dict] | None] = {}
    per_sheet: list[dict[str, Any]] = []
    n_skipped_limit = 0

    for sheet_id, data in sheet_data.items():
        n_json, n_graph = _rag_grid_cell_counts(data)
        # Gate on n_graph (non-empty cells = the actual GNN node count) not n_json
        # (len(cells) includes empty cells). predict_sheet + training both build nodes
        # from non-empty cells only, so a sparse sheet (e.g. 127926 grid cells but 106
        # populated) is a tiny 106-node graph and must NOT be skipped.
        if n_graph > GNN_CELL_LIMIT:
            cache[sheet_id] = None
            n_skipped_limit += 1
            continue
        t0 = time.perf_counter()
        try:
            p = predict_sheet(data, model_override=model)
            elapsed = time.perf_counter() - t0
            cache[sheet_id] = p if p else None
            success = bool(p)
            per_sheet.append({
                "sheet_id": sheet_id,
                "elapsed_s": round(elapsed, 6),
                "n_json_cells": n_json,
                "n_graph_nodes": n_graph,
                "success": success,
                "skipped_limit": False,
                "ms_per_graph_node": round(elapsed * 1000.0 / max(n_graph, 1), 4),
                "ms_per_json_cell": round(elapsed * 1000.0 / max(n_json, 1), 4),
            })
        except (RuntimeError, MemoryError) as e:
            elapsed = time.perf_counter() - t0
            if log:
                log(f"  predict_sheet failed {sheet_id[:40]}... ({n_graph} nodes): {e}")
            logger.warning("predict_sheet failed on %s: %s", sheet_id, e)
            import gc; gc.collect()
            cache[sheet_id] = None
            per_sheet.append({
                "sheet_id": sheet_id,
                "elapsed_s": round(elapsed, 6),
                "n_json_cells": n_json,
                "n_graph_nodes": n_graph,
                "success": False,
                "skipped_limit": False,
                "error": str(e),
                "ms_per_graph_node": round(elapsed * 1000.0 / max(n_graph, 1), 4),
                "ms_per_json_cell": round(elapsed * 1000.0 / max(n_json, 1), 4),
            })

    stats_rows = per_sheet
    if timing_exclude_first_sheet and len(per_sheet) > 1:
        stats_rows = per_sheet[1:]
    agg = _aggregate_predict_timing(
        per_sheet, n_skipped_limit=n_skipped_limit, stats_rows=stats_rows,
    )
    bundle = {"aggregate": agg, "per_sheet": per_sheet}
    if log:
        if per_sheet:
            a = agg
            log(
                f"  predict_sheet timing: total={a.get('predict_total_s')}s "
                f"ok={a.get('n_sheets_predict_ok')}/{a.get('n_sheets_attempted')} "
                f"mean_ms/node={a.get('mean_ms_per_graph_node')} "
                f"p95_ms/node={a.get('p95_ms_per_graph_node')} "
                f"nodes/s={a.get('throughput_nodes_per_s')} "
                f"skipped_limit={a.get('n_sheets_skipped_gnn_cell_limit')}"
            )
        else:
            log(
                f"  predict_sheet timing: no predict attempts "
                f"(skipped GNN_CELL_LIMIT={n_skipped_limit} / {len(sheet_data)} sheets)"
            )

    return cache, bundle


def _aggregate_structure_sheet_results(rows: list[dict]) -> dict[str, float | None]:
    """Macro mean (equal weight per sheet) over ``evaluate_sheet`` outputs."""

    def _mean(getter: Callable[[dict], float | None]) -> float | None:
        vals = [getter(r) for r in rows]
        nums = [float(v) for v in vals if v is not None and isinstance(v, (int, float))]
        if not nums:
            return None
        return sum(nums) / len(nums)

    if not rows:
        return {}

    out: dict[str, float | None] = {}
    out["level1_macro_f1"] = _mean(lambda r: r.get("level1", {}).get("macro_f1"))
    out["level1_weighted_f1"] = _mean(lambda r: r.get("level1", {}).get("weighted_f1"))
    out["level2_macro_f1"] = _mean(lambda r: r.get("level2", {}).get("macro_f1"))
    out["level3_joint_accuracy"] = _mean(lambda r: r.get("level3", {}).get("joint_accuracy"))
    out["level3_ari"] = _mean(lambda r: r.get("level3", {}).get("ari"))
    l4k = (
        "chunk_f1", "chunk_precision", "chunk_recall", "soft_chunk_f1",
        "chunk_answerability", "soft_chunk_answerability", "soft_mean_iou",
    )
    for k in l4k:
        out[f"level4_{k}"] = _mean(lambda r, kk=k: r.get("level4", {}).get(kk))

    return out


def _compute_structure_vs_gold_for_arch(
    sheet_data: dict[str, dict],
    pred_cache: dict[str, list[dict] | None],
    *,
    save_per_sheet: bool = False,
) -> dict[str, Any]:
    """Run ``evaluate_sheet`` on sheets that have human RAG structure labels."""
    per_eval: list[dict] = []
    sheet_ids_used: list[str] = []
    skipped_no_gold: list[str] = []
    skipped_no_pred: list[str] = []

    for sheet_id, data in sheet_data.items():
        if not _grid_has_rag_structure_labels(data):
            skipped_no_gold.append(sheet_id)
            continue
        preds = pred_cache.get(sheet_id)
        if not preds:
            skipped_no_pred.append(sheet_id)
            continue
        ev = evaluate_sheet(data, preds)
        if not ev:
            skipped_no_pred.append(sheet_id)
            continue
        sheet_ids_used.append(sheet_id)
        per_eval.append(ev)

    agg = _aggregate_structure_sheet_results(per_eval) if per_eval else {}

    meta: dict[str, Any] = {
        "n_sheets_with_gold": len(sheet_ids_used),
        "sheet_ids_evaluated": sheet_ids_used,
        "skipped_no_structure_labels": skipped_no_gold,
        "skipped_no_predictions_or_empty_eval": skipped_no_pred,
        "aggregates": agg,
    }
    if save_per_sheet and per_eval:
        meta["_per_sheet"] = [
            {"sheet_id": sid, "levels": row} for sid, row in zip(sheet_ids_used, per_eval)
        ]
    return meta


def _load_rag_structure_metrics_doc() -> dict[str, Any]:
    p = config.RAG_EVAL_STRUCTURE_METRICS
    if not p.exists():
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _write_rag_structure_metrics_doc(doc: dict[str, Any]) -> None:
    path = config.RAG_EVAL_STRUCTURE_METRICS
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, default=str)


def _should_skip_structure_resume(
    method_key_base: str,
    resume: bool,
    existing: dict[str, Any],
    force: bool,
) -> bool:
    if force or not resume:
        return False
    entry = existing.get(method_key_base)
    if not isinstance(entry, dict):
        return False
    if entry.get("error"):
        return False
    agg = entry.get("aggregates")
    if isinstance(agg, dict) and agg.get("level4_chunk_f1") is not None:
        return True
    if isinstance(agg, dict) and entry.get("n_sheets_with_gold", 0) == 0:
        return True
    return False


def _graph_chunks(
    grid_data: dict,
    model=None,
    *,
    sheet_id: str = "",
    pred_cache: dict[str, list[dict] | None] | None = None,
) -> list[dict]:
    """Run GNN prediction → structured chunking (value + header paths)."""
    labeled = _predict_and_label(
        grid_data, model=model,
        sheet_id=sheet_id or None, pred_cache=pred_cache,
    )
    chunks = extract_chunks(labeled)
    result = []
    for c in chunks:
        text = chunk_to_text(c)
        if text:
            pos = c.get("position", {})
            result.append({
                "text": text,
                "method": "graph",
                "row": pos.get("row"),
                "col": pos.get("col"),
            })
    if not result:
        return _naive_chunks(labeled)
    return result


def _graph_row_chunks(
    grid_data: dict,
    model=None,
    *,
    sheet_id: str = "",
    pred_cache: dict[str, list[dict] | None] | None = None,
) -> list[dict]:
    """Run GNN prediction → row-based structured chunking."""
    labeled = _predict_and_label(
        grid_data, model=model,
        sheet_id=sheet_id or None, pred_cache=pred_cache,
    )
    chunks = extract_row_chunks(labeled)
    result = []
    for c in chunks:
        text = c.get("text", "")
        if text:
            pos = c.get("position", {})
            result.append({
                "text": text,
                "method": "graph_row",
                "row": pos.get("row"),
                "col": pos.get("col"),
            })
    if not result:
        return _naive_chunks(labeled)
    return result


def _remap_depth_labels(cells: list[dict], mode: str) -> list[dict]:
    """Collapse header-depth labels for the depth ablation.

    ``flat``    → every col/row header level becomes level 1 (models a flat
                  cell-typer: DeEx/TUTA/Ghasemi-Gol Top/Left-Attribute).
    ``coarse2`` → level 1 stays; levels 2+ merge into level 2 (models DECO's
                  Header vs GroupHeader 2-tier cap).
    Only the depth index is changed; which cells are headers/values is untouched.
    """
    for c in cells:
        lb = c.get("label") or ""
        for pref in ("col_header_", "row_header_"):
            if lb.startswith(pref):
                lvl = lb[len(pref):]
                if mode == "flat":
                    c["label"] = pref + "1"
                elif mode == "coarse2":
                    c["label"] = pref + ("1" if lvl == "1" else "2")
                break
    return cells


def _graph_row_remap_chunks(
    grid_data: dict, model, sheet_id: str,
    pred_cache: dict[str, list[dict] | None] | None, mode: str, method_name: str,
) -> list[dict]:
    """graph_row with header depth collapsed (``flat`` / ``coarse2``) before chunking."""
    labeled = _predict_and_label(
        grid_data, model=model, sheet_id=sheet_id or None, pred_cache=pred_cache,
    )
    labeled = dict(labeled)
    labeled["cells"] = _remap_depth_labels([dict(c) for c in labeled["cells"]], mode)
    chunks = extract_row_chunks(labeled)
    result = []
    for c in chunks:
        text = c.get("text", "")
        if text:
            pos = c.get("position", {})
            result.append({
                "text": text, "method": method_name,
                "row": pos.get("row"), "col": pos.get("col"),
            })
    if not result:
        return _naive_chunks(labeled)
    return result


def _graph_row_merged_chunks(
    grid_data: dict, model, sheet_id: str,
    pred_cache: dict[str, list[dict] | None] | None,
    method_name: str = "graph_row_merged",
) -> list[dict]:
    """graph_row, but STC-style: merge consecutive per-row chunks up to a token
    budget and state sheet/table metadata ONCE per merged chunk (not per row).
    Isolates the chunk-granularity / metadata-repetition factor from role quality.
    """
    from chunk_builder import extract_row_chunks

    budget = int(os.environ.get("GRAPH_MERGE_BUDGET", "200"))
    labeled = _predict_and_label(
        grid_data, model=model, sheet_id=sheet_id or None, pred_cache=pred_cache,
    )
    row_chunks = extract_row_chunks(labeled)
    if not row_chunks:
        return _naive_chunks(labeled)

    # extract_row_chunks renders each row into ``text`` with a repeated "\nMetadata:"
    # block. Keep the metadata but state it ONCE per merged chunk, at the BOTTOM, so
    # it does not dominate retrieval; strip the repeated copy from each row body.
    meta_suffix = ""
    for rc in row_chunks:
        t = rc.get("text", "")
        if "\nMetadata:" in t:
            meta_suffix = "Metadata:" + t.split("\nMetadata:", 1)[1].strip()
            break

    rendered = []
    for rc in row_chunks:
        t = rc.get("text", "")
        body = t.split("\nMetadata:", 1)[0].rstrip()
        if body:
            rendered.append((rc.get("position", {}).get("row"), body))

    result: list[dict] = []
    cur: list[str] = []
    cur_words = 0
    cur_first = None

    def _flush():
        nonlocal cur, cur_words, cur_first
        if not cur:
            return
        body = "\n---\n".join(cur)
        text = (body + "\n\n" + meta_suffix) if meta_suffix else body
        result.append({"text": text, "method": method_name, "row": cur_first, "col": None})
        cur, cur_words, cur_first = [], 0, None

    for row, t in rendered:
        w = len(t.split())
        if cur and cur_words + w > budget:
            _flush()
        if cur_first is None:
            cur_first = row
        cur.append(t)
        cur_words += w
    _flush()
    return result if result else _naive_chunks(labeled)


# "same as above" repeat markers. "" (blank) is a value-ditto ONLY for the section
# label (sparse group headers are stated once); for column VALUES a blank means missing
# data, so it is never forward-filled (would inject wrong values on multi-table sheets).
_GRAPH_DITTO = {"", "----", "-", '"', "do", "same", "''"}
_GRAPH_VAL_DITTO = {"----", '"', "do", "same", "''"}


def _graph_ffill_rows(row_chunks):
    """For compact_ffill: forward-fill (a) per-column ditto VALUES and (b) the
    SECTION/group label, so each row line is self-contained. The section is filled
    ONLY on tables where row_header is SPARSE (density <0.5 -> a grouping header stated
    once, e.g. a brand spanning rows); on DENSE tables row_header is a per-row KEY,
    used inline for its own row and never inherited (avoids mislabeling rows on
    QuickFacts / multi-table sheets). Returns rows of {row, tid, title, section, pairs}."""
    from collections import defaultdict
    tot = defaultdict(int)
    present = defaultdict(int)
    for rc in row_chunks:
        tid = rc.get("table")
        tot[tid] += 1
        rh = (rc.get("row_header") or "").strip()
        if rh and rh not in _GRAPH_DITTO:
            present[tid] += 1
    sparse = {tid: (present[tid] / tot[tid] < 0.5) for tid in tot}

    def _title_of(rc):
        for ln in (rc.get("text") or "").split("\n"):
            s = ln.strip()
            if s.startswith("Table:"):
                return s[len("Table:"):].strip()
        return ""

    out = []
    last_section = ""
    last_by_col: dict = {}
    cur_table = object()
    for rc in row_chunks:
        tid = rc.get("table")
        if tid != cur_table:
            cur_table = tid
            last_section = ""
            last_by_col = {}
        rh = (rc.get("row_header") or "").strip()
        rh_real = rh and rh not in _GRAPH_DITTO
        if sparse.get(tid, True):
            if rh_real:
                last_section = rh
            section = last_section
        else:
            section = rh if rh_real else ""
        pairs = []
        for c, v in zip(rc.get("col_headers") or [], rc.get("values") or []):
            v = ("" if v is None else str(v)).strip()
            if v in _GRAPH_VAL_DITTO:
                v = last_by_col.get(c, "")
            elif v not in _GRAPH_DITTO:
                last_by_col[c] = v
            if v and v not in _GRAPH_DITTO:
                pairs.append((str(c).strip(), v))
        out.append({
            "row": rc.get("position", {}).get("row"),
            "tid": tid, "table": _title_of(rc),
            "section": section, "pairs": pairs,
        })
    return out


def _graph_ffill_chunks(row_chunks, method_name, budget):
    """compact_ffill renderer: minimal superset of base compact (merge rows to word
    budget, title once, metadata suffix at bottom) whose only change is that each row
    line has ditto (----) resolved and its sparse group label forward-filled as a
    [Group] prefix. Wins on nested-record sheets; see render-variant findings."""
    meta_suffix = ""
    for rc in row_chunks:
        t = rc.get("text", "")
        if "\nMetadata:" in t:
            block = t.split("\nMetadata:", 1)[1].strip()
            meta_suffix = "Metadata: " + " | ".join(
                ln.strip() for ln in block.split("\n") if ln.strip())
            break
    rows = _graph_ffill_rows(row_chunks)
    seq = []
    for r in rows:
        body = " | ".join(f"{c}: {v}" for c, v in r["pairs"])
        if not body:
            continue
        grp = f"[{r['section']}] " if r["section"] else ""
        seq.append((r["tid"], r["table"], grp + body))
    res: list[dict] = []
    cur: list[str] = []
    cur_w = 0
    cur_tid = object()
    cur_title = None

    def _flush():
        nonlocal cur, cur_w, cur_tid, cur_title
        if cur:
            head = f"Table: {cur_title}\n" if cur_title else ""
            text = head + "\n".join(cur) + (("\n\n" + meta_suffix) if meta_suffix else "")
            res.append({"text": text, "method": method_name, "row": None, "col": None})
        cur, cur_w, cur_tid, cur_title = [], 0, object(), None

    for tid, title, line in seq:
        w = len(line.split())
        if cur and cur_w + w > budget:
            _flush()
        if not cur:
            cur_tid, cur_title = tid, title
        cur.append(line)
        cur_w += w
    _flush()
    return res


def _graph_row_compact_chunks(
    grid_data: dict, model, sheet_id: str,
    pred_cache: dict[str, list[dict] | None] | None,
    method_name: str = "graph_row_compact",
) -> list[dict]:
    """graph_row rendered as compactly as STC: one line per row, the table title
    stated once per merged chunk, metadata once at the bottom. Isolates learned
    roles vs STC's first-row-header heuristic at matched chunk granularity.

    Set ``GRAPH_FFILL=1`` to use the compact_ffill variant (ditto resolved + sparse
    group labels forward-filled per row) — wins on nested-record sheets; default off
    keeps the base compact behaviour."""
    from chunk_builder import extract_row_chunks

    budget = int(os.environ.get("GRAPH_MERGE_BUDGET", "200"))
    labeled = _predict_and_label(
        grid_data, model=model, sheet_id=sheet_id or None, pred_cache=pred_cache,
    )
    row_chunks = extract_row_chunks(labeled)
    if not row_chunks:
        return _naive_chunks(labeled)

    if os.environ.get("GRAPH_FFILL", "").strip() in ("1", "true", "True"):
        out = _graph_ffill_chunks(row_chunks, method_name, budget)
        return out if out else _naive_chunks(labeled)

    meta_suffix = ""
    for rc in row_chunks:
        t = rc.get("text", "")
        if "\nMetadata:" in t:
            block = t.split("\nMetadata:", 1)[1].strip()
            meta_suffix = "Metadata: " + " | ".join(
                ln.strip() for ln in block.split("\n") if ln.strip()
            )
            break

    def _compact(t: str):
        body = t.split("\nMetadata:", 1)[0]
        title, lines = "", []
        for ln in body.split("\n"):
            s = ln.strip()
            if not s or s.startswith("Sheet:"):
                continue
            if s.startswith("Table:"):
                title = s[len("Table:"):].strip()
                continue
            lines.append(s)
        return title, " | ".join(lines)

    rendered = []
    for rc in row_chunks:
        title, line = _compact(rc.get("text", ""))
        if line:
            rendered.append((rc.get("position", {}).get("row"), title, line))

    result: list[dict] = []
    cur: list[str] = []
    cur_words = 0
    cur_first = None
    cur_title = None

    def _flush():
        nonlocal cur, cur_words, cur_first, cur_title
        if not cur:
            return
        head = f"Table: {cur_title}\n" if cur_title else ""
        text = head + "\n".join(cur) + (("\n\n" + meta_suffix) if meta_suffix else "")
        result.append({"text": text, "method": method_name, "row": cur_first, "col": None})
        cur, cur_words, cur_first, cur_title = [], 0, None, None

    for row, title, line in rendered:
        w = len(line.split())
        if cur and cur_words + w > budget:
            _flush()
        if cur_first is None:
            cur_first = row
        if cur_title is None:
            cur_title = title
        cur.append(line)
        cur_words += w
    _flush()
    return result if result else _naive_chunks(labeled)


def _graph_kg_chunks(
    grid_data: dict,
    model=None,
    *,
    sheet_id: str = "",
    pred_cache: dict[str, list[dict] | None] | None = None,
) -> list[dict]:
    """Run GNN prediction → knowledge graph → graph-walk chunking."""
    from chunk_builder import build_knowledge_graph, generate_chunks_from_graph

    labeled = _predict_and_label(
        grid_data, model=model,
        sheet_id=sheet_id or None, pred_cache=pred_cache,
    )
    sheet_name = labeled.get("sheet_name", "")
    G = build_knowledge_graph(labeled["cells"], sheet_name)
    kg_chunks = generate_chunks_from_graph(G, sheet_name)
    result = []
    for c in kg_chunks:
        if c.get("text"):
            result.append({
                "text": c["text"],
                "method": "graph_kg",
                "row": None,
                "col": None,
            })
    if not result:
        return _naive_chunks(labeled)
    return result


# ── Oracle chunking (human labels from cached JSON; no _predict_and_label) ──


def _graph_chunks_gold(grid_data: dict) -> list[dict]:
    """Structured graph chunks using labels in ``grid_data`` as-is (oracle / upper bound)."""
    chunks = extract_chunks(dict(grid_data))
    result = []
    for c in chunks:
        text = chunk_to_text(c)
        if text:
            pos = c.get("position", {})
            result.append({
                "text": text,
                "method": "graph_gold",
                "row": pos.get("row"),
                "col": pos.get("col"),
            })
    if not result:
        return _naive_chunks(dict(grid_data))
    return result


def _corrupt_gold_labels(grid_data: dict) -> dict:
    """Per-role ablation hook: demote a fraction of the cells labelled ``CORRUPT_ROLE``
    to a generic class (``CORRUPT_TARGET``, default ``value``), simulating an architecture
    that failed to recover that role. Deterministic per (seed, sheet, role). No-op unless
    ``CORRUPT_ROLE`` is set. Never mutates the cached grid (copies chosen cells)."""
    role = os.environ.get("CORRUPT_ROLE", "").strip()
    if not role:
        return grid_data
    frac = float(os.environ.get("CORRUPT_FRAC", "1.0"))
    seed = os.environ.get("CORRUPT_SEED", "0")
    target = os.environ.get("CORRUPT_TARGET", "value").strip()
    import random as _rnd
    cells = grid_data.get("cells", [])
    idxs = [i for i, c in enumerate(cells) if c.get("label") == role]
    if not idxs:
        return grid_data
    k = int(round(frac * len(idxs)))
    if k <= 0:
        return grid_data
    sid = str((grid_data.get("source") or {}).get("drive_file_id")
              or grid_data.get("sheet_name") or "")
    rng = _rnd.Random(f"{seed}:{sid}:{role}")
    chosen = set(idxs) if k >= len(idxs) else set(rng.sample(idxs, k))
    new_cells = [dict(c, label=target) if i in chosen else c for i, c in enumerate(cells)]
    return dict(grid_data, cells=new_cells)


def _graph_row_chunks_gold(grid_data: dict) -> list[dict]:
    """Row chunks from human labels only (oracle). Honors the CORRUPT_ROLE ablation hook."""
    grid_data = _corrupt_gold_labels(grid_data)
    chunks = extract_row_chunks(dict(grid_data))
    result = []
    for c in chunks:
        text = c.get("text", "")
        if text:
            pos = c.get("position", {})
            result.append({
                "text": text,
                "method": "graph_row_gold",
                "row": pos.get("row"),
                "col": pos.get("col"),
            })
    if not result:
        return _naive_chunks(dict(grid_data))
    return result


def _graph_kg_chunks_gold(grid_data: dict) -> list[dict]:
    """KG walk chunks from human labels only (oracle)."""
    from chunk_builder import build_knowledge_graph, generate_chunks_from_graph

    labeled = dict(grid_data)
    sheet_name = labeled.get("sheet_name", "") or labeled.get("source", {}).get("sheet_name", "")
    G = build_knowledge_graph(labeled["cells"], sheet_name)
    kg_chunks = generate_chunks_from_graph(G, sheet_name)
    result = []
    for c in kg_chunks:
        if c.get("text"):
            result.append({
                "text": c["text"],
                "method": "graph_kg_gold",
                "row": None,
                "col": None,
            })
    if not result:
        return _naive_chunks(labeled)
    return result


def _naive_chunks(labeled_data: dict) -> list[dict]:
    cells = labeled_data["cells"]
    sheet = labeled_data.get("sheet_name", labeled_data.get("source", {}).get("sheet_name", ""))
    return naive_flat_chunks(cells, sheet)


def _single_cell_chunks(labeled_data: dict) -> list[dict]:
    cells = labeled_data["cells"]
    chunks = []
    for c in cells:
        val = c.get("value", "").strip()
        if val:
            chunks.append({"text": val, "method": "single_cell",
                           "row": c["row"], "col": c["col"]})
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# Retrieval strategies
# ═══════════════════════════════════════════════════════════════════════════

RETRIEVAL_STRATEGIES = ["vector", "bm25", "hybrid_rrf", "hybrid_rrf_rerank"]
DEFAULT_RETRIEVAL_STRATEGIES = ["vector", "bm25", "hybrid_rrf"]


def _build_faiss_index(embeddings: np.ndarray):
    """Build a FAISS inner-product index."""
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def _retrieve_vector(index, query_vec: np.ndarray, k: int = 10) -> list[int]:
    """Return top-K indices via dense vector similarity."""
    D, I = index.search(query_vec.reshape(1, -1), k)
    return [int(idx) for idx in I[0] if idx >= 0]


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercasing tokenizer for BM25."""
    import re
    return re.findall(r"\w+", text.lower())


def _build_bm25_index(texts: list[str]):
    """Build a BM25 index over tokenized chunk texts."""
    from rank_bm25 import BM25Okapi
    tokenized = [_tokenize(t) for t in texts]
    return BM25Okapi(tokenized)


def _retrieve_bm25(bm25_index, query: str, k: int = 10) -> list[int]:
    """Return top-K indices via BM25 keyword matching."""
    scores = bm25_index.get_scores(_tokenize(query))
    top_k = np.argsort(scores)[::-1][:k]
    return [int(idx) for idx in top_k if scores[idx] > 0]


def _retrieve_hybrid_rrf(
    faiss_index, query_vec: np.ndarray,
    bm25_index, query_text: str,
    k: int = 10, rrf_k: int = 60,
) -> list[int]:
    """Reciprocal Rank Fusion of vector + BM25 results."""
    vec_ids = _retrieve_vector(faiss_index, query_vec, k=k * 2)
    bm25_ids = _retrieve_bm25(bm25_index, query_text, k=k * 2)

    rrf_scores: dict[int, float] = {}
    for rank, idx in enumerate(vec_ids):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (rrf_k + rank + 1)
    for rank, idx in enumerate(bm25_ids):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (rrf_k + rank + 1)

    ranked = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
    return ranked[:k]


def _retrieve_hybrid_rrf_rerank(
    faiss_index,
    query_vec: np.ndarray,
    bm25_index,
    query_text: str,
    chunk_embs: np.ndarray,
    k: int = 10,
    pool_factor: int = 4,
    rrf_k: int = 60,
) -> list[int]:
    """RRF fusion for a wide candidate pool, then re-order by dense similarity."""
    pool = max(k * pool_factor, k)
    vec_ids = _retrieve_vector(faiss_index, query_vec, k=pool)
    bm25_ids = _retrieve_bm25(bm25_index, query_text, k=pool)
    rrf_scores: dict[int, float] = {}
    for rank, idx in enumerate(vec_ids):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (rrf_k + rank + 1)
    for rank, idx in enumerate(bm25_ids):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (rrf_k + rank + 1)
    candidates = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:pool]
    if not candidates:
        return []
    q = query_vec.reshape(-1)
    scored = [(float(np.dot(chunk_embs[idx], q)), idx) for idx in candidates]
    scored.sort(reverse=True)
    return [idx for _, idx in scored[:k]]


# ═══════════════════════════════════════════════════════════════════════════
# Source cell matching
# ═══════════════════════════════════════════════════════════════════════════

def _chunk_contains_source(chunk: dict, source_cells: list[dict]) -> bool:
    """Check if a chunk covers any of the expected source cells.

    Two matching strategies (tried in order):
      1. **Value match** — if source cells carry a ``value`` field, check
         whether that value string appears anywhere in the chunk text.
         This works for *all* chunking methods, even those without positional
         metadata (pandas, unstructured, beautifulsoup …).
      2. **Position match** — fall back to row/col matching when chunk has
         positional metadata.
    """
    chunk_text = chunk.get("text", "")
    c_row = chunk.get("row")
    c_col = chunk.get("col")

    for src in source_cells:
        src_val = src.get("value", "")
        if src_val and src_val in chunk_text:
            return True
        s_row, s_col = src.get("row"), src.get("col")
        if c_row is not None and c_row == s_row:
            if c_col is None or c_col == s_col:
                return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
# LLM-as-a-Judge
# ═══════════════════════════════════════════════════════════════════════════

_ANSWER_GEN_PROMPT = """You are answering questions about data in spreadsheets.
Given the following spreadsheet excerpts, answer the question.
Include the specific values and numbers from the data that support your answer.
If you cannot find the answer in the provided excerpts, say "NOT FOUND".

Spreadsheet excerpts:
{chunks}

Question: {question}

Answer:"""

# Single source of truth for LLM judge + human parity UI (see GET /api/rag_eval/judge_rubric).
JUDGE_BINARY_THRESHOLD = 4

JUDGE_RUBRIC: list[dict[str, int | str]] = [
    {
        "score": 1,
        "description": "Completely wrong, contradicts the expected answer, or unrelated",
    },
    {
        "score": 2,
        "description": "Partially related but key facts are wrong or misleading",
    },
    {
        "score": 3,
        "description": "Answers a different aspect of the question, or gives only tangentially related information",
    },
    {
        "score": 4,
        "description": "Correctly answers the core question but with less detail or supporting data than the expected answer",
    },
    {
        "score": 5,
        "description": "Correctly answers the question with equivalent or sufficient detail",
    },
]

JUDGE_IMPORTANT_NOTE = (
    'Important: if the question is yes/no or asks "which one", and the generated answer gives the '
    "correct yes/no/choice, that is at least a 4 even if it omits supporting numbers. "
    "The core answer matters most."
)


def judge_rubric_lines_for_prompt() -> str:
    """Rubric lines embedded in the LLM judge prompt (kept in sync with JUDGE_RUBRIC)."""
    return "\n".join(f"{row['score']} = {row['description']}" for row in JUDGE_RUBRIC)


_JUDGE_PROMPT_TEMPLATE = """You are evaluating whether a generated answer correctly answers the same question as an expected answer.
Both answers refer to data extracted from a spreadsheet.

Expected answer: {expected}
Generated answer: {generated}

Rate the generated answer on a scale of 1-5:
{rubric_lines}

{important}

Respond with ONLY a single integer (1-5)."""


def format_judge_prompt(expected: str, generated: str) -> str:
    """Build the judge LLM prompt from JUDGE_RUBRIC (same text as human-facing rubric)."""
    return _JUDGE_PROMPT_TEMPLATE.format(
        expected=expected,
        generated=generated,
        rubric_lines=judge_rubric_lines_for_prompt(),
        important=JUDGE_IMPORTANT_NOTE,
    )

# NOTE (2026-07): gemini-2.0-flash / -lite are no longer invocable on the
# pentecost-pub Vertex project (404 on generate_content, though they still show
# up in models.list()). The 2.5 family is the available Gemini tier there.
# gemini-2.5-flash overlaps with the ORIGINAL judge panel, so its per-model
# score is the clean comparison anchor against pre-existing rag_eval results.
# (Add gemini-2.5-pro for a stronger third judge if desired.)
# Fully-open, versioned judge panel (served via OpenRouter, provider "open"). Pinned
# open-weight snapshots across four model families -> reproducible and provider-independent,
# unlike the retiring proprietary Gemini/GPT lines. Set OPEN_JUDGE_API_KEY (OpenRouter key);
# base URL defaults to OpenRouter. Verify slugs against openrouter.ai/models if one 404s.
JUDGE_MODELS = [
    ("open", "deepseek/deepseek-v4-flash-0731"),
    ("open", "meta-llama/llama-3.3-70b-instruct"),
    ("open", "qwen/qwen3.7-flash"),
    ("open", "google/gemma-3-27b-it"),
    ("open", "mistralai/mistral-small-24b-instruct-2501"),
]

def _bootstrap_adc_from_base64() -> None:
    """Materialise a base64 service account into an ADC key file, if provided.

    ``genai.Client(vertexai=True, ...)`` authenticates via Application Default
    Credentials (a ``GOOGLE_APPLICATION_CREDENTIALS`` key file, or gcloud ADC).
    Some deployments instead ship the service account as base64 in the
    environment (``GCS_SERVICE_ACCOUNT_JSON_BASE64``) with no key file on disk.
    When no explicit key file is configured, decode that base64 SA to a temp key
    file and point ADC at it so every LLM call in the pipeline can authenticate.
    No-op when an explicit key file already exists or no base64 SA is present, so
    gcloud ADC and real key files keep working unchanged.
    """
    gac = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    if gac and os.path.isfile(gac):
        return
    b64 = os.getenv("GCS_SERVICE_ACCOUNT_JSON_BASE64", "").strip().strip('"').strip("'")
    if not b64:
        return
    import atexit
    import base64
    import tempfile
    try:
        raw = base64.b64decode(b64)
        info = json.loads(raw)
    except Exception:
        logger.warning(
            "GCS_SERVICE_ACCOUNT_JSON_BASE64 is set but is not valid base64 JSON — ignoring"
        )
        return  # malformed base64/JSON -> leave ADC untouched
    fd, path = tempfile.mkstemp(prefix="excel_chunker_vertex_sa_", suffix=".json")
    with os.fdopen(fd, "wb") as fh:
        fh.write(raw)
    atexit.register(lambda: os.path.exists(path) and os.remove(path))
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = path
    pid = info.get("project_id")
    if pid:
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", pid)
    logger.info("Vertex ADC bootstrapped from GCS_SERVICE_ACCOUNT_JSON_BASE64 (project=%s)", pid)


# Materialise the base64 SA (if any) BEFORE reading the project/location below,
# so GOOGLE_CLOUD_PROJECT set from the key file is picked up here.
_bootstrap_adc_from_base64()

_VERTEX_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "example-project")
_VERTEX_LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")

_openai_client = None
_vertex_google_client = None
_anthropic_client = None
_open_judge_client = None


def _has_vertex_credentials() -> bool:
    """Check if Google Cloud / Vertex AI credentials are available."""
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        return True
    try:
        import google.auth
        google.auth.default()
        return True
    except Exception:
        return False


def _gemini_api_key() -> str:
    """Gemini Developer API key (Google AI Studio), if set.

    Lets the same ``gemini-*`` judge/generation models run via an API key when
    the Vertex/GCP path is unavailable — the model IDs are identical, so this is
    still the *same LLMs* as the original runs (AI-Studio vs Vertex serving of
    the same model version may differ marginally).
    """
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def _get_available_judges() -> list[tuple[str, str]]:
    """Return the subset of JUDGE_MODELS whose credentials are available."""
    has_vertex = _has_vertex_credentials() or bool(_gemini_api_key())
    has_openai = bool(os.environ.get("OPENAI_API_KEY"))
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_open = bool(_open_judge_api_key())  # base URL defaults to OpenRouter

    available = []
    for provider, model in JUDGE_MODELS:
        if provider == "vertex_google" and has_vertex:
            available.append((provider, model))
        elif provider == "anthropic" and has_anthropic:
            available.append((provider, model))
        elif provider == "openai" and has_openai:
            available.append((provider, model))
        elif provider == "open" and has_open:
            available.append((provider, model))
    return available


def _call_openai(prompt: str, model: str) -> str:
    global _openai_client
    import openai
    if _openai_client is None:
        oa_to = float(os.environ.get("RAG_EVAL_OPENAI_TIMEOUT_SEC", "120"))
        _openai_client = openai.OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            timeout=max(15.0, oa_to),
        )
    resp = _openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0,
    )
    return resp.choices[0].message.content.strip()


def _open_judge_base_url() -> str:
    """OpenAI-compatible base URL for the open-weight judge provider (e.g. OpenRouter
    https://openrouter.ai/api/v1, Together https://api.together.xyz/v1, Groq
    https://api.groq.com/openai/v1)."""
    return (os.environ.get("OPEN_JUDGE_BASE_URL") or "https://openrouter.ai/api/v1").strip()


def _open_judge_api_key() -> str:
    return (os.environ.get("OPEN_JUDGE_API_KEY") or "").strip()


def _call_open(prompt: str, model: str) -> str:
    """Versioned OPEN-WEIGHT judge (DeepSeek/Llama/Qwen/Gemma/Mistral) served over any
    OpenAI-compatible endpoint (OpenRouter by default). Reproducible, provider-independent
    panel — the model IDs are pinned open snapshots, unlike the retiring proprietary
    Gemini/GPT lines. Uses a direct HTTP POST (requests) to avoid the openai-SDK/httpx
    ``proxies`` version conflict."""
    import time
    import requests
    to = float(os.environ.get("RAG_EVAL_OPEN_TIMEOUT_SEC", "120"))
    url = _open_judge_base_url().rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {_open_judge_api_key()}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0,
        # Prefer high-throughput (paid) upstream providers over rate-limited free ones,
        # so a judge is not perpetually 429'd. Cost is negligible for this judge workload.
        "provider": {"sort": "throughput"},
    }
    # A few QUICK retries only. If an upstream provider keeps 429'ing, fail fast and let
    # the panel average over the judges that did answer (missing one of five is fine) —
    # long backoffs here would erase the concurrency win.
    attempts = int(os.environ.get("RAG_EVAL_OPEN_RETRIES", "3"))
    last = ""
    for i in range(attempts):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=max(15.0, to))
            if r.status_code == 200:
                data = r.json()
                msg = (data.get("choices") or [{}])[0].get("message", {}).get("content")
                if msg:
                    return msg.strip()
                last = f"empty response: {str(data)[:160]}"
            else:
                last = f"HTTP {r.status_code}: {r.text[:160]}"
        except Exception as e:  # network / timeout / json
            last = str(e)[:160]
        if i < attempts - 1:
            time.sleep(0.6 * (i + 1))
    raise RuntimeError(f"{model} failed after {attempts} attempts: {last}")


def _call_vertex_google(prompt: str, model: str) -> str:
    global _vertex_google_client
    from google import genai
    from google.genai.types import GenerateContentConfig, HttpOptions, ThinkingConfig
    if _vertex_google_client is None:
        # Milliseconds; prevents a hung Vertex request from blocking fill for hours.
        timeout_ms = int(os.environ.get("RAG_EVAL_VERTEX_TIMEOUT_MS", "180000"))
        timeout_ms = max(30_000, min(timeout_ms, 600_000))
        http_opts = HttpOptions(timeout=timeout_ms)
        if _has_vertex_credentials():
            _vertex_google_client = genai.Client(
                vertexai=True,
                project=_VERTEX_PROJECT,
                location=_VERTEX_LOCATION,
                http_options=http_opts,
            )
        else:
            api_key = _gemini_api_key()
            if not api_key:
                raise RuntimeError(
                    "No Vertex credentials and no GEMINI_API_KEY/GOOGLE_API_KEY set "
                    "— cannot call gemini models."
                )
            # Gemini Developer API (AI Studio): same model IDs, key-based auth.
            _vertex_google_client = genai.Client(api_key=api_key, http_options=http_opts)
    resp = _vertex_google_client.models.generate_content(
        model=model,
        contents=prompt,
        # gemini-2.5-* default "thinking" spends the output-token budget, truncating the
        # visible answer/judge digit. Disable it and give room for the full answer.
        config=GenerateContentConfig(
            max_output_tokens=1024, temperature=0,
            thinking_config=ThinkingConfig(thinking_budget=0),
        ),
    )
    text = resp.text
    if text is None:
        raise RuntimeError(f"Empty response from {model}")
    return text.strip()


def _call_anthropic(prompt: str, model: str) -> str:
    global _anthropic_client
    import anthropic
    if _anthropic_client is None:
        an_to = float(os.environ.get("RAG_EVAL_ANTHROPIC_TIMEOUT_SEC", "120"))
        _anthropic_client = anthropic.Anthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            timeout=max(15.0, an_to),
        )
    resp = _anthropic_client.messages.create(
        model=model,
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()


_CALL_DISPATCH = {
    "openai": _call_openai,
    "vertex_google": _call_vertex_google,
    "anthropic": _call_anthropic,
    "open": _call_open,
}


_last_llm_monotonic = 0.0


def _call_llm(prompt: str, provider: str, model: str) -> str:
    """Call a single LLM by provider and model name."""
    global _last_llm_monotonic
    fn = _CALL_DISPATCH.get(provider)
    if fn is None:
        raise ValueError(f"Unknown provider: {provider}")
    max_attempts = int(os.environ.get("RAG_EVAL_LLM_MAX_RETRIES", "14"))
    max_attempts = max(4, min(max_attempts, 24))
    cooldown = float(os.environ.get("RAG_EVAL_LLM_COOLDOWN_SEC", "0.4"))
    # The "open" provider (OpenRouter) is called concurrently across the judge panel and
    # handles its own concurrency + quick retry, so skip the global serialising cooldown
    # (meant for Vertex/Gemini limits) AND skip this wrapper's long exponential backoff —
    # a persistently rate-limited judge should fail fast and be omitted, not stall the run.
    if provider == "open":
        cooldown = 0.0
        max_attempts = 1
    for attempt in range(max_attempts):
        if cooldown > 0:
            now = time.monotonic()
            gap = _last_llm_monotonic + cooldown - now
            if gap > 0:
                time.sleep(gap)
        try:
            out = fn(prompt, model)
            if cooldown > 0:
                _last_llm_monotonic = time.monotonic()
            return out
        except Exception as e:
            msg = str(e).lower()
            transient = (
                "429" in msg
                or "resource exhausted" in msg
                or "503" in msg
                or "unavailable" in msg
                or "deadline exceeded" in msg
                or "timeout" in msg
                or "timed out" in msg
                or "readtimeout" in msg.replace(" ", "")
                or type(e).__name__ in ("ReadTimeout", "ConnectTimeout", "TimeoutError", "APITimeoutError")
            )
            if transient and attempt + 1 < max_attempts:
                delay = min(180.0, (2**attempt) * 0.55 + random.random())
                logger.warning(
                    "LLM %s/%s transient error (attempt %s/%s): %s — sleeping %.1fs",
                    provider, model, attempt + 1, max_attempts, e, delay,
                )
                time.sleep(delay)
                continue
            raise


# Answer-GENERATION model — kept INDEPENDENT of the judge panel so that changing the
# judges never changes what produced the answers. All prior results generated answers
# with gemini-2.5-flash (thinking disabled); keep that fixed regardless of JUDGE_MODELS.
GEN_PROVIDER = os.environ.get("RAG_EVAL_GEN_PROVIDER", "vertex_google")
GEN_MODEL = os.environ.get("RAG_EVAL_GEN_MODEL", "gemini-2.5-flash")


def _generate_answer(question: str, chunks: list[str]) -> str:
    """Generate an answer with the fixed generation model (NOT a judge)."""
    chunk_text = "\n---\n".join(chunks[:5])
    prompt = _ANSWER_GEN_PROMPT.format(chunks=chunk_text, question=question)
    return _call_llm(prompt, GEN_PROVIDER, GEN_MODEL)


def _parse_judge_score(response: str) -> int:
    """Extract a 1-5 integer from a judge response."""
    try:
        score = int(response.strip())
        return max(1, min(5, score))
    except (ValueError, TypeError):
        import re
        match = re.search(r"[1-5]", response)
        return int(match.group()) if match else 1


def _judge_answer(expected: str, generated: str) -> dict:
    """Score answer correctness using all available judge models.

    Returns dict with per-model scores and the averaged score.
    """
    if not generated or generated == "NOT FOUND":
        judges = _get_available_judges()
        per_model = {f"{p}/{m}": 1 for p, m in judges} if judges else {}
        return {"score": 1, "per_model": per_model}

    prompt = format_judge_prompt(expected, generated)
    judges = _get_available_judges()
    if not judges:
        raise RuntimeError("No LLM credentials found.")

    scores: dict[str, int] = {}

    def _one(pm):
        provider, model = pm
        key = f"{provider}/{model}"
        try:
            return key, _parse_judge_score(_call_llm(prompt, provider, model))
        except Exception as e:
            logger.warning("Judge %s failed: %s", key, e)
            return key, None

    # Judges are independent → score them concurrently. Safe for the "open" provider
    # (stateless requests, cooldown disabled); Vertex/OpenAI clients are also thread-safe.
    if len(judges) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(judges)) as ex:
            results = list(ex.map(_one, judges))
    else:
        results = [_one(judges[0])]
    for key, sc in results:
        if sc is not None:
            scores[key] = sc

    if not scores:
        return {"score": 1, "per_model": {}}

    avg = sum(scores.values()) / len(scores)
    return {"score": round(avg, 2), "per_model": scores}


# ═══════════════════════════════════════════════════════════════════════════
# Unified evaluation
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_method_v2(
    chunks: list[dict],
    queries: list[dict],
    embed_model,
    retrieval: str = "vector",
    ks: tuple[int, ...] = (1, 5, 10),
    use_llm_judge: bool = False,
    save_details: bool = False,
    _prebuilt_faiss=None,
    _prebuilt_bm25=None,
    _prebuilt_chunk_embs=None,
) -> dict:
    """Evaluate retrieval quality with source accuracy and optional LLM judge.

    Args:
        retrieval: one of "vector", "bm25", "hybrid_rrf", "hybrid_rrf_rerank"
        save_details: if True, ``result["_details"]`` will contain per-query
            data (retrieved chunks, generated answer, per-judge scores).
        _prebuilt_*: optional pre-computed indices to avoid rebuilding across
                     retrieval strategies for the same set of chunks.
    """
    texts = [c.get("text", "") for c in chunks]
    if not texts:
        result = {f"recall@{k}": 0.0 for k in ks}
        result.update({f"source_recall@{k}": 0.0 for k in ks})
        result.update({"mrr": 0.0, "source_mrr": 0.0, "n_chunks": 0})
        if use_llm_judge:
            result.update({"judge_score": 0.0, "judge_binary_acc": 0.0})
        return result

    needs_vector = retrieval in ("vector", "hybrid_rrf", "hybrid_rrf_rerank")
    needs_bm25 = retrieval in ("bm25", "hybrid_rrf", "hybrid_rrf_rerank")

    chunk_embs = _prebuilt_chunk_embs
    faiss_index = _prebuilt_faiss
    bm25_index = _prebuilt_bm25

    if needs_vector and chunk_embs is None:
        chunk_embs = _embed_texts(embed_model, texts)
    if needs_vector and faiss_index is None:
        faiss_index = _build_faiss_index(chunk_embs)
    if needs_bm25 and bm25_index is None:
        bm25_index = _build_bm25_index(texts)

    q_texts = [q["question"] for q in queries]
    q_embs = None
    if needs_vector:
        q_embs = _embed_texts(embed_model, q_texts)

    recalls = {k: 0 for k in ks}
    source_recalls = {k: 0 for k in ks}
    rr_sum = 0.0
    source_rr_sum = 0.0
    judge_scores = []
    per_query_details: list[dict] = []
    llm_jobs: list = []  # (qi, question, retrieved_texts[:5], expected, detail) for phase 2

    n_total = len(queries)
    for qi, q in enumerate(queries):
        expected_answer = q.get("expected_answer", q.get("expected_value", ""))
        source_cells = q.get("source_cells", [])

        if retrieval == "vector":
            valid_indices = _retrieve_vector(faiss_index, q_embs[qi], k=max(ks))
        elif retrieval == "bm25":
            valid_indices = _retrieve_bm25(bm25_index, q["question"], k=max(ks))
        elif retrieval == "hybrid_rrf":
            valid_indices = _retrieve_hybrid_rrf(
                faiss_index, q_embs[qi], bm25_index, q["question"], k=max(ks),
            )
        elif retrieval == "hybrid_rrf_rerank":
            if chunk_embs is None:
                raise ValueError("hybrid_rrf_rerank requires chunk embeddings")
            valid_indices = _retrieve_hybrid_rrf_rerank(
                faiss_index, q_embs[qi], bm25_index, q["question"], chunk_embs, k=max(ks),
            )
        else:
            raise ValueError(f"Unknown retrieval strategy: {retrieval}")

        retrieved_texts = [texts[idx] for idx in valid_indices]
        retrieved_chunks = [chunks[idx] for idx in valid_indices]

        first_answer_hit = None
        for rank, text in enumerate(retrieved_texts, start=1):
            if expected_answer and expected_answer in text:
                if first_answer_hit is None:
                    first_answer_hit = rank
                break
        for k in ks:
            if any(expected_answer and expected_answer in t for t in retrieved_texts[:k]):
                recalls[k] += 1
        if first_answer_hit is not None:
            rr_sum += 1.0 / first_answer_hit

        source_hit_rank = None
        if source_cells:
            first_source_hit = None
            for rank, chunk in enumerate(retrieved_chunks, start=1):
                if _chunk_contains_source(chunk, source_cells):
                    if first_source_hit is None:
                        first_source_hit = rank
                    break
            source_hit_rank = first_source_hit
            for k in ks:
                if any(_chunk_contains_source(c, source_cells) for c in retrieved_chunks[:k]):
                    source_recalls[k] += 1
            if first_source_hit is not None:
                source_rr_sum += 1.0 / first_source_hit

        detail = None
        if save_details:
            detail = {
                "query_id": q.get("id", f"q_{qi}"),
                "question": q["question"],
                "expected_answer": expected_answer,
                "sheet_id": q.get("sheet_id", ""),
                "query_difficulty": q.get("query_difficulty"),
                "sheet_complexity": q.get("sheet_complexity"),
                "retrieved_chunks": [
                    {"rank": r + 1, "text": retrieved_texts[r],
                     "row": retrieved_chunks[r].get("row"),
                     "col": retrieved_chunks[r].get("col"),
                     "contains_answer": bool(expected_answer and expected_answer in retrieved_texts[r]),
                     "contains_source": _chunk_contains_source(retrieved_chunks[r], source_cells) if source_cells else None}
                    for r in range(len(retrieved_texts))
                ],
                "answer_hit_rank": first_answer_hit,
                "source_hit_rank": source_hit_rank,
                "generated_answer": None,
                "judge_verdict": None,
            }
            per_query_details.append(detail)

        if use_llm_judge:
            llm_jobs.append((qi, q["question"], list(retrieved_texts[:5]), expected_answer, detail))

    # ── Phase 2: generation + judging, PARALLEL across queries ──────────────────
    # Retrieval/recall above is cheap and sequential; the LLM calls are the bottleneck.
    # Each job does 1 generation (gemini) + the judge panel (5 open models, themselves
    # concurrent). Order-preserving map keeps judge_scores in query order.
    if use_llm_judge and llm_jobs:
        from concurrent.futures import ThreadPoolExecutor
        workers = max(1, int(os.environ.get("RAG_EVAL_JUDGE_WORKERS", "6")))

        def _do_llm(job):
            _qi, question, rtexts, expected, det = job
            try:
                ga = _generate_answer(question, rtexts)
                vd = _judge_answer(expected, ga)
            except Exception as e:
                logger.warning("LLM judge failed for query %d: %s", _qi, e)
                ga, vd = None, {"score": 1, "per_model": {}}
            return det, ga, vd

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for det, ga, vd in ex.map(_do_llm, llm_jobs):
                judge_scores.append(vd)
                if det is not None:
                    det["generated_answer"] = ga
                    det["judge_verdict"] = vd
                done += 1
                if done % 20 == 0 or done == len(llm_jobs):
                    running_avg = sum(v["score"] for v in judge_scores) / len(judge_scores)
                    print(f"    [judge] {done}/{len(llm_jobs)} queries scored  (running avg: {running_avg:.2f})")

    n_q = max(len(queries), 1)
    result = {f"recall@{k}": recalls[k] / n_q for k in ks}
    result["mrr"] = rr_sum / n_q
    result.update({f"source_recall@{k}": source_recalls[k] / n_q for k in ks})
    result["source_mrr"] = source_rr_sum / n_q
    result["n_chunks"] = len(texts)

    if use_llm_judge and judge_scores:
        avg_scores = [v["score"] for v in judge_scores]
        result["judge_score"] = sum(avg_scores) / len(avg_scores)
        result["judge_binary_acc"] = sum(1 for s in avg_scores if s >= 4) / len(avg_scores)

        all_model_keys: set[str] = set()
        for v in judge_scores:
            all_model_keys.update(v.get("per_model", {}).keys())
        for mk in sorted(all_model_keys):
            model_scores = [v["per_model"][mk] for v in judge_scores if mk in v.get("per_model", {})]
            if model_scores:
                result[f"judge_{mk}"] = round(sum(model_scores) / len(model_scores), 3)

    if save_details:
        result["_details"] = per_query_details

    return result


# ═══════════════════════════════════════════════════════════════════════════
# V2 runner (used by the API)
# ═══════════════════════════════════════════════════════════════════════════

def _resolve_xlsx_path(query: dict, sheet_id: str) -> str | None:
    """Find the xlsx file path for a query's sheet.

    Checks (in order): query's spreadsheet_file, temp downloads, raw dir.
    """
    if query.get("spreadsheet_file") and Path(query["spreadsheet_file"]).exists():
        return query["spreadsheet_file"]

    drive_fid = query.get("drive_file_id", "")
    if drive_fid:
        tmp_path = config.TEMP_DIR / f"{drive_fid}.xlsx"
        if tmp_path.exists():
            return str(tmp_path)
        try:
            import drive_client
            drive_client.download_file(drive_fid, str(tmp_path))
            return str(tmp_path)
        except Exception:
            pass

    raw_dir = config.DATA_DIR / "raw"
    if raw_dir.exists():
        for sub in raw_dir.iterdir():
            if sub.is_dir():
                for xlsx in sub.glob("*.xlsx"):
                    sid = drive_fid or sheet_id.rsplit("_", 1)[0]
                    if sid and sid in xlsx.stem:
                        return str(xlsx)
    return None


def _adapter_sheet_key(xlsx_path: str, sheet_name: str) -> tuple[str, str]:
    """Canonical key so the same workbook+sheet is not chunked twice."""
    try:
        p = str(Path(xlsx_path).resolve())
    except OSError:
        p = os.path.normpath(xlsx_path)
    return (p, sheet_name)


def _load_sheet_data(sheet_id: str) -> dict | None:
    """Load grid data for RAG eval (RAG structure labels from Drive/local, else raw cache)."""
    return rag_eval_storage.load_rag_eval_grid_for_sheet(sheet_id)


def _grid_has_rag_structure_labels(grid: dict | None) -> bool:
    """True if the loaded grid JSON has at least one non-trivial cell label (oracle / human structure)."""
    if not grid or not isinstance(grid, dict):
        return False
    for c in grid.get("cells") or []:
        lb = (c.get("label") or "").strip().lower()
        if lb and lb not in ("empty", "unlabeled"):
            return True
    return False


def _load_rag_existing_aggregates() -> dict[str, Any]:
    """Load ``rag_eval_results.json`` if present (for resume / merge)."""
    path = config.DATA_DIR / "rag_eval_results.json"
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _should_skip_rag_resume(
    key: str,
    resume: bool,
    existing_agg: dict[str, Any],
    log_fn: Callable[[str], None] | None,
    *,
    need_judge: bool = False,
) -> bool:
    """Skip re-eval if this key already has a successful checkpoint (no ``error``).

    If ``need_judge`` is True (LLM-as-a-judge requested), only skip when retrieval
    metrics *and* judge fields are present — otherwise a prior ``--no-judge`` run
    would block adding judge scores.
    """
    if not resume:
        return False
    val = existing_agg.get(key)
    if not isinstance(val, dict):
        return False
    if val.get("error"):
        return False
    has_retrieval = any(k in val for k in ("recall@1", "mrr"))
    has_judge = any(k in val for k in ("judge_score", "judge_binary_acc"))
    if need_judge:
        if has_retrieval and has_judge:
            if log_fn:
                log_fn(f"  SKIP {key} (resume — already in rag_eval_results.json)")
            return True
        return False
    if has_retrieval or has_judge:
        if log_fn:
            log_fn(f"  SKIP {key} (resume — already in rag_eval_results.json)")
        return True
    return False


def _rag_key_method_base(key: str) -> str:
    """Chunking method segment before the first ``/`` (e.g. ``pandas`` from ``pandas/hybrid_rrf``)."""
    return key.split("/", 1)[0].strip().lower()


def _should_skip_rag_eval(
    key: str,
    resume: bool,
    existing_agg: dict[str, Any],
    log_fn: Callable[[str], None] | None,
    *,
    need_judge: bool = False,
    frozen_bases: frozenset[str],
) -> bool:
    """Resume skip and/or **hard freeze** for baseline methods (human-judge parity).

    Frozen method bases never re-run once a valid checkpoint exists, even if
    ``resume=False`` (CLI ``--no-resume``). If frozen but no checkpoint yet,
    the first run still evaluates so you can populate results, then freezes apply.
    """
    if frozen_bases and _rag_key_method_base(key) in frozen_bases:
        if _should_skip_rag_resume(key, True, existing_agg, None, need_judge=need_judge):
            if log_fn:
                log_fn(
                    f"  SKIP {key} (frozen baseline — never regenerate; "
                    "clear RAG_EVAL_FROZEN_METHOD_BASES or delete this key from rag_eval_results.json to rebuild)"
                )
            return True
        if log_fn:
            log_fn(
                f"  Note: {key} is frozen-listed but has no valid checkpoint yet — "
                "running once to populate; future runs will skip."
            )
    return _should_skip_rag_resume(key, resume, existing_agg, log_fn, need_judge=need_judge)


def _write_rag_results_batch(
    batch: dict[str, dict],
    *,
    save_details: bool,
    log_fn: Callable[[str], None] | None,
    existing_agg: dict[str, Any],
) -> None:
    """Merge ``batch`` into ``rag_eval_results.json`` on disk; optionally ``rag_eval_details.json``.

    Call after each method/strategy (or error batch) so a crash does not lose progress.
    """
    if not batch:
        return
    path = config.DATA_DIR / "rag_eval_results.json"
    existing: dict[str, Any] = {}
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}
    details_delta: dict[str, Any] = {}
    for key, val in batch.items():
        if isinstance(val, dict) and "_details" in val:
            details_delta[key] = val["_details"]
            val = {k: v for k, v in val.items() if k != "_details"}
        existing[key] = val
        existing_agg[key] = val
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, default=str)
    if log_fn:
        log_fn(f"  [checkpoint] saved {len(batch)} key(s) → {path.name}")
    if save_details and details_delta:
        dpath = config.DATA_DIR / "rag_eval_details.json"
        ex_d: dict[str, Any] = {}
        if dpath.exists():
            try:
                with open(dpath, encoding="utf-8") as f:
                    ex_d = json.load(f)
            except Exception:
                ex_d = {}
        ex_d.update(details_delta)
        with open(dpath, "w", encoding="utf-8") as f:
            json.dump(ex_d, f, indent=2, default=str)
        if log_fn:
            log_fn(f"  [checkpoint] details {len(details_delta)} key(s) → {dpath.name}")


def _stub_rag_detail_row(q: dict, qi: int) -> dict:
    """Placeholder per-query row until incremental fill completes (keeps 300-row ordering on disk)."""
    qid = q.get("id") or f"q_{qi}"
    ea = q.get("expected_answer", q.get("expected_value", ""))
    return {
        "query_id": qid,
        "question": q["question"],
        "expected_answer": ea,
        "sheet_id": q.get("sheet_id", ""),
        "query_difficulty": q.get("query_difficulty"),
        "sheet_complexity": q.get("sheet_complexity"),
        "retrieved_chunks": [],
        "answer_hit_rank": None,
        "source_hit_rank": None,
        "generated_answer": None,
        "judge_verdict": None,
    }


def _detail_row_has_generated_answer(row: dict | None) -> bool:
    """True if this per-query row already has a non-empty generated answer (skip re-gen)."""
    if not row:
        return False
    ga = row.get("generated_answer")
    if ga is None:
        return False
    if isinstance(ga, str) and not ga.strip():
        return False
    return True


def aggregate_rag_metrics_from_details(
    rows: list[dict],
    ks: tuple[int, ...] = (1, 5, 10),
    *,
    n_chunks: int | None = None,
) -> dict[str, Any]:
    """Recompute headline metrics from per-query detail rows (aligned with ``evaluate_method_v2``)."""
    n_q = max(len(rows), 1)
    recalls = {k: 0 for k in ks}
    source_recalls = {k: 0 for k in ks}
    rr_sum = 0.0
    source_rr_sum = 0.0
    judge_payloads: list[dict] = []

    for row in rows:
        ah = row.get("answer_hit_rank")
        if ah is not None:
            rr_sum += 1.0 / ah
        sh = row.get("source_hit_rank")
        if sh is not None:
            source_rr_sum += 1.0 / sh
        for k in ks:
            if ah is not None and ah <= k:
                recalls[k] += 1
            if sh is not None and sh <= k:
                source_recalls[k] += 1
        jv = row.get("judge_verdict")
        if isinstance(jv, dict) and jv.get("score") is not None:
            judge_payloads.append(jv)
        elif _detail_row_has_generated_answer(row):
            # Same spirit as evaluate_method_v2 when judge fails: neutral low score, no per-model.
            judge_payloads.append({"score": 1.0, "per_model": {}})

    out: dict[str, Any] = {
        **{f"recall@{k}": recalls[k] / n_q for k in ks},
        "mrr": rr_sum / n_q,
        **{f"source_recall@{k}": source_recalls[k] / n_q for k in ks},
        "source_mrr": source_rr_sum / n_q,
    }
    if n_chunks is not None:
        out["n_chunks"] = n_chunks
    if judge_payloads:
        avg_scores = [float(v["score"]) for v in judge_payloads]
        # Only publish headline judge numbers when every query has a score (avoids
        # misleading averages during incremental fill checkpoints).
        if len(judge_payloads) == n_q:
            out["judge_score"] = sum(avg_scores) / len(avg_scores)
            out["judge_binary_acc"] = sum(1 for s in avg_scores if s >= 4) / len(avg_scores)
            all_model_keys: set[str] = set()
            for v in judge_payloads:
                all_model_keys.update(v.get("per_model", {}).keys())
            for mk in sorted(all_model_keys):
                model_scores = [
                    v["per_model"][mk] for v in judge_payloads if mk in v.get("per_model", {})
                ]
                if model_scores:
                    out[f"judge_{mk}"] = round(sum(model_scores) / len(model_scores), 3)
        else:
            out["judge_queries_scored"] = len(judge_payloads)
            out["judge_queries_total"] = n_q
    return out


def rejudge_saved_details_from_dataset(
    *,
    query_ids: Set[str] | None = None,
    detail_keys: Set[str] | None = None,
    log_fn: Callable[[str], None] | None = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Re-run LLM-as-a-judge on rows in ``rag_eval_details.json`` using **current** gold from the dataset.

    Does **not** re-run retrieval or answer generation. Updates each row's ``judge_verdict`` (and
    syncs ``expected_answer`` to the dataset), then recomputes headline judge metrics in
    ``rag_eval_results.json`` via ``aggregate_rag_metrics_from_details`` (recall/MRR unchanged
    if ranks were unchanged).

    Args:
        query_ids: If set, only rows whose ``query_id`` is in this set are re-judged.
        detail_keys: If set, only these ``detail_key`` entries in the details file are processed.
        log_fn: Optional line logger (e.g. app status buffer).
        cancel_check: If set, called before each row; when it returns True, stop without writing JSON.

    Returns:
        Summary dict with counts and any non-fatal issues.
    """
    def log(msg: str) -> None:
        print(msg, flush=True)
        if log_fn:
            log_fn(msg)

    dataset = rag_eval_storage.load_rag_eval_dataset()
    queries = dataset.get("queries") or []
    expected_by_qid: dict[str, str] = {}
    for q in queries:
        qid = q.get("id")
        if not qid:
            continue
        expected_by_qid[str(qid)] = str(q.get("expected_answer") or q.get("expected_value") or "")

    details_path = config.DATA_DIR / "rag_eval_details.json"
    if not details_path.exists():
        log("rejudge: rag_eval_details.json not found — nothing to do.")
        return {"ok": False, "error": "rag_eval_details.json not found", "rows_updated": 0}

    with open(details_path, encoding="utf-8") as f:
        details_doc = json.load(f)
    if not isinstance(details_doc, dict):
        return {"ok": False, "error": "invalid rag_eval_details.json shape", "rows_updated": 0}

    results_path = config.DATA_DIR / "rag_eval_results.json"
    existing_results: dict[str, Any] = {}
    if results_path.exists():
        try:
            with open(results_path, encoding="utf-8") as f:
                blob = json.load(f)
            if isinstance(blob, dict):
                existing_results = blob
        except Exception as e:
            log(f"rejudge: could not read rag_eval_results.json: {e}")

    judges = _get_available_judges()
    if not judges:
        return {"ok": False, "error": "No LLM judge credentials (Vertex / OpenAI / Anthropic).", "rows_updated": 0}
    log(f"rejudge: using judges: {', '.join(f'{p}/{m}' for p, m in judges)}")

    keys_to_process = sorted(details_doc.keys())
    if detail_keys is not None:
        keys_to_process = [k for k in keys_to_process if k in detail_keys]

    planned = 0
    for dk in keys_to_process:
        rows = details_doc.get(dk)
        if not isinstance(rows, list):
            continue
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            qid = row.get("query_id")
            qid = str(qid) if qid is not None else f"q_{i}"
            if query_ids is not None and qid not in query_ids:
                continue
            if not _detail_row_has_generated_answer(row):
                continue
            planned += 1
    log(f"rejudge: {planned} detail row(s) to score (after filters).")

    rows_updated = 0
    keys_touched: set[str] = set()
    warnings: list[str] = []
    cancelled = False

    for dk in keys_to_process:
        rows = details_doc.get(dk)
        if not isinstance(rows, list):
            continue
        key_dirty = False
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            qid = row.get("query_id")
            qid = str(qid) if qid is not None else f"q_{i}"
            if query_ids is not None and qid not in query_ids:
                continue
            if not _detail_row_has_generated_answer(row):
                continue
            if cancel_check is not None and cancel_check():
                cancelled = True
                log("rejudge: cancelled — stopping without writing files.")
                break
            expected = expected_by_qid.get(qid)
            if expected is None:
                warnings.append(f"{dk}::{qid}: query_id not in dataset — using row expected_answer")
                expected = str(row.get("expected_answer") or row.get("expected_value") or "")
            generated = row.get("generated_answer")
            if not isinstance(generated, str):
                generated = str(generated) if generated is not None else ""
            try:
                verdict = _judge_answer(expected, generated)
            except Exception as e:
                warnings.append(f"{dk}::{qid}: judge failed: {e}")
                verdict = {"score": 1.0, "per_model": {}}
            row["judge_verdict"] = verdict
            row["expected_answer"] = expected
            rows_updated += 1
            key_dirty = True

        if key_dirty:
            keys_touched.add(dk)
            res_entry = existing_results.get(dk)
            if not isinstance(res_entry, dict) or res_entry.get("error"):
                log(f"rejudge: skip aggregate for {dk} (no valid results row)")
                continue
            n_chunks = res_entry.get("n_chunks")
            if n_chunks is not None:
                try:
                    n_chunks = int(n_chunks)
                except (TypeError, ValueError):
                    n_chunks = None
            agg = aggregate_rag_metrics_from_details(rows, n_chunks=n_chunks)
            merged = dict(res_entry)
            for rk in list(merged.keys()):
                if rk in ("judge_score", "judge_binary_acc", "judge_queries_scored", "judge_queries_total"):
                    del merged[rk]
                elif rk.startswith("judge_"):
                    del merged[rk]
            merged.update(agg)
            existing_results[dk] = merged
            log(f"rejudge: updated aggregates for {dk} (judge_score={merged.get('judge_score', '—')})")

        if cancelled:
            break

    if cancelled:
        return {
            "ok": False,
            "cancelled": True,
            "error": "cancelled",
            "rows_updated": rows_updated,
            "keys_touched": sorted(keys_touched),
            "warnings": warnings[:200],
            "warning_truncated": len(warnings) > 200,
        }

    details_path.parent.mkdir(parents=True, exist_ok=True)
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(details_doc, f, indent=2, default=str)

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(existing_results, f, indent=2, default=str)

    log(f"rejudge: finished — {rows_updated} row(s), {len(keys_touched)} method key(s) aggregate refresh.")
    return {
        "ok": True,
        "rows_updated": rows_updated,
        "keys_touched": sorted(keys_touched),
        "warnings": warnings[:200],
        "warning_truncated": len(warnings) > 200,
    }


def _recompute_one_detail_row_retrieval(row: dict, gold_by_qid: dict[str, dict]) -> dict:
    """Refresh ``answer_hit_rank`` / ``source_hit_rank`` and per-chunk flags from saved ``retrieved_chunks``.

    Uses current dataset gold when ``query_id`` is present in ``gold_by_qid``; otherwise falls back to
    fields already on the row. Does not modify ``generated_answer`` or ``judge_verdict``.
    """
    qid_raw = row.get("query_id")
    qid = str(qid_raw) if qid_raw is not None else ""
    g = gold_by_qid.get(qid) if qid else None
    if g:
        expected_answer = str(g.get("expected_answer") or g.get("expected_value") or "")
        source_cells = g.get("source_cells")
        if not isinstance(source_cells, list):
            source_cells = []
        sheet_id = str(g.get("sheet_id") or row.get("sheet_id") or "")
    else:
        expected_answer = str(row.get("expected_answer") or row.get("expected_value") or "")
        source_cells = row.get("source_cells")
        if not isinstance(source_cells, list):
            source_cells = []
        sheet_id = str(row.get("sheet_id") or "")

    chunks_in = row.get("retrieved_chunks") or []
    if not isinstance(chunks_in, list):
        chunks_in = []

    retrieved_texts: list[str] = []
    retrieved_chunks: list[dict] = []
    new_chunks: list[dict] = []
    for c in chunks_in:
        if not isinstance(c, dict):
            continue
        txt = str(c.get("text") or "")
        retrieved_texts.append(txt)
        pseudo = {"text": txt, "row": c.get("row"), "col": c.get("col")}
        retrieved_chunks.append(pseudo)
        cs = (
            _chunk_contains_source(pseudo, source_cells)
            if source_cells
            else None
        )
        new_chunks.append(
            {
                **c,
                "contains_answer": bool(expected_answer and expected_answer in txt),
                "contains_source": cs,
            }
        )

    first_answer_hit = None
    for rank, text in enumerate(retrieved_texts, start=1):
        if expected_answer and expected_answer in text:
            first_answer_hit = rank
            break

    source_hit_rank = None
    if source_cells:
        for rank, chunk in enumerate(retrieved_chunks, start=1):
            if _chunk_contains_source(chunk, source_cells):
                source_hit_rank = rank
                break

    out = {
        **row,
        "expected_answer": expected_answer,
        "sheet_id": sheet_id,
        "retrieved_chunks": new_chunks,
        "answer_hit_rank": first_answer_hit,
        "source_hit_rank": source_hit_rank,
    }
    return out


def recompute_retrieval_ranks_from_saved_details(
    *,
    detail_keys: Set[str] | None = None,
    log_fn: Callable[[str], None] | None = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Recompute recall / source recall / MRR from ``rag_eval_details.json`` without retrieval or judge.

    Reloads gold (``expected_answer``, ``source_cells``, ``sheet_id``) from the RAG eval dataset,
    re-derives ranks from **existing** ``retrieved_chunks`` text + row/col, updates
    ``rag_eval_details.json`` and merges fresh retrieval aggregates into ``rag_eval_results.json``.
    """
    def log(msg: str) -> None:
        print(msg, flush=True)
        if log_fn:
            log_fn(msg)

    dataset = rag_eval_storage.load_rag_eval_dataset()
    queries = dataset.get("queries") or []
    gold_by_qid: dict[str, dict] = {}
    for q in queries:
        qid = q.get("id")
        if not qid:
            continue
        gold_by_qid[str(qid)] = q

    details_path = config.DATA_DIR / "rag_eval_details.json"
    if not details_path.exists():
        log("recompute-retrieval: rag_eval_details.json not found — nothing to do.")
        return {"ok": False, "error": "rag_eval_details.json not found", "rows_updated": 0}

    with open(details_path, encoding="utf-8") as f:
        details_doc = json.load(f)
    if not isinstance(details_doc, dict):
        return {"ok": False, "error": "invalid rag_eval_details.json shape", "rows_updated": 0}

    results_path = config.DATA_DIR / "rag_eval_results.json"
    existing_results: dict[str, Any] = {}
    if results_path.exists():
        try:
            with open(results_path, encoding="utf-8") as f:
                blob = json.load(f)
            if isinstance(blob, dict):
                existing_results = blob
        except Exception as e:
            log(f"recompute-retrieval: could not read rag_eval_results.json: {e}")

    keys_to_process = sorted(details_doc.keys())
    if detail_keys is not None:
        keys_to_process = [k for k in keys_to_process if k in detail_keys]

    rows_updated = 0
    keys_touched: set[str] = set()
    warnings: list[str] = []
    cancelled = False

    for dk in keys_to_process:
        rows = details_doc.get(dk)
        if not isinstance(rows, list):
            continue
        if cancel_check is not None and cancel_check():
            cancelled = True
            log("recompute-retrieval: cancelled — stopping without writing files.")
            break
        new_rows: list[dict] = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                new_rows.append(row)  # type: ignore[arg-type]
                continue
            qid_raw = row.get("query_id")
            qid = str(qid_raw) if qid_raw is not None else f"q_{i}"
            if qid not in gold_by_qid:
                warnings.append(f"{dk}::{qid}: query_id not in dataset — using row gold fields")
            updated = _recompute_one_detail_row_retrieval(row, gold_by_qid)
            new_rows.append(updated)
            rows_updated += 1
        details_doc[dk] = new_rows

        res_entry = existing_results.get(dk)
        if isinstance(res_entry, dict) and not res_entry.get("error"):
            keys_touched.add(dk)
            n_chunks = res_entry.get("n_chunks")
            if n_chunks is not None:
                try:
                    n_chunks = int(n_chunks)
                except (TypeError, ValueError):
                    n_chunks = None
            agg = aggregate_rag_metrics_from_details(new_rows, n_chunks=n_chunks)
            merged = dict(res_entry)
            merged.update(agg)
            existing_results[dk] = merged
            r10 = merged.get("recall@10")
            s10 = merged.get("source_recall@10")
            r10_s = f"{float(r10):.4f}" if isinstance(r10, (int, float)) else str(r10)
            s10_s = f"{float(s10):.4f}" if isinstance(s10, (int, float)) else str(s10)
            log(
                f"recompute-retrieval: updated aggregates for {dk} "
                f"(recall@10={r10_s} source_recall@10={s10_s})"
            )

    if cancelled:
        return {
            "ok": False,
            "cancelled": True,
            "error": "cancelled",
            "rows_updated": rows_updated,
            "keys_touched": sorted(keys_touched),
            "warnings": warnings[:200],
            "warning_truncated": len(warnings) > 200,
        }

    details_path.parent.mkdir(parents=True, exist_ok=True)
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(details_doc, f, indent=2, default=str)

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(existing_results, f, indent=2, default=str)

    log(
        f"recompute-retrieval: finished — {rows_updated} row(s), "
        f"{len(keys_touched)} method key(s) aggregate refresh."
    )
    return {
        "ok": True,
        "rows_updated": rows_updated,
        "keys_touched": sorted(keys_touched),
        "warnings": warnings[:200],
        "warning_truncated": len(warnings) > 200,
    }


def _build_chunks_for_non_graph_method(
    method: str,
    queries: list[dict],
    sheet_data: dict[str, dict],
    log: Callable[[str], None],
    ADAPTERS: dict[str, Any],
    internal_methods: set[str],
) -> list[dict]:
    """Build chunk list for one baseline / internal method (same logic as ``run_rag_evaluation_v2``)."""
    all_chunks: list[dict] = []
    if method in internal_methods:
        for _sheet_id, data in sheet_data.items():
            if method == "naive":
                all_chunks.extend(_naive_chunks(data))
            elif method == "single_cell":
                all_chunks.extend(_single_cell_chunks(data))
        return all_chunks
    if method not in ADAPTERS:
        log(f"  Unknown method: {method}")
        return []
    adapter_fn = ADAPTERS[method]
    rep_q_by_sheet: dict[str, dict] = {}
    for q in queries:
        sid = q.get("sheet_id", "")
        if sid and sid not in rep_q_by_sheet:
            rep_q_by_sheet[sid] = q
    seen_sheet_keys: set[tuple[str, str]] = set()
    n_adapter_calls = 0
    for sheet_id, _grid in sheet_data.items():
        q = rep_q_by_sheet.get(sheet_id)
        if q is None:
            # Full-corpus extension (2026-08-20): distractor sheets carry no query, but the
            # cached grid knows its workbook (drive_file_id + sheet_name). Synthesize a
            # pseudo-query so adapter baselines index the same held-out corpus as the
            # learned methods. Local files only — never trigger a Drive download here.
            _fid = str((_grid or {}).get("drive_file_id") or "")
            _sname = str((_grid or {}).get("sheet_name") or "")
            if _fid and _sname and (config.TEMP_DIR / f"{_fid}.xlsx").exists():
                q = {"drive_file_id": _fid, "sheet_name": _sname}
            else:
                log(f"  No query and no local xlsx for {sheet_id!r}; skipping adapter pass")
                continue
        xlsx_path = _resolve_xlsx_path(q, sheet_id)
        sheet_name = q.get("sheet_name", "")
        if not xlsx_path or not sheet_name:
            log(f"  Could not resolve xlsx for {sheet_id!r}")
            continue
        akey = _adapter_sheet_key(xlsx_path, sheet_name)
        if akey in seen_sheet_keys:
            continue
        seen_sheet_keys.add(akey)
        try:
            adapter_chunks = adapter_fn(xlsx_path, sheet_name)
            all_chunks.extend(adapter_chunks)
            n_adapter_calls += 1
        except Exception as e:
            log(f"  Adapter {method} failed on {sheet_id} ({sheet_name!r}): {e}")
    log(
        f"  Adapter {method}: {n_adapter_calls} unique sheet(s) "
        f"({len(sheet_data)} held-out sheet(s), {len(rep_q_by_sheet)} rep queries)"
    )
    return all_chunks


def _strip_flavor_suffix(arch: str) -> tuple[str, str]:
    """Strip ``_plain`` or ``_docling`` suffix from an architecture token.

    Returns ``(bare_arch, flavor)`` where flavor is ``"plain"``, ``"docling"``,
    or ``""`` if no recognized suffix is present.
    """
    if arch.endswith("_plain"):
        return arch[: -len("_plain")], "plain"
    if arch.endswith("_docling"):
        return arch[: -len("_docling")], "docling"
    return arch, ""


def _parse_learned_graph_method_key(method: str) -> tuple[str, str, str] | None:
    """Parse a learned-graph method base into ``(family, bare_arch, flavor)``.

    Examples:
        ``graph_kg_gat_docling`` -> ``("graph_kg", "gat", "docling")``
        ``graph_row_mlp_plain``  -> ``("graph_row", "mlp", "plain")``
        ``graph_gat``            -> ``("graph", "gat", "")``  (legacy, no suffix)

    Returns ``None`` for oracles (``*_gold``) and non-learned keys.
    """
    if method in ("graph_gold", "graph_row_gold", "graph_kg_gold"):
        return None
    if method.startswith("graph_row_"):
        arch_raw = method[10:]
        if not arch_raw or arch_raw == "gold":
            return None
        bare_arch, flavor = _strip_flavor_suffix(arch_raw)
        return ("graph_row", bare_arch, flavor)
    if method.startswith("graph_kg_"):
        arch_raw = method[9:]
        if not arch_raw or arch_raw == "gold":
            return None
        bare_arch, flavor = _strip_flavor_suffix(arch_raw)
        return ("graph_kg", bare_arch, flavor)
    if method.startswith("graph_") and not method.startswith("graph_row_") and not method.startswith("graph_kg_"):
        arch_raw = method[6:]
        if not arch_raw or arch_raw == "gold":
            return None
        bare_arch, flavor = _strip_flavor_suffix(arch_raw)
        return ("graph", bare_arch, flavor)
    return None


def experiment_dir_results_score(exp_dir: Path) -> tuple[float, float]:
    """Sort key for picking a checkpoint: higher chunk answerability, then chunk F1 (RAG eval order)."""
    rp = exp_dir / "results.json"
    if not rp.exists():
        return (0.0, 0.0)
    try:
        with open(rp, encoding="utf-8") as f:
            r = json.load(f)
        if not isinstance(r, dict):
            return (0.0, 0.0)
        return (
            float(r.get("chunk_answerability_mean") or 0),
            float(r.get("chunk_f1_mean") or 0),
        )
    except Exception:
        return (0.0, 0.0)


def list_experiment_dirs_for_arch(arch_name: str) -> list[Path]:
    """Experiment directories for *arch_name* with ``best_model.pt``, best-first (same as RAG eval)."""
    experiments_dir = config.EXPERIMENTS_DIR
    raw: list[Path] = []
    if not experiments_dir.exists():
        return []
    for exp_dir in sorted(experiments_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        if not (exp_dir / "best_model.pt").exists():
            continue
        if "_seed" not in exp_dir.name:
            continue
        arch = exp_dir.name.rsplit("_seed", 1)[0]
        if arch != arch_name:
            continue
        raw.append(exp_dir)
    raw.sort(key=experiment_dir_results_score, reverse=True)
    return raw


def select_best_experiment_dir_for_arch(arch_name: str) -> Path | None:
    dirs = list_experiment_dirs_for_arch(arch_name)
    return dirs[0] if dirs else None


def _leaderboard_training_keys_from_results() -> tuple[str, ...]:
    return (
        "train_time_s",
        "chunk_f1_mean",
        "best_acc",
        "macro_f1_mean",
        "soft_chunk_f1_mean",
        "chunk_answerability_mean",
        "edge_f1_mean",
        "num_params",
        "seed",
        "fold",
    )


def _pick_best_training_run_dict(runs: list[Any]) -> dict[str, Any] | None:
    """Best run by (chunk_answerability_mean, chunk_f1_mean) — same ordering as experiment dirs."""
    best: dict[str, Any] | None = None
    best_score = (-1.0, -1.0)
    for r in runs:
        if not isinstance(r, dict):
            continue
        sc = (
            float(r.get("chunk_answerability_mean") or 0),
            float(r.get("chunk_f1_mean") or 0),
        )
        if sc > best_score:
            best_score = sc
            best = r
    return best


def _payload_from_results_dict(
    r: dict[str, Any],
    *,
    exp_dir_name: str,
    source: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"exp_dir_name": exp_dir_name}
    if source:
        payload["source"] = source
    for k in _leaderboard_training_keys_from_results():
        if k in r:
            payload[k] = r[k]
    return payload


def build_leaderboard_training_by_arch() -> dict[str, dict[str, Any]]:
    """One selected run per architecture for dashboard (RAG checkpoint order on disk).

    Uses ``results.json`` under each ``<arch>_seed*_fold*`` dir (checkpoint optional — metrics
    suffice). Fills missing arches from ``all_results.json`` when present (e.g. HF image without
    full ``best_model.pt`` trees).
    """
    experiments_dir = config.EXPERIMENTS_DIR
    by_arch: dict[str, list[Path]] = {}
    if experiments_dir.exists():
        for exp_dir in sorted(experiments_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            if "_seed" not in exp_dir.name:
                continue
            if not (exp_dir / "results.json").exists():
                continue
            arch = exp_dir.name.rsplit("_seed", 1)[0]
            by_arch.setdefault(arch, []).append(exp_dir)
    out: dict[str, dict[str, Any]] = {}
    for arch, dirs in by_arch.items():
        dirs.sort(key=experiment_dir_results_score, reverse=True)
        best = dirs[0]
        rp = best / "results.json"
        try:
            with open(rp, encoding="utf-8") as f:
                r = json.load(f)
            if isinstance(r, dict):
                out[arch] = _payload_from_results_dict(r, exp_dir_name=best.name, source="experiment_dir")
        except Exception:
            out[arch] = {"exp_dir_name": best.name, "source": "experiment_dir"}

    ar_path = experiments_dir / "all_results.json"
    if ar_path.exists():
        try:
            with open(ar_path, encoding="utf-8") as f:
                all_r = json.load(f)
            if isinstance(all_r, dict):
                for arch, runs in all_r.items():
                    if arch in out:
                        continue
                    if not isinstance(runs, list) or not runs:
                        continue
                    br = _pick_best_training_run_dict(runs)
                    if not br:
                        continue
                    seed = br.get("seed", "?")
                    fold = br.get("fold", "?")
                    tag = f"{arch}_seed{seed}_fold{fold}"
                    out[arch] = _payload_from_results_dict(br, exp_dir_name=tag, source="all_results.json")
        except Exception:
            logger.exception("build_leaderboard_training_by_arch: all_results.json")

    return out


def _checkpoint_paths_for_arch(arch_name: str) -> list[Path]:
    """Same experiment discovery / ordering as :func:`run_rag_evaluation_v2` for one architecture."""
    return [d / "best_model.pt" for d in list_experiment_dirs_for_arch(arch_name)]


def _build_learned_graph_chunks_for_fill(
    method: str,
    sheet_data: dict[str, dict],
    log: Callable[[str], None],
) -> list[dict] | None:
    """GNN chunk list for ``graph*_<arch>`` method keys, or ``None`` if *method* is not learned-graph."""
    parsed = _parse_learned_graph_method_key(method)
    if not parsed:
        return None
    gm, bare_arch, _flavor = parsed
    arch_name = bare_arch  # checkpoint dirs use bare arch names (no _plain/_docling)
    from predict import load_model_from_path
    ckpt_paths = _checkpoint_paths_for_arch(arch_name)
    if not ckpt_paths:
        default_path = config.MODELS_DIR / "best_model.pt"
        if arch_name == "default" and default_path.exists():
            ckpt_paths = [default_path]
    if not ckpt_paths:
        log(
            f"  No experiment checkpoint for learned method {method!r} (arch {arch_name!r}) — "
            f"expected e.g. {config.DATA_DIR / 'experiments' / (arch_name + '_seed*')} / best_model.pt"
        )
        return []
    model = None
    for ckpt_path in ckpt_paths:
        model = load_model_from_path(ckpt_path)
        if model:
            log(f"  Loaded {ckpt_path.parent.name} for {method!r}")
            break
    if not model:
        log(f"  ERROR: could not load any checkpoint for {method!r}")
        return []
    log("  predict_sheet cache (one inference per sheet)...")
    pred_cache, _ = _fill_prediction_cache(
        sheet_data, model, log, timing_exclude_first_sheet=False,
    )
    all_chunks: list[dict] = []
    try:
        for si, (sheet_id, data) in enumerate(sheet_data.items()):
            n_cells = len(data.get("cells", []))
            if n_cells > GNN_CELL_LIMIT:
                fallback = _naive_chunks(data)
                all_chunks.extend(fallback)
                log(
                    f"  [{si+1}/{len(sheet_data)}] {sheet_id[:30]}... ({n_cells} cells) "
                    f"-> naive fallback ({len(fallback)} chunks)"
                )
                continue
            try:
                if gm == "graph":
                    all_chunks.extend(
                        _graph_chunks(
                            data, model=model, sheet_id=sheet_id, pred_cache=pred_cache,
                        )
                    )
                elif gm == "graph_row":
                    all_chunks.extend(
                        _graph_row_chunks(
                            data, model=model, sheet_id=sheet_id, pred_cache=pred_cache,
                        )
                    )
                elif gm == "graph_kg":
                    all_chunks.extend(
                        _graph_kg_chunks(
                            data, model=model, sheet_id=sheet_id, pred_cache=pred_cache,
                        )
                    )
            except (RuntimeError, MemoryError) as sheet_err:
                log(
                    f"  [{si+1}/{len(sheet_data)}] GNN failed on {sheet_id[:30]}... "
                    f"({n_cells} cells): {sheet_err}"
                )
                log("    -> falling back to naive chunking for this sheet")
                import gc; gc.collect()
                all_chunks.extend(_naive_chunks(data))
            if (si + 1) % 5 == 0:
                log(f"  [{si+1}/{len(sheet_data)}] {len(all_chunks)} chunks so far")
    except Exception as e:
        log(f"  ERROR building learned-graph chunks for {method!r}: {e}")
        import gc; gc.collect()
        del model
        return []
    del model
    import gc; gc.collect()
    log(f"  {len(all_chunks)} chunks for learned method {method!r}")
    return all_chunks


def fill_missing_rag_detail_keys(
    keys: list[str],
    *,
    use_llm_judge: bool = True,
    save_details: bool = True,
    log_fn: Callable[[str], None] | None = None,
    fill_batch_size: int | None = None,
    fill_sleep_sec: float | None = None,
) -> dict[str, Any]:
    """Run RAG + optional LLM judge only for queries missing ``generated_answer``; merge into details.

    Ignores frozen-baseline skip rules so partial checkpoints can be completed without
    ``--no-resume``. Does **not** overwrite existing per-query rows that already have a
    generated answer.

    Missing queries are evaluated in **small batches** with a disk checkpoint after each
    batch so crashes or 429 bursts do not lose all progress. Tune via
    ``RAG_EVAL_FILL_BATCH_SIZE`` (default 3), ``RAG_EVAL_FILL_SLEEP_SEC`` (default 4),
    ``RAG_EVAL_LLM_COOLDOWN_SEC`` (default 0.4s between LLM calls), and
    ``RAG_EVAL_LLM_MAX_RETRIES``.
    """
    def log(msg: str):
        print(msg, flush=True)
        if log_fn:
            log_fn(msg)

    try:
        from rag_baselines import ADAPTERS
    except ImportError:
        log("Could not import rag_baselines — aborting fill_missing_rag_detail_keys")
        return {}

    internal_methods = {"graph", "graph_kg", "naive", "single_cell"}
    dataset = rag_eval_storage.load_rag_eval_dataset()
    queries = dataset.get("queries", [])
    held_out = set(dataset.get("held_out_sheets", []))
    if not queries:
        log("No queries in rag_eval_dataset.json")
        return {}

    sheet_data: dict[str, dict] = {}
    for sheet_id in held_out:
        data = _load_sheet_data(sheet_id)
        if data:
            sheet_data[sheet_id] = data

    for q in queries:
        sid = q.get("sheet_id", "")
        grid = sheet_data.get(sid)
        if not grid:
            continue
        cell_map = {(c["row"], c["col"]): c for c in grid.get("cells", [])}
        for sc in q.get("source_cells", []):
            if "value" not in sc:
                cell = cell_map.get((sc.get("row"), sc.get("col")))
                if cell:
                    sc["value"] = cell.get("value", "")

    details_path = config.DATA_DIR / "rag_eval_details.json"
    existing_details: dict[str, Any] = {}
    if details_path.exists():
        try:
            with open(details_path, encoding="utf-8") as f:
                existing_details = json.load(f)
        except Exception:
            existing_details = {}

    existing_agg = _load_rag_existing_aggregates()

    available_judges = _get_available_judges()
    if use_llm_judge and not available_judges:
        log("No LLM credentials — fill will run without LLM-as-a-judge")
        use_llm_judge = False
    elif use_llm_judge:
        log(f"LLM judges: {', '.join(f'{p}/{m}' for p, m in available_judges)}")

    log("Loading embedding model...")
    embed_model = _load_embed_model()

    results_out: dict[str, Any] = {}

    key_plan = [x.strip() for x in keys if x.strip()]
    log(
        "\n"
        + "=" * 64
        + "\nfill_missing: "
        + str(len(key_plan))
        + " key(s) this run — **sequential** (each finished before the next starts):\n  "
        + "\n  ".join(f"{i + 1}. {k}" for i, k in enumerate(key_plan))
        + "\n"
        + "=" * 64,
    )

    for key_index, key in enumerate(key_plan):
        if "/" not in key:
            log(f"Skip invalid key (expected method/strategy): {key!r}")
            continue
        log(f"\n>>> [{key_index + 1}/{len(key_plan)}] START {key}")
        method, strat = key.split("/", 1)
        method = method.strip()
        strat = strat.strip()

        existing_rows = existing_details.get(key)
        if not isinstance(existing_rows, list):
            existing_rows = []

        by_id: dict[str, dict] = {}
        for r in existing_rows:
            qid = r.get("query_id")
            if qid:
                by_id[qid] = r

        for qi, q in enumerate(queries):
            qid = q.get("id") or f"q_{qi}"
            if qid not in by_id:
                by_id[qid] = _stub_rag_detail_row(q, qi)

        missing_queries: list[dict] = []
        for qi, q in enumerate(queries):
            qid = q.get("id") or f"q_{qi}"
            prev = by_id.get(qid)
            if not _detail_row_has_generated_answer(prev):
                missing_queries.append(q)

        batch_n = fill_batch_size
        if batch_n is None:
            batch_n = int(os.environ.get("RAG_EVAL_FILL_BATCH_SIZE", "3"))
        batch_n = max(1, min(batch_n, 64))
        sleep_sec = fill_sleep_sec
        if sleep_sec is None:
            sleep_sec = float(os.environ.get("RAG_EVAL_FILL_SLEEP_SEC", "4.0"))
        sleep_sec = max(0.0, sleep_sec)

        log(
            f"\n== fill_missing: {key} — on disk {len(existing_rows)} row(s), "
            f"{len(missing_queries)} query/queries need generation "
            f"(batch_size={batch_n}, sleep_between_batches={sleep_sec}s)"
        )

        if not missing_queries:
            log(f"  Nothing to fill for {key} (all rows already have generated_answer)")
            results_out[key] = dict(existing_agg.get(key, {}))
            log(f">>> FINISHED [{key_index + 1}/{len(key_plan)}] {key} (already complete)")
            continue

        log(f"Building chunks for method={method!r}...")
        learned = _build_learned_graph_chunks_for_fill(method, sheet_data, log)
        if learned is not None:
            all_chunks = learned
        else:
            all_chunks = _build_chunks_for_non_graph_method(
                method, queries, sheet_data, log, ADAPTERS, internal_methods,
            )
        if not all_chunks:
            log(f"  ERROR: no chunks produced for {method!r} — skipping {key}")
            log(f">>> SKIPPED [{key_index + 1}/{len(key_plan)}] {key} (no chunks)")
            continue

        texts = [c.get("text", "") for c in all_chunks]
        log(f"  Embedding {len(texts)} chunks...")
        chunk_embs = _embed_texts(embed_model, texts)
        faiss_index = _build_faiss_index(chunk_embs)
        bm25_index = _build_bm25_index(texts)

        n_batches = (len(missing_queries) + batch_n - 1) // batch_n
        log(
            f"  Running evaluate_method_v2 in {n_batches} batch(es) "
            f"(retrieval={strat!r}, use_llm_judge={use_llm_judge})..."
        )
        prev_entry = existing_agg.get(key) if isinstance(existing_agg.get(key), dict) else {}

        for bi in range(0, len(missing_queries), batch_n):
            batch = missing_queries[bi : bi + batch_n]
            bnum = bi // batch_n + 1
            log(f"  --- batch {bnum}/{n_batches} ({len(batch)} queries) ---")
            r_new = evaluate_method_v2(
                all_chunks,
                batch,
                embed_model,
                retrieval=strat,
                use_llm_judge=use_llm_judge,
                save_details=True,
                _prebuilt_faiss=faiss_index,
                _prebuilt_bm25=bm25_index,
                _prebuilt_chunk_embs=chunk_embs,
            )
            for row in r_new.get("_details") or []:
                qid = row.get("query_id")
                if qid:
                    by_id[qid] = row

            merged = [dict(by_id[q.get("id") or f"q_{i}"]) for i, q in enumerate(queries)]
            if len(merged) != len(queries):
                log(f"  WARNING: merged length {len(merged)} != len(queries) {len(queries)}")

            agg = aggregate_rag_metrics_from_details(merged, n_chunks=len(texts))
            if "judge_score" not in agg and prev_entry:
                for k2, v2 in prev_entry.items():
                    if k2.startswith("judge") and k2 not in agg:
                        agg[k2] = v2

            ckpt = {key: {**agg, "_details": merged}}
            _write_rag_results_batch(
                ckpt, save_details=save_details, log_fn=log, existing_agg=existing_agg,
            )
            existing_details[key] = merged
            log(f"  [checkpoint] batch {bnum}/{n_batches} saved ({key})")

            if bi + batch_n < len(missing_queries) and sleep_sec > 0:
                time.sleep(sleep_sec)

        still_missing = sum(
            1
            for qi, q in enumerate(queries)
            if not _detail_row_has_generated_answer(by_id.get(q.get("id") or f"q_{qi}"))
        )
        if still_missing:
            log(
                f">>> INCOMPLETE [{key_index + 1}/{len(key_plan)}] {key}: "
                f"{still_missing} query/queries still without generated_answer"
            )
        else:
            log(
                f">>> FINISHED [{key_index + 1}/{len(key_plan)}] {key}: "
                f"all {len(queries)} queries have generated_answer"
            )

        ev = existing_agg.get(key)
        if isinstance(ev, dict):
            results_out[key] = {k: v for k, v in ev.items() if not str(k).startswith("_")}
        else:
            results_out[key] = {}

    log(
        "\n"
        + "=" * 64
        + "\nfill_missing: end of this run (see FINISHED / INCOMPLETE lines per key above).\n"
        + "=" * 64,
    )
    return results_out


def run_rag_evaluation_v2(
    methods: list[str] | None = None,
    use_llm_judge: bool = True,
    save_details: bool = False,
    retrieval_strategies: list[str] | None = None,
    log_fn: Callable[[str], None] | None = None,
    architectures: list[str] | None = None,
    resume: bool = True,
    *,
    pipeline: str = "docling",
    resume_structure: bool = True,
    force_structure_metrics: bool = False,
    save_structure_details: bool = False,
    timing_exclude_first_sheet: bool = False,
) -> dict:
    """Run full RAG evaluation using the rag_eval_dataset.json.

    Evaluates internal chunking methods (graph, naive, single_cell) and
    external baselines from rag_baselines.py.

    Sheet grids are loaded from ``rag_eval_cache`` then ``labeled`` (see
    ``_load_sheet_data``). Training data and RAG-eval data are separate concerns:
    RAG eval provides Q&A; chunking for ``graph_*`` uses the GNN on those grids.
    Oracle ``*_gold`` methods skip the GNN and use labels in the loaded JSON only,
    which is a meaningful ceiling **only** if those files actually contain human
    structure labels for the eval sheets.

    Args:
        retrieval_strategies: subset of RETRIEVAL_STRATEGIES to run (vector, bm25,
            hybrid_rrf, hybrid_rrf_rerank). Defaults to all except rerank.
        save_details: if True, merge per-query retrieval rows into ``rag_eval_details.json``.
        resume: if True (default), skip method/strategy keys already present in
            ``rag_eval_results.json`` with metrics (no ``error``), so you can restart after a crash.
            Baseline chunking methods in ``config.rag_eval_frozen_method_bases()`` **never** re-run once
            a valid checkpoint exists, even when ``resume=False`` (see ``RAG_EVAL_FROZEN_METHOD_BASES``).
        resume_structure: skip rewriting ``rag_eval_structure_metrics.json`` when an entry exists.
        force_structure_metrics: recompute structure-vs-gold even if a checkpoint exists.
        save_structure_details: include per-sheet ``_per_sheet`` in the structure metrics JSON.
        timing_exclude_first_sheet: if True, mean / percentiles for ``inference_timing`` exclude
            the first attempted ``predict_sheet`` call (reduces one-off warmup skew); counts
            still reflect all sheets.
    """
    def log(msg: str):
        print(msg)
        if log_fn:
            log_fn(msg)

    strategies = retrieval_strategies or list(DEFAULT_RETRIEVAL_STRATEGIES)
    frozen_bases = config.rag_eval_frozen_method_bases()

    existing_agg = _load_rag_existing_aggregates()
    if frozen_bases:
        log(
            "Frozen RAG chunking methods (skip re-eval when checkpoint exists; "
            "override via RAG_EVAL_FROZEN_METHOD_BASES): "
            + ", ".join(sorted(frozen_bases))
        )
    if resume and existing_agg:
        log(
            f"Resume: {len(existing_agg)} key(s) on disk — skipping rows that already "
            f"have metrics. Pass resume=False to recompute everything."
        )

    dataset = rag_eval_storage.load_rag_eval_dataset()
    if not dataset.get("queries"):
        log("No RAG eval queries found. Add Q&As at /rag-eval or upload rag_eval_dataset.json to the Drive RAG folder.")
        return {}

    queries = dataset.get("queries", [])
    held_out = set(dataset.get("held_out_sheets", []))

    log(f"Loaded {len(queries)} queries across {len(held_out)} held-out sheets")

    if methods is None:
        methods = [
            "graph", "graph_kg", "naive", "single_cell",
            "pandas", "pandas_docling",
            "beautifulsoup", "lxml",
        ]

    available_judges = _get_available_judges()
    if use_llm_judge and not available_judges:
        log("No LLM credentials found — set GOOGLE_APPLICATION_CREDENTIALS, ANTHROPIC_API_KEY, or OPENAI_API_KEY — skipping LLM judge")
        use_llm_judge = False
    elif use_llm_judge:
        judge_names = [f"{p}/{m}" for p, m in available_judges]
        log(f"LLM judges ({len(available_judges)}): {', '.join(judge_names)}")

    sheet_data: dict[str, dict] = {}
    for sheet_id in held_out:
        data = _load_sheet_data(sheet_id)
        if data:
            sheet_data[sheet_id] = data
    log(f"Loaded {len(sheet_data)} held-out sheet(s) with data")

    structure_metrics_doc = _load_rag_structure_metrics_doc()

    # Enrich source_cells with actual cell values from grid data so that
    # _chunk_contains_source can match by value for methods without row/col.
    for q in queries:
        sid = q.get("sheet_id", "")
        grid = sheet_data.get(sid)
        if not grid:
            continue
        cell_map = {(c["row"], c["col"]): c for c in grid.get("cells", [])}
        for sc in q.get("source_cells", []):
            if "value" not in sc:
                cell = cell_map.get((sc.get("row"), sc.get("col")))
                if cell:
                    sc["value"] = cell.get("value", "")

    log("Loading embedding model...")
    embed_model = _load_embed_model()

    # Discover trained model architectures. Build a map of arch -> list
    # of candidate checkpoint paths (sorted by answerability desc).
    # Models are loaded lazily one-at-a-time during evaluation to avoid OOM.
    from predict import load_model_from_path, ARCH_REGISTRY
    experiments_dir = config.DATA_DIR / "experiments"
    arch_candidates: dict[str, list[Path]] = {}
    if experiments_dir.exists():
        raw_candidates: dict[str, list[Path]] = {}
        for exp_dir in sorted(experiments_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            ckpt_path = exp_dir / "best_model.pt"
            if not ckpt_path.exists():
                continue
            arch = exp_dir.name.rsplit("_seed", 1)[0]
            if architectures and arch not in architectures:
                continue
            raw_candidates.setdefault(arch, []).append(exp_dir)

        for arch, dirs in raw_candidates.items():
            def _score(d):
                rp = d / "results.json"
                if rp.exists():
                    try:
                        r = json.load(open(rp))
                        return (r.get("chunk_answerability_mean", 0),
                                r.get("chunk_f1_mean", 0))
                    except Exception:
                        pass
                return (0, 0)
            dirs.sort(key=_score, reverse=True)
            arch_candidates[arch] = [d / "best_model.pt" for d in dirs]
            log(f"  Found model: {arch} ({len(dirs)} checkpoint(s), best: {dirs[0].name})")

    if not arch_candidates:
        log("  WARNING: No experiment models found — graph methods will use default model")
        default_path = config.MODELS_DIR / "best_model.pt"
        if default_path.exists():
            arch_candidates["default"] = [default_path]

    log(f"  {len(arch_candidates)} architecture(s) available for prediction")

    internal_methods = {"graph", "graph_kg", "naive", "single_cell"}
    try:
        from rag_baselines import ADAPTERS
    except ImportError:
        log("Could not import rag_baselines — external methods unavailable")
        ADAPTERS = {}

    results: dict[str, Any] = {}

    # Oracle methods use human labels only (no checkpoint). Model methods are per-architecture.
    ORACLE_GRAPH_METHODS = frozenset({"graph_gold", "graph_row_gold", "graph_kg_gold"})
    MODEL_GRAPH_METHODS = frozenset({"graph", "graph_kg", "graph_row", "graph_row_flat", "graph_row_coarse2", "graph_row_merged", "graph_row_compact"})
    graph_methods = ORACLE_GRAPH_METHODS | MODEL_GRAPH_METHODS
    non_graph_methods = [m for m in methods if m not in graph_methods]
    requested_graph_methods = [m for m in methods if m in graph_methods]

    if sheet_data and ORACLE_GRAPH_METHODS.intersection(set(requested_graph_methods)):
        n_oracle_ready = sum(
            1 for sid, d in sheet_data.items() if _grid_has_rag_structure_labels(d)
        )
        log(
            f"Oracle (graph_*_gold): {n_oracle_ready}/{len(sheet_data)} held-out sheets have "
            f"human cell labels in JSON — others fall back to cache-only grids (weak oracle)."
        )

    for gm in requested_graph_methods:
        # ── Oracle: human-labeled chunking (upper bound vs model predictions) ──
        if gm in ORACLE_GRAPH_METHODS:
            method_key_base = gm
            log(f"\nBuilding chunks for method: {method_key_base} (oracle / human labels)")
            all_chunks: list[dict] = []
            try:
                for si, (sheet_id, data) in enumerate(sheet_data.items()):
                    n_cells = len(data.get("cells", []))
                    if n_cells > GNN_CELL_LIMIT:
                        fallback = _naive_chunks(data)
                        all_chunks.extend(fallback)
                        log(
                            f"  [{si+1}/{len(sheet_data)}] {sheet_id[:30]}... ({n_cells} cells) "
                            f"-> naive fallback ({len(fallback)} chunks)"
                        )
                        continue
                    if gm == "graph_gold":
                        all_chunks.extend(_graph_chunks_gold(data))
                    elif gm == "graph_row_gold":
                        all_chunks.extend(_graph_row_chunks_gold(data))
                    else:
                        all_chunks.extend(_graph_kg_chunks_gold(data))
                    if (si + 1) % 5 == 0:
                        log(f"  [{si+1}/{len(sheet_data)}] {len(all_chunks)} chunks so far")
            except Exception as e:
                log(f"  ERROR building chunks for {method_key_base}: {e}")
                err_batch = {
                    f"{method_key_base}/{strat}": {"n_chunks": 0, "error": str(e)}
                    for strat in strategies
                }
                results.update(err_batch)
                _write_rag_results_batch(
                    err_batch, save_details=save_details, log_fn=log, existing_agg=existing_agg,
                )
                continue

            log(f"  {len(all_chunks)} chunks")
            if not all_chunks:
                err_batch = {
                    f"{method_key_base}/{strat}": {"n_chunks": 0, "error": "no chunks produced"}
                    for strat in strategies
                }
                results.update(err_batch)
                _write_rag_results_batch(
                    err_batch, save_details=save_details, log_fn=log, existing_agg=existing_agg,
                )
                continue

            texts = [c.get("text", "") for c in all_chunks]
            log(f"  Embedding {len(texts)} chunks for {method_key_base}...")
            chunk_embs = _embed_texts(embed_model, texts)
            faiss_index = _build_faiss_index(chunk_embs)
            bm25_index = _build_bm25_index(texts)

            for strat in strategies:
                key = f"{method_key_base}/{strat}"
                if _should_skip_rag_eval(
                    key, resume, existing_agg, log, need_judge=use_llm_judge, frozen_bases=frozen_bases,
                ):
                    results[key] = dict(existing_agg[key])
                    continue
                log(f"  Evaluating {key}...")
                r = evaluate_method_v2(
                    all_chunks, queries, embed_model,
                    retrieval=strat,
                    use_llm_judge=use_llm_judge,
                    save_details=save_details,
                    _prebuilt_faiss=faiss_index,
                    _prebuilt_bm25=bm25_index,
                    _prebuilt_chunk_embs=chunk_embs,
                )
                results[key] = r
                _write_rag_results_batch(
                    {key: r}, save_details=save_details, log_fn=log, existing_agg=existing_agg,
                )
                for k, v in sorted(r.items()):
                    if k.startswith("_"):
                        continue
                    if isinstance(v, float):
                        log(f"    {k}: {v:.4f}")
                    else:
                        log(f"    {k}: {v}")
            continue

        # ── Model-based graph methods: one run per architecture ──
        for arch_name, ckpt_paths in arch_candidates.items():
            method_key_base = f"{gm}_{arch_name}_{pipeline}" if pipeline else f"{gm}_{arch_name}"
            log(f"\nBuilding chunks for method: {method_key_base}")

            # Try each checkpoint until one loads and produces chunks
            model = None
            for ckpt_path in ckpt_paths:
                model = load_model_from_path(ckpt_path)
                if model:
                    log(f"  Loaded {ckpt_path.parent.name}")
                    break
            if not model:
                log(f"  ERROR: no loadable checkpoint for {arch_name}")
                err_batch = {
                    f"{method_key_base}/{strat}": {"n_chunks": 0, "error": "model load failed"}
                    for strat in strategies
                }
                results.update(err_batch)
                _write_rag_results_batch(
                    err_batch, save_details=save_details, log_fn=log, existing_agg=existing_agg,
                )
                continue

            log("  predict_sheet cache (one inference per sheet)...")
            pred_cache, timing_bundle = _fill_prediction_cache(
                sheet_data, model, log,
                timing_exclude_first_sheet=timing_exclude_first_sheet,
            )
            inf_agg = timing_bundle.get("aggregate") or {}
            inf_per = timing_bundle.get("per_sheet") or []

            def _attach_inference_timing(entry: dict[str, Any]) -> dict[str, Any]:
                out = dict(entry)
                out["inference_timing"] = inf_agg
                if save_structure_details and inf_per:
                    out["inference_timing_per_sheet"] = list(inf_per)
                # If this run did not emit per-sheet timing, keep any existing list from ``entry``.
                return out

            if not _should_skip_structure_resume(
                method_key_base, resume_structure, structure_metrics_doc, force_structure_metrics,
            ):
                try:
                    smeta = _compute_structure_vs_gold_for_arch(
                        sheet_data, pred_cache, save_per_sheet=save_structure_details,
                    )
                    prev_entry = structure_metrics_doc.get(method_key_base)
                    prev_dict = prev_entry if isinstance(prev_entry, dict) else {}
                    entry = {
                        **prev_dict,
                        "method_base": method_key_base,
                        "chunking": gm,
                        "computed_at": datetime.now(timezone.utc).isoformat(),
                        "rag_eval_query_count": len(queries),
                        "held_out_sheet_count": len(sheet_data),
                        **smeta,
                    }
                    entry.pop("structure_metrics_error", None)
                    structure_metrics_doc[method_key_base] = _attach_inference_timing(entry)
                    _write_rag_structure_metrics_doc(structure_metrics_doc)
                    log(
                        f"  Structure vs gold: n_sheets={smeta['n_sheets_with_gold']} → "
                        f"{config.RAG_EVAL_STRUCTURE_METRICS.name}"
                    )
                except Exception as e:
                    log(f"  WARNING: structure metrics failed for {method_key_base}: {e}")
                    logger.exception("structure metrics")
                    prev = structure_metrics_doc.get(method_key_base)
                    if not isinstance(prev, dict):
                        prev = {}
                    fallback = {
                        **prev,
                        "method_base": method_key_base,
                        "chunking": gm,
                        "computed_at": datetime.now(timezone.utc).isoformat(),
                        "structure_metrics_error": str(e),
                    }
                    structure_metrics_doc[method_key_base] = _attach_inference_timing(fallback)
                    _write_rag_structure_metrics_doc(structure_metrics_doc)
            else:
                log(f"  SKIP structure metrics for {method_key_base} (resume_structure)")
                prev = structure_metrics_doc.get(method_key_base)
                if not isinstance(prev, dict):
                    prev = {}
                merged = {**prev, "method_base": method_key_base, "chunking": gm}
                merged["inference_timing_updated_at"] = datetime.now(timezone.utc).isoformat()
                structure_metrics_doc[method_key_base] = _attach_inference_timing(merged)
                _write_rag_structure_metrics_doc(structure_metrics_doc)
                log(f"  Updated inference_timing only → {config.RAG_EVAL_STRUCTURE_METRICS.name}")

            all_chunks = []
            try:
                for si, (sheet_id, data) in enumerate(sheet_data.items()):
                    n_cells = len(data.get("cells", []))
                    if n_cells > GNN_CELL_LIMIT:
                        fallback = _naive_chunks(data)
                        all_chunks.extend(fallback)
                        log(f"  [{si+1}/{len(sheet_data)}] {sheet_id[:30]}... ({n_cells} cells) -> naive fallback ({len(fallback)} chunks)")
                        continue
                    try:
                        if gm == "graph":
                            all_chunks.extend(
                                _graph_chunks(
                                    data, model=model, sheet_id=sheet_id, pred_cache=pred_cache,
                                )
                            )
                        elif gm == "graph_row":
                            all_chunks.extend(
                                _graph_row_chunks(
                                    data, model=model, sheet_id=sheet_id, pred_cache=pred_cache,
                                )
                            )
                        elif gm in ("graph_row_flat", "graph_row_coarse2"):
                            all_chunks.extend(
                                _graph_row_remap_chunks(
                                    data, model, sheet_id, pred_cache,
                                    "flat" if gm == "graph_row_flat" else "coarse2", gm,
                                )
                            )
                        elif gm == "graph_row_merged":
                            all_chunks.extend(
                                _graph_row_merged_chunks(
                                    data, model, sheet_id, pred_cache,
                                )
                            )
                        elif gm == "graph_row_compact":
                            all_chunks.extend(
                                _graph_row_compact_chunks(
                                    data, model, sheet_id, pred_cache,
                                )
                            )
                        elif gm == "graph_kg":
                            all_chunks.extend(
                                _graph_kg_chunks(
                                    data, model=model, sheet_id=sheet_id, pred_cache=pred_cache,
                                )
                            )
                    except (RuntimeError, MemoryError) as sheet_err:
                        log(f"  [{si+1}/{len(sheet_data)}] GNN failed on {sheet_id[:30]}... ({n_cells} cells): {sheet_err}")
                        log(f"    -> falling back to naive chunking for this sheet")
                        import gc; gc.collect()
                        fallback = _naive_chunks(data)
                        all_chunks.extend(fallback)
                    if (si + 1) % 5 == 0:
                        log(f"  [{si+1}/{len(sheet_data)}] {len(all_chunks)} chunks so far")
            except Exception as e:
                log(f"  ERROR building chunks for {method_key_base}: {e}")
                err_batch = {
                    f"{method_key_base}/{strat}": {"n_chunks": 0, "error": str(e)}
                    for strat in strategies
                }
                results.update(err_batch)
                _write_rag_results_batch(
                    err_batch, save_details=save_details, log_fn=log, existing_agg=existing_agg,
                )
                del model
                import gc; gc.collect()
                continue

            del model
            import gc; gc.collect()

            log(f"  {len(all_chunks)} chunks")
            if not all_chunks:
                err_batch = {
                    f"{method_key_base}/{strat}": {"n_chunks": 0, "error": "no chunks produced"}
                    for strat in strategies
                }
                results.update(err_batch)
                _write_rag_results_batch(
                    err_batch, save_details=save_details, log_fn=log, existing_agg=existing_agg,
                )
                continue

            texts = [c.get("text", "") for c in all_chunks]
            log(f"  Embedding {len(texts)} chunks for {method_key_base}...")
            chunk_embs = _embed_texts(embed_model, texts)
            faiss_index = _build_faiss_index(chunk_embs)
            bm25_index = _build_bm25_index(texts)

            for strat in strategies:
                key = f"{method_key_base}/{strat}"
                if _should_skip_rag_eval(
                    key, resume, existing_agg, log, need_judge=use_llm_judge, frozen_bases=frozen_bases,
                ):
                    results[key] = dict(existing_agg[key])
                    continue
                log(f"  Evaluating {key}...")
                r = evaluate_method_v2(
                    all_chunks, queries, embed_model,
                    retrieval=strat,
                    use_llm_judge=use_llm_judge,
                    save_details=save_details,
                    _prebuilt_faiss=faiss_index,
                    _prebuilt_bm25=bm25_index,
                    _prebuilt_chunk_embs=chunk_embs,
                )
                results[key] = r
                _write_rag_results_batch(
                    {key: r}, save_details=save_details, log_fn=log, existing_agg=existing_agg,
                )
                for k, v in sorted(r.items()):
                    if k.startswith("_"):
                        continue
                    if isinstance(v, float):
                        log(f"    {k}: {v:.4f}")
                    else:
                        log(f"    {k}: {v}")

    for method in non_graph_methods:
        if strategies:
            all_frozen_or_resume = True
            for strat in strategies:
                kk = f"{method}/{strat}"
                if not _should_skip_rag_eval(
                    kk, resume, existing_agg, None, need_judge=use_llm_judge, frozen_bases=frozen_bases,
                ):
                    all_frozen_or_resume = False
                    break
            if all_frozen_or_resume:
                log(f"\nSkipping chunking + eval for {method} (all strategies already on disk — frozen/resume)")
                for strat in strategies:
                    kk = f"{method}/{strat}"
                    if kk in existing_agg:
                        results[kk] = dict(existing_agg[kk])
                continue

        log(f"\nBuilding chunks for method: {method}")
        all_chunks: list[dict] = []
        method_queries = queries

        if method in internal_methods:
            for sheet_id, data in sheet_data.items():
                if method == "naive":
                    all_chunks.extend(_naive_chunks(data))
                elif method == "single_cell":
                    all_chunks.extend(_single_cell_chunks(data))
        elif method in ADAPTERS:
            adapter_fn = ADAPTERS[method]
            # One chunk pass per unique (workbook path, sheet name) per held-out sheet.
            # Re-running the adapter for every query duplicated the corpus and skewed metrics.
            rep_q_by_sheet: dict[str, dict] = {}
            for q in queries:
                sid = q.get("sheet_id", "")
                if sid and sid not in rep_q_by_sheet:
                    rep_q_by_sheet[sid] = q
            seen_sheet_keys: set[tuple[str, str]] = set()
            n_adapter_calls = 0
            for sheet_id, _grid in sheet_data.items():
                q = rep_q_by_sheet.get(sheet_id)
                if q is None:
                    # Full-corpus extension (2026-08-20): synthesize a pseudo-query from the
                    # cached grid's workbook metadata so baselines index the same held-out
                    # corpus as learned methods. Local files only — no Drive downloads.
                    _fid = str((_grid or {}).get("drive_file_id") or "")
                    _sname = str((_grid or {}).get("sheet_name") or "")
                    if _fid and _sname and (config.TEMP_DIR / f"{_fid}.xlsx").exists():
                        q = {"drive_file_id": _fid, "sheet_name": _sname}
                    else:
                        log(f"  No query and no local xlsx for {sheet_id!r}; skipping adapter pass")
                        continue
                xlsx_path = _resolve_xlsx_path(q, sheet_id)
                sheet_name = q.get("sheet_name", "")
                if not xlsx_path or not sheet_name:
                    log(f"  Could not resolve xlsx for {sheet_id!r}")
                    continue
                key = _adapter_sheet_key(xlsx_path, sheet_name)
                if key in seen_sheet_keys:
                    continue
                seen_sheet_keys.add(key)
                try:
                    adapter_chunks = adapter_fn(xlsx_path, sheet_name)
                    all_chunks.extend(adapter_chunks)
                    n_adapter_calls += 1
                except Exception as e:
                    log(f"  Adapter {method} failed on {sheet_id} ({sheet_name!r}): {e}")
            log(
                f"  Adapter {method}: {n_adapter_calls} unique sheet(s) "
                f"({len(sheet_data)} held-out sheet(s), {len(rep_q_by_sheet)} rep queries)"
            )
        else:
            log(f"  Unknown method: {method}, skipping")
            continue

        log(f"  {len(all_chunks)} chunks")
        if not all_chunks:
            err_batch = {
                f"{method}/{strat}": {"n_chunks": 0, "error": "no chunks produced"}
                for strat in strategies
            }
            results.update(err_batch)
            _write_rag_results_batch(
                err_batch, save_details=save_details, log_fn=log, existing_agg=existing_agg,
            )
            continue

        texts = [c.get("text", "") for c in all_chunks]
        log(f"  Embedding {len(texts)} chunks for {method}...")
        chunk_embs = _embed_texts(embed_model, texts)
        faiss_index = _build_faiss_index(chunk_embs)
        bm25_index = _build_bm25_index(texts)

        for strat in strategies:
            key = f"{method}/{strat}"
            if _should_skip_rag_eval(
                key, resume, existing_agg, log, need_judge=use_llm_judge, frozen_bases=frozen_bases,
            ):
                results[key] = dict(existing_agg[key])
                continue
            log(f"  Evaluating {key}...")
            r = evaluate_method_v2(
                all_chunks, method_queries, embed_model,
                retrieval=strat,
                use_llm_judge=use_llm_judge,
                save_details=save_details,
                _prebuilt_faiss=faiss_index,
                _prebuilt_bm25=bm25_index,
                _prebuilt_chunk_embs=chunk_embs,
            )
            results[key] = r
            _write_rag_results_batch(
                {key: r}, save_details=save_details, log_fn=log, existing_agg=existing_agg,
            )
            for k, v in sorted(r.items()):
                if k.startswith("_"):
                    continue
                if isinstance(v, float):
                    log(f"    {k}: {v:.4f}")
                else:
                    log(f"    {k}: {v}")

    # Separate per-query details from aggregate metrics
    details_data = {}
    agg_results = {}
    for key, val in results.items():
        if isinstance(val, dict) and "_details" in val:
            details_data[key] = val.pop("_details")
        agg_results[key] = val

    out_path = config.DATA_DIR / "rag_eval_results.json"
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        existing.update(agg_results)
        agg_results = existing
    with open(out_path, "w") as f:
        json.dump(agg_results, f, indent=2)
    log(f"\nAggregate results saved to {out_path}")

    if details_data:
        details_path = config.DATA_DIR / "rag_eval_details.json"
        existing_details = {}
        if details_path.exists():
            with open(details_path) as f:
                existing_details = json.load(f)
        existing_details.update(details_data)
        with open(details_path, "w") as f:
            json.dump(existing_details, f, indent=2)
        log(f"Per-query details saved to {details_path}")

    for key in results:
        if key in details_data:
            results[key]["_details"] = details_data[key]
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Legacy v1 evaluation (backward compatible)
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_method(
    chunk_texts: list[str],
    queries: list[dict],
    embed_model,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict:
    """Evaluate retrieval quality for one chunking method (legacy v1)."""
    if not chunk_texts:
        return {f"recall@{k}": 0.0 for k in ks} | {"mrr": 0.0, "n_chunks": 0}

    chunk_embs = _embed_texts(embed_model, chunk_texts)
    index = _build_index(chunk_embs)

    q_texts = [q["question"] for q in queries]
    q_embs = _embed_texts(embed_model, q_texts)

    recalls = {k: 0 for k in ks}
    rr_sum = 0.0

    for qi, q in enumerate(queries):
        expected = q.get("expected_value", "")
        _, indices = _retrieve(index, q_embs[qi], k=max(ks))
        retrieved = [chunk_texts[int(idx)] for idx in indices if idx >= 0]

        first_hit = None
        for rank, text in enumerate(retrieved, start=1):
            if expected in text:
                if first_hit is None:
                    first_hit = rank
                break

        for k in ks:
            top_k = retrieved[:k]
            if any(expected in t for t in top_k):
                recalls[k] += 1

        if first_hit is not None:
            rr_sum += 1.0 / first_hit

    n_q = max(len(queries), 1)
    return {
        f"recall@{k}": recalls[k] / n_q for k in ks
    } | {
        "mrr": rr_sum / n_q,
        "n_chunks": len(chunk_texts),
    }


def run_rag_evaluation(
    queries_path: Path | None = None,
) -> dict:
    """Run full RAG evaluation across internal methods (legacy v1)."""
    if queries_path is None:
        queries_path = config.DATA_DIR / "rag_queries.json"

    if not queries_path.exists():
        print(f"No queries file at {queries_path}. Create it first.")
        print('Format: [{"question": "...", "expected_value": "...", "sheet_id": "..."}]')
        return {}

    with open(queries_path) as f:
        queries = json.load(f)

    print(f"Loaded {len(queries)} queries from {queries_path}")

    labeled_files = sorted(config.LABELED_DIR.glob("*.json"))
    if not labeled_files:
        print("No labeled data found.")
        return {}

    graph_texts: list[str] = []
    naive_texts: list[str] = []
    single_texts: list[str] = []

    for fp in labeled_files:
        with open(fp) as f:
            data = json.load(f)
        graph_texts.extend(c["text"] for c in _graph_chunks(data))
        naive_texts.extend(c["text"] for c in _naive_chunks(data))
        single_texts.extend(c["text"] for c in _single_cell_chunks(data))

    print(f"Chunks: graph={len(graph_texts)}, naive={len(naive_texts)}, single={len(single_texts)}")

    print("Loading embedding model...")
    embed_model = _load_embed_model()

    results = {}
    for name, texts in [("graph", graph_texts), ("naive", naive_texts),
                         ("single_cell", single_texts)]:
        print(f"\nEvaluating {name}...")
        r = evaluate_method(texts, queries, embed_model)
        results[name] = r
        for k, v in r.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

    # Separate per-query details from aggregate metrics
    details_data = {}
    agg_results = {}
    for key, val in results.items():
        if isinstance(val, dict) and "_details" in val:
            details_data[key] = val.pop("_details")
        agg_results[key] = val

    out_path = config.DATA_DIR / "rag_eval_results.json"
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        existing.update(agg_results)
        agg_results = existing
    with open(out_path, "w") as f:
        json.dump(agg_results, f, indent=2)
    log(f"\nAggregate results saved to {out_path}")

    if details_data:
        details_path = config.DATA_DIR / "rag_eval_details.json"
        existing_details = {}
        if details_path.exists():
            with open(details_path) as f:
                existing_details = json.load(f)
        existing_details.update(details_data)
        with open(details_path, "w") as f:
            json.dump(existing_details, f, indent=2)
        log(f"Per-query details saved to {details_path}")

    for key in results:
        if key in details_data:
            results[key]["_details"] = details_data[key]
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG evaluation")
    parser.add_argument("--queries", type=str, help="Path to queries JSON file (legacy v1)")
    parser.add_argument("--methods", type=str, default=None,
                        help="Comma-separated list of methods (v2)")
    parser.add_argument("--no-judge", action="store_true",
                        help="Skip LLM-as-a-judge evaluation")
    parser.add_argument("--architectures", type=str, default=None,
                        help="Comma-separated list of model architectures to evaluate")
    parser.add_argument("--strategies", type=str, default=None,
                        help="Comma-separated retrieval strategies (vector,bm25,hybrid_rrf,hybrid_rrf_rerank)")
    parser.add_argument("--save-details", action="store_true",
                        help="Save per-query details (retrieved chunks, judge verdicts)")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run all method/strategy keys (ignore checkpoints in rag_eval_results.json)",
    )
    parser.add_argument(
        "--pull-drive",
        action="store_true",
        help="Before eval: download rag_eval_dataset + RAG structure JSONs from Drive (OAuth or service account)",
    )
    parser.add_argument(
        "--no-resume-structure",
        action="store_true",
        help="Recompute rag_eval_structure_metrics.json entries even if present",
    )
    parser.add_argument(
        "--force-structure-metrics",
        action="store_true",
        help="Same as --no-resume-structure (recompute structure-vs-gold)",
    )
    parser.add_argument(
        "--save-structure-details",
        action="store_true",
        help="Store per-sheet _per_sheet in rag_eval_structure_metrics.json",
    )
    parser.add_argument(
        "--timing-exclude-first-sheet",
        action="store_true",
        help="For inference_timing aggregates only: drop the first predict_sheet call from mean/p95 (warmup)",
    )
    parser.add_argument(
        "--fill-missing-keys",
        type=str,
        default=None,
        help=(
            "Comma-separated rag_eval keys (e.g. pandas/hybrid_rrf). "
            "Runs generation + LLM judge only for queries missing generated_answer; "
            "merges into rag_eval_details.json and refreshes aggregates (bypasses frozen skip). "
            "Uses small batches with disk checkpoints (see --fill-batch-size, RAG_EVAL_FILL_*)."
        ),
    )
    parser.add_argument(
        "--fill-batch-size",
        type=int,
        default=None,
        help="Queries per fill batch (default: env RAG_EVAL_FILL_BATCH_SIZE or 3)",
    )
    parser.add_argument(
        "--fill-sleep-sec",
        type=float,
        default=None,
        help="Pause between fill batches in seconds (default: env RAG_EVAL_FILL_SLEEP_SEC or 4)",
    )
    parser.add_argument(
        "--recompute-retrieval-from-details",
        action="store_true",
        help=(
            "Reload rag_eval_details.json; recompute answer/source ranks from saved retrieved_chunks "
            "and current dataset gold (no retrieval, no LLM judge). Refreshes recall / source recall / MRR "
            "in rag_eval_results.json."
        ),
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        default="docling",
        choices=["plain", "docling"],
        help="Pipeline flavor suffix appended to learned-graph method keys (default: docling)",
    )
    args = parser.parse_args()

    if args.pull_drive:
        info = rag_eval_storage.prefetch_rag_eval_from_drive()
        print(json.dumps(info, indent=2))

    if args.queries:
        qp = Path(args.queries)
        run_rag_evaluation(qp)
    elif args.fill_missing_keys:
        key_list = [k.strip() for k in args.fill_missing_keys.split(",") if k.strip()]
        fill_missing_rag_detail_keys(
            key_list,
            use_llm_judge=not args.no_judge,
            save_details=True,
            fill_batch_size=args.fill_batch_size,
            fill_sleep_sec=args.fill_sleep_sec,
        )
    elif args.recompute_retrieval_from_details:
        summary = recompute_retrieval_ranks_from_saved_details()
        print(json.dumps(summary, indent=2))
    else:
        method_list = args.methods.split(",") if args.methods else None
        arch_list = args.architectures.split(",") if args.architectures else None
        strat_list = args.strategies.split(",") if args.strategies else None
        run_rag_evaluation_v2(
            methods=method_list,
            use_llm_judge=not args.no_judge,
            architectures=arch_list,
            retrieval_strategies=strat_list,
            save_details=args.save_details,
            resume=not args.no_resume,
            pipeline=args.pipeline,
            resume_structure=not args.no_resume_structure,
            force_structure_metrics=args.force_structure_metrics,
            save_structure_details=args.save_structure_details,
            timing_exclude_first_sheet=args.timing_exclude_first_sheet,
        )
