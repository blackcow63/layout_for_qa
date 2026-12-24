"""Evaluation pipeline for SpreadsheetGraph.

Four-level nested metrics:
  Level 1 — Coarse cell type (9 classes)
  Level 2 — Fine-grained cell type (13 classes)
  Level 3 — Fine-grained + table assignment
  Level 4 — Chunk match (position-based)

Plus ablation helpers and RAG comparison stubs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
)

import config
from chunk_builder import extract_chunks, chunk_to_text
from label_utils import (
    CELL_LABELS,
    COARSE_LABELS,
    is_data_label as _is_data_label,
    normalize_label as _normalize_label,
    clamp_header_level as _clamp,
    is_col_header,
    is_row_header,
)


# ═══════════════════════════════════════════════════════════════════════════
# Level 0 — Predicted Graph Structure Quality
# ═══════════════════════════════════════════════════════════════════════════

def _edge_set_from_index(edge_index) -> set[tuple[int, int]]:
    """Convert a (2, E) tensor to a set of (src, dst) tuples."""
    if edge_index is None or edge_index.numel() == 0:
        return set()
    src = edge_index[0].cpu().tolist()
    dst = edge_index[1].cpu().tolist()
    return {(s, d) for s, d in zip(src, dst)}


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def evaluate_adjacency(
    pred_adj: set[tuple[int, int]] | None,
    true_adj: set[tuple[int, int]] | None,
) -> dict:
    """Edge-level precision / recall / F1 for a single adjacency type."""
    pred = pred_adj or set()
    true = true_adj or set()
    tp = len(pred & true)
    fp = len(pred - true)
    fn = len(true - pred)
    return _prf(tp, fp, fn)


def dice_score(
    pred_adj: set[tuple[int, int]] | None,
    true_adj: set[tuple[int, int]] | None,
) -> float:
    """Dice coefficient between predicted and true edge sets."""
    pred = pred_adj or set()
    true = true_adj or set()
    intersection = len(pred & true)
    return 2 * intersection / max(len(pred) + len(true), 1)


def evaluate_level0(
    pred_adjs: dict[str, set[tuple[int, int]]],
    true_adjs: dict[str, set[tuple[int, int]]],
    pred_tables: list[int] | None = None,
    true_tables: list[int] | None = None,
) -> dict:
    """Level 0: predicted graph structure quality.

    Args:
        pred_adjs: dict mapping adjacency type name to predicted edge sets.
        true_adjs: dict mapping adjacency type name to ground-truth edge sets.
        pred_tables: predicted table assignments per node (for ARI).
        true_tables: ground-truth table assignments per node (for ARI).

    Returns dict with per-type edge F1, Dice, and table clustering ARI.
    """
    results: dict = {}
    for adj_type in ("table", "hier", "row", "col"):
        pred = pred_adjs.get(adj_type, set())
        true = true_adjs.get(adj_type, set())
        results[f"{adj_type}_edge"] = evaluate_adjacency(pred, true)
        results[f"{adj_type}_dice"] = dice_score(pred, true)

    if pred_tables is not None and true_tables is not None:
        results["table_ari"] = adjusted_rand_score(true_tables, pred_tables)
    else:
        results["table_ari"] = None

    all_pred = set()
    all_true = set()
    for adj_type in ("table", "hier", "row", "col"):
        all_pred |= {(adj_type, s, d) for s, d in pred_adjs.get(adj_type, set())}
        all_true |= {(adj_type, s, d) for s, d in true_adjs.get(adj_type, set())}
    tp = len(all_pred & all_true)
    fp = len(all_pred - all_true)
    fn = len(all_true - all_pred)
    results["overall_edge"] = _prf(tp, fp, fn)
    results["overall_dice"] = 2 * tp / max(len(all_pred) + len(all_true), 1)

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Level 1 — Coarse Cell Classification (9 classes)
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_level1(true_labels: list[str], pred_labels: list[str]) -> dict:
    """Coarse (9-class) cell classification metrics."""
    true_c = [_normalize_label(t) for t in true_labels]
    pred_c = [_normalize_label(p) for p in pred_labels]
    present = sorted({t for t in true_c + pred_c if t in set(COARSE_LABELS)})
    names = [l for l in COARSE_LABELS if l in present]
    report = classification_report(
        true_c, pred_c, labels=names, target_names=names,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": report.get("accuracy", 0.0),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class": {k: report[k] for k in names if k in report},
        "confusion_matrix": confusion_matrix(
            true_c, pred_c, labels=names,
        ).tolist(),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Level 2 — Fine-Grained Cell Classification (13 classes)
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_level2(true_labels: list[str], pred_labels: list[str]) -> dict:
    """Fine-grained (13-class) cell classification metrics."""
    true_f = [_clamp(t) for t in true_labels]
    pred_f = [_clamp(p) for p in pred_labels]
    present = sorted({t for t in true_f + pred_f if t in set(CELL_LABELS)})
    names = [l for l in CELL_LABELS if l in present]

    report = classification_report(
        true_f, pred_f, labels=names, target_names=names,
        output_dict=True, zero_division=0,
    )

    # Conditional header level accuracy
    col_correct, col_total = 0, 0
    row_correct, row_total = 0, 0
    for t, p in zip(true_f, pred_f):
        if is_col_header(t) and is_col_header(p):
            col_total += 1
            if t == p:
                col_correct += 1
        if is_row_header(t) and is_row_header(p):
            row_total += 1
            if t == p:
                row_correct += 1

    return {
        "accuracy": report.get("accuracy", 0.0),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class": {k: report[k] for k in names if k in report},
        "col_level_accuracy": col_correct / max(col_total, 1),
        "col_level_total": col_total,
        "row_level_accuracy": row_correct / max(row_total, 1),
        "row_level_total": row_total,
        "confusion_matrix": confusion_matrix(
            true_f, pred_f, labels=names,
        ).tolist(),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Level 3 — Fine-Grained + Table Assignment
# ═══════════════════════════════════════════════════════════════════════════

def _remap_table_ids(
    true_tables: list[int], pred_tables: list[int],
) -> dict[int, int]:
    """Find optimal mapping from predicted table IDs to true table IDs
    via the Hungarian algorithm on the cell-overlap matrix."""
    from scipy.optimize import linear_sum_assignment

    true_set = sorted(set(true_tables))
    pred_set = sorted(set(pred_tables))
    if not true_set or not pred_set:
        return {}

    overlap = np.zeros((len(true_set), len(pred_set)), dtype=int)
    t_idx = {t: i for i, t in enumerate(true_set)}
    p_idx = {p: i for i, p in enumerate(pred_set)}
    for t, p in zip(true_tables, pred_tables):
        overlap[t_idx[t], p_idx[p]] += 1

    row_ind, col_ind = linear_sum_assignment(-overlap)
    mapping: dict[int, int] = {}
    for ri, ci in zip(row_ind, col_ind):
        mapping[pred_set[ci]] = true_set[ri]
    return mapping


def evaluate_level3(
    true_labels: list[str], pred_labels: list[str],
    true_tables: list[int], pred_tables: list[int],
) -> dict:
    """Fine-grained + table assignment metrics."""
    mapping = _remap_table_ids(true_tables, pred_tables)
    remapped = [mapping.get(p, p) for p in pred_tables]

    true_f = [_clamp(t) for t in true_labels]
    pred_f = [_clamp(p) for p in pred_labels]

    joint_correct = sum(
        1 for t, p, tt, pt in zip(true_f, pred_f, true_tables, remapped)
        if t == p and tt == pt
    )
    total = len(true_labels)

    ari = adjusted_rand_score(true_tables, pred_tables) if total > 0 else 0.0

    # ARI only for multi-table sheets
    multi_table = len(set(t for t in true_tables if t > 0)) > 1
    ari_multi = ari if multi_table else None

    return {
        "joint_accuracy": joint_correct / max(total, 1),
        "ari": ari,
        "ari_multi_table": ari_multi,
        "table_remap": mapping,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Level 4 — Chunk Match
# ═══════════════════════════════════════════════════════════════════════════

def _chunk_key(chunk: dict, table_remap: dict[int, int] | None = None) -> tuple:
    """Position-based key for matching chunks."""
    pos = chunk.get("position", {})
    ctype = chunk.get("type", "value")
    if ctype in ("value", "aggregation"):
        row = chunk.get("row") or pos.get("row")
        col = chunk.get("col") or pos.get("col")
        return ("val", row, col)
    tid = chunk.get("table", 0)
    if table_remap:
        tid = table_remap.get(tid, tid)
    row = chunk.get("row") or pos.get("row", 0)
    rows = chunk.get("row_range", (row,))
    return ("rec", min(rows) if isinstance(rows, (list, tuple)) else rows, tid)


def _chunk_answerability(tc: dict, pc: dict) -> float:
    """Weighted content quality score for a matched chunk pair.

    Weights reflect RAG importance: column headers give the LLM context
    to interpret values, so they matter most.
    """
    v = float(tc.get("value") == pc.get("value"))
    ch = float(set(tc.get("col_headers") or []) == set(pc.get("col_headers") or []))
    rh = float((tc.get("row_headers") or []) == (pc.get("row_headers") or []))

    # For record chunks, compare attribute dicts instead of value
    if tc.get("type") == "record":
        v = float(tc.get("attributes") == pc.get("attributes"))

    m = float(tc.get("metadata") == pc.get("metadata"))
    return 0.35 * ch + 0.25 * rh + 0.25 * v + 0.15 * m


def _chunk_cells(chunk: dict) -> set[tuple[int, int]]:
    """Extract the set of (row, col) cell coordinates covered by a chunk."""
    ctype = chunk.get("type", "value")
    pos = chunk.get("position", {})

    if ctype in ("value", "aggregation"):
        r = pos.get("row", chunk.get("row"))
        c = pos.get("col", chunk.get("col"))
        if r is not None and c is not None:
            return {(r, c)}
        return set()

    if ctype == "record":
        row = pos.get("row", chunk.get("row"))
        if row is None:
            return set()
        attrs = chunk.get("attributes", {})
        cells = set()
        for key in attrs:
            parts = key.split(" > ")
            cells.add((row, key))
        if not cells:
            cells.add((row, 0))
        return {(row, i) for i in range(len(attrs) or 1)}

    return set()


def _chunk_cells_from_text(chunk: dict) -> str:
    """Use rendered text as a content fingerprint for soft matching."""
    return chunk.get("_text", "")


def _soft_match_chunks(
    true_chunks: list[dict], pred_chunks: list[dict],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Match true chunks to predicted chunks using text-overlap IoU.

    Falls back to text similarity when cell coordinates aren't reliable
    (record chunks have synthetic column indices). Uses token-level IoU
    on the rendered chunk text, which captures value, header, and metadata
    content.

    Returns list of (true_idx, pred_idx, iou) for matches above threshold.
    """
    def _tokens(text: str) -> set[str]:
        return set(text.lower().split())

    true_toks = [_tokens(c.get("_text", "")) for c in true_chunks]
    pred_toks = [_tokens(c.get("_text", "")) for c in pred_chunks]

    used_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    for ti, t_set in enumerate(true_toks):
        if not t_set:
            continue
        best_pi, best_iou = -1, 0.0
        for pi, p_set in enumerate(pred_toks):
            if pi in used_pred or not p_set:
                continue
            intersection = len(t_set & p_set)
            union = len(t_set | p_set)
            iou = intersection / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou = iou
                best_pi = pi
        if best_iou >= iou_threshold and best_pi >= 0:
            matches.append((ti, best_pi, best_iou))
            used_pred.add(best_pi)

    return matches


def evaluate_level4(
    true_data: dict, pred_data: dict,
    table_remap: dict[int, int] | None = None,
) -> dict:
    """Chunk-level precision / recall / F1, content accuracy, and RAG-aligned metrics.

    *true_data* and *pred_data* are the full labeled JSON dicts (with
    ``cells`` list).  Chunks are extracted internally so the caller
    doesn't need to do it.

    Returns both hard (exact key match) and soft (text-IoU) metrics,
    plus chunk_answerability scores.
    """
    true_chunks = extract_chunks(true_data)
    pred_chunks = extract_chunks(pred_data)

    for c in true_chunks:
        c["_text"] = chunk_to_text(c)
    for c in pred_chunks:
        c["_text"] = chunk_to_text(c)

    # ── Hard matching (existing, unchanged) ──────────────────────────────
    true_by_key: dict[tuple, dict] = {}
    for c in true_chunks:
        true_by_key[_chunk_key(c)] = c
    pred_by_key: dict[tuple, dict] = {}
    for c in pred_chunks:
        pred_by_key[_chunk_key(c, table_remap)] = c

    matched_keys = set(true_by_key) & set(pred_by_key)
    n_true = len(true_by_key)
    n_pred = len(pred_by_key)
    n_match = len(matched_keys)

    recall = n_match / max(n_true, 1)
    precision = n_match / max(n_pred, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    exact_match = 0
    val_match = 0
    col_hdr_match = 0
    row_hdr_match = 0
    meta_match = 0
    answerability_scores: list[float] = []

    for k in matched_keys:
        tc, pc = true_by_key[k], pred_by_key[k]
        if tc["_text"] == pc["_text"]:
            exact_match += 1
        if tc.get("value") == pc.get("value"):
            val_match += 1
        if set(tc.get("col_headers") or []) == set(pc.get("col_headers") or []):
            col_hdr_match += 1
        if (tc.get("row_headers") or []) == (pc.get("row_headers") or []):
            row_hdr_match += 1
        if tc.get("metadata") == pc.get("metadata"):
            meta_match += 1
        answerability_scores.append(_chunk_answerability(tc, pc))

    denom = max(n_match, 1)
    mean_ans = float(np.mean(answerability_scores)) if answerability_scores else 0.0
    chunk_answerability = mean_ans * recall

    # ── Soft matching (text-IoU) ─────────────────────────────────────────
    soft_matches = _soft_match_chunks(true_chunks, pred_chunks)
    n_soft = len(soft_matches)
    soft_recall = n_soft / max(n_true, 1)
    soft_precision = n_soft / max(n_pred, 1)
    soft_f1 = 2 * soft_precision * soft_recall / max(soft_precision + soft_recall, 1e-9)
    soft_mean_iou = float(np.mean([iou for _, _, iou in soft_matches])) if soft_matches else 0.0

    soft_ans_scores: list[float] = []
    for ti, pi, iou in soft_matches:
        soft_ans_scores.append(_chunk_answerability(true_chunks[ti], pred_chunks[pi]) * iou)
    soft_mean_ans = float(np.mean(soft_ans_scores)) if soft_ans_scores else 0.0
    soft_chunk_answerability = soft_mean_ans * soft_recall

    return {
        "chunk_recall": recall,
        "chunk_precision": precision,
        "chunk_f1": f1,
        "true_chunks": n_true,
        "pred_chunks": n_pred,
        "matched_chunks": n_match,
        "content_exact_match": exact_match / denom,
        "value_match": val_match / denom,
        "col_header_match": col_hdr_match / denom,
        "row_header_match": row_hdr_match / denom,
        "metadata_match": meta_match / denom,
        "chunk_answerability": chunk_answerability,
        "soft_chunk_recall": soft_recall,
        "soft_chunk_precision": soft_precision,
        "soft_chunk_f1": soft_f1,
        "soft_mean_iou": soft_mean_iou,
        "soft_chunk_answerability": soft_chunk_answerability,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Naive baseline chunks (for RAG comparison)
# ═══════════════════════════════════════════════════════════════════════════

def naive_flat_chunks(cells: list[dict], sheet_name: str = "") -> list[dict]:
    """Baseline: each spreadsheet row becomes one chunk."""
    rows_data: dict[int, list[str]] = {}
    for c in cells:
        if c.get("value", ""):
            rows_data.setdefault(c["row"], []).append(c["value"])

    chunks = []
    for row_idx in sorted(rows_data.keys()):
        text = f"Sheet: {sheet_name}. Row {row_idx}: " + " | ".join(rows_data[row_idx])
        chunks.append({"text": text, "method": "naive", "row": row_idx})
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# Graph quality (existing)
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_graph_quality(
    true_graph: nx.DiGraph, pred_graph: nx.DiGraph,
) -> dict:
    """Compare predicted graph edges against ground-truth."""
    def _edge_set(G):
        edges = set()
        for src, dst, data in G.edges(data=True):
            src_val = G.nodes[src].get("value", "")
            dst_val = G.nodes[dst].get("value", "")
            rel = data.get("relation", "unknown")
            edges.add((src_val, dst_val, rel))
        return edges

    true_edges = _edge_set(true_graph)
    pred_edges = _edge_set(pred_graph)

    if not true_edges and not pred_edges:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                "true_edges": 0, "pred_edges": 0}

    tp = len(true_edges & pred_edges)
    precision = tp / max(len(pred_edges), 1)
    recall = tp / max(len(true_edges), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "true_edges": len(true_edges), "pred_edges": len(pred_edges),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Per-sheet evaluation (used by train_compare for k-fold)
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_sheet(
    labeled_data: dict, predictions: list[dict],
) -> dict:
    """Run all 4 evaluation levels on a single sheet.

    Args:
        labeled_data: Full labeled JSON dict (ground truth).
        predictions: List of prediction dicts from ``predict_sheet``.

    Returns dict with keys ``level1``, ``level2``, ``level3``, ``level4``.
    """
    cells = labeled_data["cells"]
    labeled_map = {
        (c["row"], c["col"]): c
        for c in cells if _is_data_label(c.get("label", "unlabeled"))
    }
    pred_map = {(p["row"], p["col"]): p for p in predictions}

    # Align on common positions
    common_keys = sorted(set(labeled_map) & set(pred_map))
    if not common_keys:
        return {}

    true_labels = [labeled_map[k].get("label", "unlabeled") for k in common_keys]
    pred_labels = [pred_map[k]["label"] for k in common_keys]
    true_tables = [labeled_map[k].get("table", 0) for k in common_keys]
    pred_tables = [pred_map[k].get("table", 0) for k in common_keys]

    l1 = evaluate_level1(true_labels, pred_labels)
    l2 = evaluate_level2(true_labels, pred_labels)
    l3 = evaluate_level3(true_labels, pred_labels, true_tables, pred_tables)

    # Build pseudo-data dicts for chunk evaluation
    pred_data = dict(labeled_data)
    pred_cells = []
    for c in cells:
        key = (c["row"], c["col"])
        if key in pred_map:
            pc = dict(c)
            pc["label"] = pred_map[key]["label"]
            pc["table"] = pred_map[key].get("table", c.get("table", 0))
            pred_cells.append(pc)
        else:
            pred_cells.append(c)
    pred_data["cells"] = pred_cells

    l4 = evaluate_level4(labeled_data, pred_data, l3.get("table_remap"))

    return {"level1": l1, "level2": l2, "level3": l3, "level4": l4}


# ═══════════════════════════════════════════════════════════════════════════
# Ablation evaluation helpers
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_ablation_variant(
    labeled_data: dict,
    predictions: list[dict],
    variant: str = "A",
) -> dict:
    """Evaluate one of four ablation variants on a single sheet.

    Variants:
      A — Full learned (fine-grained labels + learned table edges)
      B — Fine-grained labels + heuristic table assignment
      C — Coarse labels + learned table edges + heuristic levels
      D — Coarse labels + heuristic table + heuristic levels (current pipeline)
    """
    import predict as _predict

    preds = [dict(p) for p in predictions]

    if variant in ("C", "D"):
        for p in preds:
            p["label"] = _normalize_label(p["label"])

    if variant in ("B", "D"):
        cells_raw = labeled_data.get("cells", [])
        _predict._assign_table_ids(cells_raw, preds)

    if variant in ("C", "D"):
        _predict._assign_header_levels(preds)

    return evaluate_sheet(labeled_data, preds)


# ═══════════════════════════════════════════════════════════════════════════
# Full evaluation (CLI entry-point, backward-compatible)
# ═══════════════════════════════════════════════════════════════════════════

def _run_model_classification_eval(labeled_files: list[Path]) -> Optional[dict]:
    """Run the trained model against labeled data, reporting 4-level metrics."""
    try:
        import predict as _predict
    except ImportError:
        return None

    model = _predict.load_model()
    if model is None:
        print("\nNo trained model found — skipping classification evaluation.")
        return None

    all_sheet_results: list[dict] = []

    for fp in labeled_files:
        with open(fp) as f:
            data = json.load(f)

        grid = {
            "cells": data["cells"],
            "grid_size": data.get("grid_size"),
            "merges": data.get("merges", []),
            "spreadsheet_id": data["source"]["spreadsheet_id"],
            "sheet_name": data["source"]["sheet_name"],
        }

        predictions = _predict.predict_sheet(grid)
        if not predictions:
            continue

        result = evaluate_sheet(data, predictions)
        if result:
            result["sheet_id"] = fp.stem
            all_sheet_results.append(result)

    if not all_sheet_results:
        print("\nNo overlapping predictions with labeled data.")
        return None

    # Aggregate
    def _mean(key_path: str) -> float:
        vals = []
        for r in all_sheet_results:
            obj = r
            for k in key_path.split("."):
                obj = obj.get(k, {}) if isinstance(obj, dict) else {}
            if isinstance(obj, (int, float)):
                vals.append(obj)
        return float(np.mean(vals)) if vals else 0.0

    summary = {
        "num_sheets": len(all_sheet_results),
        "level1_macro_f1": _mean("level1.macro_f1"),
        "level2_macro_f1": _mean("level2.macro_f1"),
        "level3_joint_accuracy": _mean("level3.joint_accuracy"),
        "level3_ari": _mean("level3.ari"),
        "level4_chunk_f1": _mean("level4.chunk_f1"),
        "level4_content_em": _mean("level4.content_exact_match"),
    }

    print(f"\n=== Evaluation Summary ({len(all_sheet_results)} sheets) ===")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    return summary


def run_full_evaluation():
    """Run evaluation on all labeled data: chunk quality + model classification."""
    labeled_files = sorted(config.LABELED_DIR.glob("*.json"))
    if not labeled_files:
        print("No labeled data found. Label some sheets first.")
        return

    print(f"Found {len(labeled_files)} labeled files\n")

    # Graph-based vs naive chunk quality comparison
    all_graph_chunks = []
    all_naive_chunks = []

    for fp in labeled_files:
        with open(fp) as f:
            data = json.load(f)

        sheet_name = data["source"]["sheet_name"]
        cells = data["cells"]
        labeled_cells = [c for c in cells if _is_data_label(c.get("label", "unlabeled"))]
        if not labeled_cells:
            continue

        print(f"\n--- {sheet_name} ({fp.name}) ---")
        print(f"  Labeled cells: {len(labeled_cells)}")

        graph_chunks = extract_chunks(data)
        for c in graph_chunks:
            c["_text"] = chunk_to_text(c)

        naive = naive_flat_chunks(cells, sheet_name)

        all_graph_chunks.extend(graph_chunks)
        all_naive_chunks.extend(naive)

        print(f"  Graph chunks: {len(graph_chunks)}, Naive chunks: {len(naive)}")

    print("\n\n=== Overall Chunk Quality ===")
    print(f"  Graph chunks total: {len(all_graph_chunks)}")
    print(f"  Naive chunks total: {len(all_naive_chunks)}")
    if all_graph_chunks:
        graph_texts = [c.get("_text", "") for c in all_graph_chunks]
        print(f"  Graph avg context length: {np.mean([len(t) for t in graph_texts]):.0f}")

    classification_results = _run_model_classification_eval(labeled_files)

    results: dict = {
        "num_sheets": len(labeled_files),
        "graph_chunk_count": len(all_graph_chunks),
        "naive_chunk_count": len(all_naive_chunks),
    }
    if classification_results:
        results["classification"] = classification_results

    out_path = config.DATA_DIR / "evaluation_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    run_full_evaluation()
