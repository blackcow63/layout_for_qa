"""Naive rule-based cell labeling baseline (zero ML).

Three tiers of increasing sophistication:
  T0 — content type only (value string + formula type)
  T1 — content + position relative to detected data rectangle
  T2 — content + position + formatting + neighborhood analysis

Each tier produces coarse labels (9 classes). T2 also assigns fine-grained
header levels (13 classes) and table IDs via blank-row segmentation.

Usage:
    python naive_baseline.py                     # evaluate all tiers
    python naive_baseline.py --tier 2            # single tier
    python naive_baseline.py --output results.json
"""

from __future__ import annotations

import json
import re
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import config
from evaluate import evaluate_sheet
from label_utils import is_known_label

AGGREGATION_FORMULAS = {"sum", "average", "count", "max", "min", "sumproduct"}
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")
_PLACEHOLDERS = {"-", "–", "—", "--", "n/a", "na", "n.a.", "..", "...", "x", "*", "nd", "(na)", "(d)", "(x)"}
# Export artifacts (pandas "Unnamed: 3", "Column4", "Field 2"): same pattern as rag_baselines._ARTIFACT_RE
_ARTIFACT_RE = re.compile(r"^(Unnamed[:\s]*\d+|Column\s?\d+|Field\s?\d+)$", re.I)


def _is_numeric(value: str) -> bool:
    if not value.strip():
        return False
    try:
        float(value.replace(",", "").replace(" ", "").replace("%", "").replace("$", "")
              .replace("£", "").replace("€", "").replace("(", "").replace(")", ""))
        return True
    except ValueError:
        return False


# ═══════════════════════════════════════════════════════════════════════════
# Tier 0: Content-Type Only
# ═══════════════════════════════════════════════════════════════════════════

def classify_tier0(cell: dict) -> str:
    value = (cell.get("value") or "").strip()

    if not value:
        return "empty"
    if re.match(r"^(Unnamed[:\s]*\d+|Column\d+|Field\d+)$", value, re.I):
        return "junk"
    ft = (cell.get("formula_type") or "").lower()
    if cell.get("has_formula") and ft in AGGREGATION_FORMULAS:
        return "aggregation"
    return "value"


# ═══════════════════════════════════════════════════════════════════════════
# Tier 1: Content + Position (data-rectangle heuristic)
# ═══════════════════════════════════════════════════════════════════════════

def _find_data_rectangle(grid: dict, max_row: int, max_col: int):
    row_num = defaultdict(int)
    col_num = defaultdict(int)
    for (r, c), cell in grid.items():
        if _is_numeric((cell.get("value") or "")):
            row_num[r] += 1
            col_num[c] += 1

    data_start_row = max_row + 1
    for r in sorted(row_num):
        filled = sum(1 for cc in range(max_col + 1)
                     if (r, cc) in grid and (grid[(r, cc)].get("value") or "").strip())
        if filled > 0 and row_num[r] / filled >= 0.3:
            data_start_row = r
            break

    data_start_col = 0
    for c in sorted(col_num):
        filled = sum(1 for rr in range(max_row + 1)
                     if (rr, c) in grid and (grid[(rr, c)].get("value") or "").strip())
        if filled > 0 and col_num[c] / filled >= 0.3:
            data_start_col = c
            break

    data_end_row = max(row_num.keys(), default=max_row)
    data_end_col = max(col_num.keys(), default=max_col)

    return data_start_row, data_start_col, data_end_row, data_end_col


def classify_tier1(cell: dict, data_rect: tuple, grid: dict) -> str:
    value = (cell.get("value") or "").strip()
    r, c = cell["row"], cell["col"]
    sr, sc, er, ec = data_rect

    if not value:
        return "empty"
    if re.match(r"^(Unnamed[:\s]*\d+|Column\d+|Field\d+)$", value, re.I):
        return "junk"
    ft = (cell.get("formula_type") or "").lower()
    if cell.get("has_formula") and ft in AGGREGATION_FORMULAS:
        return "aggregation"

    is_num = _is_numeric(value)
    in_data_rows = sr <= r <= er
    in_data_cols = sc <= c <= ec

    if r < sr:
        if is_num:
            return "value"
        return "col_header" if r >= sr - 3 else "metadata"

    if in_data_rows and c < sc:
        return "value" if is_num else "row_header"

    if r > er:
        return "aggregation" if is_num else "metadata"

    if in_data_rows and in_data_cols:
        return "value"

    if in_data_rows and c > ec:
        return "metadata"

    return "value"


# ═══════════════════════════════════════════════════════════════════════════
# Tier 2: Content + Position + Formatting + Neighborhood
# ═══════════════════════════════════════════════════════════════════════════

def classify_tier2(cell: dict, data_rect: tuple, grid: dict) -> str:
    value = (cell.get("value") or "").strip()
    r, c = cell["row"], cell["col"]
    sr, sc, er, ec = data_rect

    if not value:
        return "empty"
    if re.match(r"^(Unnamed[:\s]*\d+|Column\d+|Field\d+)$", value, re.I):
        return "junk"

    ft = (cell.get("formula_type") or "").lower()
    if cell.get("has_formula") and ft in AGGREGATION_FORMULAS:
        return "aggregation"

    is_num = _is_numeric(value)

    colspan = cell.get("colspan", 1) or 1
    if cell.get("is_merged") and colspan >= 3 and not is_num:
        return "metadata"

    if r <= 1 and not is_num and len(value) > 20:
        return "metadata"

    if re.match(r"^[\*†‡§]", value) or re.match(r"^(note|see |source[:\s])", value, re.I):
        has_numeric_neighbor = any(
            _is_numeric((grid.get((r + dr, c + dc)) or {}).get("value", ""))
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
        )
        return "comment" if has_numeric_neighbor else "metadata"

    if is_num and cell.get("is_bold"):
        row_cells = [grid.get((r, cc)) for cc in range(c) if (r, cc) in grid]
        row_text = " ".join((rc.get("value") or "").lower() for rc in row_cells if rc)
        if re.search(r"(total|sum|razem|ogółem|subtotal|grand|suma|итого)", row_text):
            return "aggregation"

    in_data_rows = sr <= r <= er
    in_data_cols = sc <= c <= ec

    if r < sr:
        if is_num:
            return "value"
        if r >= sr - 1:
            return "col_header"
        header_band_start = sr - 1
        while header_band_start > 0 and any(
            (grid.get((header_band_start - 1, cc)) or {}).get("value", "").strip()
            for cc in range(sc, ec + 1)
        ):
            header_band_start -= 1
        return "col_header" if r >= header_band_start else "metadata"

    if in_data_rows and c < sc:
        return "value" if is_num else "row_header"

    if r > er:
        return "aggregation" if is_num else "metadata"

    if in_data_rows and in_data_cols:
        if is_num:
            return "value"
        col_cells = [grid.get((rr, c)) for rr in range(sr, er + 1) if (rr, c) in grid]
        col_vals = [(cc.get("value") or "") for cc in col_cells if cc and (cc.get("value") or "").strip()]
        num_ratio = sum(1 for v in col_vals if _is_numeric(v)) / max(len(col_vals), 1)
        return "value" if num_ratio < 0.3 else "row_header"

    return "metadata"


def _assign_header_levels(cells: list[dict], data_rect: tuple,
                          coarse_labels: dict) -> dict:
    sr, sc, _, _ = data_rect
    result = {}
    for cell in cells:
        r, c = cell["row"], cell["col"]
        coarse = coarse_labels.get((r, c), "empty")
        if coarse == "col_header":
            level = max(1, min(sr - r, 3))
            result[(r, c)] = f"col_header_{level}"
        elif coarse == "row_header":
            level = max(1, min(sc - c, 3))
            result[(r, c)] = f"row_header_{level}"
        else:
            result[(r, c)] = coarse
    return result


def _detect_tables(grid: dict, max_row: int, max_col: int) -> dict:
    blank_rows = set()
    for r in range(max_row + 1):
        if all(
            not (grid.get((r, c)) or {}).get("value", "").strip()
            for c in range(max_col + 1)
        ):
            blank_rows.add(r)

    table_id = 0
    row_to_table = {}
    in_table = False
    for r in range(max_row + 1):
        if r in blank_rows:
            in_table = False
            continue
        if not in_table:
            table_id += 1
            in_table = True
        row_to_table[r] = table_id

    return {(r, c): row_to_table.get(r, 0) for (r, c) in grid}


# ═══════════════════════════════════════════════════════════════════════════
# Sheet-level prediction (matches predict.predict_sheet output format)
# ═══════════════════════════════════════════════════════════════════════════

def predict_sheet_naive(data: dict, tier: int = 2) -> list[dict]:
    """Run naive baseline on a labeled JSON dict, returning predictions.

    Returns list of {"row", "col", "label", "table", "confidence"} dicts.
    """
    cells = data.get("cells", [])
    if not cells:
        return []

    grid = {}
    for c in cells:
        grid[(c["row"], c["col"])] = c

    max_row = max(r for r, _ in grid) if grid else 0
    max_col = max(c for _, c in grid) if grid else 0

    if tier == 0:
        coarse = {(c["row"], c["col"]): classify_tier0(c) for c in cells}
        fine = coarse
        tables = {k: 0 for k in grid}
    else:
        data_rect = _find_data_rectangle(grid, max_row, max_col)

        if tier == 1:
            coarse = {(c["row"], c["col"]): classify_tier1(c, data_rect, grid) for c in cells}
            fine = coarse
        else:
            coarse = {(c["row"], c["col"]): classify_tier2(c, data_rect, grid) for c in cells}
            fine = _assign_header_levels(cells, data_rect, coarse)

        tables = _detect_tables(grid, max_row, max_col)

    predictions = []
    for c in cells:
        key = (c["row"], c["col"])
        predictions.append({
            "row": c["row"],
            "col": c["col"],
            "label": fine.get(key, "empty"),
            "table": tables.get(key, 0),
            "confidence": 1.0,
        })
    return predictions


# ═══════════════════════════════════════════════════════════════════════════
# Rule roles inside detected tables (PVLDB 2027 rule baseline, added 2026-12-20)
# ═══════════════════════════════════════════════════════════════════════════

def predict_sheet_rules(grid: dict) -> list[dict] | None:
    """Rule-based 13-class roles inside the SAME tables the learned pipeline uses.

    Differs from :func:`predict_sheet_naive` only in scope: the tier-2 rules run
    separately inside each table found by ``predict._synthesise_table_ids`` (the
    Docling-style flood fill the GNN pipeline uses), instead of once over the
    whole sheet. Table ids are then assigned with the same post-classification
    call as ``predict.predict_sheet``. No trained model is involved.

    Output format matches ``predict.predict_sheet``:
    ``[{"row", "col", "label", "table", "confidence"}, ...]`` over non-empty cells.
    """
    from predict import _synthesise_table_ids, _assign_synthesised_table_ids

    cells = grid.get("cells", [])
    all_cells = [c for c in cells if c.get("value", "") != ""]  # same node set as predict_sheet
    if len(all_cells) < 3:
        return None

    tid_geo = _synthesise_table_ids(all_cells, predictions=None)
    by_table: dict[int, dict] = defaultdict(dict)
    for c in all_cells:
        by_table[tid_geo.get((c["row"], c["col"]), 0)][(c["row"], c["col"])] = c

    labels: dict[tuple[int, int], str] = {}
    # Export artifacts carry no meaning: junk, and hidden from the table rules below.
    for tid in list(by_table):
        for k, c in list(by_table[tid].items()):
            if _ARTIFACT_RE.match((c.get("value") or "").strip()):
                labels[k] = "junk"
                del by_table[tid][k]
        if not by_table[tid]:
            del by_table[tid]
    for tid, sub in by_table.items():
        if tid == 0:
            continue
        # Rows of year labels (1960 | 1961 | ...) above the data are headers, not values:
        # hide them from the numeric test by working on a copy with prefixed values.
        rows_vals = defaultdict(list)
        for (r, c), cell in sub.items():
            rows_vals[r].append((cell.get("value") or "").strip())
        year_rows = {
            r for r, vs in rows_vals.items()
            if sum(1 for v in vs if _YEAR_RE.match(v)) >= 3
            and all(_YEAR_RE.match(v) or not _is_numeric(v) for v in vs)
        }
        if year_rows:
            sub = {k: (dict(c, value="Y" + str(c.get("value"))) if k[0] in year_rows
                       and _YEAR_RE.match((c.get("value") or "").strip()) else c)
                   for k, c in sub.items()}
        max_r = max(r for r, _ in sub)
        max_c = max(c for _, c in sub)
        rect = _find_data_rectangle(sub, max_r, max_c)
        # Header anchor (same rule as rag_baselines._mr_header_band): the lowest non-numeric row
        # above the data that fills >= half the table width is the column-header row. Text-only
        # rows between it and the first numeric row (e.g. countries without data) are data rows.
        sr0, sc0, er0, ec0 = rect
        width = ec0 - sc0 + 1
        fill = defaultdict(int)
        numeric_row = defaultdict(bool)
        for (r, c), cell in sub.items():
            if sc0 <= c <= ec0 and r < sr0:
                fill[r] += 1
                if _is_numeric((cell.get("value") or "").strip()):
                    numeric_row[r] = True
        anchors = [r for r, n in fill.items() if n >= max(2, 0.5 * width) and not numeric_row[r]]
        if anchors and max(anchors) < sr0 - 1:
            rect = (max(anchors) + 1, sc0, er0, ec0)
        tcells = list(sub.values())
        coarse = {(c["row"], c["col"]): classify_tier2(c, rect, sub) for c in tcells}
        # Missing-value placeholders inside the data block are values, not headers.
        sr0, sc0, er0, ec0 = rect
        for c in tcells:
            if (sr0 <= c["row"] <= er0 and sc0 <= c["col"] <= ec0
                    and (c.get("value") or "").strip().lower() in _PLACEHOLDERS):
                coarse[(c["row"], c["col"])] = "value"
        fine = _assign_header_levels(tcells, rect, coarse)
        # The topmost metadata row above the header band is the table title.
        sr = rect[0]
        meta_rows = sorted({r for (r, _c), lab in fine.items() if lab == "metadata" and r < sr})
        if meta_rows:
            top = meta_rows[0]
            for (r, c), lab in list(fine.items()):
                if r == top and lab == "metadata":
                    fine[(r, c)] = "header"
        labels.update(fine)

    # Sheet-level cells outside every table: the first text cell ABOVE the first table
    # is the sheet title, everything else (notes, footnotes, stray values) is metadata.
    first_table_row = min((r for tid, sub in by_table.items() if tid for (r, _c) in sub), default=10**9)
    t0 = sorted(by_table.get(0, {}).values(), key=lambda c: (c["row"], c["col"]))
    title_done = False
    for c in t0:
        v = (c.get("value") or "").strip()
        if (not title_done and v and not _is_numeric(v) and c["row"] < first_table_row):
            labels[(c["row"], c["col"])] = "header"
            title_done = True
        else:
            labels[(c["row"], c["col"])] = "metadata"

    predictions = [
        {"row": c["row"], "col": c["col"], "label": labels.get((c["row"], c["col"]), "value"),
         "confidence": 1.0, "table": 1}
        for c in all_cells
    ]
    _assign_synthesised_table_ids(all_cells, predictions)
    return predictions


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation runner
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_baseline(tier: int = 2, verbose: bool = True) -> dict:
    """Evaluate a naive baseline tier on all labeled data.

    Returns a dict with aggregate metrics and per_sheet detail (same shape
    as the GNN experiment results for dashboard integration).
    """
    labeled_files = sorted(config.LABELED_DIR.glob("*.json"))
    labeled_files = [
        fp for fp in labeled_files
        if not fp.stem.endswith("_embeddings")
    ]

    per_sheet = []
    for fp in labeled_files:
        with open(fp) as f:
            data = json.load(f)

        labeled_cells = [c for c in data.get("cells", [])
                         if is_known_label(c.get("label", ""))]
        if not labeled_cells:
            continue

        predictions = predict_sheet_naive(data, tier=tier)
        result = evaluate_sheet(data, predictions)
        if result:
            result["sheet_id"] = fp.stem
            per_sheet.append(result)
            if verbose:
                l1 = result.get("level1", {})
                print(f"  {fp.stem[:60]:60s}  "
                      f"acc={l1.get('accuracy', 0):.3f}  "
                      f"mF1={l1.get('macro_f1', 0):.3f}")

    if not per_sheet:
        print("No sheets evaluated.")
        return {}

    def _mean(key_path: str) -> float:
        vals = []
        for r in per_sheet:
            obj = r
            for k in key_path.split("."):
                obj = obj.get(k, {}) if isinstance(obj, dict) else {}
            if isinstance(obj, (int, float)):
                vals.append(obj)
        return float(np.mean(vals)) if vals else 0.0

    summary = {
        "tier": tier,
        "tier_name": f"T{tier}",
        "arch": f"naive_t{tier}",
        "seed": 0,
        "fold": 0,
        "num_sheets": len(per_sheet),
        "best_acc": _mean("level1.accuracy"),
        "macro_f1_mean": _mean("level1.macro_f1"),
        "chunk_f1_mean": _mean("level4.chunk_f1"),
        "train_time_s": 0,
        "num_params": 0,
        "level1_macro_f1": _mean("level1.macro_f1"),
        "level2_macro_f1": _mean("level2.macro_f1"),
        "level3_joint_accuracy": _mean("level3.joint_accuracy"),
        "level3_ari": _mean("level3.ari"),
        "level4_chunk_f1": _mean("level4.chunk_f1"),
        "level4_content_em": _mean("level4.content_exact_match"),
        "per_sheet": per_sheet,
    }
    return summary


def run_all_tiers(output_path: Path | None = None) -> dict:
    """Evaluate all three tiers, save results, and print summary."""
    results = {}
    for tier in (0, 1, 2):
        print(f"\n{'='*60}")
        print(f"  Naive Baseline — Tier {tier}")
        print(f"{'='*60}")
        results[f"naive_t{tier}"] = evaluate_baseline(tier=tier)

    # Print summary table
    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    print(f"{'Tier':<8} {'Accuracy':>10} {'Macro F1':>10} {'Chunk F1':>10} "
          f"{'ARI':>10} {'Content EM':>12} {'Sheets':>8}")
    print("-" * 70)
    for key, r in results.items():
        if not r:
            continue
        print(f"{r['tier_name']:<8} {r['best_acc']:>10.4f} {r['level1_macro_f1']:>10.4f} "
              f"{r['level4_chunk_f1']:>10.4f} {r['level3_ari']:>10.4f} "
              f"{r['level4_content_em']:>12.4f} {r['num_sheets']:>8d}")

    out = output_path or (config.EXPERIMENTS_DIR / "naive_baseline_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run naive rule-based baseline evaluation")
    parser.add_argument("--tier", type=int, choices=[0, 1, 2],
                        help="Evaluate a single tier (default: all three)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path")
    args = parser.parse_args()

    if args.tier is not None:
        print(f"\n  Naive Baseline — Tier {args.tier}\n")
        result = evaluate_baseline(tier=args.tier)
        if result:
            out = Path(args.output) if args.output else (config.EXPERIMENTS_DIR / f"naive_t{args.tier}_results.json")
            with open(out, "w") as f:
                json.dump(result, f, indent=2, default=str)
            print(f"\nSaved to {out}")
    else:
        run_all_tiers(Path(args.output) if args.output else None)
