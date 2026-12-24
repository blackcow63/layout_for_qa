"""
Extract TableSense-inspired structural features from labeled JSON files.
Outputs a parquet file ready for ML training.

Features include formula-derived attributes and respect table boundaries
for neighborhood computation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

import config
from label_utils import is_row_header, is_col_header, header_level
from xlsx_client import count_formula_refs, formula_has_cross_sheet

FORMULA_TYPES = ["sum", "average", "count", "vlookup", "hlookup",
                 "index_match", "if", "max", "min", "round",
                 "sumproduct", "arithmetic", "other"]
FTYPE_TO_IDX = {ft: i + 1 for i, ft in enumerate(FORMULA_TYPES)}


_FOOTNOTE_MARKERS = {"*", "**", "***", "†", "‡", "§", "¶", "||"}

_UNIT_INDICATORS_WORD = {
    "usd", "eur", "pln", "jpy", "gbp", "chf", "cad", "aud", "cny", "krw",
    "mln", "tys", "bln", "trn",
    "millions", "thousands", "billions", "units",
    "bps", "pp", "kg", "mt", "mwh", "gwh", "kwh",
}
_UNIT_INDICATORS_SUBSTR = {"p.p.", "000s"}


def _content_features(value: str) -> dict:
    """String-level features for a cell value."""
    n = len(value)
    if n == 0:
        return {
            "is_empty": True, "is_numeric": False, "is_date": False,
            "string_length": 0, "digit_ratio": 0.0, "letter_ratio": 0.0,
            "upper_ratio": 0.0, "has_special_chars": False, "word_count": 0,
            "starts_footnote": False, "has_footnote_ref": False,
            "ends_colon": False, "has_parenthetical": False,
            "is_all_caps": False, "has_numbering": False,
            "has_unit": False, "char_diversity": 0.0,
            "special_char_ratio": 0.0, "line_count": 1,
            "token_len_var": 0.0, "leading_spaces": 0,
            "starts_paren": False, "ends_paren": False,
            "has_internal_colon": False,
        }

    digits = sum(c.isdigit() for c in value)
    letters = sum(c.isalpha() for c in value)
    uppers = sum(c.isupper() for c in value)

    is_numeric = False
    try:
        float(value.replace(",", "").replace(" ", "").replace("%", ""))
        is_numeric = True
    except ValueError:
        pass

    date_pattern = re.compile(
        r"\d{1,4}[-/\.]\d{1,2}[-/\.]\d{1,4}|"
        r"\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", re.I
    )
    is_date = bool(date_pattern.search(value))

    val_stripped = value.strip()
    val_lower = value.lower().strip()

    starts_footnote = (val_stripped in _FOOTNOTE_MARKERS
                       or any(val_stripped.startswith(m) for m in _FOOTNOTE_MARKERS))
    has_footnote_ref = bool(
        re.search(r"\[\d+\]|\(\d+\)|\[[a-z]\]|[\u00B9\u00B2\u00B3\u2070-\u2079]", value))
    ends_colon = val_stripped.endswith(":")
    has_parenthetical = bool(re.search(r"\([a-zA-Z%][a-zA-Z0-9% .,]*\)", value))

    letter_chars = [ch for ch in value if ch.isalpha()]
    is_all_caps = len(letter_chars) > 0 and all(ch.isupper() for ch in letter_chars)

    has_numbering = bool(
        re.match(r"^(\d{1,3}[\.\)]\s|[a-zA-Z][\.\)]\s|[ivxIVX]+[\.\)]\s)", val_stripped))

    val_lower_words = set(re.findall(r"[a-z0-9.]+", val_lower))
    has_unit = (bool(val_lower_words & _UNIT_INDICATORS_WORD)
                or any(u in val_lower for u in _UNIT_INDICATORS_SUBSTR)
                or any(sym in value for sym in ("$", "£", "€", "¥", "₩", "₽", "zł")))

    char_diversity = len(set(value)) / n
    special_chars = sum(1 for ch in value if not ch.isalnum() and not ch.isspace())
    special_char_ratio = special_chars / n
    line_count = value.count("\n") + 1

    words = value.split()
    if len(words) > 1:
        wlens = [len(w) for w in words]
        mean_wl = sum(wlens) / len(wlens)
        token_len_var = sum((wl - mean_wl) ** 2 for wl in wlens) / len(wlens)
    else:
        token_len_var = 0.0

    leading_spaces = len(value) - len(value.lstrip(" "))

    return {
        "is_empty": False,
        "is_numeric": is_numeric,
        "is_date": is_date,
        "string_length": n,
        "digit_ratio": digits / n,
        "letter_ratio": letters / n,
        "upper_ratio": uppers / max(letters, 1),
        "has_special_chars": bool(re.search(r"[^\w\s.,%-]", value)),
        "word_count": len(words),
        "starts_footnote": starts_footnote,
        "has_footnote_ref": has_footnote_ref,
        "ends_colon": ends_colon,
        "has_parenthetical": has_parenthetical,
        "is_all_caps": is_all_caps,
        "has_numbering": has_numbering,
        "has_unit": has_unit,
        "char_diversity": char_diversity,
        "special_char_ratio": special_char_ratio,
        "line_count": line_count,
        "token_len_var": token_len_var,
        "leading_spaces": leading_spaces,
        "starts_paren": val_stripped.startswith("("),
        "ends_paren": val_stripped.endswith(")"),
        "has_internal_colon": ":" in value and not val_stripped.endswith(":"),
    }


def _formula_features(cell: dict) -> dict:
    """Extract formula-related features from a cell."""
    has_formula = cell.get("has_formula", False)
    formula = cell.get("formula") or ""
    formula_type = cell.get("formula_type")

    return {
        "has_formula": bool(has_formula),
        "formula_type_idx": FTYPE_TO_IDX.get(formula_type, 0) if formula_type else 0,
        "formula_ref_count": count_formula_refs(formula) if formula else 0,
        "formula_cross_sheet": formula_has_cross_sheet(formula) if formula else False,
    }


def _neighborhood_features(
    row: int, col: int, cell_lookup: dict, grid_rows: int, grid_cols: int,
    table_id: int = 0, table_lookup: dict | None = None,
) -> dict:
    """Features based on the 4-directional neighborhood, respecting table boundaries."""
    directions = {"above": (-1, 0), "below": (1, 0), "left": (0, -1), "right": (0, 1)}
    feats = {}
    empty_count = 0
    numeric_count = 0

    for name, (dr, dc) in directions.items():
        nr, nc = row + dr, col + dc
        key = f"{nr},{nc}"
        neighbor = cell_lookup.get(key)

        # Respect table boundary: treat cross-table neighbors as empty
        if neighbor is not None and table_lookup is not None:
            neighbor_table = table_lookup.get(key, 0)
            if table_id != 0 and neighbor_table != 0 and neighbor_table != table_id:
                neighbor = None

        if neighbor is None or neighbor["value"] == "":
            feats[f"neighbor_{name}_empty"] = True
            feats[f"neighbor_{name}_numeric"] = False
            feats[f"neighbor_{name}_type"] = "empty"
            empty_count += 1
        else:
            val = neighbor["value"]
            cf = _content_features(val)
            is_num = cf["is_numeric"]
            feats[f"neighbor_{name}_empty"] = False
            feats[f"neighbor_{name}_numeric"] = is_num
            feats[f"neighbor_{name}_type"] = "numeric" if is_num else "string"
            if is_num:
                numeric_count += 1

    feats["empty_neighbor_count"] = empty_count
    feats["numeric_neighbor_count"] = numeric_count

    feats["at_top_edge"] = row == 0
    feats["at_left_edge"] = col == 0
    feats["at_bottom_edge"] = row == grid_rows - 1
    feats["at_right_edge"] = col == grid_cols - 1

    return feats


def extract_features_from_file(filepath: Path) -> list[dict]:
    """Extract feature vectors from a single labeled JSON."""
    with open(filepath) as f:
        data = json.load(f)

    source = data["source"]
    cells = data["cells"]
    sheet_id = f"{source['spreadsheet_id']}_{source['sheet_name']}"

    cell_lookup = {}
    table_lookup = {}
    for c in cells:
        key = f"{c['row']},{c['col']}"
        cell_lookup[key] = c
        table_lookup[key] = c.get("table", 0)

    inline_comment_targets = set()
    for c in cells:
        if c.get("label") == "comment" and c.get("comment_target"):
            tgt = c["comment_target"]
            inline_comment_targets.add((tgt["row"], tgt["col"]))

    max_row = max((c["row"] for c in cells), default=0) + 1
    max_col = max((c["col"] for c in cells), default=0) + 1

    rows = []
    for c in cells:
        r, col_idx = c["row"], c["col"]
        value = c.get("value", "")
        label = c.get("label", "unlabeled")
        table_id = c.get("table", 0)

        feat = {
            "sheet_id": sheet_id,
            "row": r,
            "col": col_idx,
            "rel_row": r / max(max_row, 1),
            "rel_col": col_idx / max(max_col, 1),
            "dist_from_origin": (r**2 + col_idx**2) ** 0.5,
            "table_id": table_id,
            "is_sheet_metadata": int(table_id == 0),
        }

        feat.update(_content_features(value))

        feat["is_bold"] = c.get("is_bold", False)
        feat["is_italic"] = c.get("is_italic", False)
        feat["is_underline"] = c.get("is_underline", False)
        feat["is_merged"] = c.get("is_merged", False)
        feat["has_border_top"] = c.get("has_border_top", False)
        feat["has_border_left"] = c.get("has_border_left", False)
        feat["has_border_bottom"] = c.get("has_border_bottom", False)
        feat["has_border_right"] = c.get("has_border_right", False)
        feat["indent"] = c.get("indent", 0)
        feat["has_comment"] = bool(c.get("comment"))
        feat["has_inline_note"] = (r, col_idx) in inline_comment_targets

        feat.update(_formula_features(c))

        if is_row_header(label) or is_col_header(label):
            feat["header_level"] = header_level(label)
        else:
            feat["header_level"] = 0

        feat.update(
            _neighborhood_features(
                r, col_idx, cell_lookup, max_row, max_col,
                table_id=table_id, table_lookup=table_lookup,
            )
        )

        feat["label"] = label
        rows.append(feat)

    return rows


def extract_all() -> pd.DataFrame:
    """Process all labeled JSONs and return a single DataFrame."""
    labeled_dir = config.LABELED_DIR
    all_rows = []

    json_files = sorted(labeled_dir.glob("*.json"))
    if not json_files:
        print(f"No labeled files found in {labeled_dir}")
        return pd.DataFrame()

    for fp in json_files:
        print(f"Processing {fp.name}...")
        rows = extract_features_from_file(fp)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)

    bool_cols = [c for c in df.columns if df[c].dtype == "bool" or c.startswith("is_") or c.startswith("at_") or c.startswith("has_")]
    for c in bool_cols:
        if c in df.columns:
            df[c] = df[c].astype(int)

    type_cols = [c for c in df.columns if c.endswith("_type")]
    for c in type_cols:
        df[c] = df[c].astype("category").cat.codes

    return df


if __name__ == "__main__":
    df = extract_all()
    if not df.empty:
        out_path = config.DATA_DIR / "features.parquet"
        df.to_parquet(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")
        print(f"Label distribution:\n{df['label'].value_counts()}")
    else:
        print("No data to process.")
