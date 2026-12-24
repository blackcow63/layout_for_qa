"""Local .xlsx file reader. Produces the same output format as sheets_client.py.

Dual-loads workbooks to extract both computed values and formula strings.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from openpyxl import load_workbook
from openpyxl.cell.cell import Cell
from openpyxl.styles import Border, Side, PatternFill

_FORMULA_TYPE_PATTERNS = [
    (re.compile(r"^=\s*SUMPRODUCT\b", re.I), "sumproduct"),
    (re.compile(r"^=\s*SUMIFS?\b", re.I), "sum"),
    (re.compile(r"^=\s*SUM\b", re.I), "sum"),
    (re.compile(r"^=\s*AVERAGEIFS?\b", re.I), "average"),
    (re.compile(r"^=\s*AVERAGE\b", re.I), "average"),
    (re.compile(r"^=\s*COUNTIFS?\b", re.I), "count"),
    (re.compile(r"^=\s*COUNT\b", re.I), "count"),
    (re.compile(r"^=\s*VLOOKUP\b", re.I), "vlookup"),
    (re.compile(r"^=\s*HLOOKUP\b", re.I), "hlookup"),
    (re.compile(r"^=\s*INDEX\b", re.I), "index_match"),
    (re.compile(r"^=\s*MATCH\b", re.I), "index_match"),
    (re.compile(r"^=\s*IFS?\b", re.I), "if"),
    (re.compile(r"^=\s*MAX\b", re.I), "max"),
    (re.compile(r"^=\s*MIN\b", re.I), "min"),
    (re.compile(r"^=\s*ROUND\b", re.I), "round"),
]

_CELL_REF_RE = re.compile(
    r"(?:(?:'[^']*'|[A-Za-z0-9_.]+)!)?"
    r"\$?[A-Z]{1,3}\$?\d+"
    r"(?::\$?[A-Z]{1,3}\$?\d+)?"
)


def classify_formula(formula: str) -> str:
    """Classify a formula string into a category."""
    for pattern, ftype in _FORMULA_TYPE_PATTERNS:
        if pattern.search(formula):
            return ftype
    if re.search(r"[+\-*/^]", formula):
        return "arithmetic"
    return "other"


def count_formula_refs(formula: str) -> int:
    """Count cell/range references in a formula."""
    return len(_CELL_REF_RE.findall(formula))


def formula_has_cross_sheet(formula: str) -> bool:
    """Check if formula references another sheet."""
    return bool(re.search(r"(?:'[^']*'|[A-Za-z0-9_.]+)!", formula))


def fetch_xlsx_sheet(file_path: str, sheet_name: str) -> dict[str, Any]:
    """Read a single sheet from a local .xlsx file.

    Dual-loads: data_only=True for computed values, data_only=False for formulas.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    wb_values = load_workbook(str(path), read_only=False, data_only=True)
    wb_formulas = load_workbook(str(path), read_only=False, data_only=False)

    if sheet_name not in wb_values.sheetnames:
        available = ", ".join(wb_values.sheetnames)
        wb_values.close()
        wb_formulas.close()
        raise ValueError(f"Sheet '{sheet_name}' not found. Available: {available}")

    ws_val = wb_values[sheet_name]
    ws_frm = wb_formulas[sheet_name]

    merges = []
    for merged_range in ws_val.merged_cells.ranges:
        merges.append({
            "startRow": merged_range.min_row - 1,
            "endRow": merged_range.max_row,
            "startCol": merged_range.min_col - 1,
            "endCol": merged_range.max_col,
        })

    row_count = ws_val.max_row or 0
    col_count = ws_val.max_column or 0

    # Build formula lookup from the formula workbook
    formula_lookup = {}
    for row in ws_frm.iter_rows(min_row=1, max_row=row_count, max_col=col_count):
        for cell in row:
            raw = cell.value
            if isinstance(raw, str) and raw.startswith("="):
                formula_lookup[(cell.row - 1, cell.column - 1)] = raw

    cells = []
    for row in ws_val.iter_rows(min_row=1, max_row=row_count, max_col=col_count):
        for cell in row:
            r_idx = cell.row - 1
            c_idx = cell.column - 1

            value = ""
            if cell.value is not None:
                value = str(cell.value)

            font = cell.font
            is_bold = bool(font and font.bold)
            is_italic = bool(font and font.italic)
            is_underline = bool(font and font.underline and font.underline != "none")
            font_size = float(font.size) if font and font.size else None
            font_color = _extract_font_color(cell)

            align = cell.alignment
            h_align = str(align.horizontal) if align and align.horizontal else None
            v_align = str(align.vertical) if align and align.vertical else None
            wrap_text = bool(align and align.wrap_text)
            indent = int(align.indent) if align and align.indent else 0

            number_format = cell.number_format if cell.number_format != "General" else None

            has_border_top = _has_openpyxl_border(cell.border.top if cell.border else None)
            has_border_left = _has_openpyxl_border(cell.border.left if cell.border else None)
            has_border_bottom = _has_openpyxl_border(cell.border.bottom if cell.border else None)
            has_border_right = _has_openpyxl_border(cell.border.right if cell.border else None)

            bg_color = _extract_bg_color(cell)
            merge_info = _find_merge(r_idx, c_idx, merges)

            formula_raw = formula_lookup.get((r_idx, c_idx))
            has_formula = formula_raw is not None
            formula_type = classify_formula(formula_raw) if has_formula else None

            comment_text = None
            comment_author = None
            if cell.comment is not None:
                comment_text = cell.comment.text.strip() if cell.comment.text else None
                comment_author = cell.comment.author.strip() if cell.comment.author else None

            cells.append({
                "row": r_idx,
                "col": c_idx,
                "value": value,
                "comment": comment_text,
                "comment_author": comment_author,
                "formula": formula_raw,
                "has_formula": has_formula,
                "formula_type": formula_type,
                "is_bold": is_bold,
                "is_italic": is_italic,
                "is_underline": is_underline,
                "font_size": font_size,
                "font_color": font_color,
                "bg_color": bg_color,
                "h_align": h_align,
                "v_align": v_align,
                "wrap_text": wrap_text,
                "indent": indent,
                "number_format": number_format,
                "has_border_top": has_border_top,
                "has_border_left": has_border_left,
                "has_border_bottom": has_border_bottom,
                "has_border_right": has_border_right,
                "is_merged": merge_info is not None,
                "is_merge_origin": (
                    merge_info is not None
                    and merge_info["startRow"] == r_idx
                    and merge_info["startCol"] == c_idx
                ),
                "rowspan": (
                    merge_info["endRow"] - merge_info["startRow"]
                    if merge_info else 1
                ),
                "colspan": (
                    merge_info["endCol"] - merge_info["startCol"]
                    if merge_info else 1
                ),
            })

    wb_values.close()
    wb_formulas.close()

    spreadsheet_id = path.stem

    return {
        "spreadsheet_id": spreadsheet_id,
        "sheet_name": sheet_name,
        "grid_size": {"rows": row_count, "cols": col_count},
        "merges": merges,
        "cells": cells,
    }


def list_sheets(file_path: str) -> list[str]:
    """Return list of sheet names in an xlsx file."""
    wb = load_workbook(str(file_path), read_only=True)
    names = wb.sheetnames
    wb.close()
    return names


def _has_openpyxl_border(side: Optional[Side]) -> bool:
    if not side:
        return False
    return side.style is not None and side.style != "none"


def _extract_font_color(cell: Cell) -> Optional[str]:
    """Return hex color string (#RRGGBB) for the font color, or None for default black."""
    try:
        font = cell.font
        if not font or not font.color:
            return None
        color = font.color
        if color.type == "rgb" and color.rgb:
            rgb = str(color.rgb)
            if len(rgb) == 8:
                rgb = rgb[2:]
            if rgb == "000000" or rgb == "000000FF":
                return None
            return f"#{rgb}"
        if color.type == "indexed" and color.indexed is not None:
            from openpyxl.styles.colors import COLOR_INDEX
            if 0 <= color.indexed < len(COLOR_INDEX):
                idx_val = COLOR_INDEX[color.indexed]
                if isinstance(idx_val, str) and len(idx_val) >= 6:
                    hex_part = idx_val[-6:]
                    if hex_part == "000000":
                        return None
                    return f"#{hex_part}"
    except Exception:
        return None
    return None


def _extract_bg_color(cell: Cell) -> Optional[str]:
    """Return hex color string (#RRGGBB) for the cell background, or None."""
    try:
        fill = cell.fill
        if not fill or fill.patternType is None or fill.patternType == "none":
            return None
        color = fill.fgColor
        if color is None or color.type is None:
            return None
        if color.type == "rgb" and color.rgb and color.rgb != "00000000":
            rgb = str(color.rgb)
            if len(rgb) == 8:
                rgb = rgb[2:]
            return f"#{rgb}"
        if color.type == "indexed" and color.indexed is not None:
            from openpyxl.styles.colors import COLOR_INDEX
            if 0 <= color.indexed < len(COLOR_INDEX):
                idx_val = COLOR_INDEX[color.indexed]
                if isinstance(idx_val, str) and len(idx_val) >= 6:
                    hex_part = idx_val[-6:]
                    return f"#{hex_part}"
        if color.type == "theme":
            return None
    except Exception:
        return None
    return None


def _find_merge(row: int, col: int, merges: list[dict]) -> Optional[dict]:
    for m in merges:
        if m["startRow"] <= row < m["endRow"] and m["startCol"] <= col < m["endCol"]:
            return m
    return None
