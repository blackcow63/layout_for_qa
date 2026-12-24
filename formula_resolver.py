"""Resolve cell references in formulas to human-readable descriptions.

Given a grid of cells with labels, replaces raw cell references (e.g. B3:B6)
with the semantic names derived from row/column headers.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from label_utils import is_row_header, is_col_header, header_level

_COL_LETTER_RE = re.compile(r"[A-Z]+")

_SINGLE_REF_RE = re.compile(
    r"(?:(?P<sheet>'[^']*'|[A-Za-z0-9_.]+)!)?"
    r"\$?(?P<col>[A-Z]{1,3})\$?(?P<row>\d+)"
)

_RANGE_RE = re.compile(
    r"(?:(?P<sheet>'[^']*'|[A-Za-z0-9_.]+)!)?"
    r"\$?(?P<col1>[A-Z]{1,3})\$?(?P<row1>\d+)"
    r":\$?(?P<col2>[A-Z]{1,3})\$?(?P<row2>\d+)"
)

_FUNC_NAME_RE = re.compile(r"^=\s*(\w+)\s*\(")


def col_letter_to_index(letters: str) -> int:
    """Convert column letters (A, B, ..., AA, AB) to 0-based index."""
    result = 0
    for ch in letters.upper():
        result = result * 26 + (ord(ch) - ord("A") + 1)
    return result - 1


def _find_header_for_cell(
    row: int, col: int, cells_by_coord: dict, label_map: dict, table_map: dict,
    axis: str, *, max_row: int = 0, max_col: int = 0,
) -> Optional[str]:
    """Find the nearest header label for a cell by scanning both directions.

    Tries the default direction first (up for col, left for row).  If nothing
    is found, falls back to the opposite direction so that non-standard
    layouts (headers below data or to the right) are handled.
    """
    target_table = table_map.get((row, col), 0)

    if axis == "row":
        for scan_c in range(col - 1, -1, -1):
            lbl = label_map.get((row, scan_c))
            tbl = table_map.get((row, scan_c), 0)
            if tbl != target_table and tbl != 0:
                continue
            if is_row_header(lbl):
                cell = cells_by_coord.get((row, scan_c))
                if cell and cell.get("value"):
                    return cell["value"]
        for scan_c in range(col + 1, max_col):
            lbl = label_map.get((row, scan_c))
            tbl = table_map.get((row, scan_c), 0)
            if tbl != target_table and tbl != 0:
                continue
            if is_row_header(lbl):
                cell = cells_by_coord.get((row, scan_c))
                if cell and cell.get("value"):
                    return cell["value"]
    elif axis == "col":
        found_header_row = None
        for scan_r in range(row - 1, -1, -1):
            lbl = label_map.get((scan_r, col))
            tbl = table_map.get((scan_r, col), 0)
            if tbl != target_table and tbl != 0:
                continue
            if is_col_header(lbl):
                cell = cells_by_coord.get((scan_r, col))
                if cell and cell.get("value"):
                    return cell["value"]
                found_header_row = scan_r
                break
        if found_header_row is None:
            # Sideways fallback: scan leftward in rows above for sparse headers
            for scan_r in range(row - 1, -1, -1):
                tbl_r = table_map.get((scan_r, col), 0)
                if tbl_r != target_table and tbl_r != 0:
                    break
                for scan_c in range(col - 1, -1, -1):
                    lbl = label_map.get((scan_r, scan_c))
                    if lbl is None:
                        continue
                    tbl = table_map.get((scan_r, scan_c), 0)
                    if tbl != target_table and tbl != 0:
                        break
                    if is_col_header(lbl):
                        cell = cells_by_coord.get((scan_r, scan_c))
                        if cell and cell.get("value"):
                            return cell["value"]
                        break
        if found_header_row is None:
            for scan_r in range(row + 1, max_row):
                lbl = label_map.get((scan_r, col))
                tbl = table_map.get((scan_r, col), 0)
                if tbl != target_table and tbl != 0:
                    continue
                if is_col_header(lbl):
                    cell = cells_by_coord.get((scan_r, col))
                    if cell and cell.get("value"):
                        return cell["value"]
    return None


def _describe_cell(
    row: int, col: int, cells_by_coord: dict, label_map: dict, table_map: dict,
    *, max_row: int = 0, max_col: int = 0,
) -> str:
    """Build a human-readable description for a referenced cell."""
    cell = cells_by_coord.get((row, col))
    value = cell["value"] if cell else ""

    row_hdr = _find_header_for_cell(
        row, col, cells_by_coord, label_map, table_map, "row",
        max_row=max_row, max_col=max_col,
    )
    col_hdr = _find_header_for_cell(
        row, col, cells_by_coord, label_map, table_map, "col",
        max_row=max_row, max_col=max_col,
    )

    lbl = label_map.get((row, col), "")
    if is_row_header(lbl) or is_col_header(lbl):
        return value or f"R{row+1}C{col+1}"

    parts = []
    if row_hdr:
        parts.append(row_hdr)
    if col_hdr:
        parts.append(col_hdr)

    name = " > ".join(parts) if parts else f"R{row+1}C{col+1}"
    if value:
        return f"{name}: {value}"
    return name


def _expand_range(col1: str, row1: int, col2: str, row2: int) -> list[tuple[int, int]]:
    """Expand a cell range like B3:B6 into a list of (row_0based, col_0based)."""
    c1 = col_letter_to_index(col1)
    c2 = col_letter_to_index(col2)
    coords = []
    for r in range(row1 - 1, row2):
        for c in range(c1, c2 + 1):
            coords.append((r, c))
    return coords


def resolve_single_formula(
    formula: str,
    cells_by_coord: dict,
    label_map: dict,
    table_map: dict,
    *,
    max_row: int = 0,
    max_col: int = 0,
) -> Optional[str]:
    """Resolve a single formula string to a human-readable form."""
    if not formula or not formula.startswith("="):
        return None

    func_match = _FUNC_NAME_RE.match(formula)
    func_name = func_match.group(1).upper() if func_match else ""

    referenced_descriptions = []

    for m in _RANGE_RE.finditer(formula):
        sheet = m.group("sheet")
        if sheet:
            referenced_descriptions.append(f"[{sheet.strip(chr(39))}]")
            continue
        coords = _expand_range(m.group("col1"), int(m.group("row1")),
                               m.group("col2"), int(m.group("row2")))
        for r, c in coords:
            desc = _describe_cell(r, c, cells_by_coord, label_map, table_map,
                                  max_row=max_row, max_col=max_col)
            if desc:
                referenced_descriptions.append(desc)

    remaining = _RANGE_RE.sub("", formula)
    for m in _SINGLE_REF_RE.finditer(remaining):
        sheet = m.group("sheet")
        if sheet:
            referenced_descriptions.append(f"[{sheet.strip(chr(39))}]")
            continue
        r = int(m.group("row")) - 1
        c = col_letter_to_index(m.group("col"))
        desc = _describe_cell(r, c, cells_by_coord, label_map, table_map,
                              max_row=max_row, max_col=max_col)
        if desc:
            referenced_descriptions.append(desc)

    if not referenced_descriptions:
        return None

    if func_name:
        return f"{func_name}({', '.join(referenced_descriptions)})"
    return ", ".join(referenced_descriptions)


def resolve_formulas(
    cells: list[dict],
    label_map: dict[tuple[int, int], str],
    table_map: dict[tuple[int, int], int],
) -> None:
    """Add formula_resolved field to all cells that have formulas. Mutates cells in-place."""
    cells_by_coord = {}
    for c in cells:
        cells_by_coord[(c["row"], c["col"])] = c

    max_row = max((c["row"] for c in cells), default=0) + 1
    max_col = max((c["col"] for c in cells), default=0) + 1

    for cell in cells:
        formula = cell.get("formula")
        if not formula:
            cell["formula_resolved"] = None
            continue

        resolved = resolve_single_formula(
            formula, cells_by_coord, label_map, table_map,
            max_row=max_row, max_col=max_col,
        )
        cell["formula_resolved"] = resolved
