"""Extract LLM-readable chunks from labeled spreadsheet JSON files.

Each chunk represents one information atom:
- For value/aggregation cells: one chunk per cell, with full header path + formula context
- For attribute cells: one chunk per row, with all attributes as key-value pairs

Chunks carry their full path to the sheet root:
  value -> row headers -> col headers -> table metadata -> sheet metadata

Usage:
    python chunk_builder.py                          # process all labeled files
    python chunk_builder.py --file path/to/label.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

try:
    import networkx as nx
except ImportError:
    nx = None

from statistics import median

import config
from label_utils import (
    is_row_header, is_col_header, is_junk, header_level,
    VALUE_LABELS, DATA_LABELS,
)


def _build_lookups(cells: list[dict]) -> tuple[dict, dict, dict]:
    """Build coordinate -> cell, label, and table lookups."""
    by_coord: dict[tuple[int, int], dict] = {}
    by_label: dict[tuple[int, int], str] = {}
    by_table: dict[tuple[int, int], int] = {}
    for c in cells:
        key = (c["row"], c["col"])
        by_coord[key] = c
        by_label[key] = c.get("label", "unlabeled")
        by_table[key] = c.get("table", 0)
    return by_coord, by_label, by_table


_STOP_LABELS = {"value", "attribute", "aggregation"}  # "attribute" kept for legacy data compatibility
_STOP_LABELS_SCAN_THROUGH_AGG = {"value", "attribute"}


def _detect_table_orientation(
    table_cells: list[dict], by_label: dict[tuple[int, int], str]
) -> tuple[str, str]:
    """Determine header placement relative to data for a single table.

    Compares the median position of col/row header cells against data cells
    to decide whether headers sit in the conventional position (above / left)
    or in an inverted one (below / right).

    Returns (col_dir, row_dir) where col_dir is "up" or "down" and
    row_dir is "left" or "right".
    """
    col_header_rows: list[int] = []
    row_header_cols: list[int] = []
    data_rows: list[int] = []
    data_cols: list[int] = []

    for c in table_cells:
        lbl = by_label.get((c["row"], c["col"]), "")
        if is_col_header(lbl):
            col_header_rows.append(c["row"])
        elif is_row_header(lbl):
            row_header_cols.append(c["col"])
        elif lbl in _STOP_LABELS:
            data_rows.append(c["row"])
            data_cols.append(c["col"])

    col_dir = "up"
    if col_header_rows and data_rows:
        if median(col_header_rows) > median(data_rows):
            col_dir = "down"

    row_dir = "left"
    if row_header_cols and data_cols:
        if median(row_header_cols) > median(data_cols):
            row_dir = "right"

    return col_dir, row_dir


def _header_text_with_comment(cell: dict | None) -> str:
    """Return the header text, annotating with its comment if present.

    E.g. 'Revenue' becomes 'Revenue (note: includes foreign subsidiaries)'.
    This keeps comment attribution unambiguous in the final chunk text.
    """
    if not cell or not cell.get("value"):
        return ""
    text = cell["value"]
    comment = cell.get("comment")
    if comment:
        text += f" (note: {comment})"
    return text


def _find_row_header_for_header_row(
    row: int, col: int, by_coord: dict, by_label: dict, by_table: dict,
    table_id: int,
) -> str:
    """Scan left from a column header cell to find its row header on the same row."""
    for scan_c in range(col - 1, -1, -1):
        lbl = by_label.get((row, scan_c), "")
        tbl = by_table.get((row, scan_c), 0)
        if table_id != 0 and tbl != 0 and tbl != table_id:
            break
        if is_row_header(lbl):
            return _header_text_with_comment(by_coord.get((row, scan_c)))
    return ""


def _collect_col_headers(
    row: int, col: int, by_coord: dict, by_label: dict, by_table: dict,
    table_id: int, *, direction: str = "up", max_row: int = 0,
) -> list[str]:
    """Walk along a column to collect column headers, outermost first.

    Phase 1 — vertical scan in the same column.
    Phase 2 — leftward scan in header rows above to find sparse higher-level
    headers that were written only in one column (e.g. a merged L2 that
    spans several L1 columns).  Only active when ``direction == "up"``.

    Same-level headers are concatenated with ", ".  When a row header sits
    on the same row as a column header it is prefixed as "row_hdr: col_hdr".
    """
    headers_by_level: dict[int, list[str]] = defaultdict(list)
    topmost_row = row

    if direction == "down":
        scan_range = range(row + 1, max_row)
    else:
        scan_range = range(row - 1, -1, -1)

    found_header = False
    for scan_r in scan_range:
        lbl = by_label.get((scan_r, col), "")
        if is_junk(lbl):
            continue
        tbl = by_table.get((scan_r, col), 0)
        if table_id != 0 and tbl != 0 and tbl != table_id:
            break
        if direction == "up" and is_row_header(lbl):
            break
        # Once a header block has been found, a data cell above it means we have
        # crossed into a *separate* stacked sub-table that repeats its own header
        # (e.g. a "Week 2" schedule block under "Week 1"). Its headers must not
        # leak onto this row's value, so stop the scan. Genuine multi-row headers
        # (contiguous header rows, no data between) are unaffected.
        if direction == "up" and found_header and lbl in _STOP_LABELS:
            break
        if is_col_header(lbl):
            found_header = True
            level = header_level(lbl)
            cell = by_coord.get((scan_r, col))
            text = _header_text_with_comment(cell)
            if text:
                row_hdr = _find_row_header_for_header_row(
                    scan_r, col, by_coord, by_label, by_table, table_id,
                )
                entry = f"{row_hdr}: {text}" if row_hdr else text
                headers_by_level[level].append(entry)
            if direction == "up" and scan_r < topmost_row:
                topmost_row = scan_r
            elif direction == "down" and scan_r > topmost_row:
                topmost_row = scan_r

    if direction == "up" and headers_by_level:
        max_level = max(headers_by_level.keys())
        stop_scan = False
        for scan_r in range(topmost_row - 1, -1, -1):
            if stop_scan:
                break
            for scan_c in range(col - 1, -1, -1):
                lbl = by_label.get((scan_r, scan_c), "")
                if is_junk(lbl):
                    continue
                tbl = by_table.get((scan_r, scan_c), 0)
                if table_id != 0 and tbl != 0 and tbl != table_id:
                    stop_scan = True
                    break
                if lbl in _STOP_LABELS:
                    stop_scan = True
                    break
                if is_col_header(lbl):
                    level = header_level(lbl)
                    if level > max_level:
                        cell = by_coord.get((scan_r, scan_c))
                        text = _header_text_with_comment(cell)
                        if text:
                            row_hdr = _find_row_header_for_header_row(
                                scan_r, scan_c, by_coord, by_label,
                                by_table, table_id,
                            )
                            entry = f"{row_hdr}: {text}" if row_hdr else text
                            headers_by_level[level].append(entry)
                            max_level = level
                    break

    result = []
    for level in sorted(headers_by_level.keys(), reverse=True):
        result.append(", ".join(headers_by_level[level]))

    # Fallback: if no headers found within the same table, scan upward
    # across table boundaries to find the nearest col_header or any
    # non-empty cell that could serve as a column label (like pandas'
    # first-row-as-header heuristic).
    if not result and direction == "up":
        for scan_r in range(row - 1, -1, -1):
            lbl = by_label.get((scan_r, col), "")
            if is_junk(lbl):
                continue
            if is_col_header(lbl):
                cell = by_coord.get((scan_r, col))
                text = _header_text_with_comment(cell)
                if text:
                    result.append(text)
                break
            if lbl in _STOP_LABELS:
                break

    # Last resort: use the topmost non-empty cell in this column
    if not result:
        for scan_r in range(0, row):
            cell = by_coord.get((scan_r, col))
            if cell and cell.get("value", "").strip():
                lbl = by_label.get((scan_r, col), "")
                if lbl not in _STOP_LABELS:
                    result.append(cell["value"].strip())
                break

    return result


def _collect_row_headers(
    row: int, col: int, by_coord: dict, by_label: dict, by_table: dict,
    table_id: int, *, direction: str = "left", max_col: int = 0,
) -> list[str]:
    """Collect row headers for a cell, broadest first.

    Phase 1 — horizontal scan along the current row (left or right).
    Phase 2 — upward scan for broader row headers sitting on their own rows
    above the data (only when direction="left").

    Convention: L1 = most specific (closest to data), higher = broader.
    """
    headers_with_level: list[tuple[int, str]] = []
    leftmost_col = col

    if direction == "right":
        scan_range = range(col + 1, max_col)
    else:
        scan_range = range(col - 1, -1, -1)

    for scan_c in scan_range:
        lbl = by_label.get((row, scan_c), "")
        if is_junk(lbl):
            continue
        tbl = by_table.get((row, scan_c), 0)
        if table_id != 0 and tbl != 0 and tbl != table_id:
            break
        if direction == "left" and is_col_header(lbl):
            break
        if is_row_header(lbl):
            cell = by_coord.get((row, scan_c))
            text = _header_text_with_comment(cell)
            if text:
                level = header_level(lbl)
                headers_with_level.append((level, text))
                if scan_c < leftmost_col:
                    leftmost_col = scan_c

    if direction == "left" and headers_with_level:
        max_level = max(lv for lv, _ in headers_with_level)
        stop_upward = False
        for scan_r in range(row - 1, -1, -1):
            if stop_upward:
                break
            found_header_in_row = False
            for scan_c in range(leftmost_col + 1):
                lbl = by_label.get((scan_r, scan_c), "")
                if is_junk(lbl):
                    continue
                tbl = by_table.get((scan_r, scan_c), 0)
                if table_id != 0 and tbl != 0 and tbl != table_id:
                    stop_upward = True
                    break
                if lbl in _STOP_LABELS_SCAN_THROUGH_AGG:
                    stop_upward = True
                    break
                if is_row_header(lbl):
                    level = header_level(lbl)
                    if level > max_level:
                        cell = by_coord.get((scan_r, scan_c))
                        text = _header_text_with_comment(cell)
                        if text:
                            headers_with_level.append((level, text))
                            max_level = level
                            if scan_c < leftmost_col:
                                leftmost_col = scan_c
                    found_header_in_row = True
                    break

    headers_with_level.sort(key=lambda x: -x[0])
    return [text for _, text in headers_with_level]


def _collect_metadata(cells: list[dict], table_id: int) -> list[str]:
    """Collect metadata text for a given table and sheet-level (T0) metadata.

    If a metadata cell has a comment, it's appended as a parenthetical note
    so the comment stays attributed to the metadata it belongs to.
    """
    meta_texts = []
    for c in cells:
        if c.get("label") != "metadata":
            continue
        t = c.get("table", 0)
        if t == 0 or t == table_id:
            if c.get("value"):
                text = c["value"]
                if c.get("comment"):
                    text += f" (note: {c['comment']})"
                meta_texts.append(text)
    return meta_texts


def _build_value_chunk(
    cell: dict,
    by_coord: dict,
    by_label: dict,
    by_table: dict,
    metadata: list[str],
    source_info: dict,
    *,
    header_title: str = "",
    col_dir: str = "up",
    row_dir: str = "left",
    max_row: int = 0,
    max_col: int = 0,
) -> dict[str, Any]:
    """Build a chunk for a single value or aggregation cell."""
    row, col = cell["row"], cell["col"]
    table_id = cell.get("table", 0)

    col_headers = _collect_col_headers(
        row, col, by_coord, by_label, by_table, table_id,
        direction=col_dir, max_row=max_row,
    )
    row_headers = _collect_row_headers(
        row, col, by_coord, by_label, by_table, table_id,
        direction=row_dir, max_col=max_col,
    )

    chunk = {
        "type": "value" if cell.get("label") == "value" else "aggregation",
        "value": cell.get("value", ""),
        "col_headers": col_headers,
        "row_headers": row_headers,
        "metadata": metadata,
        "header_title": header_title,
        "table": table_id,
        "position": {"row": row, "col": col},
        "source": source_info,
    }

    if cell.get("comment"):
        chunk["comment"] = cell["comment"]
        chunk["comment_cell"] = f"{row},{col}"

    if cell.get("has_formula"):
        chunk["formula_raw"] = cell.get("formula")
        chunk["formula_resolved"] = cell.get("formula_resolved")
        chunk["formula_type"] = cell.get("formula_type")

    return chunk


def _build_attribute_row_chunk(
    row_cells: list[dict],
    col_header_map: dict[int, list[str]],
    metadata: list[str],
    table_id: int,
    source_info: dict,
    *,
    header_title: str = "",
) -> dict[str, Any]:
    """Build a chunk for a row of attribute cells."""
    row = row_cells[0]["row"]
    attributes = {}
    comments = {}
    for cell in row_cells:
        col = cell["col"]
        headers = col_header_map.get(col, [])
        key = " > ".join(headers) if headers else f"col_{col}"
        attributes[key] = cell.get("value", "")
        if cell.get("comment"):
            comments[key] = cell["comment"]

    chunk = {
        "type": "record",
        "attributes": attributes,
        "metadata": metadata,
        "header_title": header_title,
        "table": table_id,
        "position": {"row": row},
        "source": source_info,
    }
    if comments:
        chunk["comments"] = comments
    return chunk


def chunk_to_text(chunk: dict) -> str:
    """Render a chunk as a human/LLM-readable text block."""
    lines = []
    meta_list = chunk.get("metadata") or []
    header_title = (chunk.get("header_title") or "").strip()

    table_title_text = ""
    metadata_notes: list[str] = []
    if meta_list or header_title:
        t, notes = _split_metadata_title_and_notes(meta_list, header_title)
        if t:
            table_title_text = t
        if notes:
            metadata_notes.append("Metadata:")
            for m in notes:
                metadata_notes.append(f"  {m}")

    if chunk["type"] in ("value", "aggregation"):
        if table_title_text:
            lines.append(f"Table: {table_title_text}")
        if chunk.get("col_headers"):
            lines.append("Column: " + " > ".join(chunk["col_headers"]))
        if chunk.get("row_headers"):
            lines.append("Row: " + " > ".join(chunk["row_headers"]))

        prefix = "Value"
        if chunk["type"] == "aggregation":
            prefix = chunk.get("formula_type", "Aggregation") or "Aggregation"
            prefix = prefix.upper()
        lines.append(f"{prefix}: {chunk['value']}")

        if chunk.get("comment"):
            lines.append(f"Note [{chunk.get('comment_cell', '?')}]: {chunk['comment']}")

        if chunk.get("row_context"):
            lines.append("Same row: " + " | ".join(chunk["row_context"]))

        if chunk.get("formula_raw"):
            lines.append(f"Formula: {chunk['formula_raw']}")
        if chunk.get("formula_resolved"):
            lines.append(f"Resolved: {chunk['formula_resolved']}")

    elif chunk["type"] == "record":
        if table_title_text:
            lines.append(f"Table: {table_title_text}")
        record_comments = chunk.get("comments", {})
        pairs = []
        for key, val in chunk["attributes"].items():
            if val:
                pair = f"{key}: {val}"
                if key in record_comments:
                    pair += f"  (note: {record_comments[key]})"
                pairs.append(pair)
        if pairs:
            lines.append(" | ".join(pairs))

    if chunk.get("inline_notes"):
        for note in chunk["inline_notes"]:
            lines.append(f"Note: {note}")

    lines.extend(metadata_notes)

    src = chunk.get("source", {})
    source_parts = []
    if src.get("spreadsheet_id"):
        source_parts.append(src["spreadsheet_id"])
    if src.get("sheet_name"):
        source_parts.append(f"sheet: {src['sheet_name']}")
    if source_parts:
        lines.append(f"Source: {' / '.join(source_parts)}")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# Graph construction via table-aware ray-casting
# ═══════════════════════════════════════════════════════════════════════════

def _normalize_role(label: str | None) -> str | None:
    """Map a stored label to a graph role, or None if not relevant."""
    if label in ("value", "attribute", "aggregation"):
        return "value"
    if is_col_header(label):
        return "col_header"
    if is_row_header(label):
        return "row_header"
    if label in ("header", "metadata"):
        return "metadata"
    return None


def build_knowledge_graph(cells: list[dict], sheet_name: str = "") -> nx.DiGraph:
    """Build a hierarchical knowledge graph from classified cells.

    Table-aware: ray-casting respects table boundaries so headers from
    one table never bleed into another.  Orientation is detected per table
    so that non-standard layouts (headers below / to the right) are handled.

    Returns a directed graph where edges point from child -> parent
    (value -> header -> parent_header -> metadata).
    """
    G = nx.DiGraph()

    by_coord, by_label, by_table = _build_lookups(cells)

    max_row = max((c["row"] for c in cells), default=0) + 1
    max_col = max((c["col"] for c in cells), default=0) + 1

    tables_cells: dict[int, list[dict]] = defaultdict(list)
    coord_map: dict[tuple[int, int], str] = {}
    for c in cells:
        r, col = c["row"], c["col"]
        label = c.get("label", "unlabeled")
        role = _normalize_role(label)
        if role is None:
            continue
        node_id = f"{r},{col}"
        table_id = c.get("table", 0)
        G.add_node(node_id, row=r, col=col, value=c.get("value", ""),
                   role=role, table=table_id)
        coord_map[(r, col)] = node_id
        tables_cells[table_id].append(c)

    orientation_cache: dict[int, tuple[str, str]] = {}
    for tid, tcells in tables_cells.items():
        if tid == 0:
            continue
        orientation_cache[tid] = _detect_table_orientation(tcells, by_label)

    def _raycast_col(node_id, r, col, allowed_tables, target_roles, table_id):
        col_dir = orientation_cache.get(table_id, ("up", "left"))[0]
        if col_dir == "down":
            _graph_raycast_down(G, node_id, r, col, coord_map, by_table,
                                allowed_tables, target_roles, max_row)
        else:
            _graph_raycast_up(G, node_id, r, col, coord_map, by_table,
                              allowed_tables, target_roles)

    def _raycast_row(node_id, r, col, allowed_tables, target_roles, table_id):
        row_dir = orientation_cache.get(table_id, ("up", "left"))[1]
        if row_dir == "right":
            _graph_raycast_right(G, node_id, r, col, coord_map, by_table,
                                 allowed_tables, target_roles, max_col)
        else:
            _graph_raycast_left(G, node_id, r, col, coord_map, by_table,
                                allowed_tables, target_roles)

    for node_id, attrs in G.nodes(data=True):
        r, col = attrs["row"], attrs["col"]
        role = attrs["role"]
        table_id = attrs["table"]
        allowed_tables = {table_id, 0} if table_id != 0 else {0}

        if role == "value":
            _raycast_col(node_id, r, col, allowed_tables, {"col_header"}, table_id)
            _raycast_row(node_id, r, col, allowed_tables, {"row_header"}, table_id)

        elif role == "col_header":
            _raycast_col(node_id, r, col, allowed_tables, {"col_header", "metadata"}, table_id)

        elif role == "row_header":
            _raycast_row(node_id, r, col, allowed_tables, {"row_header", "metadata"}, table_id)

    for node_id, attrs in G.nodes(data=True):
        role = attrs["role"]
        r, col = attrs["row"], attrs["col"]
        table_id = attrs["table"]
        allowed_tables = {table_id, 0} if table_id != 0 else {0}
        if role in ("value", "row_header"):
            _graph_scan_up_for_row_headers(G, node_id, r, col, coord_map,
                                           by_label, by_table, allowed_tables)
        if role in ("value", "col_header"):
            _graph_scan_left_for_col_headers(G, node_id, r, col, coord_map,
                                             by_label, by_table, allowed_tables)

    metadata_nodes = [n for n, d in G.nodes(data=True) if d["role"] == "metadata"]
    if metadata_nodes:
        meta = metadata_nodes[0]
        for node_id, attrs in G.nodes(data=True):
            if attrs["role"] in ("col_header", "row_header"):
                if G.out_degree(node_id) == 0 and node_id != meta:
                    G.add_edge(node_id, meta, relation="belongs_to")

    return G


def _graph_raycast_up(G, node_id, row, col, coord_map, by_table,
                      allowed_tables, target_roles):
    """Scan upward respecting table boundaries to find nearest target-role cell."""
    for scan_r in range(row - 1, -1, -1):
        target_id = coord_map.get((scan_r, col))
        if target_id is None:
            continue
        tbl = by_table.get((scan_r, col), 0)
        if tbl not in allowed_tables and tbl != 0:
            break
        if G.nodes[target_id]["role"] in target_roles:
            G.add_edge(node_id, target_id, relation="has_column_header")
            return


def _graph_raycast_left(G, node_id, row, col, coord_map, by_table,
                        allowed_tables, target_roles):
    """Scan leftward respecting table boundaries to find nearest target-role cell."""
    for scan_c in range(col - 1, -1, -1):
        target_id = coord_map.get((row, scan_c))
        if target_id is None:
            continue
        tbl = by_table.get((row, scan_c), 0)
        if tbl not in allowed_tables and tbl != 0:
            break
        if G.nodes[target_id]["role"] in target_roles:
            G.add_edge(node_id, target_id, relation="has_row_header")
            return


def _graph_raycast_down(G, node_id, row, col, coord_map, by_table,
                        allowed_tables, target_roles, max_row):
    """Scan downward respecting table boundaries to find nearest target-role cell."""
    for scan_r in range(row + 1, max_row):
        target_id = coord_map.get((scan_r, col))
        if target_id is None:
            continue
        tbl = by_table.get((scan_r, col), 0)
        if tbl not in allowed_tables and tbl != 0:
            break
        if G.nodes[target_id]["role"] in target_roles:
            G.add_edge(node_id, target_id, relation="has_column_header")
            return


def _graph_raycast_right(G, node_id, row, col, coord_map, by_table,
                         allowed_tables, target_roles, max_col):
    """Scan rightward respecting table boundaries to find nearest target-role cell."""
    for scan_c in range(col + 1, max_col):
        target_id = coord_map.get((row, scan_c))
        if target_id is None:
            continue
        tbl = by_table.get((row, scan_c), 0)
        if tbl not in allowed_tables and tbl != 0:
            break
        if G.nodes[target_id]["role"] in target_roles:
            G.add_edge(node_id, target_id, relation="has_row_header")
            return


def _graph_scan_up_for_row_headers(G, node_id, row, col, coord_map, by_label,
                                    by_table, allowed_tables):
    """Scan upward to find broader row headers sitting on their own rows.

    After leftward scanning found a row_header at level N, this function
    scans upward to find row_headers at level > N (broader groupings).
    Creates has_row_header edges from the current node to each parent found.
    """
    current_level = 0
    leftmost_col = col

    for _, target, edata in G.out_edges(node_id, data=True):
        if edata.get("relation") == "has_row_header":
            target_attrs = G.nodes[target]
            target_lbl = by_label.get((target_attrs["row"], target_attrs["col"]), "")
            if is_row_header(target_lbl):
                lv = header_level(target_lbl)
                if lv > current_level:
                    current_level = lv
                if target_attrs["col"] < leftmost_col:
                    leftmost_col = target_attrs["col"]

    if current_level == 0:
        node_lbl = by_label.get((row, col), "")
        if is_row_header(node_lbl):
            current_level = header_level(node_lbl)
            leftmost_col = col

    if current_level == 0:
        return

    max_level = current_level
    for scan_r in range(row - 1, -1, -1):
        for scan_c in range(leftmost_col + 1):
            target_id = coord_map.get((scan_r, scan_c))
            if target_id is None:
                continue
            tbl = by_table.get((scan_r, scan_c), 0)
            if tbl not in allowed_tables and tbl != 0:
                break
            target_attrs = G.nodes[target_id]
            if target_attrs["role"] == "row_header":
                target_lbl = by_label.get((scan_r, scan_c), "")
                if is_row_header(target_lbl):
                    lv = header_level(target_lbl)
                    if lv > max_level:
                        G.add_edge(node_id, target_id, relation="has_row_header")
                        max_level = lv
                        if scan_c < leftmost_col:
                            leftmost_col = scan_c
                break


def _graph_scan_left_for_col_headers(G, node_id, row, col, coord_map, by_label,
                                      by_table, allowed_tables):
    """Scan leftward in header rows to find sparse broader col headers.

    After upward scanning found a col_header at level N directly above,
    this function scans leftward in rows above to find col_headers at
    level > N that were written only in one column (sparse higher-level
    headers).  Creates has_column_header edges.
    """
    current_level = 0
    topmost_row = row

    for _, target, edata in G.out_edges(node_id, data=True):
        if edata.get("relation") == "has_column_header":
            target_attrs = G.nodes[target]
            target_lbl = by_label.get((target_attrs["row"], target_attrs["col"]), "")
            if is_col_header(target_lbl):
                lv = header_level(target_lbl)
                if lv > current_level:
                    current_level = lv
                if target_attrs["row"] < topmost_row:
                    topmost_row = target_attrs["row"]

    if current_level == 0:
        node_lbl = by_label.get((row, col), "")
        if is_col_header(node_lbl):
            current_level = header_level(node_lbl)
            topmost_row = row

    if current_level == 0:
        return

    max_level = current_level
    for scan_r in range(topmost_row - 1, -1, -1):
        for scan_c in range(col - 1, -1, -1):
            target_id = coord_map.get((scan_r, scan_c))
            if target_id is None:
                continue
            tbl = by_table.get((scan_r, scan_c), 0)
            if tbl not in allowed_tables and tbl != 0:
                break
            target_attrs = G.nodes[target_id]
            if target_attrs["role"] == "col_header":
                target_lbl = by_label.get((scan_r, scan_c), "")
                if is_col_header(target_lbl):
                    lv = header_level(target_lbl)
                    if lv > max_level:
                        G.add_edge(node_id, target_id, relation="has_column_header")
                        max_level = lv
            break


def _walk_chain(G: nx.DiGraph, start_node: str, relation: str) -> list[str]:
    """Follow a specific edge relation type from start, collecting the path."""
    chain = []
    current = start_node
    visited = {start_node}
    while True:
        found_next = False
        for _, target, edata in G.out_edges(current, data=True):
            if edata.get("relation") == relation and target not in visited:
                chain.append(target)
                visited.add(target)
                current = target
                found_next = True
                break
        if not found_next:
            break
    return chain


def generate_chunks_from_graph(G: nx.DiGraph, sheet_name: str = "") -> list[dict]:
    """Generate text chunks by walking value -> root paths in the graph."""
    value_nodes = [n for n, d in G.nodes(data=True) if d["role"] == "value"]
    chunks = []

    for vn in value_nodes:
        attrs = G.nodes[vn]
        value_text = attrs["value"]

        col_chain = _walk_chain(G, vn, "has_column_header")
        row_chain = _walk_chain(G, vn, "has_row_header")

        metadata_text = ""
        for chain in [col_chain, row_chain]:
            if chain:
                last_attrs = G.nodes[chain[-1]]
                if last_attrs["role"] == "metadata":
                    metadata_text = last_attrs["value"]
                    chain = chain[:-1]
                    break

        if not metadata_text:
            for chain in [col_chain, row_chain]:
                if chain:
                    for _, target, edata in G.out_edges(chain[-1], data=True):
                        if edata.get("relation") == "belongs_to":
                            metadata_text = G.nodes[target]["value"]
                            break
                if metadata_text:
                    break

        def _strip_metadata(chain):
            if chain and G.nodes[chain[-1]]["role"] == "metadata":
                return chain[:-1]
            return chain

        col_chain = _strip_metadata(col_chain)
        row_chain = _strip_metadata(row_chain)

        col_path = " > ".join(G.nodes[n]["value"] for n in reversed(col_chain)) if col_chain else ""
        row_path = " > ".join(G.nodes[n]["value"] for n in reversed(row_chain)) if row_chain else ""

        parts = []
        if sheet_name:
            parts.append(f"Sheet: {sheet_name}")
        if metadata_text:
            parts.append(f"Table: {metadata_text}")
        if col_path:
            parts.append(f"Column: {col_path}")
        if row_path:
            parts.append(f"Row: {row_path}")
        parts.append(f"Value: {value_text}")

        chunk_text = ". ".join(parts) + "."

        chunks.append({
            "text": chunk_text,
            "value": value_text,
            "column_path": col_path,
            "row_path": row_path,
            "table": metadata_text,
            "sheet": sheet_name,
            "cell": f"({attrs['row']}, {attrs['col']})",
        })

    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# Direct chunk extraction (primary API)
# ═══════════════════════════════════════════════════════════════════════════

def _build_inline_comment_map(cells: list[dict]) -> dict[tuple[int, int], list[str]]:
    """Build target->(list of comment texts) from cells labeled 'comment' with a comment_target."""
    result: dict[tuple[int, int], list[str]] = defaultdict(list)
    for c in cells:
        if c.get("label") != "comment":
            continue
        target = c.get("comment_target")
        if not target:
            continue
        text = c.get("value", "").strip()
        if text:
            tgt_key = (target["row"], target["col"])
            result[tgt_key].append(text)
    return dict(result)


def extract_chunks(labeled_data: dict) -> list[dict]:
    """Extract all chunks from a labeled JSON structure."""
    cells = labeled_data["cells"]
    source_info = labeled_data.get("source", {})
    by_coord, by_label, by_table = _build_lookups(cells)

    max_row = max((c["row"] for c in cells), default=0) + 1
    max_col = max((c["col"] for c in cells), default=0) + 1

    inline_comments = _build_inline_comment_map(cells)

    tables = defaultdict(list)
    for c in cells:
        tables[c.get("table", 0)].append(c)

    all_chunks = []

    for table_id, table_cells in tables.items():
        if table_id == 0:
            continue

        col_dir, row_dir = _detect_table_orientation(table_cells, by_label)
        metadata = _collect_metadata(cells, table_id)
        header_title = _table_title_from_header_cells(table_cells, by_label)

        col_header_map = {}
        for c in table_cells:
            if is_col_header(by_label.get((c["row"], c["col"]), "")):
                continue
            col = c["col"]
            if col not in col_header_map:
                col_header_map[col] = _collect_col_headers(
                    c["row"], col, by_coord, by_label, by_table, table_id,
                    direction=col_dir, max_row=max_row,
                )

        cells_by_row: dict[int, list[dict]] = defaultdict(list)
        for c in table_cells:
            cells_by_row[c["row"]].append(c)

        for c in table_cells:
            lbl = by_label.get((c["row"], c["col"]), "")
            if lbl in VALUE_LABELS:
                chunk = _build_value_chunk(
                    c, by_coord, by_label, by_table, metadata, source_info,
                    header_title=header_title,
                    col_dir=col_dir, row_dir=row_dir,
                    max_row=max_row, max_col=max_col,
                )
                _attach_inline_comments(chunk, c, inline_comments)
                _attach_row_context(
                    chunk, c, cells_by_row.get(c["row"], []),
                    col_header_map, by_label,
                )
                all_chunks.append(chunk)

        attr_by_row = defaultdict(list)
        for c in table_cells:
            lbl = by_label.get((c["row"], c["col"]), "")
            if lbl == "attribute":
                attr_by_row[c["row"]].append(c)

        for row_idx in sorted(attr_by_row):
            row_cells = sorted(attr_by_row[row_idx], key=lambda x: x["col"])
            chunk = _build_attribute_row_chunk(
                row_cells, col_header_map, metadata, table_id, source_info,
                header_title=header_title,
            )
            _attach_inline_comments_record(chunk, row_cells, inline_comments)
            all_chunks.append(chunk)

    return all_chunks


def _attach_row_context(
    chunk: dict,
    cell: dict,
    row_cells: list[dict],
    col_header_map: dict[int, list[str]],
    by_label: dict[tuple[int, int], str],
) -> None:
    """Attach other cells from the same row as contextual key-value pairs.

    This gives the LLM row-level context even when only a single value
    chunk is retrieved, bridging the gap with pandas-style row chunks.
    """
    cell_col = cell["col"]
    pairs = []
    for sibling in sorted(row_cells, key=lambda c: c["col"]):
        if sibling["col"] == cell_col:
            continue
        lbl = by_label.get((sibling["row"], sibling["col"]), "")
        if is_col_header(lbl) or is_junk(lbl) or lbl == "empty":
            continue
        val = sibling.get("value", "").strip()
        if not val:
            continue
        headers = col_header_map.get(sibling["col"], [])
        key = " > ".join(headers) if headers else None
        if key:
            pairs.append(f"{key}: {val}")
        else:
            pairs.append(val)
    if pairs:
        chunk["row_context"] = pairs


def _attach_inline_comments(
    chunk: dict, cell: dict, inline_comments: dict[tuple[int, int], list[str]]
) -> None:
    """Attach inline (labeled) comments targeting this cell."""
    key = (cell["row"], cell["col"])
    notes = inline_comments.get(key)
    if not notes:
        return
    existing = chunk.get("inline_notes", [])
    existing.extend(notes)
    chunk["inline_notes"] = existing


def _attach_inline_comments_record(
    chunk: dict, row_cells: list[dict], inline_comments: dict[tuple[int, int], list[str]]
) -> None:
    """Attach inline comments targeting any cell in this attribute row."""
    notes = []
    for c in row_cells:
        key = (c["row"], c["col"])
        cell_notes = inline_comments.get(key)
        if cell_notes:
            for n in cell_notes:
                notes.append(f"[{c['row']},{c['col']}] {n}")
    if notes:
        chunk["inline_notes"] = chunk.get("inline_notes", []) + notes


def _col_letter(col_idx: int) -> str:
    """Convert 0-based column index to Excel-style letter (A, B, ..., Z, AA, ...)."""
    result = ""
    n = col_idx
    while True:
        result = chr(ord("A") + n % 26) + result
        n = n // 26 - 1
        if n < 0:
            break
    return result


_META_TITLE_MAX_LEN = 80


def _select_table_title(metadata_texts: list[str]) -> str:
    """Pick the best metadata text to use as a table title.

    Heuristic: prefer short texts (likely titles) over long ones (footnotes).
    """
    candidates = [m for m in metadata_texts if m and len(m) <= _META_TITLE_MAX_LEN]
    if candidates:
        return candidates[0]
    if metadata_texts and metadata_texts[0]:
        return metadata_texts[0][:_META_TITLE_MAX_LEN]
    return ""


def _table_title_from_header_cells(
    table_cells: list[dict],
    by_label: dict[tuple[int, int], str],
) -> str:
    """Table / section title from cells labeled ``header`` (read order: row, col)."""
    parts: list[str] = []
    for c in sorted(table_cells, key=lambda x: (x["row"], x["col"])):
        if by_label.get((c["row"], c["col"])) != "header":
            continue
        v = (c.get("value") or "").strip()
        if v:
            parts.append(v)
    return " — ".join(parts) if parts else ""


def _split_metadata_title_and_notes(
    meta_list: list[str],
    header_title: str,
) -> tuple[str, list[str]]:
    """Split ``metadata``-labeled strings into a table title line vs footnote lines.

    If ``header_title`` is set (from ``header`` cells), it wins for the title line and
    all metadata strings are kept as footnotes. Otherwise the first short metadata
    string is the title and the rest are footnotes.
    """
    if header_title:
        return header_title, list(meta_list)
    title = _select_table_title(meta_list)
    if not title:
        return "", list(meta_list)
    notes = [m for m in meta_list if m != title]
    return title, notes


def extract_row_chunks(labeled_data: dict) -> list[dict]:
    """Extract one chunk per (table, data_row) with structured header context.

    Produces chunks in the format:
        Sheet: <name>
        Table: <title>
        <Row Header>
          <Col Header 1>: <Value 1>
          <Col Header 2>: <Value 2>
          ...

    This groups all data cells in a row together (regardless of value/attribute
    distinction) with their column headers, producing dense, retrieval-friendly
    chunks that carry full context.
    """
    cells = labeled_data["cells"]
    source_info = labeled_data.get("source", {})
    sheet_name = (
        source_info.get("sheet_name", "")
        or labeled_data.get("sheet_name", "")
    )
    by_coord, by_label, by_table = _build_lookups(cells)

    max_row = max((c["row"] for c in cells), default=0) + 1
    max_col = max((c["col"] for c in cells), default=0) + 1

    tables = defaultdict(list)
    for c in cells:
        tables[c.get("table", 0)].append(c)

    all_chunks: list[dict] = []

    for table_id, table_cells in tables.items():
        if table_id == 0:
            continue

        col_dir, row_dir = _detect_table_orientation(table_cells, by_label)
        meta_list = _collect_metadata(cells, table_id)
        header_title = _table_title_from_header_cells(table_cells, by_label)
        table_title, meta_footnotes = _split_metadata_title_and_notes(meta_list, header_title)

        col_header_map: dict[int, list[str]] = {}
        for c in table_cells:
            lbl = by_label.get((c["row"], c["col"]), "")
            if is_col_header(lbl):
                continue
            col = c["col"]
            if col not in col_header_map:
                col_header_map[col] = _collect_col_headers(
                    c["row"], col, by_coord, by_label, by_table, table_id,
                    direction=col_dir, max_row=max_row,
                )

        data_by_row: dict[int, list[dict]] = defaultdict(list)
        agg_rows: set[int] = set()
        for c in table_cells:
            lbl = by_label.get((c["row"], c["col"]), "")
            if lbl in DATA_LABELS:
                data_by_row[c["row"]].append(c)
            if lbl == "aggregation":
                agg_rows.add(c["row"])

        # Collect all row header texts in this table for aggregation context
        all_row_header_texts: list[str] = []
        if agg_rows:
            seen_rh: set[str] = set()
            for c in table_cells:
                lbl = by_label.get((c["row"], c["col"]), "")
                if is_row_header(lbl):
                    v = c.get("value", "").strip()
                    if v and v not in seen_rh:
                        seen_rh.add(v)
                        all_row_header_texts.append(v)

        # Collect unique column header paths for aggregation context
        all_col_header_texts: list[str] = []
        if agg_rows:
            seen_ch: set[str] = set()
            for col_idx in sorted(col_header_map.keys()):
                path = col_header_map[col_idx]
                if path:
                    key = " > ".join(path)
                    if key not in seen_ch:
                        seen_ch.add(key)
                        all_col_header_texts.append(key)

        # Per-row column headers: stacked sub-tables that repeat their header
        # (e.g. weekly schedule blocks, or "QuickFacts" fact blocks) must each
        # use their OWN header, not the first block's. Resolve the nearest header
        # in the scan direction for each data row; cache by (col, band) so every
        # distinct header band is computed only once.
        col_hdr_rows: dict[int, list[int]] = defaultdict(list)
        for c in table_cells:
            if is_col_header(by_label.get((c["row"], c["col"]), "")):
                col_hdr_rows[c["col"]].append(c["row"])
        for _cc in col_hdr_rows:
            col_hdr_rows[_cc].sort()
        _band_cache: dict[tuple[int, int], list[str]] = {}

        def _headers_for(r: int, col: int) -> list[str]:
            hrs = col_hdr_rows.get(col, [])
            near = None
            if col_dir == "down":
                for hr in hrs:
                    if hr > r:
                        near = hr
                        break
            else:
                for hr in hrs:
                    if hr < r:
                        near = hr
                    else:
                        break
            key = (col, near if near is not None else -1)
            if key not in _band_cache:
                _band_cache[key] = _collect_col_headers(
                    r, col, by_coord, by_label, by_table, table_id,
                    direction=col_dir, max_row=max_row,
                )
            return _band_cache[key]

        for row_idx in sorted(data_by_row):
            row_cells = sorted(data_by_row[row_idx], key=lambda x: x["col"])
            is_agg = row_idx in agg_rows

            row_headers = _collect_row_headers(
                row_idx, row_cells[0]["col"],
                by_coord, by_label, by_table, table_id,
                direction=row_dir, max_col=max_col,
            )
            row_header_text = " > ".join(row_headers) if row_headers else ""

            kv_pairs: list[tuple[str, str]] = []
            cell_positions: list[dict] = []
            for c in row_cells:
                val = c.get("value", "").strip()
                if not val:
                    continue
                col = c["col"]
                headers = _headers_for(c["row"], col)
                if headers:
                    col_key = " > ".join(headers)
                else:
                    col_key = f"Col {_col_letter(col)}"
                kv_pairs.append((col_key, val))
                cell_positions.append({"row": c["row"], "col": c["col"]})

            if not kv_pairs:
                continue

            lines = []
            if sheet_name:
                lines.append(f"Sheet: {sheet_name}")
            if table_title:
                lines.append(f"Table: {table_title}")

            if is_agg:
                # Render an aggregation/total row like a normal row: its header label + the
                # actual header->value pairs (below). The previous "Columns: ... | Rows: ..."
                # schema dump listed every column/row name in the table (hundreds of chars of
                # noise) and buried the values, so the LLM returned NOT FOUND despite retrieval.
                label = row_header_text or "Total"
                lines.append(f"{label} (total)")
            else:
                if row_header_text:
                    lines.append(row_header_text)

            for col_key, val in kv_pairs:
                lines.append(f"  {col_key}: {val}")

            if meta_footnotes:
                lines.append("")
                lines.append("Metadata:")
                for m in meta_footnotes:
                    lines.append(f"  {m}")

            chunk_text = "\n".join(lines)

            all_chunks.append({
                "type": "aggregation" if is_agg else "row",
                "text": chunk_text,
                "table": table_id,
                "position": {
                    "row": row_idx,
                    "col": row_cells[0]["col"],
                    "cells": cell_positions,
                },
                "source": source_info,
                "row_header": row_header_text,
                "col_headers": [k for k, _ in kv_pairs],
                "values": [v for _, v in kv_pairs],
            })

    return all_chunks


def process_file(filepath: Path) -> list[dict]:
    """Process a single labeled JSON file and return chunks."""
    with open(filepath) as f:
        data = json.load(f)
    return extract_chunks(data)


def process_all() -> list[dict]:
    """Process all labeled JSON files and return all chunks."""
    all_chunks = []
    for fp in sorted(config.LABELED_DIR.glob("*.json")):
        chunks = process_file(fp)
        all_chunks.extend(chunks)
        print(f"{fp.name}: {len(chunks)} chunks")
    return all_chunks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract chunks from labeled spreadsheets")
    parser.add_argument("--file", type=str, help="Process a single labeled JSON file")
    parser.add_argument("--output", type=str, help="Output JSON file path")
    args = parser.parse_args()

    if args.file:
        chunks = process_file(Path(args.file))
    else:
        chunks = process_all()

    print(f"\nTotal chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i+1} ---")
        print(chunk_to_text(chunk))

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = config.DATA_DIR / "chunks.json"

    out_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(chunks)} chunks to {out_path}")
