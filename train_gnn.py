"""
Train a heterogeneous GNN (SpreadsheetGNN) for joint cell classification
and hierarchical edge prediction on spreadsheet grids.

Graph construction respects table boundaries: each table in a sheet
becomes a separate sub-graph, joined only at the sheet level via T0 metadata.
Text embeddings (from embed_text.py) are concatenated with structural features.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.metrics import classification_report

import config
from chunk_builder import _detect_table_orientation
from features import _content_features, _formula_features, FTYPE_TO_IDX
from label_utils import (
    CELL_LABELS, LABEL2IDX, NUM_CLASSES,
    COARSE_LABELS, COARSE_LABEL2IDX, NUM_COARSE_CLASSES,
    is_row_header, is_col_header, header_level,
    normalize_label, is_known_label, clamp_header_level,
)

STRUCTURAL_FEAT_DIM = 89
EDGE_TYPE_DIM = 23  # 5 edge types (one-hot) + 16 relative PE + 2 distance features
EMBED_DIM = 768

CNN_GRID_CHANNELS = 10
CNN_GRID_MAX_ROWS = 512
CNN_GRID_MAX_COLS = 128
CNN_GRID_OUT_DIM = 32

EDGE_TYPE_SPATIAL = 0
EDGE_TYPE_HIERARCHICAL = 1
EDGE_TYPE_SHEET_TO_TABLE = 2
EDGE_TYPE_ROW = 3
EDGE_TYPE_COL = 4
EDGE_TYPE_UP = 5
EDGE_TYPE_DOWN = 6
EDGE_TYPE_LEFT = 7
EDGE_TYPE_RIGHT = 8
EDGE_TYPE_VCOL = 9
EDGE_TYPE_VROW = 10


from dataclasses import dataclass, field


@dataclass
class GraphConfig:
    """Controls how cell graphs are built from labeled spreadsheet data.

    Field **defaults** on this dataclass favour an **inference-style** scaffold
    (global row/column scope, no label-dependent sheet→table edges). For
    **training** with gold per-cell ``table`` ids, use :meth:`table_scoped_training`
    or pass an explicit instance (``json_to_pyg`` uses
    :meth:`table_scoped_training` when ``graph_cfg`` is ``None``).
    """
    spatial_radius: str = "4-neighbor"       # "4-neighbor", "8-neighbor"
    directed_spatial: bool = False           # 4 separate types (up/down/left/right)
    virtual_col_nodes: bool = False
    virtual_row_nodes: bool = False
    content_edge_features: bool = False      # append is_numeric / transition signals
    distance_edge_features: bool = True      # TUTA-inspired: manhattan + log distance decay
    use_cnn_grid: bool = False               # TableSense-inspired: 2D CNN grid encoder
    row_col_scope: str = "global"            # "global", "table", "knn-8"
    use_sheet_to_table: bool = False         # off by default (uses labels)
    use_rel_pe: bool = True
    use_row_col_edges: bool = True

    @property
    def n_edge_types(self) -> int:
        """Number of distinct edge types for one-hot encoding."""
        base = 9 if self.directed_spatial else 5  # 4 dir + hier + s2t + row + col
        if self.virtual_col_nodes:
            base += 1
        if self.virtual_row_nodes:
            base += 1
        return base

    @property
    def edge_type_dim(self) -> int:
        dim = self.n_edge_types
        if self.use_rel_pe:
            dim += 16
        if self.content_edge_features:
            dim += 4
        if self.distance_edge_features:
            dim += 2
        return dim

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in self.__dataclass_fields__.values()}

    @classmethod
    def from_dict(cls, d: dict) -> "GraphConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})

    @classmethod
    def table_scoped_training(cls) -> "GraphConfig":
        """Graph recipe for **training** when gold per-cell ``table`` ids exist.

        Spatial and row/column strip edges respect table boundaries (T1, T2, …
        mostly disconnected on the grid; T0 sheet-level cells can bridge).
        Enables sheet→table edges (T0 ``metadata`` ↔ top of each data table),
        which needs labels—so this preset is inappropriate for naive inference
        without table ids.

        This is what ``json_to_pyg`` uses when ``graph_cfg`` is ``None`` (the
        Vertex 90-run ``train_compare`` jobs omit ``--graph-config``).
        """
        return cls(
            row_col_scope="table",
            use_sheet_to_table=True,
        )

    @classmethod
    def legacy(cls) -> "GraphConfig":
        """Alias for :meth:`table_scoped_training` (older name in scripts/docs)."""
        return cls.table_scoped_training()


class FocalLoss(torch.nn.Module):
    """Focal loss (Lin et al., ICCV 2017) with per-class alpha weights.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    When gamma=0 this reduces to weighted cross-entropy.
    """

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer("alpha", alpha)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        p_t = torch.exp(-ce_loss)
        focal_weight = (1 - p_t) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            focal_weight = alpha_t * focal_weight
        loss = focal_weight * ce_loss
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class ValueAttributeMarginLoss(torch.nn.Module):
    """Pairwise margin loss pushing value logit above attribute logit for
    numeric cells that are ground-truth ``value``.

    For each numeric cell where target == value (idx 0):
        loss += max(0, margin - (logit_value - logit_attribute))

    This directly addresses the value/attribute confusion: the model must
    produce value logit at least ``margin`` higher than attribute logit for
    numeric cells labeled as value.
    """

    VALUE_IDX = 0
    ATTR_IDX = 1

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                cell_is_numeric: torch.Tensor) -> torch.Tensor:
        mask = (targets == self.VALUE_IDX) & cell_is_numeric
        if mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device)
        val_logit = logits[mask, self.VALUE_IDX]
        attr_logit = logits[mask, self.ATTR_IDX]
        margin_loss = torch.clamp(self.margin - (val_logit - attr_logit), min=0.0)
        return margin_loss.mean()


class ColumnConsistencyLoss(torch.nn.Module):
    """Regularization encouraging consistent value/attribute predictions
    within each column.

    For each column of numeric cells, computes the mean logit difference
    (value - attribute) and penalizes deviation from that mean.  This
    discourages the model from predicting some numeric cells in a column
    as value and others as attribute.
    """

    VALUE_IDX = 0
    ATTR_IDX = 1

    def forward(self, logits: torch.Tensor,
                node_cols: torch.Tensor,
                cell_is_numeric: torch.Tensor,
                train_mask: torch.Tensor) -> torch.Tensor:
        mask = train_mask & cell_is_numeric
        if mask.sum() < 2:
            return torch.tensor(0.0, device=logits.device)

        diff = logits[mask, self.VALUE_IDX] - logits[mask, self.ATTR_IDX]
        cols = node_cols[mask]

        total_var = torch.tensor(0.0, device=logits.device)
        n_groups = 0
        for col_id in cols.unique():
            col_mask = cols == col_id
            if col_mask.sum() < 2:
                continue
            col_diff = diff[col_mask]
            col_mean = col_diff.mean()
            total_var = total_var + ((col_diff - col_mean) ** 2).mean()
            n_groups += 1

        if n_groups == 0:
            return torch.tensor(0.0, device=logits.device)
        return total_var / n_groups


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

_MONTH_ABBREVS = {
    # English
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
    # German
    "mär", "mai", "okt", "dez",
    # French
    "janv", "févr", "mars", "avr", "juin", "juil", "août", "sept", "déc",
    # Spanish
    "ene", "abr", "ago", "dic",
    # Polish
    "sty", "lut", "kwi", "maj", "cze", "lip", "sie", "wrz", "paź", "lis", "gru",
}

_KW_TOTAL = {
    # English
    "total", "subtotal", "grand total",
    # German
    "gesamt", "summe", "zwischensumme", "insgesamt",
    # French
    "sous-total", "somme",
    # Spanish / Portuguese / Catalan
    "suma", "subtotal",
    # Portuguese
    "soma",
    # Italian
    "totale", "subtotale", "somma",
    # Polish
    "razem", "podsuma", "ogółem", "łącznie",
    # Dutch
    "totaal", "subtotaal", "som",
    # Russian
    "итого", "всего", "сумма",
    # Japanese
    "合計", "小計", "総計",
    # Chinese
    "合计", "小计", "总计",
    # Korean
    "합계", "소계", "총계",
    # Turkish
    "toplam", "ara toplam",
    # Czech
    "celkem", "součet",
    # Swedish / Finnish
    "totalt", "yhteensä",
}

_KW_SUM_AVG = {
    # English
    "sum", "average", "avg", "mean", "count",
    # German
    "durchschnitt", "mittelwert", "anzahl",
    # French
    "moyenne", "nombre",
    # Spanish
    "promedio", "media", "cuenta",
    # Polish
    "średnia", "liczba",
    # Russian
    "среднее", "количество",
    # Japanese / Chinese
    "平均",
}

_KW_DATE_TIME = {
    # English
    "date", "year", "month", "quarter",
    # German
    "datum", "jahr", "monat", "quartal",
    # French
    "année", "mois", "trimestre",
    # Spanish
    "fecha", "año", "mes",
    # Polish
    "data", "rok", "miesiąc", "kwartał",
    # Russian
    "дата", "год", "месяц", "квартал",
    # Japanese
    "日付", "年", "月", "四半期",
    # Chinese
    "日期", "季度",
}

_KW_NOTE_SOURCE = {
    # English
    "note", "notes", "source", "*see", "footnote", "remark",
    # German
    "quelle", "anmerkung", "hinweis", "fußnote",
    # French
    "remarque",
    # Spanish
    "fuente", "nota", "observación",
    # Polish
    "źródło", "uwaga", "przypis",
    # Russian
    "источник", "примечание", "сноска",
}

_UNIT_INDICATORS_WORD = {
    "usd", "eur", "pln", "jpy", "gbp", "chf", "cad", "aud", "cny", "krw",
    "mln", "tys", "bln", "trn",
    "millions", "thousands", "billions", "units",
    "bps", "pp", "kg", "mt", "mwh", "gwh", "kwh",
}
_UNIT_INDICATORS_SUBSTR = {"p.p.", "000s"}

_FOOTNOTE_MARKERS = {"*", "**", "***", "†", "‡", "§", "¶", "||"}


def _compute_col_row_stats(cells: list[dict]) -> dict:
    """Pre-compute per-column and per-row statistics for context features.

    Returns a dict with keys:
      col_frac_numeric[c]  — fraction of non-empty cells in column c that are numeric
      col_size[c]          — number of non-empty cells in column c
      col_first_row[c]     — row index of first non-empty cell in column c
      col_last_row[c]      — row index of last non-empty cell in column c
      row_frac_numeric[r]  — fraction of non-empty cells in row r that are numeric
      row_size[r]          — number of non-empty cells in row r
      col_text_rows[c]     — set of row indices containing text (non-numeric) cells
    """
    from collections import defaultdict
    col_total: dict[int, int] = defaultdict(int)
    col_numeric: dict[int, int] = defaultdict(int)
    col_first_row: dict[int, int] = {}
    col_last_row: dict[int, int] = {}
    col_text_rows: dict[int, set] = defaultdict(set)
    row_total: dict[int, int] = defaultdict(int)
    row_numeric: dict[int, int] = defaultdict(int)

    for c in cells:
        val = c.get("value", "").strip()
        if not val:
            continue
        r, col = c["row"], c["col"]
        col_total[col] += 1
        row_total[r] += 1

        cf = _content_features(val)
        if cf["is_numeric"]:
            col_numeric[col] += 1
            row_numeric[r] += 1
        else:
            col_text_rows[col].add(r)

        if col not in col_first_row or r < col_first_row[col]:
            col_first_row[col] = r
        if col not in col_last_row or r > col_last_row[col]:
            col_last_row[col] = r

    col_frac_numeric = {}
    for col, tot in col_total.items():
        col_frac_numeric[col] = col_numeric.get(col, 0) / tot if tot > 0 else 0.0

    row_frac_numeric = {}
    for r, tot in row_total.items():
        row_frac_numeric[r] = row_numeric.get(r, 0) / tot if tot > 0 else 0.0

    return {
        "col_frac_numeric": col_frac_numeric,
        "col_size": col_total,
        "col_first_row": col_first_row,
        "col_last_row": col_last_row,
        "col_text_rows": col_text_rows,
        "row_frac_numeric": row_frac_numeric,
        "row_size": row_total,
    }


def _compute_cohesion_stats(cells: list[dict]) -> dict:
    """Pre-compute per-cell format signatures and content types for cohesion features.

    Inspired by TableSense: detecting cell-level cohesion within table
    components and contrast across component boundaries is key for
    understanding table structure.

    Returns a dict with:
      cell_lookup[(r,c)]  — the cell dict
      format_sig[(r,c)]   — hashable format signature tuple
      content_type[(r,c)] — "numeric" | "text" | "empty"
      row_cells[r]        — sorted list of (col, format_sig, content_type)
      col_cells[c]        — sorted list of (row, format_sig, content_type)
    """
    cell_lookup: dict[tuple[int, int], dict] = {}
    format_sig: dict[tuple[int, int], tuple] = {}
    content_type: dict[tuple[int, int], str] = {}
    row_cells: dict[int, list] = defaultdict(list)
    col_cells: dict[int, list] = defaultdict(list)

    for c in cells:
        r, col = c["row"], c["col"]
        key = (r, col)
        cell_lookup[key] = c

        val = c.get("value", "").strip()
        if not val:
            ct = "empty"
        else:
            cf = _content_features(val)
            ct = "numeric" if cf["is_numeric"] else "text"
        content_type[key] = ct

        sig = (
            bool(c.get("is_bold", False)),
            bool(c.get("has_border_top", False)),
            bool(c.get("has_border_bottom", False)),
            bool(c.get("has_border_left", False)),
            bool(c.get("has_border_right", False)),
            c.get("bg_color") or "",
            c.get("number_format") or "",
        )
        format_sig[key] = sig

        row_cells[r].append((col, sig, ct))
        col_cells[col].append((r, sig, ct))

    for r in row_cells:
        row_cells[r].sort()
    for c in col_cells:
        col_cells[c].sort()

    return {
        "cell_lookup": cell_lookup,
        "format_sig": format_sig,
        "content_type": content_type,
        "row_cells": row_cells,
        "col_cells": col_cells,
    }


def _cohesion_features(cell: dict, cohesion_stats: dict | None) -> list[float]:
    """6 TableSense-inspired cohesion/contrast features.

    Captures format and type consistency within local row/column neighborhoods,
    plus boundary transitions that mark table component edges.
    """
    if cohesion_stats is None:
        return [0.0] * 6

    r, c = cell["row"], cell["col"]
    key = (r, c)
    my_sig = cohesion_stats["format_sig"].get(key)
    my_type = cohesion_stats["content_type"].get(key, "empty")
    if my_sig is None:
        return [0.0] * 6

    row_cells = cohesion_stats["row_cells"].get(r, [])
    col_cells = cohesion_stats["col_cells"].get(c, [])
    RADIUS = 5

    def _cohesion(neighbors: list, my_pos: int, my_sig_val, my_type_val, axis_idx: int):
        fmt_match = 0
        type_match = 0
        total = 0
        for entry in neighbors:
            pos = entry[0]
            if pos == my_pos:
                continue
            if abs(pos - my_pos) > RADIUS:
                continue
            total += 1
            if entry[1] == my_sig_val:
                fmt_match += 1
            if entry[2] == my_type_val:
                type_match += 1
        if total == 0:
            return 0.0, 0.0
        return fmt_match / total, type_match / total

    fmt_coh_row, type_coh_row = _cohesion(row_cells, c, my_sig, my_type, 0)
    fmt_coh_col, type_coh_col = _cohesion(col_cells, r, my_sig, my_type, 1)

    left_key = (r, c - 1)
    left_type = cohesion_stats["content_type"].get(left_key, "empty")
    left_sig = cohesion_stats["format_sig"].get(left_key)
    is_type_boundary = float(my_type != left_type and my_type != "empty" and left_type != "empty")
    is_fmt_boundary = float(left_sig is not None and my_sig != left_sig)

    return [
        fmt_coh_row,
        fmt_coh_col,
        type_coh_row,
        type_coh_col,
        is_type_boundary,
        is_fmt_boundary,
    ]


def _col_row_context_features(cell: dict, max_row: int,
                              col_row_stats: dict | None) -> list[float]:
    """8 column/row context features (indices [75-82])."""
    if col_row_stats is None:
        return [0.0] * 8
    r, c = cell["row"], cell["col"]

    frac_num_col = col_row_stats["col_frac_numeric"].get(c, 0.0)
    frac_num_row = col_row_stats["row_frac_numeric"].get(r, 0.0)
    col_size = min(col_row_stats["col_size"].get(c, 0), 200) / 200.0
    row_size = min(col_row_stats["row_size"].get(r, 0), 200) / 200.0

    text_rows = col_row_stats["col_text_rows"].get(c, set())
    has_text_above = float(any(tr < r for tr in text_rows))

    first_row = col_row_stats["col_first_row"].get(c, r)
    last_row = col_row_stats["col_last_row"].get(c, r)
    col_height = max(last_row - first_row, 1)
    rel_pos_in_col = (r - first_row) / col_height

    is_topmost = float(r == first_row)

    frac_text_col = 1.0 - frac_num_col
    col_homogeneity = max(frac_num_col, frac_text_col)

    return [
        frac_num_col,      # [71]
        frac_num_row,      # [72]
        col_size,          # [73]
        row_size,          # [74]
        has_text_above,    # [75]
        rel_pos_in_col,    # [76]
        is_topmost,        # [77]
        col_homogeneity,   # [78]
    ]


def _cell_features(cell: dict, max_row: int, max_col: int,
                   median_font_size: float = 11.0,
                   col_row_stats: dict | None = None,
                   cohesion_stats: dict | None = None) -> list[float]:
    """Build a fixed-size numeric feature vector for a cell node.

    89 dimensions total:
      [0-2]   position (3)
      [3-11]  content stats (9)
      [12-27] formatting (16)
      [28-31] formula (4)
      [32-43] content type (12)
      [44-54] keywords (11, multilingual)
      [55]    merge span (1)
      [56-70] textual / punctuation features (15)
      [71-74] TUTA-inspired numerical features (4)
      [75-82] column/row context features (8)
      [83-88] TableSense-inspired cohesion/contrast features (6)

    Does NOT include table_id, is_sheet_metadata, or header_level — those
    are ground-truth labels and would cause leakage if used as input features.
    """
    val = cell.get("value", "")
    cf = _content_features(val)
    ff = _formula_features(cell)
    r = cell["row"]
    c = cell["col"]
    val_lower = val.lower().strip()

    # --- Group A: additional formatting ---
    fs = cell.get("font_size") or median_font_size
    font_color = cell.get("font_color")
    has_font_color = float(font_color is not None and font_color != "#000000")
    has_bg_color = float(cell.get("bg_color") is not None)

    h_align = cell.get("h_align") or ""
    h_left = float(h_align == "left")
    h_center = float(h_align == "center")
    h_right = float(h_align == "right")

    # --- Group B: content type ---
    nf = cell.get("number_format") or ""
    is_text_only = float(val_lower.isalpha()) if val_lower else 0.0
    is_currency = float(any(sym in val + nf for sym in ("$", "£", "€")))
    is_percentage = float("%" in val or "%" in nf)
    starts_with_letter = float(val_lower[:1].isalpha()) if val_lower else 0.0

    is_integer = 0.0
    if cf["is_numeric"] and val_lower:
        try:
            fv = float(val.replace(",", "").replace(" ", "").replace("%", ""))
            is_integer = float(fv == int(fv))
        except (ValueError, OverflowError):
            pass

    has_parens = float("(" in val and ")" in val)
    has_nf = float(bool(nf))

    nf_lower = nf.lower()
    nf_number = float(any(x in nf_lower for x in ("#,##0", "0.0", "0.00")))
    nf_date = float(any(x in nf_lower for x in ("mmm", "yy", "dd", "mm-")))
    nf_currency = float(any(x in nf for x in ("$", "£", "€")))
    nf_percent = float("%" in nf)

    rowspan = min(cell.get("rowspan", 1), 20) / 20.0
    colspan = min(cell.get("colspan", 1), 20) / 20.0
    is_merge_origin = float(cell.get("is_merge_origin", False))

    # --- Group C: keywords (now multilingual) ---
    kw_total = float(any(w in val_lower for w in _KW_TOTAL))
    kw_sum_avg = float(any(w in val_lower for w in _KW_SUM_AVG))
    kw_date_time = float(any(w in val_lower for w in _KW_DATE_TIME))
    kw_note_source = float(any(w in val_lower for w in _KW_NOTE_SOURCE))
    kw_unnamed = float("unnamed:" in val_lower)
    kw_ref_error = float(any(w in val_lower for w in ("#ref!", "#n/a", "#value!", "#div!")))
    kw_asterisk = float(val_lower.startswith("*"))
    kw_na = float(val_lower in ("n/a", "na", "n/a***"))
    kw_item_desc = float(any(w in val_lower for w in ("item", "description", "category")))
    kw_financial = float(any(w in val_lower for w in (
        "amount", "price", "cost", "revenue", "profit", "loss", "net", "gross")))
    kw_month = float(any(m in val_lower.split() for m in _MONTH_ABBREVS))

    # --- Group D: textual / punctuation features ---
    val_stripped = val.strip()

    starts_footnote = float(val_stripped in _FOOTNOTE_MARKERS
                            or any(val_stripped.startswith(m) for m in _FOOTNOTE_MARKERS))

    has_footnote_ref = float(bool(
        re.search(r"\[\d+\]|\(\d+\)|\[[a-z]\]|[\u00B9\u00B2\u00B3\u2070-\u2079]", val)))

    ends_colon = float(val_stripped.endswith(":"))

    has_parenthetical = float(bool(
        re.search(r"\([a-zA-Z%][a-zA-Z0-9% .,]*\)", val)))

    letters_in_val = [ch for ch in val if ch.isalpha()]
    is_all_caps = float(len(letters_in_val) > 0 and all(ch.isupper() for ch in letters_in_val))

    has_numbering = float(bool(
        re.match(r"^(\d{1,3}[\.\)]\s|[a-zA-Z][\.\)]\s|[ivxIVX]+[\.\)]\s)", val_stripped)))

    val_lower_words = set(re.findall(r"[a-z0-9.]+", val_lower))
    has_unit = float(bool(val_lower_words & _UNIT_INDICATORS_WORD)
                     or any(u in val_lower for u in _UNIT_INDICATORS_SUBSTR)
                     or any(sym in val for sym in ("$", "£", "€", "¥", "₩", "₽", "zł")))

    n = len(val)
    char_diversity = len(set(val)) / max(n, 1)
    special_chars = sum(1 for ch in val if not ch.isalnum() and not ch.isspace())
    special_char_ratio = special_chars / max(n, 1)
    line_count = min(val.count("\n") + 1, 10) / 10.0

    words = val.split()
    if len(words) > 1:
        wlens = [len(w) for w in words]
        mean_wl = sum(wlens) / len(wlens)
        token_len_var = sum((wl - mean_wl) ** 2 for wl in wlens) / len(wlens)
        token_len_var = min(token_len_var, 100.0) / 100.0
    else:
        token_len_var = 0.0

    leading_spaces = float(len(val) - len(val.lstrip(" "))) / 10.0

    # --- Group E: TUTA-inspired numerical features ---
    # Magnitude, precision, first/last digit — give the model richer
    # understanding of numeric cell semantics (years vs percentages vs
    # large dollar amounts, etc.).
    num_magnitude = 0.0
    num_precision = 0.0
    num_first_digit = 0.0
    num_last_digit = 0.0
    if cf["is_numeric"] and val_lower:
        try:
            cleaned = val.replace(",", "").replace(" ", "").replace("%", "")
            for sym in ("$", "£", "€", "¥", "₩"):
                cleaned = cleaned.replace(sym, "")
            fv = float(cleaned)
            if fv != 0:
                num_magnitude = (math.log10(abs(fv)) + 2) / 17.0
                num_magnitude = max(0.0, min(1.0, num_magnitude))
            if "." in cleaned:
                decimal_part = cleaned.split(".")[-1].rstrip("0")
                num_precision = min(len(decimal_part), 10) / 10.0
            abs_str = str(abs(fv)).lstrip("0").lstrip(".")
            if abs_str and abs_str[0].isdigit() and abs_str[0] != "0":
                num_first_digit = int(abs_str[0]) / 9.0
            int_val = int(abs(fv))
            if int_val > 0:
                num_last_digit = (int_val % 10) / 9.0
        except (ValueError, OverflowError):
            pass

    return [
        # [0-2] position (3)
        r / max(max_row, 1),
        c / max(max_col, 1),
        (r**2 + c**2) ** 0.5 / max((max_row**2 + max_col**2) ** 0.5, 1),
        # [3-11] content stats (9)
        float(cf["is_empty"]),
        float(cf["is_numeric"]),
        float(cf["is_date"]),
        cf["string_length"] / 100.0,
        cf["digit_ratio"],
        cf["letter_ratio"],
        cf["upper_ratio"],
        float(cf["has_special_chars"]),
        cf["word_count"] / 20.0,
        # [12-27] formatting (16)
        float(cell.get("is_bold", False)),
        float(cell.get("is_italic", False)),
        float(cell.get("is_merged", False)),
        float(cell.get("has_border_top", False)),
        float(cell.get("has_border_left", False)),
        float(cell.get("has_border_bottom", False)),
        float(cell.get("has_border_right", False)),
        cell.get("indent", 0) / 5.0,
        float(cell.get("is_underline", False)),
        float(cell.get("wrap_text", False)),
        fs / max(median_font_size, 1.0),
        has_font_color,
        has_bg_color,
        h_left, h_center, h_right,
        # [28-31] formula (4)
        float(ff["has_formula"]),
        ff["formula_type_idx"] / max(len(FTYPE_TO_IDX), 1),
        min(ff["formula_ref_count"], 20) / 20.0,
        float(ff["formula_cross_sheet"]),
        # [32-43] content type (12)
        is_text_only,
        is_currency,
        is_percentage,
        starts_with_letter,
        is_integer,
        has_parens,
        has_nf,
        nf_number, nf_date, nf_currency, nf_percent,
        is_merge_origin,
        # [44-54] keywords (11, now multilingual)
        kw_total,
        kw_sum_avg,
        kw_date_time,
        kw_note_source,
        kw_unnamed,
        kw_ref_error,
        kw_asterisk,
        kw_na,
        kw_item_desc,
        kw_financial,
        kw_month,
        # [55] merge span (1)
        (rowspan + colspan) / 2.0,
        # [56-70] textual / punctuation features (15)
        starts_footnote,
        has_footnote_ref,
        ends_colon,
        has_parenthetical,
        is_all_caps,
        has_numbering,
        has_unit,
        char_diversity,
        special_char_ratio,
        line_count,
        token_len_var,
        leading_spaces,
        float(val_stripped.startswith("(")),
        float(val_stripped.endswith(")")),
        float(":" in val and not val_stripped.endswith(":")),
        # [71-74] TUTA-inspired numerical features (4)
        num_magnitude,
        num_precision,
        num_first_digit,
        num_last_digit,
        # [75-82] column/row context features (8)
        *_col_row_context_features(cell, max_row, col_row_stats),
        # [83-88] TableSense-inspired cohesion/contrast features (6)
        *_cohesion_features(cell, cohesion_stats),
    ]


def _build_all_spatial_edges(
    cells: list[dict], idx_map: dict,
) -> Tuple[list[int], list[int]]:
    """Build spatial edges connecting ALL adjacent cells regardless of table.

    Used for table-edge supervision so the classifier sees both same-table
    (positive) and cross-table (negative) examples.
    """
    coord_to_idx: dict[tuple[int, int], int] = {}
    for c in cells:
        key = (c["row"], c["col"])
        if key in idx_map:
            coord_to_idx[key] = idx_map[key]

    src: list[int] = []
    dst: list[int] = []
    for (r, c_col), node_idx in coord_to_idx.items():
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (r + dr, c_col + dc)
            if neighbor in coord_to_idx:
                src.append(node_idx)
                dst.append(coord_to_idx[neighbor])

    return src, dst


def _build_spatial_edges(
    cells: list[dict], idx_map: dict, table_groups: dict[int, set]
) -> Tuple[list[list[int]], list[int]]:
    """Build spatial edges scoped within each table group."""
    coord_to_idx = {}
    coord_to_table = {}
    for c in cells:
        key = (c["row"], c["col"])
        if key in idx_map:
            coord_to_idx[key] = idx_map[key]
            coord_to_table[key] = c.get("table", 0)

    src, dst, edge_types = [], [], []

    for (r, c), node_idx in coord_to_idx.items():
        t = coord_to_table[(r, c)]
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (r + dr, c + dc)
            if neighbor in coord_to_idx:
                nt = coord_to_table[neighbor]
                if t == 0 or nt == 0 or t == nt:
                    src.append(node_idx)
                    dst.append(coord_to_idx[neighbor])
                    edge_types.append(EDGE_TYPE_SPATIAL)

    return [src, dst], edge_types


# ── GraphConfig-aware edge builders ──────────────────────────────────────

_DIRS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_DIRS_8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
_DIR_TO_ETYPE = {(-1, 0): EDGE_TYPE_UP, (1, 0): EDGE_TYPE_DOWN,
                 (0, -1): EDGE_TYPE_LEFT, (0, 1): EDGE_TYPE_RIGHT}


def _build_spatial_edges_cfg(
    cells: list[dict], idx_map: dict, table_groups: dict[int, set],
    cfg: "GraphConfig",
) -> Tuple[list[list[int]], list[int]]:
    """Build spatial edges controlled by GraphConfig."""
    coord_to_idx = {}
    coord_to_table = {}
    for c in cells:
        key = (c["row"], c["col"])
        if key in idx_map:
            coord_to_idx[key] = idx_map[key]
            coord_to_table[key] = c.get("table", 0)

    dirs = _DIRS_8 if cfg.spatial_radius == "8-neighbor" else _DIRS_4
    scope_by_table = (cfg.row_col_scope == "table")

    src, dst, edge_types = [], [], []
    for (r, c_col), node_idx in coord_to_idx.items():
        t = coord_to_table[(r, c_col)]
        for dr, dc in dirs:
            neighbor = (r + dr, c_col + dc)
            if neighbor not in coord_to_idx:
                continue
            if scope_by_table:
                nt = coord_to_table[neighbor]
                if not (t == 0 or nt == 0 or t == nt):
                    continue
            if cfg.directed_spatial and (dr, dc) in _DIR_TO_ETYPE:
                etype = _DIR_TO_ETYPE[(dr, dc)]
            else:
                etype = EDGE_TYPE_SPATIAL
            src.append(node_idx)
            dst.append(coord_to_idx[neighbor])
            edge_types.append(etype)

    return [src, dst], edge_types


def _build_row_col_edges_cfg(
    cells: list[dict], idx_map: dict, table_groups: dict[int, set],
    cfg: "GraphConfig",
) -> Tuple[list[list[int]], list[int]]:
    """Build row/col edges controlled by GraphConfig."""
    if not cfg.use_row_col_edges:
        return [[], []], []

    scope = cfg.row_col_scope
    knn_k = 8
    if scope.startswith("knn-"):
        knn_k = int(scope.split("-")[1])

    rows_map: dict[object, list[Tuple[int, int]]] = defaultdict(list)
    cols_map: dict[object, list[Tuple[int, int]]] = defaultdict(list)

    for c in cells:
        key = (c["row"], c["col"])
        if key not in idx_map:
            continue
        nid = idx_map[key]
        tid = c.get("table", 0)
        if scope == "table":
            if tid == 0:
                continue
            rows_map[(tid, c["row"])].append((nid, c["col"]))
            cols_map[(tid, c["col"])].append((nid, c["row"]))
        else:
            rows_map[c["row"]].append((nid, c["col"]))
            cols_map[c["col"]].append((nid, c["row"]))

    src, dst, edge_types = [], [], []
    max_k = knn_k if scope.startswith("knn") else 32

    def _add_edges(nodes_with_pos: list[Tuple[int, int]], etype: int):
        nodes_with_pos.sort(key=lambda x: x[1])
        node_ids = [n for n, _ in nodes_with_pos]
        n = len(node_ids)
        if n <= 1:
            return
        if scope.startswith("knn"):
            for i in range(n):
                lo = max(0, i - max_k // 2)
                hi = min(n, i + max_k // 2 + 1)
                for j in range(lo, hi):
                    if j != i:
                        src.append(node_ids[i]); dst.append(node_ids[j]); edge_types.append(etype)
        elif n <= max_k:
            for i in range(n):
                for j in range(i + 1, n):
                    src.append(node_ids[i]); dst.append(node_ids[j]); edge_types.append(etype)
                    src.append(node_ids[j]); dst.append(node_ids[i]); edge_types.append(etype)
        else:
            for i in range(n):
                lo = max(0, i - max_k // 2)
                hi = min(n, i + max_k // 2 + 1)
                targets = set(range(lo, hi))
                targets.add(0); targets.add(n - 1); targets.discard(i)
                for j in targets:
                    src.append(node_ids[i]); dst.append(node_ids[j]); edge_types.append(etype)

    for group in rows_map.values():
        _add_edges(group, EDGE_TYPE_ROW)
    for group in cols_map.values():
        _add_edges(group, EDGE_TYPE_COL)

    return [src, dst], edge_types


def _build_virtual_col_nodes(
    cells: list[dict], idx_map: dict, num_real_nodes: int,
) -> Tuple[list[list[int]], list[int], int]:
    """Add one virtual node per column, connected to all cells in it.

    Returns (edge_lists, edge_types, num_virtual_nodes).
    """
    cols: dict[int, list[int]] = defaultdict(list)
    for c in cells:
        key = (c["row"], c["col"])
        if key in idx_map:
            cols[c["col"]].append(idx_map[key])

    virtual_idx = num_real_nodes
    src, dst, edge_types = [], [], []
    for col_id in sorted(cols.keys()):
        for nid in cols[col_id]:
            src.append(nid); dst.append(virtual_idx); edge_types.append(EDGE_TYPE_VCOL)
            src.append(virtual_idx); dst.append(nid); edge_types.append(EDGE_TYPE_VCOL)
        virtual_idx += 1

    return [src, dst], edge_types, virtual_idx - num_real_nodes


def _build_virtual_row_nodes(
    cells: list[dict], idx_map: dict, num_real_nodes: int,
) -> Tuple[list[list[int]], list[int], int]:
    """Add one virtual node per row, connected to all cells in it."""
    rows: dict[int, list[int]] = defaultdict(list)
    for c in cells:
        key = (c["row"], c["col"])
        if key in idx_map:
            rows[c["row"]].append(idx_map[key])

    virtual_idx = num_real_nodes
    src, dst, edge_types = [], [], []
    for row_id in sorted(rows.keys()):
        for nid in rows[row_id]:
            src.append(nid); dst.append(virtual_idx); edge_types.append(EDGE_TYPE_VROW)
            src.append(virtual_idx); dst.append(nid); edge_types.append(EDGE_TYPE_VROW)
        virtual_idx += 1

    return [src, dst], edge_types, virtual_idx - num_real_nodes


def _build_content_edge_features(
    all_cells: list[dict], src_list: list[int], dst_list: list[int],
) -> torch.Tensor:
    """Build (E, 4) content-aware edge features."""
    is_num = []
    for c in all_cells:
        val = c.get("value", "").strip()
        if val:
            cf = _content_features(val)
            is_num.append(float(cf["is_numeric"]))
        else:
            is_num.append(0.0)

    n_edges = len(src_list)
    feat = torch.zeros(n_edges, 4)
    for i in range(n_edges):
        s_num = is_num[src_list[i]] if src_list[i] < len(is_num) else 0.0
        d_num = is_num[dst_list[i]] if dst_list[i] < len(is_num) else 0.0
        feat[i, 0] = s_num
        feat[i, 1] = d_num
        feat[i, 2] = float(s_num == d_num)
        if s_num == 0.0 and d_num == 1.0:
            feat[i, 3] = 1.0   # text -> numeric
        elif s_num == 1.0 and d_num == 0.0:
            feat[i, 3] = -1.0  # numeric -> text
    return feat


def _build_row_col_edges(
    cells: list[dict], idx_map: dict, table_groups: dict[int, set],
    max_k: int = 32,
) -> Tuple[list[list[int]], list[int]]:
    """Connect cells sharing the same row or column within a table.

    For groups with <=max_k cells, creates all pairwise edges.
    For larger groups, connects each cell to max_k nearest neighbors
    plus the first/last cell in the group.
    """
    table_rows: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    table_cols: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))

    for c in cells:
        key = (c["row"], c["col"])
        if key not in idx_map:
            continue
        tid = c.get("table", 0)
        if tid == 0:
            continue
        table_rows[tid][c["row"]].append(idx_map[key])
        table_cols[tid][c["col"]].append(idx_map[key])

    src, dst, edge_types = [], [], []

    def _add_edges(node_ids: list[int], etype: int):
        n = len(node_ids)
        if n <= 1:
            return
        if n <= max_k:
            for i in range(n):
                for j in range(i + 1, n):
                    src.append(node_ids[i]); dst.append(node_ids[j]); edge_types.append(etype)
                    src.append(node_ids[j]); dst.append(node_ids[i]); edge_types.append(etype)
        else:
            for i in range(n):
                lo = max(0, i - max_k // 2)
                hi = min(n, i + max_k // 2 + 1)
                targets = set(range(lo, hi))
                targets.add(0)
                targets.add(n - 1)
                targets.discard(i)
                for j in targets:
                    src.append(node_ids[i]); dst.append(node_ids[j]); edge_types.append(etype)

    for tid in table_rows:
        for row_nodes in table_rows[tid].values():
            _add_edges(row_nodes, EDGE_TYPE_ROW)
    for tid in table_cols:
        for col_nodes in table_cols[tid].values():
            _add_edges(col_nodes, EDGE_TYPE_COL)

    return [src, dst], edge_types


_COL_RE = re.compile(r"^\$?([A-Z]{1,3})")
_RANGE_RE = re.compile(
    r"\$?([A-Z]{1,3})\$?(\d+):\$?([A-Z]{1,3})\$?(\d+)"
)


def _col_str_to_idx(col_str: str) -> int:
    """Convert Excel column letters to 0-based index (A=0, Z=25, AA=26)."""
    result = 0
    for ch in col_str.upper():
        result = result * 26 + (ord(ch) - ord('A') + 1)
    return result - 1


def _parse_formula_ranges(formula: str) -> list[tuple[int, int, int, int]]:
    """Extract (min_row, min_col, max_row, max_col) from range refs in a formula.

    Only extracts ranges like A1:A10 — ignores cross-sheet refs.
    Returns list of 0-based (row_start, col_start, row_end, col_end).
    """
    if "!" in formula:
        return []
    ranges = []
    for m in _RANGE_RE.finditer(formula):
        c1, r1, c2, r2 = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
        col1 = _col_str_to_idx(c1)
        col2 = _col_str_to_idx(c2)
        ranges.append((r1 - 1, col1, r2 - 1, col2))
    return ranges


def _build_hierarchical_ground_truth(
    cells: list[dict], idx_map: dict, table_groups: dict[int, set]
) -> Tuple[list[list[int]], list[int]]:
    """Build hierarchical edges scoped within each table.

    Orientation is detected per table so that non-standard layouts
    (headers below data or to the right) produce correct edges.
    """
    coord_map = {}
    by_label: dict[tuple[int, int], str] = {}
    tables_cells: dict[int, list[dict]] = defaultdict(list)
    for c in cells:
        coord_map[(c["row"], c["col"])] = c
        by_label[(c["row"], c["col"])] = c.get("label", "unlabeled")
        tables_cells[c.get("table", 0)].append(c)

    max_row = max((c["row"] for c in cells), default=0) + 1
    max_col = max((c["col"] for c in cells), default=0) + 1

    orientation_cache: dict[int, tuple[str, str]] = {}
    for tid, tcells in tables_cells.items():
        if tid == 0:
            continue
        orientation_cache[tid] = _detect_table_orientation(tcells, by_label)

    src, dst, edge_types = [], [], []

    labeled_cells = [c for c in cells if is_known_label(c.get("label", ""))]

    def _scan_col(cell_key, r, c_col, allowed_tables, target_check, table_id):
        col_dir = orientation_cache.get(table_id, ("up", "left"))[0]
        scan_range = range(r - 1, -1, -1) if col_dir == "up" else range(r + 1, max_row)
        for scan_r in scan_range:
            candidate = coord_map.get((scan_r, c_col))
            if candidate and candidate.get("table", 0) in allowed_tables:
                clbl = candidate.get("label", "")
                if target_check(clbl) and (scan_r, c_col) in idx_map:
                    src.append(idx_map[cell_key])
                    dst.append(idx_map[(scan_r, c_col)])
                    edge_types.append(EDGE_TYPE_HIERARCHICAL)
                    break

    def _scan_row(cell_key, r, c_col, allowed_tables, target_check, table_id):
        row_dir = orientation_cache.get(table_id, ("up", "left"))[1]
        scan_range = range(c_col - 1, -1, -1) if row_dir == "left" else range(c_col + 1, max_col)
        for scan_c in scan_range:
            candidate = coord_map.get((r, scan_c))
            if candidate and candidate.get("table", 0) in allowed_tables:
                clbl = candidate.get("label", "")
                if target_check(clbl) and (r, scan_c) in idx_map:
                    src.append(idx_map[cell_key])
                    dst.append(idx_map[(r, scan_c)])
                    edge_types.append(EDGE_TYPE_HIERARCHICAL)
                    break

    for cell in labeled_cells:
        r, c_col = cell["row"], cell["col"]
        label = cell["label"]
        table_id = cell.get("table", 0)
        cell_key = (r, c_col)
        if cell_key not in idx_map:
            continue

        allowed_tables = {table_id, 0} if table_id != 0 else {0}

        if label in ("value", "attribute", "aggregation"):
            _scan_col(cell_key, r, c_col, allowed_tables, is_col_header, table_id)
            _scan_row(cell_key, r, c_col, allowed_tables, is_row_header, table_id)

        elif is_col_header(label):
            _scan_col(
                cell_key, r, c_col, allowed_tables,
                lambda lbl: is_col_header(lbl) or lbl == "metadata",
                table_id,
            )

        elif is_row_header(label):
            _scan_row(
                cell_key, r, c_col, allowed_tables,
                lambda lbl: is_row_header(lbl) or lbl == "metadata",
                table_id,
            )

    # Phase 2: sideways fill for sparse col_headers.
    # For each data/col_header cell, find the highest col_header level
    # directly above, then scan leftward in rows above to find
    # higher-level col_headers in different columns.
    for cell in labeled_cells:
        r, c_col = cell["row"], cell["col"]
        label = cell["label"]
        table_id = cell.get("table", 0)
        cell_key = (r, c_col)
        if cell_key not in idx_map:
            continue

        is_relevant = (
            label in ("value", "attribute", "aggregation")
            or is_col_header(label)
        )
        if not is_relevant:
            continue

        allowed_tables = {table_id, 0} if table_id != 0 else {0}
        col_dir = orientation_cache.get(table_id, ("up", "left"))[0]
        if col_dir != "up":
            continue

        topmost_row = r
        max_lv = 0
        for scan_r in range(r - 1, -1, -1):
            candidate = coord_map.get((scan_r, c_col))
            if not candidate or candidate.get("table", 0) not in allowed_tables:
                break
            clbl = candidate.get("label", "")
            if is_col_header(clbl):
                lv = header_level(clbl)
                if lv > max_lv:
                    max_lv = lv
                    topmost_row = scan_r
                break

        if max_lv == 0 and is_col_header(label):
            max_lv = header_level(label)
            topmost_row = r

        if max_lv == 0:
            continue

        for scan_r in range(topmost_row - 1, -1, -1):
            for scan_c in range(c_col - 1, -1, -1):
                candidate = coord_map.get((scan_r, scan_c))
                if not candidate:
                    continue
                if candidate.get("table", 0) not in allowed_tables:
                    break
                clbl = candidate.get("label", "")
                if is_col_header(clbl):
                    lv = header_level(clbl)
                    if lv > max_lv and (scan_r, scan_c) in idx_map:
                        src.append(idx_map[cell_key])
                        dst.append(idx_map[(scan_r, scan_c)])
                        edge_types.append(EDGE_TYPE_HIERARCHICAL)
                        max_lv = lv
                break

    existing_edges = set(zip(src, dst))

    # Phase 3: formula-based hierarchy — SUM/AVERAGE cells aggregate ranges,
    # so the formula cell is a parent of all cells it references.
    for cell in cells:
        formula = cell.get("formula") or ""
        ftype = cell.get("formula_type")
        if ftype not in ("sum", "average"):
            continue
        cell_key = (cell["row"], cell["col"])
        if cell_key not in idx_map:
            continue
        parent_idx = idx_map[cell_key]
        for r_start, c_start, r_end, c_end in _parse_formula_ranges(formula):
            for rr in range(r_start, r_end + 1):
                for cc in range(c_start, c_end + 1):
                    child_key = (rr, cc)
                    if child_key in idx_map and child_key != cell_key:
                        child_idx = idx_map[child_key]
                        edge = (child_idx, parent_idx)
                        if edge not in existing_edges:
                            src.append(child_idx)
                            dst.append(parent_idx)
                            edge_types.append(EDGE_TYPE_HIERARCHICAL)
                            existing_edges.add(edge)

    # Phase 4: indentation-based hierarchy — cells with higher indent levels
    # are children of the nearest cell above with a lower indent level.
    col_to_cells: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for cell in cells:
        indent = cell.get("indent", 0)
        if indent > 0:
            col_to_cells[cell["col"]].append(
                (cell["row"], indent, cell.get("table", 0))
            )

    for col, col_cells in col_to_cells.items():
        col_cells.sort(key=lambda x: x[0])
        for i, (row, indent, tid) in enumerate(col_cells):
            child_key = (row, col)
            if child_key not in idx_map:
                continue
            for j in range(i - 1, -1, -1):
                prev_row, prev_indent, prev_tid = col_cells[j]
                if prev_tid != tid:
                    continue
                if prev_indent < indent:
                    parent_key = (prev_row, col)
                    if parent_key in idx_map:
                        child_idx = idx_map[child_key]
                        parent_idx = idx_map[parent_key]
                        edge = (child_idx, parent_idx)
                        if edge not in existing_edges:
                            src.append(child_idx)
                            dst.append(parent_idx)
                            edge_types.append(EDGE_TYPE_HIERARCHICAL)
                            existing_edges.add(edge)
                    break

    return [src, dst], edge_types


def _pairwise_edges(nodes: list[int], max_group: int = 500) -> Tuple[list[int], list[int]]:
    """Generate symmetric pairwise edges from a group of node indices.

    For groups larger than *max_group*, sample a random subset to keep
    the edge count manageable (avoids O(n^2) blowup on huge tables).
    """
    if len(nodes) > max_group:
        rng = random.Random(42)
        nodes = rng.sample(nodes, max_group)
    src, dst = [], []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            src.append(nodes[i]); dst.append(nodes[j])
            src.append(nodes[j]); dst.append(nodes[i])
    return src, dst


def _build_adj_table(
    cells: list[dict], idx_map: dict,
) -> Tuple[list[int], list[int]]:
    """Build ground-truth table-membership adjacency (symmetric).

    A_table[i,j] = 1 iff cells i and j belong to the same table (table > 0).
    Stored as sparse positive edge lists.
    """
    table_to_nodes: dict[int, list[int]] = defaultdict(list)
    for c in cells:
        key = (c["row"], c["col"])
        if key not in idx_map:
            continue
        tid = c.get("table", 0)
        if tid > 0:
            table_to_nodes[tid].append(idx_map[key])

    all_src, all_dst = [], []
    for tid, nodes in table_to_nodes.items():
        s, d = _pairwise_edges(nodes)
        all_src.extend(s); all_dst.extend(d)
    return all_src, all_dst


def _build_adj_row(
    cells: list[dict], idx_map: dict,
) -> Tuple[list[int], list[int]]:
    """Build ground-truth same-row adjacency (symmetric, within tables).

    A_row[i,j] = 1 iff cells i and j share the same row in the same table.
    """
    key_to_nodes: dict[Tuple[int, int], list[int]] = defaultdict(list)
    for c in cells:
        coord = (c["row"], c["col"])
        if coord not in idx_map:
            continue
        tid = c.get("table", 0)
        if tid > 0:
            key_to_nodes[(tid, c["row"])].append(idx_map[coord])

    all_src, all_dst = [], []
    for nodes in key_to_nodes.values():
        s, d = _pairwise_edges(nodes)
        all_src.extend(s); all_dst.extend(d)
    return all_src, all_dst


def _build_adj_col(
    cells: list[dict], idx_map: dict,
) -> Tuple[list[int], list[int]]:
    """Build ground-truth same-column adjacency (symmetric, within tables).

    A_col[i,j] = 1 iff cells i and j share the same column in the same table.
    """
    key_to_nodes: dict[Tuple[int, int], list[int]] = defaultdict(list)
    for c in cells:
        coord = (c["row"], c["col"])
        if coord not in idx_map:
            continue
        tid = c.get("table", 0)
        if tid > 0:
            key_to_nodes[(tid, c["col"])].append(idx_map[coord])

    all_src, all_dst = [], []
    for nodes in key_to_nodes.values():
        s, d = _pairwise_edges(nodes)
        all_src.extend(s); all_dst.extend(d)
    return all_src, all_dst


def _build_sheet_to_table_edges(
    cells: list[dict], idx_map: dict, table_groups: dict[int, set]
) -> Tuple[list[list[int]], list[int]]:
    """Connect T0 metadata nodes to the topmost header/metadata of each table."""
    t0_indices = []
    for c in cells:
        if c.get("table", 0) == 0 and c.get("label") == "metadata":
            key = (c["row"], c["col"])
            if key in idx_map:
                t0_indices.append(idx_map[key])

    if not t0_indices:
        return [[], []], []

    src, dst, edge_types = [], [], []

    for tid, coord_set in table_groups.items():
        if tid == 0:
            continue
        table_cells = [c for c in cells if c.get("table") == tid]
        if not table_cells:
            continue

        top_cell = None
        top_row = float("inf")
        for c in table_cells:
            lbl = c.get("label", "")
            if is_col_header(lbl) or lbl == "metadata":
                if c["row"] < top_row:
                    top_row = c["row"]
                    top_cell = c

        if top_cell is None:
            top_cell = min(table_cells, key=lambda x: (x["row"], x["col"]))

        top_key = (top_cell["row"], top_cell["col"])
        if top_key not in idx_map:
            continue

        for t0_idx in t0_indices:
            src.append(t0_idx)
            dst.append(idx_map[top_key])
            edge_types.append(EDGE_TYPE_SHEET_TO_TABLE)
            src.append(idx_map[top_key])
            dst.append(t0_idx)
            edge_types.append(EDGE_TYPE_SHEET_TO_TABLE)

    return [src, dst], edge_types


def _build_cnn_grid(
    cells: list[dict], max_row: int, max_col: int,
) -> torch.Tensor:
    """Build a dense (1, C, H, W) feature grid for 2D CNN processing.

    C = CNN_GRID_CHANNELS (10):
      0: is_non_empty
      1: is_numeric
      2: is_bold
      3: has_border_top
      4: has_border_bottom
      5: has_border_left
      6: has_border_right
      7: has_formula
      8: has_bg_color
      9: indent (normalized)

    Grid is capped at (CNN_GRID_MAX_ROWS, CNN_GRID_MAX_COLS) for memory safety.
    """
    H = min(max_row, CNN_GRID_MAX_ROWS)
    W = min(max_col, CNN_GRID_MAX_COLS)
    grid = torch.zeros(1, CNN_GRID_CHANNELS, H, W)

    for c in cells:
        r, col = c["row"], c["col"]
        if r >= H or col >= W:
            continue
        val = c.get("value", "").strip()
        grid[0, 0, r, col] = float(bool(val))
        if val:
            cf = _content_features(val)
            grid[0, 1, r, col] = float(cf["is_numeric"])
        grid[0, 2, r, col] = float(c.get("is_bold", False))
        grid[0, 3, r, col] = float(c.get("has_border_top", False))
        grid[0, 4, r, col] = float(c.get("has_border_bottom", False))
        grid[0, 5, r, col] = float(c.get("has_border_left", False))
        grid[0, 6, r, col] = float(c.get("has_border_right", False))
        grid[0, 7, r, col] = float(c.get("has_formula", False))
        grid[0, 8, r, col] = float(c.get("bg_color") is not None)
        grid[0, 9, r, col] = min(c.get("indent", 0), 5) / 5.0

    return grid


def _load_embeddings(filepath: Path) -> dict[str, np.ndarray]:
    """Load text embeddings from npz file if it exists."""
    embed_path = filepath.with_name(filepath.stem + "_embeddings.npz")
    if not embed_path.exists():
        return {}
    data = np.load(embed_path, allow_pickle=True)
    return dict(data)


def json_to_pyg(filepath: Path, use_row_col_edges: bool = True,
                use_rel_pe: bool = True,
                graph_cfg: GraphConfig | None = None) -> Optional[Data]:
    """Convert a labeled JSON file into a PyG Data object.

    When *graph_cfg* is provided it controls every aspect of edge construction.
    The legacy *use_row_col_edges* / *use_rel_pe* flags are respected when
    *graph_cfg* is ``None`` for backward compatibility.
    """
    if graph_cfg is None:
        graph_cfg = GraphConfig.table_scoped_training()
        graph_cfg.use_row_col_edges = use_row_col_edges
        graph_cfg.use_rel_pe = use_rel_pe

    with open(filepath) as f:
        data = json.load(f)

    cells = data["cells"]
    labeled = [c for c in cells if is_known_label(c.get("label", ""))]
    if len(labeled) < 5:
        return None

    all_cells = [c for c in cells if c.get("value", "") != "" or is_known_label(c.get("label", ""))]
    if not all_cells:
        return None

    max_row = max(c["row"] for c in all_cells) + 1
    max_col = max(c["col"] for c in all_cells) + 1

    idx_map = {}
    table_groups = defaultdict(set)
    for i, c in enumerate(all_cells):
        key = (c["row"], c["col"])
        idx_map[key] = i
        table_groups[c.get("table", 0)].add(key)

    # Compute median font size for normalization
    font_sizes = [c.get("font_size") for c in all_cells if c.get("font_size")]
    median_fs = float(sorted(font_sizes)[len(font_sizes) // 2]) if font_sizes else 11.0

    # Pre-compute column/row context statistics
    crs = _compute_col_row_stats(all_cells)
    coh = _compute_cohesion_stats(all_cells)

    # Structural features
    x_structural = torch.tensor(
        [_cell_features(c, max_row, max_col, median_fs, crs, coh) for c in all_cells],
        dtype=torch.float,
    )

    # Text embeddings
    embed_path = filepath.with_name(filepath.stem + "_embeddings.npz")
    embeddings = _load_embeddings(filepath)
    if config.EXCEL_CHUNKER_STRICT_EMBEDDINGS:
        from embed_text import cell_value_needs_text_embedding

        if not embed_path.exists():
            raise ValueError(
                f"Strict embeddings: missing {embed_path.name} for {filepath.name}. "
                "Run `python embed_text.py` or sync *_embeddings.npz from your data prep."
            )
        for c in all_cells:
            if not cell_value_needs_text_embedding(c.get("value", "")):
                continue
            ekey = f"{c['row']},{c['col']}"
            if ekey not in embeddings:
                raise ValueError(
                    f"Strict embeddings: {filepath.name} cell {ekey} has no E5 vector in "
                    f"{embed_path.name} (re-run embed_text for this sheet)."
                )
    embed_list = []
    for c in all_cells:
        ekey = f"{c['row']},{c['col']}"
        if ekey in embeddings:
            embed_list.append(embeddings[ekey])
        else:
            embed_list.append(np.zeros(EMBED_DIM, dtype=np.float32))
    x_embed = torch.tensor(np.array(embed_list), dtype=torch.float)

    x = torch.cat([x_structural, x_embed], dim=1)

    num_real_nodes = len(all_cells)

    # Node labels — fine-grained (13 classes)
    y = torch.full((num_real_nodes,), -1, dtype=torch.long)
    for i, c in enumerate(all_cells):
        label = c.get("label")
        if label:
            clamped = clamp_header_level(label)
            if clamped in LABEL2IDX:
                y[i] = LABEL2IDX[clamped]
            else:
                nlabel = normalize_label(label)
                if nlabel == "col_header":
                    y[i] = LABEL2IDX["col_header_1"]
                elif nlabel == "row_header":
                    y[i] = LABEL2IDX["row_header_1"]
                elif nlabel in LABEL2IDX:
                    y[i] = LABEL2IDX[nlabel]

    train_mask = y >= 0

    # ── Edge construction via GraphConfig ────────────────────────────────
    spatial_edges, spatial_types = _build_spatial_edges_cfg(
        all_cells, idx_map, table_groups, graph_cfg)

    rc_edges, rc_types = _build_row_col_edges_cfg(
        all_cells, idx_map, table_groups, graph_cfg)

    # Hierarchical edges — supervision only, never added to conv edges
    hier_edges, hier_types = _build_hierarchical_ground_truth(
        all_cells, idx_map, table_groups)

    # Sheet-to-table edges (only if explicitly requested — uses labels)
    if graph_cfg.use_sheet_to_table:
        s2t_edges, s2t_types = _build_sheet_to_table_edges(
            all_cells, idx_map, table_groups)
    else:
        s2t_edges, s2t_types = [[], []], []

    # Combine conv edges
    all_src = spatial_edges[0] + rc_edges[0] + s2t_edges[0]
    all_dst = spatial_edges[1] + rc_edges[1] + s2t_edges[1]
    all_types = spatial_types + rc_types + s2t_types

    # Virtual column/row super-nodes
    num_virtual = 0
    if graph_cfg.virtual_col_nodes:
        vc_edges, vc_types, n_vc = _build_virtual_col_nodes(
            all_cells, idx_map, num_real_nodes + num_virtual)
        all_src += vc_edges[0]; all_dst += vc_edges[1]; all_types += vc_types
        num_virtual += n_vc

    if graph_cfg.virtual_row_nodes:
        vr_edges, vr_types, n_vr = _build_virtual_row_nodes(
            all_cells, idx_map, num_real_nodes + num_virtual)
        all_src += vr_edges[0]; all_dst += vr_edges[1]; all_types += vr_types
        num_virtual += n_vr

    total_nodes = num_real_nodes + num_virtual

    if not all_src:
        return None

    edge_index = torch.tensor([all_src, all_dst], dtype=torch.long)

    # ── Edge features ────────────────────────────────────────────────────
    num_edges = len(all_types)
    net = graph_cfg.n_edge_types
    edge_type_onehot = torch.zeros(num_edges, net)
    et_arr = torch.tensor(all_types, dtype=torch.long).clamp(max=net - 1)
    edge_type_onehot.scatter_(1, et_arr.unsqueeze(1), 1.0)

    parts = [edge_type_onehot]

    if graph_cfg.use_rel_pe:
        node_rows_f = torch.zeros(total_nodes, dtype=torch.float)
        node_cols_f = torch.zeros(total_nodes, dtype=torch.float)
        for i, c in enumerate(all_cells):
            node_rows_f[i] = c["row"]
            node_cols_f[i] = c["col"]

        src_t = torch.tensor(all_src, dtype=torch.long)
        dst_t = torch.tensor(all_dst, dtype=torch.long)
        dr = node_rows_f[dst_t] - node_rows_f[src_t]
        dc = node_cols_f[dst_t] - node_cols_f[src_t]

        REL_PE_DIM = 16
        half = REL_PE_DIM // 4
        div_term = torch.exp(
            torch.arange(0, half, dtype=torch.float) * -(math.log(10000.0) / max(half, 1))
        )
        rel_pe = torch.cat([
            torch.sin(dr.unsqueeze(-1) * div_term),
            torch.cos(dr.unsqueeze(-1) * div_term),
            torch.sin(dc.unsqueeze(-1) * div_term),
            torch.cos(dc.unsqueeze(-1) * div_term),
        ], dim=1)
        parts.append(rel_pe)

    if graph_cfg.content_edge_features:
        content_feat = _build_content_edge_features(all_cells, all_src, all_dst)
        parts.append(content_feat)

    if graph_cfg.distance_edge_features:
        if not graph_cfg.use_rel_pe:
            node_rows_f = torch.zeros(total_nodes, dtype=torch.float)
            node_cols_f = torch.zeros(total_nodes, dtype=torch.float)
            for i, c in enumerate(all_cells):
                node_rows_f[i] = c["row"]
                node_cols_f[i] = c["col"]
            src_t = torch.tensor(all_src, dtype=torch.long)
            dst_t = torch.tensor(all_dst, dtype=torch.long)
            dr = node_rows_f[dst_t] - node_rows_f[src_t]
            dc = node_cols_f[dst_t] - node_cols_f[src_t]
        manhattan = dr.abs() + dc.abs()
        norm_dist = manhattan / max(max_row + max_col, 1)
        dist_decay = torch.exp(-0.3 * manhattan)
        dist_feat = torch.stack([norm_dist, dist_decay], dim=1)
        parts.append(dist_feat)

    edge_type_tensor = torch.cat(parts, dim=1)

    # ── Supervision targets (unchanged) ──────────────────────────────────
    if hier_edges[0]:
        hier_edge_index = torch.tensor(hier_edges, dtype=torch.long)
    else:
        hier_edge_index = torch.zeros((2, 0), dtype=torch.long)

    flat_src, flat_dst = _build_all_spatial_edges(all_cells, idx_map)
    if flat_src:
        flat_spatial_edge_index = torch.tensor([flat_src, flat_dst], dtype=torch.long)
        table_edge_labels = torch.zeros(len(flat_src), dtype=torch.float)
        for ei in range(len(flat_src)):
            si, di = flat_src[ei], flat_dst[ei]
            st = all_cells[si].get("table", 0)
            dt = all_cells[di].get("table", 0)
            if st > 0 and dt > 0 and st == dt:
                table_edge_labels[ei] = 1.0
    else:
        flat_spatial_edge_index = torch.zeros((2, 0), dtype=torch.long)
        table_edge_labels = torch.zeros(0, dtype=torch.float)

    sheet_id = f"{data['source']['spreadsheet_id']}_{data['source']['sheet_name']}"

    cell_is_numeric = torch.zeros(num_real_nodes, dtype=torch.bool)
    for i, c in enumerate(all_cells):
        val = c.get("value", "").strip()
        if val:
            cf = _content_features(val)
            cell_is_numeric[i] = cf["is_numeric"]

    node_rows = torch.tensor([c["row"] for c in all_cells], dtype=torch.long)
    node_cols = torch.tensor([c["col"] for c in all_cells], dtype=torch.long)

    adj_table_src, adj_table_dst = _build_adj_table(all_cells, idx_map)
    adj_row_src, adj_row_dst = _build_adj_row(all_cells, idx_map)
    adj_col_src, adj_col_dst = _build_adj_col(all_cells, idx_map)

    def _to_edge_index(s, d):
        if s:
            return torch.tensor([s, d], dtype=torch.long)
        return torch.zeros((2, 0), dtype=torch.long)

    # Extend node features for virtual nodes (zero-padded)
    if num_virtual > 0:
        x = torch.cat([x, torch.zeros(num_virtual, x.size(1))], dim=0)
        y = torch.cat([y, torch.full((num_virtual,), -1, dtype=torch.long)])
        train_mask = torch.cat([train_mask, torch.zeros(num_virtual, dtype=torch.bool)])
        cell_is_numeric = torch.cat([
            cell_is_numeric, torch.zeros(num_virtual, dtype=torch.bool)])
        node_rows = torch.cat([node_rows, torch.zeros(num_virtual, dtype=torch.long)])
        node_cols = torch.cat([node_cols, torch.zeros(num_virtual, dtype=torch.long)])

    # ── CNN grid features (TableSense-inspired) ────────────────────────
    if graph_cfg.use_cnn_grid:
        grid_features = _build_cnn_grid(all_cells, max_row, max_col)
        grid_H = min(max_row, CNN_GRID_MAX_ROWS)
        grid_W = min(max_col, CNN_GRID_MAX_COLS)
        grid_row_col = torch.zeros(num_real_nodes, 2, dtype=torch.long)
        grid_valid = torch.zeros(num_real_nodes, dtype=torch.bool)
        for i, c in enumerate(all_cells):
            r, col = c["row"], c["col"]
            if r < grid_H and col < grid_W:
                grid_row_col[i, 0] = r
                grid_row_col[i, 1] = col
                grid_valid[i] = True
    else:
        grid_features = None
        grid_row_col = None
        grid_valid = None

    data = Data(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_attr=edge_type_tensor,
        train_mask=train_mask,
        hier_edge_index=hier_edge_index,
        flat_spatial_edge_index=flat_spatial_edge_index,
        table_edge_labels=table_edge_labels,
        num_nodes=total_nodes,
        num_real_nodes=num_real_nodes,
        sheet_id=sheet_id,
        cells=all_cells,
        cell_is_numeric=cell_is_numeric,
        node_rows=node_rows,
        node_cols=node_cols,
        adj_table=_to_edge_index(adj_table_src, adj_table_dst),
        adj_hier=hier_edge_index,
        adj_row=_to_edge_index(adj_row_src, adj_row_dst),
        adj_col=_to_edge_index(adj_col_src, adj_col_dst),
        graph_config=graph_cfg.to_dict(),
    )

    if grid_features is not None:
        data.grid_features = grid_features
        data.grid_row_col = grid_row_col
        data.grid_valid = grid_valid

    return data


def _load_rag_held_out_ids() -> set[str]:
    """Return the set of sheet IDs held out for RAG evaluation."""
    try:
        from rag_eval_storage import load_rag_eval_dataset

        ds = load_rag_eval_dataset()
        return set(ds.get("held_out_sheets", []))
    except Exception:
        return set()


def load_all_graphs(max_nodes: int = 5000,
                    use_row_col_edges: bool = True,
                    use_rel_pe: bool = True,
                    exclude_rag_holdout: bool = True,
                    graph_cfg: GraphConfig | None = None,
                    sheet_allowlist: set[str] | None = None,
                    max_graphs: int | None = None,
                    subset_percent: float | None = None,
                    subset_seed: int = 0) -> list[Data]:
    """Load all labeled JSONs as PyG Data objects.

    Sheets with more than ``max_nodes`` cells are skipped to keep memory
    bounded for attention-based models.  Set max_nodes=0 to disable.

    When ``exclude_rag_holdout`` is True (default), sheets listed in the RAG eval
    dataset (local or Drive) under ``held_out_sheets`` are skipped
    so they are never used for training.

    *sheet_allowlist*: if set, only load JSON files whose ``fp.stem`` is in the set.

    *max_graphs*: after other filters, randomly keep at most this many graphs
    (reproducible with *subset_seed*).

    *subset_percent*: if set and ``< 100``, keep a random ``pct%`` of candidates
    (after allowlist / RAG hold-out / max_nodes), then apply *max_graphs* if set.
    """
    held_out = _load_rag_held_out_ids() if exclude_rag_holdout else set()
    if held_out:
        print(f"  RAG eval hold-out: excluding {len(held_out)} sheets from training")

    candidates: list[Path] = []
    skipped = 0
    rag_skipped = 0
    for fp in sorted(config.LABELED_DIR.glob("*.json")):
        if sheet_allowlist is not None and fp.stem not in sheet_allowlist:
            continue
        if fp.stem in held_out:
            rag_skipped += 1
            continue
        if max_nodes > 0:
            with open(fp) as _f:
                _d = json.load(_f)
            _cells = _d.get("cells", [])
            _n = len([c for c in _cells if c.get("value", "") or c.get("label", "")])
            if _n > max_nodes:
                skipped += 1
                continue
        candidates.append(fp)

    if subset_percent is not None and subset_percent < 100:
        n_cand = len(candidates)
        n_keep = max(1, int(round(n_cand * (subset_percent / 100.0))))
        if n_keep < n_cand:
            rng = np.random.RandomState(subset_seed)
            perm = rng.permutation(n_cand)
            sel_idx = perm[:n_keep]
            candidates = [candidates[i] for i in sel_idx]
            candidates.sort(key=lambda p: p.stem)
            print(
                f"  Subset: {n_keep}/{n_cand} graphs ({subset_percent:g}% of candidates, "
                f"subset_seed={subset_seed})"
            )

    if max_graphs is not None and len(candidates) > max_graphs:
        rng = np.random.RandomState(subset_seed)
        perm = rng.permutation(len(candidates))
        sel_idx = perm[:max_graphs]
        candidates = [candidates[i] for i in sel_idx]
        candidates.sort(key=lambda p: p.stem)
        print(f"  Subset: using {max_graphs} graphs (subset_seed={subset_seed})")

    graphs = []
    for fp in candidates:
        g = json_to_pyg(fp, use_row_col_edges=use_row_col_edges,
                        use_rel_pe=use_rel_pe, graph_cfg=graph_cfg)
        if g is not None:
            graphs.append(g)
    if skipped:
        print(f"  Skipped {skipped} graphs with >{max_nodes} nodes")
    if rag_skipped:
        print(f"  Skipped {rag_skipped} RAG hold-out graphs")
    return graphs


def compute_class_weights(graphs: list[Data],
                          value_boost: float = 2.0,
                          attribute_reduce: float = 0.5) -> torch.Tensor:
    """Inverse-frequency class weights with value boost.

    Returns a tensor of shape ``(NUM_CLASSES,)`` with weight proportional
    to ``total_labeled / (NUM_CLASSES * count_per_class)``.  Classes with
    zero examples get weight 1.0.

    The *value_boost* multiplier increases the loss weight for value cells
    since they are the primary data-bearing class for RAG chunk retrieval.
    *attribute_reduce* is kept for API compatibility but unused.
    """
    counts = torch.zeros(NUM_CLASSES, dtype=torch.float)
    for g in graphs:
        mask = g.y >= 0
        for cls_idx in g.y[mask]:
            counts[cls_idx.item()] += 1
    total = counts.sum()
    weights = torch.ones(NUM_CLASSES, dtype=torch.float)
    for i in range(NUM_CLASSES):
        if counts[i] > 0:
            weights[i] = total / (NUM_CLASSES * counts[i])

    weights[LABEL2IDX["value"]] *= value_boost
    return weights


# ═══════════════════════════════════════════════════════════════════════════
# Model: SpreadsheetGNN (re-exported from models.py for backward compat)
# ═══════════════════════════════════════════════════════════════════════════

from models import GATModel as SpreadsheetGNN  # noqa: F401 — public re-export


# ═══════════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════════

def sample_negative_edges(num_nodes: int, positive_edges: torch.Tensor, num_neg: int) -> torch.Tensor:
    pos_set = set()
    if positive_edges.size(1) > 0:
        for i in range(positive_edges.size(1)):
            pos_set.add((positive_edges[0, i].item(), positive_edges[1, i].item()))

    neg_src, neg_dst = [], []
    attempts = 0
    while len(neg_src) < num_neg and attempts < num_neg * 10:
        s = random.randint(0, num_nodes - 1)
        d = random.randint(0, num_nodes - 1)
        if s != d and (s, d) not in pos_set:
            neg_src.append(s)
            neg_dst.append(d)
        attempts += 1

    return torch.tensor([neg_src, neg_dst], dtype=torch.long)


def _adjacency_bce_loss(
    pred_logits: torch.Tensor,
    gt_edge_index: torch.Tensor,
    num_nodes: int,
    pos_weight: float = 5.0,
    max_neg_samples: int = 5000,
) -> torch.Tensor:
    """Compute BCE loss between predicted (N,N) adjacency logits and sparse GT.

    Uses sampled negatives instead of the full NxN matrix for efficiency.
    """
    if gt_edge_index.size(1) == 0:
        diag = torch.diagonal(pred_logits)
        return F.binary_cross_entropy_with_logits(
            diag, torch.zeros_like(diag), reduction="mean") * 0.01

    num_pos = gt_edge_index.size(1)
    pos_logits = pred_logits[gt_edge_index[0], gt_edge_index[1]]
    pos_targets = torch.ones(num_pos, device=pred_logits.device)

    num_neg = min(max_neg_samples, max(num_pos * 3, 1000))
    neg_src = torch.randint(0, num_nodes, (num_neg,), device=pred_logits.device)
    neg_dst = torch.randint(0, num_nodes, (num_neg,), device=pred_logits.device)
    neg_logits = pred_logits[neg_src, neg_dst]
    neg_targets = torch.zeros(num_neg, device=pred_logits.device)

    all_logits = torch.cat([pos_logits, neg_logits])
    all_targets = torch.cat([pos_targets, neg_targets])
    weights = torch.ones_like(all_targets)
    weights[:num_pos] = pos_weight

    return F.binary_cross_entropy_with_logits(
        all_logits, all_targets, weight=weights, reduction="mean")


def _typed_edge_loss(
    pred_logits: torch.Tensor,
    pairs: torch.Tensor,
    adj_targets: dict[str, torch.Tensor],
    num_nodes: int,
) -> torch.Tensor:
    """Cross-entropy loss for SpatialEdgeTransformer's multi-class edge prediction."""
    if pairs.size(1) == 0:
        return torch.tensor(0.0, device=pred_logits.device)

    type_names = ["no_edge", "table", "hier", "row", "col"]
    labels = torch.zeros(pairs.size(1), dtype=torch.long, device=pred_logits.device)

    for type_idx, name in enumerate(type_names):
        if name == "no_edge":
            continue
        gt = adj_targets.get(name)
        if gt is None or gt.size(1) == 0:
            continue
        gt_set = set()
        for i in range(gt.size(1)):
            gt_set.add((gt[0, i].item(), gt[1, i].item()))
        for e in range(pairs.size(1)):
            s, d = pairs[0, e].item(), pairs[1, e].item()
            if (s, d) in gt_set:
                labels[e] = type_idx

    pos_count = (labels > 0).sum().float()
    neg_count = (labels == 0).sum().float()
    class_weights = torch.ones(len(type_names), device=pred_logits.device)
    if pos_count > 0 and neg_count > 0:
        class_weights[0] = pos_count / (neg_count + 1e-8)

    return F.cross_entropy(pred_logits, labels, weight=class_weights)


def train_epoch(model, graphs, optimizer, device, class_weights=None,
                focal_loss_fn=None):
    model.train()
    total_node_loss = 0
    total_edge_loss = 0
    total_table_loss = 0
    total_adj_loss = 0
    n_graphs = 0

    is_graph_learner = getattr(model, "_is_graph_learner", False)
    cw = class_weights.to(device) if class_weights is not None else None

    for g in graphs:
        g = g.to(device)
        edge_attr = g.edge_attr if hasattr(g, "edge_attr") and g.edge_attr is not None else None

        node_rows = getattr(g, "node_rows", None)
        node_cols = getattr(g, "node_cols", None)

        if is_graph_learner and node_rows is not None:
            h = model(g.x, g.edge_index, edge_attr,
                      node_rows=node_rows, node_cols=node_cols)
        else:
            h = model(g.x, g.edge_index, edge_attr)

        node_logits = model.classify_nodes(h)
        mask = g.train_mask
        if mask.sum() > 0:
            if focal_loss_fn is not None:
                node_loss = focal_loss_fn(node_logits[mask], g.y[mask])
            else:
                node_loss = F.cross_entropy(node_logits[mask], g.y[mask], weight=cw)
        else:
            node_loss = torch.tensor(0.0, device=device)

        adj_loss = torch.tensor(0.0, device=device)

        if is_graph_learner and hasattr(model, "predict_adjacency"):
            from models import SpatialEdgeTransformerModel
            n = g.num_nodes

            if isinstance(model, SpatialEdgeTransformerModel):
                pairs = model.get_candidate_pairs(node_rows, node_cols, g=g)
                sf = model.get_spatial_feats(node_rows, node_cols, g=g)
                typed_logits = model.predict_typed_edges(h, pairs, sf)
                adj_targets_dict = {
                    "table": getattr(g, "adj_table", torch.zeros(2, 0, dtype=torch.long)),
                    "hier": getattr(g, "adj_hier", torch.zeros(2, 0, dtype=torch.long)),
                    "row": getattr(g, "adj_row", torch.zeros(2, 0, dtype=torch.long)),
                    "col": getattr(g, "adj_col", torch.zeros(2, 0, dtype=torch.long)),
                }
                adj_loss = _typed_edge_loss(typed_logits, pairs, adj_targets_dict, n)
            else:
                if isinstance(model, type) or True:
                    if hasattr(model, "predict_adjacency"):
                        try:
                            adj_pred = model.predict_adjacency(h)
                        except TypeError:
                            adj_pred = model.predict_adjacency(h,
                                                                node_rows=node_rows,
                                                                node_cols=node_cols)

                        adj_gt = {
                            "table": getattr(g, "adj_table", torch.zeros(2, 0, dtype=torch.long, device=device)),
                            "hier": getattr(g, "adj_hier", torch.zeros(2, 0, dtype=torch.long, device=device)),
                            "row": getattr(g, "adj_row", torch.zeros(2, 0, dtype=torch.long, device=device)),
                            "col": getattr(g, "adj_col", torch.zeros(2, 0, dtype=torch.long, device=device)),
                        }

                        adj_losses = []
                        weights = {"table": 0.5, "hier": 0.5, "row": 0.3, "col": 0.3}
                        for adj_type, pred_mat in adj_pred.items():
                            gt_ei = adj_gt.get(adj_type, torch.zeros(2, 0, dtype=torch.long, device=device))
                            w = weights.get(adj_type, 0.3)
                            adj_losses.append(w * _adjacency_bce_loss(pred_mat, gt_ei, n))
                        adj_loss = sum(adj_losses) if adj_losses else torch.tensor(0.0, device=device)

        # --- baseline hierarchical edge loss ---
        pos_edges = g.hier_edge_index
        num_pos = pos_edges.size(1)
        edge_loss = torch.tensor(0.0, device=device)

        if not is_graph_learner and num_pos > 0:
            neg_edges = sample_negative_edges(g.num_nodes, pos_edges, num_pos).to(device)
            all_edges = torch.cat([pos_edges, neg_edges], dim=1)
            edge_logits = model.predict_edges(h, all_edges)
            edge_targets = torch.cat([
                torch.ones(num_pos, device=device),
                torch.zeros(neg_edges.size(1), device=device),
            ])
            edge_loss = F.binary_cross_entropy_with_logits(edge_logits, edge_targets)

        # --- baseline table edge loss ---
        table_loss = torch.tensor(0.0, device=device)
        flat_ei = g.flat_spatial_edge_index
        if not is_graph_learner and hasattr(model, "predict_table_edges") and flat_ei.size(1) > 0:
            table_logits = model.predict_table_edges(h, flat_ei)
            table_loss = F.binary_cross_entropy_with_logits(
                table_logits, g.table_edge_labels,
            )

        loss = node_loss + 0.5 * edge_loss + 0.3 * table_loss + 0.1 * adj_loss
        optimizer.zero_grad()
        loss.backward()
        if is_graph_learner:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_node_loss += node_loss.item()
        total_edge_loss += edge_loss.item()
        total_table_loss += table_loss.item()
        total_adj_loss += adj_loss.item()
        n_graphs += 1

    denom = max(n_graphs, 1)
    return total_node_loss / denom, total_edge_loss / denom, total_table_loss / denom, total_adj_loss / denom


@torch.no_grad()
def evaluate(model, graphs, device):
    model.eval()
    all_preds = []
    all_labels = []

    for g in graphs:
        g = g.to(device)
        edge_attr = g.edge_attr if hasattr(g, "edge_attr") and g.edge_attr is not None else None
        h = model(g.x, g.edge_index, edge_attr)
        node_logits = model.classify_nodes(h)
        mask = g.train_mask

        if mask.sum() > 0:
            preds = node_logits[mask].argmax(dim=-1).cpu().numpy()
            labels = g.y[mask].cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels)

    if not all_preds:
        return 0.0, ""

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    acc = (all_preds == all_labels).mean()

    present = sorted(set(all_labels) | set(all_preds))
    names = [CELL_LABELS[i] for i in present]
    report = classification_report(
        all_labels, all_preds, labels=present,
        target_names=names, zero_division=0,
    )
    return acc, report


def _next_model_version() -> str:
    """Scan data/models/ for existing model_v*.pt and return the next version string."""
    existing = sorted(config.MODELS_DIR.glob("model_v*.pt"))
    if not existing:
        return "001"
    last = existing[-1].stem
    last_num = int(last.split("_v")[1])
    return f"{last_num + 1:03d}"


def train_model(
    num_epochs: int = 100,
    lr: float = 1e-3,
    skip_predict: bool = False,
    *,
    subset_percent: float | None = None,
    subset_seed: int = 0,
):
    from datetime import datetime, timezone

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        from embed_text import setup_embeddings_for_training

        setup_embeddings_for_training()
    except ImportError:
        if config.EXCEL_CHUNKER_STRICT_EMBEDDINGS:
            raise
        print(
            "Warning: embed_text not available; using zero vectors where *_embeddings.npz is missing."
        )

    graphs = load_all_graphs(
        subset_percent=subset_percent,
        subset_seed=subset_seed,
    )
    if len(graphs) < 2:
        print(f"Need at least 2 labeled sheets, found {len(graphs)}. Label more data first.")
        return

    in_dim = graphs[0].x.size(1)
    print(f"Loaded {len(graphs)} graphs, input dim: {in_dim}")
    total_nodes = sum(g.num_nodes for g in graphs)
    total_labeled = sum(g.train_mask.sum().item() for g in graphs)
    print(f"Total nodes: {total_nodes}, labeled: {total_labeled}")

    class_weights = compute_class_weights(graphs)
    print(f"Class weights: {dict(zip(CELL_LABELS, class_weights.tolist()))}")

    n_val = max(1, len(graphs) // 5)
    random.shuffle(graphs)
    val_graphs = graphs[:n_val]
    train_graphs = graphs[n_val:]

    print(f"Train graphs: {len(train_graphs)}, Val graphs: {len(val_graphs)}")

    model = SpreadsheetGNN(in_dim=in_dim, hidden_dim=256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    focal_loss_fn = FocalLoss(alpha=class_weights, gamma=2.0).to(device)

    best_val_acc = 0
    best_state = None

    for epoch in range(1, num_epochs + 1):
        random.shuffle(train_graphs)
        node_loss, edge_loss, table_loss, adj_loss = train_epoch(
            model, train_graphs, optimizer, device, class_weights,
            focal_loss_fn=focal_loss_fn,
        )
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            val_acc, val_report = evaluate(model, val_graphs, device)
            train_acc, _ = evaluate(model, train_graphs, device)
            adj_str = f" adj={adj_loss:.4f}" if adj_loss > 0 else ""
            print(
                f"Epoch {epoch:3d} | node={node_loss:.4f} hier={edge_loss:.4f} "
                f"table={table_loss:.4f}{adj_str} | train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    _, final_report = evaluate(model, val_graphs, device)
    print("\nFinal validation report:")
    print(final_report)

    version = _next_model_version()
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "in_dim": in_dim,
            "hidden_dim": 256,
            "num_classes": NUM_CLASSES,
            "edge_type_dim": EDGE_TYPE_DIM,
            "use_cnn_grid": False,
            "use_two_stage": False,
        },
        "cell_labels": CELL_LABELS,
        "arch": "gat",
        "version": version,
        "num_training_sheets": len(graphs),
        "best_val_accuracy": round(best_val_acc, 4),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    versioned_path = config.MODELS_DIR / f"model_v{version}.pt"
    torch.save(checkpoint, versioned_path)
    print(f"Model saved to {versioned_path}")

    legacy_path = config.DATA_DIR / "spreadsheet_gnn.pt"
    torch.save(checkpoint, legacy_path)

    if not skip_predict:
        print(f"\nRunning batch predictions with model v{version}...")
        import predict
        predict.batch_predict_all(version)

    return model


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train SpreadsheetGNN model")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--skip-predict", action="store_true",
                        help="Skip batch predictions after training")
    args = parser.parse_args()
    train_model(num_epochs=args.epochs, skip_predict=args.skip_predict)
