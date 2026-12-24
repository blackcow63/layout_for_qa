"""Chunking adapters for external spreadsheet-processing libraries.

Each adapter function takes (xlsx_path, sheet_name) and returns a list of
chunk dicts with at minimum ``{"text": str, "method": str}``.  Where possible,
chunks also carry ``row``/``col`` or ``rows`` metadata for source-cell matching.

Usage:
    from rag_baselines import ADAPTERS
    chunks = ADAPTERS["pandas"](path, sheet)
"""

from __future__ import annotations

import logging
import os
import re
import zipfile
from pathlib import Path
from typing import Callable
from xml.etree import ElementTree as ET

logger = logging.getLogger("rag_baselines")


ChunkFn = Callable[[str, str], list[dict]]


# ═══════════════════════════════════════════════════════════════════════════
# pandas
# ═══════════════════════════════════════════════════════════════════════════

def chunk_with_pandas(xlsx_path: str, sheet_name: str) -> list[dict]:
    """Row-by-row chunks using pandas read_excel with inferred headers."""
    import pandas as pd

    try:
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=0)
    except Exception as e:
        logger.warning("pandas failed on %s/%s: %s", xlsx_path, sheet_name, e)
        return []

    chunks = []
    for row_idx, row in df.iterrows():
        pairs = []
        for col_name, val in row.items():
            if pd.notna(val):
                pairs.append(f"{col_name}: {val}")
        if pairs:
            chunks.append({
                "text": " | ".join(pairs),
                "method": "pandas",
                "row": int(row_idx) + 1,
            })
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# Docling-aware baselines
#
# These share the same table-region synthesis that the main graph method
# uses at inference (`predict._synthesise_table_ids`), but then chunk the
# regions with a trivial library (pandas / per-cell). The point is to
# isolate "gain from Docling table boundaries" from "gain from our learned
# role prediction" — give the baselines the same region info we get, and
# see how much of the gap closes.
# ═══════════════════════════════════════════════════════════════════════════


def _load_populated_cells(xlsx_path: str, sheet_name: str) -> list[dict]:
    """Return populated cells as ``[{"row","col","value"}, ...]`` (1-indexed).

    Uses ``openpyxl`` with ``data_only=True`` so formula results (not the
    formula strings) are read — matching how the labeled grids were
    captured. Empty cells are dropped.
    """
    try:
        from openpyxl import load_workbook
    except ImportError as e:
        logger.warning("openpyxl not installed: %s", e)
        return []

    try:
        wb = load_workbook(xlsx_path, data_only=True, read_only=True)
        if sheet_name not in wb.sheetnames:
            wb.close()
            return []
        ws = wb[sheet_name]
    except Exception as e:
        logger.warning("openpyxl failed on %s/%s: %s", xlsx_path, sheet_name, e)
        return []

    cells: list[dict] = []
    for row in ws.iter_rows():
        for cell in row:
            if cell.value is None:
                continue
            text = str(cell.value).strip()
            if not text:
                continue
            cells.append({"row": cell.row, "col": cell.column, "value": text})
    wb.close()
    return cells


def _synth_regions(cells: list[dict]) -> dict[tuple[int, int], int]:
    """Call the same table-id synthesiser the graph method uses.

    Returns a mapping ``(row, col) -> region_id`` where ``0`` is Docling's
    "sheet-level / no-region" bucket and ``1..K`` are detected rectangles.
    Imported lazily so baselines that don't use it don't pay the cost.
    """
    from predict import _synthesise_table_ids

    return _synthesise_table_ids(cells)


def chunk_with_pandas_docling(xlsx_path: str, sheet_name: str) -> list[dict]:
    """Like ``pandas``, but each chunk is scoped to one Docling region.

    Behaviour, relative to plain ``chunk_with_pandas``:

    * Cells are grouped into regions by ``predict._synthesise_table_ids``
      before any DataFrame is built. A chunk therefore only ever contains
      values from **one** data region — never a mash-up across tables.
    * Region 0 (Docling's "sheet-level / no-region" bucket: report
      titles, footnotes, stray metadata) is collected once into a
      ``sheet_context`` string and prepended to every data-region row
      chunk. That keeps context like "Sales Report 2024 | 2024-Q3"
      available during retrieval for every row of the sales table
      without creating a separate orphan chunk that competes with them.
    * For every region with >=2 rows the first row is treated as the
      header (matching ``chunk_with_pandas``'s ``header=0`` convention).
      Single-row regions fall back to positional ``col_N`` keys.
    """
    cells = _load_populated_cells(xlsx_path, sheet_name)
    if not cells:
        return []

    try:
        region_by_coord = _synth_regions(cells)
    except Exception as e:
        logger.warning("table synthesis failed on %s/%s: %s", xlsx_path, sheet_name, e)
        return []

    by_region: dict[int, list[dict]] = {}
    for c in cells:
        rid = region_by_coord.get((c["row"], c["col"]), 0)
        by_region.setdefault(rid, []).append(c)

    # Collapse all T0 cells into a single deterministic prefix string.
    # Sorted by (row, col) so the context reads top-to-bottom,
    # left-to-right as a human would.
    t0_cells = sorted(
        by_region.get(0, []), key=lambda c: (c["row"], c["col"])
    )
    sheet_context = " | ".join(c["value"] for c in t0_cells if c["value"])

    chunks: list[dict] = []
    for rid in sorted(by_region.keys()):
        if rid == 0:
            continue  # T0 is carried by every data chunk; no standalone chunk.

        region_cells = by_region[rid]
        rows: dict[int, dict[int, str]] = {}
        for c in region_cells:
            rows.setdefault(c["row"], {})[c["col"]] = c["value"]
        sorted_row_ids = sorted(rows.keys())
        if not sorted_row_ids:
            continue

        all_cols = sorted({c["col"] for c in region_cells})
        header_row_id = sorted_row_ids[0] if len(sorted_row_ids) >= 2 else None
        header: dict[int, str] = {}
        if header_row_id is not None:
            header_values = rows[header_row_id]
            if all(header_values.get(col) for col in all_cols):
                header = {col: header_values[col] for col in all_cols}

        data_row_ids = sorted_row_ids[1:] if header else sorted_row_ids

        for row_id in data_row_ids:
            pairs = []
            for col in all_cols:
                val = rows[row_id].get(col)
                if val is None:
                    continue
                key = header.get(col) if header else f"col_{col}"
                pairs.append(f"{key}: {val}")
            if not pairs:
                continue
            body = " | ".join(pairs)
            text = f"{sheet_context} | {body}" if sheet_context else body
            chunks.append({
                "text": text,
                "method": "pandas_docling",
                "row": int(row_id),
                "region_id": int(rid),
            })

    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# BeautifulSoup (xlsx → HTML → BS4)
# ═══════════════════════════════════════════════════════════════════════════

def chunk_with_beautifulsoup(xlsx_path: str, sheet_name: str) -> list[dict]:
    """Convert sheet to HTML via openpyxl, then extract rows with BS4."""
    try:
        from bs4 import BeautifulSoup
        from openpyxl import load_workbook
    except ImportError as e:
        logger.warning("beautifulsoup4 or openpyxl not installed: %s", e)
        return []

    try:
        wb = load_workbook(xlsx_path, data_only=True)
        if sheet_name not in wb.sheetnames:
            wb.close()
            return []
        ws = wb[sheet_name]
    except Exception as e:
        logger.warning("openpyxl failed on %s/%s: %s", xlsx_path, sheet_name, e)
        return []

    html_rows = ["<table>"]
    for row in ws.iter_rows():
        html_rows.append("<tr>")
        for cell in row:
            val = str(cell.value) if cell.value is not None else ""
            html_rows.append(f"<td>{val}</td>")
        html_rows.append("</tr>")
    html_rows.append("</table>")
    wb.close()

    soup = BeautifulSoup("\n".join(html_rows), "html.parser")
    chunks = []
    for tr_idx, tr in enumerate(soup.find_all("tr")):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        text = " | ".join(c for c in cells if c)
        if text.strip():
            chunks.append({
                "text": text,
                "method": "beautifulsoup",
                "row": tr_idx,
            })
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# lxml (parse xlsx ZIP as raw XML)
# ═══════════════════════════════════════════════════════════════════════════

def chunk_with_lxml(xlsx_path: str, sheet_name: str) -> list[dict]:
    """Parse the xlsx ZIP directly via lxml/ElementTree to extract cell values."""
    try:
        with zipfile.ZipFile(xlsx_path, "r") as zf:
            shared_strings = _parse_shared_strings(zf)
            sheet_xml_path = _find_sheet_xml(zf, sheet_name)
            if not sheet_xml_path:
                return []
            with zf.open(sheet_xml_path) as f:
                tree = ET.parse(f)
    except Exception as e:
        logger.warning("lxml/xml failed on %s/%s: %s", xlsx_path, sheet_name, e)
        return []

    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    root = tree.getroot()

    rows_data: dict[int, list[str]] = {}
    for row_el in root.findall(".//s:sheetData/s:row", ns):
        row_num = int(row_el.get("r", "0"))
        cells_text = []
        for c_el in row_el.findall("s:c", ns):
            v_el = c_el.find("s:v", ns)
            if v_el is None or v_el.text is None:
                continue
            cell_type = c_el.get("t", "")
            if cell_type == "s":
                idx = int(v_el.text)
                cells_text.append(shared_strings[idx] if idx < len(shared_strings) else "")
            else:
                cells_text.append(v_el.text)
        if cells_text:
            rows_data[row_num] = cells_text

    chunks = []
    for row_num in sorted(rows_data):
        text = " | ".join(rows_data[row_num])
        if text.strip():
            chunks.append({
                "text": text,
                "method": "lxml",
                "row": row_num - 1,
            })
    return chunks


def _parse_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    try:
        with zf.open("xl/sharedStrings.xml") as f:
            tree = ET.parse(f)
    except (KeyError, ET.ParseError):
        return []
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    strings = []
    for si in tree.getroot().findall("s:si", ns):
        parts = []
        for t_el in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"):
            if t_el.text:
                parts.append(t_el.text)
        strings.append("".join(parts))
    return strings


def _find_sheet_xml(zf: zipfile.ZipFile, sheet_name: str) -> str | None:
    """Locate the worksheet XML path inside the xlsx ZIP for a given sheet name."""
    try:
        with zf.open("xl/workbook.xml") as f:
            tree = ET.parse(f)
    except (KeyError, ET.ParseError):
        return None

    ns_wb = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
             "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    root = tree.getroot()

    rid = None
    for sheet_el in root.findall(".//s:sheets/s:sheet", ns_wb):
        if sheet_el.get("name") == sheet_name:
            rid = sheet_el.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            break
    if not rid:
        return None

    try:
        with zf.open("xl/_rels/workbook.xml.rels") as f:
            rels_tree = ET.parse(f)
    except (KeyError, ET.ParseError):
        return None

    for rel in rels_tree.getroot():
        if rel.get("Id") == rid:
            target = rel.get("Target", "")
            if not target.startswith("/"):
                target = "xl/" + target
            else:
                target = target.lstrip("/")
            return target
    return None


# ═══════════════════════════════════════════════════════════════════════════
# unstructured
# ═══════════════════════════════════════════════════════════════════════════

def chunk_with_unstructured(xlsx_path: str, sheet_name: str) -> list[dict]:
    """Use unstructured.partition.xlsx to extract table elements."""
    try:
        from unstructured.partition.xlsx import partition_xlsx
    except ImportError:
        logger.warning("unstructured not installed — run: pip install 'unstructured[xlsx]'")
        return []

    try:
        elements = partition_xlsx(filename=xlsx_path)
    except Exception as e:
        logger.warning("unstructured failed on %s: %s", xlsx_path, e)
        return []

    chunks = []
    for el in elements:
        text = str(el).strip()
        if text:
            chunks.append({
                "text": text,
                "method": "unstructured",
                "element_type": type(el).__name__,
            })
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# LlamaSheets (LlamaParse cloud API)
# ═══════════════════════════════════════════════════════════════════════════

def chunk_with_llamasheets(xlsx_path: str, sheet_name: str) -> list[dict]:
    """Use LlamaParse/LlamaSheets API to extract structured table regions."""
    api_key = os.environ.get("LLAMA_CLOUD_API_KEY")
    if not api_key:
        logger.warning("LLAMA_CLOUD_API_KEY not set — skipping LlamaSheets")
        return []

    try:
        from llama_cloud import LlamaCloud
    except ImportError:
        logger.warning("llama-cloud not installed — run: pip install llama-cloud")
        return []

    try:
        client = LlamaCloud(api_key=api_key)
        file_obj = client.files.create(file=xlsx_path, purpose="parse")
        result = client.beta.sheets.parse(
            file_id=file_obj.id,
            config={"generate_additional_metadata": True},
        )
    except Exception as e:
        logger.warning("LlamaSheets API failed on %s: %s", xlsx_path, e)
        return []

    chunks = []
    for region in getattr(result, "regions", []):
        try:
            import pandas as pd
            import io
            parquet_bytes = region.parquet if hasattr(region, "parquet") else None
            if parquet_bytes:
                df = pd.read_parquet(io.BytesIO(parquet_bytes))
                for _, row in df.iterrows():
                    pairs = [f"{c}: {v}" for c, v in row.items() if pd.notna(v)]
                    if pairs:
                        chunks.append({
                            "text": " | ".join(pairs),
                            "method": "llamasheets",
                            "region_title": getattr(region, "title", ""),
                        })
            else:
                text = str(region)
                if text.strip():
                    chunks.append({
                        "text": text,
                        "method": "llamasheets",
                    })
        except Exception as e:
            text = str(region)
            if text.strip():
                chunks.append({"text": text, "method": "llamasheets"})
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# Calamari OCR (sheet → image → OCR)
# ═══════════════════════════════════════════════════════════════════════════

def chunk_with_calamari(xlsx_path: str, sheet_name: str) -> list[dict]:
    """Render spreadsheet to image, then OCR with Calamari."""
    try:
        from openpyxl import load_workbook
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as e:
        logger.warning("openpyxl or Pillow not installed: %s", e)
        return []

    try:
        wb = load_workbook(xlsx_path, data_only=True)
        if sheet_name not in wb.sheetnames:
            wb.close()
            return []
        ws = wb[sheet_name]
    except Exception as e:
        logger.warning("Failed to load workbook for Calamari: %s", e)
        return []

    rows_text = []
    for row in ws.iter_rows():
        line = "  ".join(
            str(c.value) if c.value is not None else "" for c in row
        ).strip()
        if line:
            rows_text.append(line)
    wb.close()

    cell_w, cell_h = 100, 22
    max_cols = ws.max_column or 1
    img_w = max_cols * cell_w
    img_h = len(rows_text) * cell_h + 10
    if img_h < 10:
        return []

    img = Image.new("RGB", (img_w, img_h), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 12)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for i, line in enumerate(rows_text):
        draw.text((5, i * cell_h + 2), line, fill="black", font=font)

    img_path = Path(xlsx_path).with_suffix(".calamari_render.png")
    img.save(str(img_path))

    try:
        from calamari_ocr.ocr import Predictor
        from calamari_ocr.ocr.predict.params import PredictorParams
        predictor = Predictor.from_checkpoint(params=PredictorParams())
        results = list(predictor.predict_raw([img_path]))
        chunks = []
        for r in results:
            text = r.outputs.best_prediction.sentence if hasattr(r, "outputs") else str(r)
            if text.strip():
                chunks.append({"text": text.strip(), "method": "calamari"})
        img_path.unlink(missing_ok=True)
        return chunks
    except ImportError:
        logger.warning("calamari-ocr not installed — run: pip install calamari-ocr")
        img_path.unlink(missing_ok=True)
        return []
    except Exception as e:
        logger.warning("Calamari OCR failed: %s", e)
        lines = rows_text
        img_path.unlink(missing_ok=True)
        return [{"text": l, "method": "calamari_fallback"} for l in lines if l.strip()]


# ═══════════════════════════════════════════════════════════════════════════
# STC — Structure-Aware Chunking for Tabular Data in RAG (arXiv:2605.00318)
#
# Deterministic Row-Tree key-value chunking. Each data row is encoded as a
# ``header: value`` block (so header->value context lives inside every chunk),
# and adjacent rows are greedily merged into one chunk up to a token budget.
# The published method assumes a FLAT, single-table layout with a known header
# row; ``chunk_with_stc`` reproduces that faithfully (first populated row =
# header, the whole sheet treated as one table). ``chunk_with_stc_docling``
# additionally scopes chunks to the same Docling table regions our pipeline
# uses — mirroring the pandas / pandas_docling pair — so the comparison can
# separate "STC as published" from "STC given our detection".
# ═══════════════════════════════════════════════════════════════════════════

# Approx words per chunk (proxy for STC's token budget); override via env.
STC_TOKEN_BUDGET = int(os.environ.get("STC_TOKEN_BUDGET", "200"))


def _region_rows(region_cells: list[dict]) -> dict[int, dict[int, str]]:
    rows: dict[int, dict[int, str]] = {}
    for c in region_cells:
        rows.setdefault(c["row"], {})[c["col"]] = c["value"]
    return rows


def _detect_header(rows: dict[int, dict[int, str]], all_cols: list[int]):
    """Return ``(header_row_id, {col: name})`` if the first row spans all cols."""
    sorted_ids = sorted(rows)
    if len(sorted_ids) >= 2:
        hv = rows[sorted_ids[0]]
        if all(hv.get(col) for col in all_cols):
            return sorted_ids[0], {col: hv[col] for col in all_cols}
    return None, {}


def _row_kv(rows: dict[int, dict[int, str]], row_id: int,
            all_cols: list[int], header: dict[int, str]) -> str:
    pairs = []
    for col in all_cols:
        val = rows[row_id].get(col)
        if val is None:
            continue
        key = header.get(col) if header else f"col_{col}"
        pairs.append(f"{key}: {val}")
    return " | ".join(pairs)


def _stc_pack(region_cells: list[dict], method: str, region_id: int,
              sheet_context: str) -> list[dict]:
    """Greedily merge per-row KV blocks into token-bounded chunks."""
    rows = _region_rows(region_cells)
    if not rows:
        return []
    all_cols = sorted({c["col"] for c in region_cells})
    header_id, header = _detect_header(rows, all_cols)
    data_ids = [r for r in sorted(rows) if r != header_id] if header else sorted(rows)

    chunks: list[dict] = []
    cur_lines: list[str] = []
    cur_words = 0
    cur_first: int | None = None

    def _flush():
        nonlocal cur_lines, cur_words, cur_first
        if not cur_lines:
            return
        body = " || ".join(cur_lines)
        text = f"{sheet_context} || {body}" if sheet_context else body
        chunks.append({
            "text": text, "method": method,
            "row": cur_first, "region_id": int(region_id),
        })
        cur_lines, cur_words, cur_first = [], 0, None

    for rid in data_ids:
        kv = _row_kv(rows, rid, all_cols, header)
        if not kv:
            continue
        w = len(kv.split())
        if cur_lines and cur_words + w > STC_TOKEN_BUDGET:
            _flush()
        if cur_first is None:
            cur_first = int(rid)
        cur_lines.append(kv)
        cur_words += w
    _flush()
    return chunks


def chunk_with_stc(xlsx_path: str, sheet_name: str) -> list[dict]:
    """STC as published: whole sheet = one flat table, first row = header."""
    cells = _load_populated_cells(xlsx_path, sheet_name)
    if not cells:
        return []
    return _stc_pack(cells, "stc", 1, "")


def chunk_with_stc_docling(xlsx_path: str, sheet_name: str) -> list[dict]:
    """STC given our Docling table regions (T0 context prepended to each chunk)."""
    cells = _load_populated_cells(xlsx_path, sheet_name)
    if not cells:
        return []
    try:
        region_by_coord = _synth_regions(cells)
    except Exception as e:
        logger.warning("STC region synth failed on %s/%s: %s", xlsx_path, sheet_name, e)
        return chunk_with_stc(xlsx_path, sheet_name)

    by_region: dict[int, list[dict]] = {}
    for c in cells:
        rid = region_by_coord.get((c["row"], c["col"]), 0)
        by_region.setdefault(rid, []).append(c)

    t0 = sorted(by_region.get(0, []), key=lambda c: (c["row"], c["col"]))
    sheet_context = " | ".join(c["value"] for c in t0 if c["value"])

    chunks: list[dict] = []
    for rid in sorted(by_region):
        if rid == 0:
            continue
        chunks.extend(_stc_pack(by_region[rid], "stc_docling", rid, sheet_context))
    return chunks


# ── STC with multi-row header recovery (PVLDB 2027 rule baseline, added 2026-12-20) ──
# Answers the reviewers' "simple header propagation" baseline: inside each Docling
# region, skip title rows and pandas-export artifacts ("Unnamed: 3"), take up to three
# text rows above the first data row as the header band, forward-fill the upper header
# rows to the right (spanning headers), and join each column's headers top-down into a
# path ("Year > Quarter"). Row packing and the word budget are STC's.

_ARTIFACT_RE = re.compile(r"^(Unnamed[:\s]*\d+|Column\s?\d+|Field\s?\d+)$", re.I)
_NUM_RE = re.compile(r"^[\s$€£(+-]*\d[\d,.\s]*%?\)?$")
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")
STC_MULTIROW_MAX_HEADER_ROWS = 3


def _mr_is_number(v: str) -> bool:
    return bool(_NUM_RE.match(v.strip())) if v else False


def _mr_clean(vals: dict[int, str]) -> dict[int, str]:
    return {c: v.strip() for c, v in vals.items() if v and v.strip() and not _ARTIFACT_RE.match(v.strip())}


def _mr_header_band(rows: dict[int, dict[int, str]], all_cols: list[int]):
    """Return (context_row_ids, header_row_ids) for one region.

    Rules, in order:
      1. Data starts at the first row holding a number that is not a year.
      2. The anchor header is the lowest text row above it filled in >= 50% of the
         region's columns (else the fullest text row with >= 2 cells, else none).
      3. Up to two contiguous text rows directly above the anchor join as upper
         levels, unless they are artifact-only, a lone title cell in the first
         column, or a two-cell "key: value" note in the first two columns.
      4. Every other text row above the data (titles, units, notes) is context.
    """
    ids = sorted(rows)
    first_col = all_cols[0] if all_cols else 0
    pre: list[int] = []
    for rid in ids:
        vals = [v for v in rows[rid].values() if v]
        if any(_mr_is_number(v) and not _YEAR_RE.match(v.strip()) for v in vals):
            break
        pre.append(rid)
    if len(pre) == len(ids):           # text-only region: STC's own first-row rule
        pre = ids[:1] if len(ids) >= 2 else []
    clean = {rid: _mr_clean(rows[rid]) for rid in pre}
    pre = [rid for rid in pre if clean[rid]]
    if not pre:
        return [], []
    n = max(len(all_cols), 1)
    anchors = [rid for rid in pre if len(clean[rid]) >= 0.5 * n]
    if anchors:
        anchor = anchors[-1]
    else:
        best = max(pre, key=lambda r: len(clean[r]))
        anchor = best if len(clean[best]) >= 2 else None
    if anchor is None:
        return pre, []
    header = [anchor]
    i = pre.index(anchor)
    while i > 0 and len(header) < STC_MULTIROW_MAX_HEADER_ROWS:
        up = pre[i - 1]
        if up != header[0] - 1 and up != header[0] - 2:
            break                      # not contiguous (allow one blank separator row)
        cv = clean[up]
        cols = sorted(cv)
        if len(cv) == 1 and cols[0] == first_col:
            break                      # lone title in the first column
        if len(cv) == 2 and cols == all_cols[:2]:
            break                      # "Last updated: 2014-01-30" style note
        header.insert(0, up)
        i -= 1
    # Only rows ABOVE the header band are context. Text rows below the anchor stay data
    # rows (e.g. records whose numeric cells are all empty).
    context = [rid for rid in pre if rid < header[0]]
    return context, header


def _mr_load_merges(xlsx_path: str, sheet_name: str) -> list[tuple[int, int, int, int]]:
    try:
        from openpyxl import load_workbook
        wb = load_workbook(xlsx_path, data_only=True, read_only=False)
        ws = wb[sheet_name]
        out = [(m.min_row, m.min_col, m.max_row, m.max_col) for m in ws.merged_cells.ranges]
        wb.close()
        return out
    except Exception:
        return []


def _mr_header_paths(rows, header_ids, all_cols, merges) -> dict[int, str]:
    """Join each column's header cells top-down; a merged header covers its whole span."""
    parts: dict[int, list[str]] = {col: [] for col in all_cols}
    for rid in header_ids:
        clean = _mr_clean(rows[rid])
        spans = {}
        for (r0, c0, r1, c1) in merges:
            if r0 <= rid <= r1 and c0 in clean:
                for cc in range(c0, c1 + 1):
                    spans[cc] = clean[c0]
        for col in all_cols:
            v = clean.get(col) or spans.get(col, "")
            if v and (not parts[col] or parts[col][-1] != v):
                parts[col].append(v)
    return {col: " > ".join(p) for col, p in parts.items() if p}


def _stc_multirow_pack(region_cells: list[dict], method: str, region_id: int,
                       sheet_context: str, merges=()) -> list[dict]:
    rows = _region_rows(region_cells)
    if not rows:
        return []
    all_cols = sorted({c["col"] for c in region_cells})
    titles, header_ids = _mr_header_band(rows, all_cols)
    header = _mr_header_paths(rows, header_ids, all_cols, merges)
    title_txt = " | ".join(
        v for rid in titles for _c, v in sorted(_mr_clean(rows[rid]).items())
    )
    context = " | ".join(x for x in (sheet_context, title_txt) if x)
    skip = set(titles) | set(header_ids)
    data_ids = [r for r in sorted(rows) if r not in skip]

    chunks: list[dict] = []
    cur_lines: list[str] = []
    cur_words = 0
    cur_first: int | None = None

    def _flush():
        nonlocal cur_lines, cur_words, cur_first
        if not cur_lines:
            return
        body = " || ".join(cur_lines)
        text = f"{context} || {body}" if context else body
        chunks.append({"text": text, "method": method, "row": cur_first, "region_id": int(region_id)})
        cur_lines, cur_words, cur_first = [], 0, None

    for rid in data_ids:
        pairs = []
        for col in all_cols:
            val = rows[rid].get(col)
            if val is None:
                continue
            pairs.append(f"{header.get(col, f'col_{col}')}: {val}")
        kv = " | ".join(pairs)
        if not kv:
            continue
        w = len(kv.split())
        if cur_lines and cur_words + w > STC_TOKEN_BUDGET:
            _flush()
        if cur_first is None:
            cur_first = int(rid)
        cur_lines.append(kv)
        cur_words += w
    _flush()
    return chunks


def chunk_with_stc_multirow(xlsx_path: str, sheet_name: str) -> list[dict]:
    """STC inside Docling regions, with multi-row header paths recovered by rules."""
    cells = _load_populated_cells(xlsx_path, sheet_name)
    if not cells:
        return []
    try:
        region_by_coord = _synth_regions(cells)
    except Exception as e:
        logger.warning("STC-multirow region synth failed on %s/%s: %s", xlsx_path, sheet_name, e)
        region_by_coord = {(c["row"], c["col"]): 1 for c in cells}

    by_region: dict[int, list[dict]] = {}
    for c in cells:
        by_region.setdefault(region_by_coord.get((c["row"], c["col"]), 0), []).append(c)
    t0 = sorted(by_region.get(0, []), key=lambda c: (c["row"], c["col"]))
    sheet_context = " | ".join(c["value"] for c in t0 if c["value"] and not _ARTIFACT_RE.match(c["value"]))
    merges = _mr_load_merges(xlsx_path, sheet_name)

    chunks: list[dict] = []
    for rid in sorted(by_region):
        if rid == 0:
            continue
        chunks.extend(_stc_multirow_pack(by_region[rid], "stc_multirow", rid, sheet_context, merges))
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# SheetCompressor — SpreadsheetLLM (Dong et al., EMNLP 2024, arXiv:2407.09025)
#
# Faithful-ish reimplementation of ALL THREE SheetCompressor modules, using the
# rich cell features the RAG-eval grids carry (values, merges, borders, fill,
# number-format) — read from the grid cache when available (exactly what the eval
# canonicalises for every method), else a values-only openpyxl fallback (modules
# 1 & 3 then degrade).
#   1. Structural-anchor extraction: anchor rows/cols = boundaries where the
#      value-presence / merge / border / fill pattern differs from the neighbour;
#      keep everything within k cells of an anchor (paper default k=4).
#   2. Inverted-index translation: value -> A1 address ranges (empties excluded).
#   3. Data-format-aware aggregation: runs of adjacent same-type cells (Year /
#      Integer / Float / Percentage / Scientific / Date / Time / Currency / Email)
#      collapse to a "<A1:A10> -> <Type>" region; the rest go through the index.
# Documented deviations (their code is unreleased): SpreadsheetLLM has no retrieval
# — its usage is whole-sheet-in-context QA (Chain of Spreadsheet). We emit ONE
# compressed chunk per sheet so it is comparable inside the RAG harness; the anchor
# heuristic is ours. Tune via SHEETCOMPRESSOR_ANCHOR_K (default 4).
# ═══════════════════════════════════════════════════════════════════════════

SHEETCOMPRESSOR_ANCHOR_K = int(os.environ.get("SHEETCOMPRESSOR_ANCHOR_K", "4"))


def _col_letter(col: int) -> str:
    s = ""
    while col > 0:
        col, r = divmod(col - 1, 26)
        s = chr(65 + r) + s
    return s


def _sc_cells(xlsx_path: str, sheet_name: str) -> tuple[list[dict], bool]:
    """Normalized 1-indexed cells with style features; rich=True if from grid cache.

    The grid JSON (data/rag_eval_cache/<sheet_id>.json) carries value, is_merged,
    has_border_*, bg_color and number_format — the exact signals modules 1 & 3 need.
    Falls back to openpyxl values only (no style) when the grid is unavailable.
    """
    try:
        import json as _json
        import config as _config

        stem = Path(xlsx_path).stem  # <drive_file_id>
        gp = _config.RAG_EVAL_CACHE_DIR / f"{stem}_{sheet_name}.json"
        if gp.exists():
            grid = _json.loads(gp.read_text(encoding="utf-8"))
            out: list[dict] = []
            for c in grid.get("cells", []):
                v = c.get("value")
                if v is None or v == "":
                    continue
                out.append({
                    "row": int(c["row"]) + 1, "col": int(c["col"]) + 1, "value": str(v),
                    "merged": bool(c.get("is_merged") or c.get("is_merge_origin")),
                    "border": any(c.get(f"has_border_{s}") for s in ("top", "left", "bottom", "right")),
                    "fill": c.get("bg_color"),
                    "nfs": c.get("number_format"),
                })
            if out:
                return out, True
    except Exception as e:
        logger.warning("SheetCompressor grid load failed (%s); values-only fallback", e)

    out = [{"row": c["row"], "col": c["col"], "value": c["value"],
            "merged": False, "border": False, "fill": None, "nfs": None}
           for c in _load_populated_cells(xlsx_path, sheet_name)]
    return out, False


def _sc_anchor_keep(cells: list[dict]) -> tuple[set[int], set[int]]:
    """Module 1: keep rows/cols within k of a boundary where value/merge/border/fill changes."""
    rows = sorted({c["row"] for c in cells})
    cols = sorted({c["col"] for c in cells})
    by_row: dict[int, dict[int, dict]] = {}
    by_col: dict[int, dict[int, dict]] = {}
    for c in cells:
        by_row.setdefault(c["row"], {})[c["col"]] = c
        by_col.setdefault(c["col"], {})[c["row"]] = c

    def _sig_row(r: int) -> frozenset:
        return frozenset((col, cell["merged"], cell["border"], cell["fill"])
                         for col, cell in by_row.get(r, {}).items())

    def _sig_col(cc: int) -> frozenset:
        return frozenset((r, cell["merged"], cell["border"], cell["fill"])
                         for r, cell in by_col.get(cc, {}).items())

    def _anchors(ordered: list[int], sig) -> set[int]:
        a: set[int] = set()
        prev = None
        for i, v in enumerate(ordered):
            s = sig(v)
            if prev is None or s != prev or i == 0 or i == len(ordered) - 1:
                a.add(v)
            prev = s
        return a

    def _expand(anchors: set[int], ordered: list[int]) -> set[int]:
        idx = {v: i for i, v in enumerate(ordered)}
        keep: set[int] = set()
        for x in anchors:
            i = idx[x]
            for j in range(max(0, i - SHEETCOMPRESSOR_ANCHOR_K),
                           min(len(ordered), i + SHEETCOMPRESSOR_ANCHOR_K + 1)):
                keep.add(ordered[j])
        return keep

    return (_expand(_anchors(rows, _sig_row), rows),
            _expand(_anchors(cols, _sig_col), cols))


_SC_INT = re.compile(r"-?\d+")
_SC_FLOAT = re.compile(r"-?\d+\.\d+")
_SC_PCT = re.compile(r"-?\d+(?:\.\d+)?\s*%")
_SC_YEAR = re.compile(r"(?:19|20)\d{2}")
_SC_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_SC_DATE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")
_SC_TIME = re.compile(r"\d{1,2}:\d{2}(?::\d{2})?")


def _sc_type(value: str, nfs: str | None) -> str | None:
    """Module 3: infer a data-format category, or None for free text."""
    if nfs:
        f = nfs.lower()
        if any(t in f for t in ("yy", "dd", "mmm")):
            return "Date"
        if "h" in f and ":" in f:
            return "Time"
        if "%" in f:
            return "Percentage"
        if any(s in f for s in ("$", "€", "zł", "usd", "eur")):
            return "Currency"
        if "e+" in f or "e-" in f:
            return "Scientific"
        if "0" in f or "#" in f:
            return "Float" if "." in f else "Integer"
    v = value.strip()
    if not v:
        return None
    if _SC_PCT.fullmatch(v):
        return "Percentage"
    if _SC_EMAIL.fullmatch(v):
        return "Email"
    if _SC_YEAR.fullmatch(v):
        return "Year"
    if _SC_FLOAT.fullmatch(v):
        return "Float"
    if _SC_INT.fullmatch(v):
        return "Integer"
    if _SC_TIME.fullmatch(v):
        return "Time"
    if _SC_DATE.fullmatch(v):
        return "Date"
    return None


def _sheetcompressor_encode(cells: list[dict]) -> str:
    keep_rows, keep_cols = _sc_anchor_keep(cells)
    kept = [c for c in cells if c["row"] in keep_rows and c["col"] in keep_cols] or cells

    # Module 3: aggregate vertical runs (>=2) of same-type cells per column.
    by_col: dict[int, dict[int, dict]] = {}
    for c in kept:
        by_col.setdefault(c["col"], {})[c["row"]] = c
    aggregated: set[tuple[int, int]] = set()
    region_lines: list[str] = []
    for col in sorted(by_col):
        rmap = by_col[col]
        rws = sorted(rmap)
        i = 0
        while i < len(rws):
            t = _sc_type(rmap[rws[i]]["value"], rmap[rws[i]].get("nfs"))
            if t is None:
                i += 1
                continue
            j = i
            while (j + 1 < len(rws) and rws[j + 1] == rws[j] + 1
                   and _sc_type(rmap[rws[j + 1]]["value"], rmap[rws[j + 1]].get("nfs")) == t):
                j += 1
            if j > i:
                region_lines.append(
                    f"{_col_letter(col)}{rws[i]}:{_col_letter(col)}{rws[j]} -> {t}"
                )
                for k in range(i, j + 1):
                    aggregated.add((rws[k], col))
            i = j + 1

    # Module 2: inverted index over the remaining (non-aggregated) cells.
    from collections import defaultdict
    addr_by_val: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for c in kept:
        if (c["row"], c["col"]) in aggregated:
            continue
        addr_by_val[c["value"]].append((c["row"], c["col"]))

    index_lines: list[str] = []
    for val, addrs in addr_by_val.items():
        addrs.sort(key=lambda rc: (rc[1], rc[0]))  # column, then row
        ranges: list[str] = []
        i = 0
        while i < len(addrs):
            r0, col = addrs[i]
            r1 = r0
            j = i + 1
            while j < len(addrs) and addrs[j][1] == col and addrs[j][0] == r1 + 1:
                r1 = addrs[j][0]
                j += 1
            ranges.append(
                f"{_col_letter(col)}{r0}" if r1 == r0
                else f"{_col_letter(col)}{r0}:{_col_letter(col)}{r1}"
            )
            i = j
        index_lines.append(f"{val}\t{','.join(ranges)}")

    return "\n".join(index_lines + region_lines)


def chunk_with_sheetcompressor(xlsx_path: str, sheet_name: str) -> list[dict]:
    """One SheetCompressor-serialized chunk per sheet (3 modules; rich features from grid cache)."""
    cells, _rich = _sc_cells(xlsx_path, sheet_name)
    if not cells:
        return []
    text = _sheetcompressor_encode(cells)
    if not text.strip():
        return []
    return [{"text": text, "method": "sheetcompressor", "row": None}]


# ═══════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════

ADAPTERS: dict[str, ChunkFn] = {
    "pandas": chunk_with_pandas,
    "pandas_docling": chunk_with_pandas_docling,
    "beautifulsoup": chunk_with_beautifulsoup,
    "lxml": chunk_with_lxml,
    "unstructured": chunk_with_unstructured,
    "llamasheets": chunk_with_llamasheets,
    "calamari": chunk_with_calamari,
    # New literature baselines (Exp 1 & 2):
    "stc": chunk_with_stc,
    "stc_docling": chunk_with_stc_docling,
    "sheetcompressor": chunk_with_sheetcompressor,
    # PVLDB 2027 rule baseline (header recovery without a trained model):
    "stc_multirow": chunk_with_stc_multirow,
}
