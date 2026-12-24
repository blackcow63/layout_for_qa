"""Whole-sheet inputs for the reader check.

text : SpreadsheetLLM 'vanilla' encoding, one line per row, "A1,value|B1,value", empty cells dropped.
image: the sheet drawn as a grid (Excel row numbers + column letters, bold/italic, fills, indent,
       merges), split into tiles of TILE_R x TILE_C cells, at most MAX_TILES tiles per sheet.
"""
import html
import json
import os

ROOT = os.path.join(os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))), "data", "benchmark_all")
CACHE = os.path.join(ROOT, "rag_eval_cache")
TILE_R, TILE_C, MAX_TILES = 60, 20, 16


def col_letter(c):
    s, c = "", c + 1
    while c:
        c, r = divmod(c - 1, 26)
        s = chr(65 + r) + s
    return s


_G = {}


def load(sid):
    if sid not in _G:
        _G[sid] = json.load(open(os.path.join(CACHE, sid + ".json"), encoding="utf-8"))
    return _G[sid]


def to_text(sid):
    rows = {}
    for c in load(sid)["cells"]:
        v = str(c.get("value", "")).strip()
        if v:
            rows.setdefault(c["row"], []).append((c["col"], v.replace("\n", " ")))
    return "\n".join("|".join(f"{col_letter(cc)}{r + 1},{v}" for cc, v in sorted(rows[r])) for r in sorted(rows))


def extent(sid):
    """Rows/cols that actually hold content (trailing empty rows/cols are not drawn)."""
    cs = [c for c in load(sid)["cells"] if str(c.get("value", "")).strip()]
    if not cs:
        return 1, 1
    return max(c["row"] for c in cs) + 1, max(c["col"] for c in cs) + 1


def tiles(sid):
    nr, nc = extent(sid)
    out = [(r0, min(r0 + TILE_R, nr), c0, min(c0 + TILE_C, nc))
           for r0 in range(0, nr, TILE_R) for c0 in range(0, nc, TILE_C)]
    return out[:MAX_TILES], len(out)


def tile_html(sid, r0, r1, c0, c1):
    g = load(sid)
    cells = {(c["row"], c["col"]): c for c in g["cells"]}
    covered = set()
    for c in g["cells"]:
        if c.get("is_merge_origin") and r0 <= c["row"] < r1 and c0 <= c["col"] < c1:
            for dr in range(c.get("rowspan", 1)):
                for dc in range(c.get("colspan", 1)):
                    if dr or dc:
                        covered.add((c["row"] + dr, c["col"] + dc))
    h = ["<html><head><meta charset='utf-8'><style>",
         "body{margin:0;font:13px Calibri,Arial,sans-serif;background:#fff;color:#000}",
         "table{border-collapse:collapse}",
         "td,th{border:1px solid #d0d0d0;padding:1px 4px;white-space:nowrap;max-width:280px;overflow:hidden}",
         "th{background:#ececec;color:#444;font-weight:normal;text-align:center}",
         "</style></head><body><table><tr><th></th>"]
    h += [f"<th>{col_letter(j)}</th>" for j in range(c0, c1)]
    h.append("</tr>")
    for i in range(r0, r1):
        h.append(f"<tr><th>{i + 1}</th>")
        for j in range(c0, c1):
            if (i, j) in covered:
                continue
            c = cells.get((i, j), {})
            st = []
            if c.get("is_bold"):
                st.append("font-weight:bold")
            if c.get("is_italic"):
                st.append("font-style:italic")
            bg = str(c.get("bg_color") or "").strip()
            if bg and bg.lower().lstrip("#")[-6:] not in ("ffffff", "none", ""):
                st.append(f"background:#{bg.lstrip('#')[-6:]}")
            if c.get("indent"):
                st.append(f"padding-left:{4 + 10 * int(c['indent'])}px")
            if c.get("h_align") in ("center", "right", "left"):
                st.append(f"text-align:{c['h_align']}")
            span = ""
            if c.get("is_merge_origin") and c.get("rowspan", 1) * c.get("colspan", 1) > 1:
                span = f" rowspan={min(c.get('rowspan', 1), r1 - i)} colspan={min(c.get('colspan', 1), c1 - j)}"
            h.append(f"<td{span} style='{';'.join(st)}'>{html.escape(str(c.get('value', '')))}</td>")
        h.append("</tr>")
    h.append("</table></body></html>")
    return "".join(h)


def render_all(sids, out_dir):
    """Draw every tile of every sheet once; returns {sid: {"files": [...], "tiles": [...], "n_total": n}}."""
    from playwright.sync_api import sync_playwright
    os.makedirs(out_dir, exist_ok=True)
    meta = {}
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        pg = b.new_page(viewport={"width": 600, "height": 400}, device_scale_factor=2)
        for sid in sids:
            ts, n_total = tiles(sid)
            files = []
            for k, (r0, r1, c0, c1) in enumerate(ts):
                f = os.path.join(out_dir, f"{sid.replace(' ', '_')}__{k:02d}.png")
                if not os.path.exists(f):
                    pg.set_content(tile_html(sid, r0, r1, c0, c1))
                    pg.screenshot(path=f, full_page=True)
                files.append(f)
            meta[sid] = {"files": files, "tiles": ts, "n_total": n_total}
        b.close()
    return meta


def cells_rendered(tiles_, source_cells):
    return all(any(r0 <= s["row"] < r1 and c0 <= s["col"] < c1 for r0, r1, c0, c1 in tiles_) for s in source_cells)
