"""Proposed causes of the GAT "NOT FOUND" answers whose answer cell WAS retrieved (§6.6), for the author to approve.

Cases: GAT, generator replied NOT FOUND, answer cell present in the top 5 (cell provenance, strict), sheet under the
size limit (the 16 fallback sheets are a known cause already). For each case the chunk line that holds the answer
value is compared with the ANNOTATED headers of the answer cell:

  no column header     the value is written under "Col X" (the chunker found no column header for it)
  wrong column path    the written column path shares no content word with the annotated column headers,
                       or a path segment is a bare number that the annotated headers do not have
  row context missing  the column path is right, but a question word that the sheet holds (a country, a
                       brand, a section name) is missing from the answer line: the row lost its row header
  path right           column path right and every such question word is in the line, so the chunk was
                       readable and the generator still gave up

Automatic and coarse: the author checks every row of the CSV (column auto_category -> category).
  py -3 nf_categories.py  -> _openpanel/pvldb/nf_categories_gat.csv and nf_categories_gat.json
"""
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "provenance.py"), encoding="utf-8").read()
exec(src.split("\ndef main():")[0])

LIMIT = 3000
STOP = set("the of and in a an to for by on at is are was were what which how many much did does do from with as "
           "or per total all its it this that be value number year more less than there people any have has had "
           "whole".split())
words = lambda s: {w for w in re.findall(r"[a-z]{3,}", str(s).lower()) if w not in STOP}  # noqa: E731


def gold_headers(g, r, c):
    """Annotated column headers above (r, c) and row headers left of it, in the same table."""
    by = {(x["row"], x["col"]): x for x in g["cells"]}
    t = (by.get((r, c)) or {}).get("table")
    col = [str(by[(rr, c)]["value"]) for rr in range(r) if (rr, c) in by
           and str(by[(rr, c)].get("label", "")).startswith("col_header") and by[(rr, c)].get("table") == t]
    # merged column headers sit in the first column of their range: look left along header rows
    if not col:
        for rr in range(r):
            for cc in range(c, -1, -1):
                x = by.get((rr, cc))
                if x and str(x.get("label", "")).startswith("col_header") and x.get("table") == t:
                    col.append(str(x["value"]))
                    break
    row = [str(by[(r, cc)]["value"]) for cc in range(c) if (r, cc) in by
           and str(by[(r, cc)].get("label", "")).startswith("row_header")]
    return col, row


def line_with(v, labels, text):
    for ln in text.split("\n"):
        if value_in(v, ln, num_tokens(ln)) and (not labels or any(
                re.search(r"(?<!\w)" + re.escape(l) + r"(?!\w)", ln, re.I) for l in labels[:8])):
            return ln
    return None


def segment_path(v, ln):
    """The 'path: value' segment of a line that holds v -> path."""
    for seg in ln.split(" | "):
        if ":" in seg:
            path, val = seg.rsplit(":", 1)
            if value_in(v, val, num_tokens(val)):
                return path.strip()
    return None


sm = SheetMap("gat")
rows = []
for q in QIDS:
    if not notfound("GAT", q):
        continue
    sid = Q[q]["sheet_id"]
    g = grid(sid)
    if len(g["cells"]) > LIMIT:
        continue
    texts = [ch["text"] for ch in retrieved("GAT", q)[:5] if sid in sm.sheets(ch["text"])]
    cells = answer_cells(Q[q])
    if not cells or not covered(cells, texts, True):
        continue
    v, labels = cells[0]
    sc = (Q[q].get("source_cells") or [{}])[0]
    ln = next((x for x in (line_with(v, labels, t) for t in texts) if x), None)
    path = segment_path(v, ln) if ln else None
    gcol, grow = gold_headers(g, sc.get("row"), sc.get("col"))
    # question words that the sheet holds somewhere but the answer line does not: the line lost its row context
    sheet_words = words(" ".join(str(x.get("value") or "") for x in g["cells"]
                                 if x.get("label") not in ("header", "metadata", "comment")))
    missing = sorted((words(Q[q]["question"]) & sheet_words) - words(ln or "") - words(path or ""))
    if path is None:
        cat = "unclear"
    elif re.fullmatch(r"Col [A-Z]+", path):
        cat = "no column header"
    elif any(re.fullmatch(r"[\d.,%$ -]+", p.strip()) and p.strip() not in " ".join(gcol) for p in path.split(">")) \
            or (gcol and not (words(path) & words(" ".join(gcol)))):
        cat = "wrong column path"
    elif missing:
        cat = "row context missing"
    else:
        cat = "path right"
    rows.append(dict(query_id=q, sheet_id=sid, question=Q[q]["question"], expected=Q[q]["expected_answer"],
                     answer_cells=len(cells), written_path=path, gold_col_headers=" > ".join(gcol),
                     gold_row_headers=" > ".join(grow), chunk_line=(ln or "")[:400],
                     question_words_missing_in_line=" ".join(missing),
                     auto_category=cat, category=""))

out = os.path.join(PV, "nf_categories_gat.csv")
with open(out, "w", newline="", encoding="utf-8-sig") as f:  # BOM so that Excel reads UTF-8
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
cnt = {}
for r in rows:
    cnt[r["auto_category"]] = cnt.get(r["auto_category"], 0) + 1
json.dump(dict(n=len(rows), auto=cnt, note="automatic proposal, to be approved by the author"),
          open(os.path.join(PV, "nf_categories_gat.json"), "w"), indent=1)
print(len(rows), "cases ->", out)
print(cnt)
