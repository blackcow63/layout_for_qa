"""Cell-provenance retrieval metric and the symmetric decomposition of all 480 questions (WP3, R1 W2, finding 2).

The paper's recall@k counts a hit when the expected-answer STRING occurs in a retrieved chunk. That can fire on a
chunk from another sheet and misses re-formatted values. Here every saved top-k chunk is mapped back to its sheet
(exact text match against the per-sheet rebuild of build_chunk_maps.py, token-Jaccard fallback for GAT, whose
re-inference flips a few roles) and the answer cells are checked by value inside chunks of the ANSWER sheet only.

  answer cell covered (strict) = a top-k chunk from the answer sheet holds the cell's value (number-aware match,
                                 word-boundary text match) AND, when the cell's row has a text cell, one of the
                                 row's text values (the row label). Multi-cell answers need every cell covered.
  loose                         = value only (sensitivity check)

Decomposition at k=5: wrong sheet | right sheet, answer cell missing | answer cell present.

  py -3 provenance.py            -> prints report, writes _openpanel/pvldb/provenance.json
"""
import ast
import collections
import json
import os
import re

import numpy as np

ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
B = os.path.join(ROOT, "data", "benchmark_all")
PV = os.path.join(B, "_openpanel", "pvldb")
CM = os.path.join(PV, "chunkmaps")

METHODS = {  # name -> (details key, chunkmap name)
    "BeautifulSoup": ("beautifulsoup", "beautifulsoup"), "Unstructured": ("unstructured", "unstructured"),
    "SheetCompr+CoS": ("sheetcompressor_cos", "sheetcompressor"),
    "STC": ("stc", "stc"), "STC+Docling": ("stc_docling", "stc_docling"),
    "STC-multirow": ("stc_multirow", "stc_multirow"), "Rules roles": ("rules", "rules"),
    "GAT": ("graph_row_compact_gat_docling", "gat"), "Oracle": ("graph_row_gold", "oracle"),
}

D = collections.defaultdict(dict)
for d in ["_humaneval", "_humaneval_fullcorpus", "_humaneval_oracle"]:
    for k, rows in json.load(open(os.path.join(B, d, "rag_eval_details.json"), encoding="utf-8")).items():
        for r in rows:
            D[k.split("/")[0]][r["query_id"]] = r
for tag in ["rules", "stc_multirow"]:
    for k, rows in json.load(open(os.path.join(PV, tag + "_details.json"), encoding="utf-8")).items():
        for r in rows:
            D[k.split("/")[0]][r["query_id"]] = r
Q = {q["id"]: q for q in json.load(open(os.path.join(B, "_humaneval_fullcorpus", "rag_eval_dataset.json"),
                                       encoding="utf-8"))["queries"]}
QIDS = sorted(Q)


def grid(sid):
    for d in ("rag_eval_labeled", "rag_eval_cache"):
        p = os.path.join(B, d, sid + ".json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))


# ---------------------------------------------------------------- answer cells with their row labels
NUM = re.compile(r"[-+]?\(?[$€£]?\d[\d,]*\.?\d*\)?%?|[-+]?\.\d+%?")


def parse_num(s):
    s = str(s).strip()
    if not s or not re.search(r"\d", s):
        return None
    pct = s.endswith("%")
    neg = s.startswith("(") and s.endswith(")") or s.startswith("-")
    t = re.sub(r"[()$€£%,\s+-]", "", s)
    if not re.fullmatch(r"\d*\.?\d+(e\d+)?", t, re.I):
        return None
    try:
        x = float(t)
    except ValueError:
        return None
    dec = len(t.split(".")[1]) if "." in t else 0
    return (-x if neg else x), pct, dec


def answer_cells(q):
    g = grid(q["sheet_id"])
    by = {(c["row"], c["col"]): c for c in g["cells"]}
    out = []
    for sc in q.get("source_cells") or []:
        c = by.get((sc["row"], sc["col"]))
        v = str((c or {}).get("value") or "").strip()
        if not v:
            continue
        labels = [str(x["value"]).strip() for x in g["cells"]
                  if x["row"] == sc["row"] and x["col"] != sc["col"] and str(x.get("value") or "").strip()
                  and parse_num(x["value"]) is None and len(str(x["value"]).strip()) >= 2]
        out.append((v, labels))
    return out


def num_tokens(text):
    out = []
    for m in NUM.finditer(text):
        p = parse_num(m.group())
        if p:
            out.append(p)
    return out


def value_in(v, text, toks):
    p = parse_num(v)
    if p is None:
        return re.search(r"(?<!\w)" + re.escape(re.sub(r"\s+", " ", v)) + r"(?!\w)",
                         re.sub(r"\s+", " ", text), re.I) is not None
    x, pct, _ = p
    cands = {x, x / 100} if pct else {x}  # "64.2%" may be stored or shown as 0.642
    for t, tp, td in toks:
        tol = 0.5 * 10 ** (-td) + 1e-9
        for c in cands:
            if abs(t - c) <= tol and (td > 0 or abs(t - c) < 1e-9):
                # an integer token must equal exactly, a rounded token must be the value rounded
                return True
            if tp and abs(t / 100 - c) <= tol / 100:
                return True
    return False


def covered(cells, texts, strict):
    toks = [num_tokens(t) for t in texts]
    for v, labels in cells:
        ok = False
        for t, tk in zip(texts, toks):
            if value_in(v, t, tk) and (not strict or not labels
                                       or any(re.search(r"(?<!\w)" + re.escape(l) + r"(?!\w)", t, re.I)
                                              for l in labels[:8])):
                ok = True
                break
        if not ok:
            return False
    return True


# ---------------------------------------------------------------- chunk -> sheet
TOK = re.compile(r"[a-z0-9][a-z0-9.,%$-]*")


class SheetMap:
    def __init__(self, name):
        per_sheet = json.load(open(os.path.join(CM, name + ".json"), encoding="utf-8"))
        self.t2s = collections.defaultdict(set)
        for s, texts in per_sheet.items():
            for t in texts:
                self.t2s[t].add(s)
        self.fuzzy_ok = name == "gat"
        if self.fuzzy_ok:
            self.items = [(set(TOK.findall(t.lower())), s) for t, s in self.t2s.items()]
            self.inv = collections.defaultdict(list)
            for i, (ts, _) in enumerate(self.items):
                for tk in ts:
                    self.inv[tk].append(i)
        self.stats = collections.Counter()

    def sheets(self, text):
        s = self.t2s.get(text)
        if s:
            self.stats["exact"] += 1
            return s
        if self.fuzzy_ok:
            q = set(TOK.findall(text.lower()))
            cnt = collections.Counter()
            for tk in q:
                lst = self.inv.get(tk, [])
                if len(lst) <= 500:
                    cnt.update(lst)
            best, bj = None, 0.0
            for i, inter in cnt.most_common(200):
                ts, s = self.items[i]
                j = inter / (len(q) + len(ts) - inter)
                if j > bj:
                    best, bj = s, j
            if best and bj >= 0.5:
                self.stats["fuzzy"] += 1
                return best
        self.stats["unmatched"] += 1
        return set()


def retrieved(m, q):
    rc = D[METHODS[m][0]][q].get("retrieved_chunks") or []
    return ast.literal_eval(rc) if isinstance(rc, str) else rc


def paper_rank(m, q):
    try:
        return int(float(D[METHODS[m][0]][q].get("answer_hit_rank")))
    except (TypeError, ValueError):
        return 0


def notfound(m, q):
    a = str(D[METHODS[m][0]][q].get("generated_answer") or "").strip()
    return bool(re.match(r"^\W*not found", a, re.I)) or a == ""


def main():
    CELLS = {q: answer_cells(Q[q]) for q in QIDS}
    HAS = [q for q in QIDS if CELLS[q]]
    print(f"questions with answer cells that hold a value: {len(HAS)}/480")

    R = {"n_questions": len(HAS), "methods": {}, "discordant": {}}
    CAT = {}
    for m, (key, cm) in METHODS.items():
        if not os.path.exists(os.path.join(CM, cm + ".json")):
            print(f"{m}: chunk map {cm}.json missing, skipped")
            continue
        sm = SheetMap(cm)
        res = collections.Counter()
        cat = {}
        for q in HAS:
            sid = Q[q]["sheet_id"]
            rc = retrieved(m, q)
            on_sheet = [(i + 1, ch["text"]) for i, ch in enumerate(rc) if sid in sm.sheets(ch["text"])]
            for k in (1, 5, 10):
                texts = [t for r_, t in on_sheet if r_ <= k]
                res[f"sheet@{k}"] += bool(texts)
                res[f"cell_loose@{k}"] += bool(texts) and covered(CELLS[q], texts, strict=False)
                res[f"cell@{k}"] += bool(texts) and covered(CELLS[q], texts, strict=True)
                res[f"paper@{k}"] += 0 < paper_rank(m, q) <= k
            t5 = [t for r_, t in on_sheet if r_ <= 5]
            c = "wrong sheet" if not t5 else ("cell present" if covered(CELLS[q], t5, strict=True) else "cell missing")
            cat[q] = c
            res[c] += 1
            pr5 = 0 < paper_rank(m, q) <= 5
            res["paper hit, provenance miss"] += pr5 and c != "cell present"
            res["paper miss, provenance hit"] += (not pr5) and c == "cell present"
            res[f"answered|{c}"] += not notfound(m, q)
        n = len(HAS)
        row = {k: v / n for k, v in res.items() if "@" in k}
        row.update({k: v for k, v in res.items() if "@" not in k})
        row["match_stats"] = dict(sm.stats)
        R["methods"][m] = row
        CAT[m] = cat

    print(f"\n=== Retrieval with cell provenance (n={len(HAS)}) ===")
    print(f"{'method':14s} {'sheet@5':>7s} {'cell@1':>7s} {'cell@5':>7s} {'loose@5':>8s} {'paper@5':>8s} "
          f"{'wrong':>6s} {'missing':>8s} {'present':>8s} {'p+/v-':>6s} {'p-/v+':>6s}  match")
    for m, r in R["methods"].items():
        print(f"{m:14s} {r['sheet@5']:7.3f} {r['cell@1']:7.3f} {r['cell@5']:7.3f} {r['cell_loose@5']:8.3f} {r['paper@5']:8.3f} "
              f"{r.get('wrong sheet', 0):6d} {r.get('cell missing', 0):8d} {r.get('cell present', 0):8d} "
              f"{r['paper hit, provenance miss']:6d} {r['paper miss, provenance hit']:6d}  {r['match_stats']}")

    print("\n=== answer rate inside each retrieval outcome (k=5) ===")
    for m, r in R["methods"].items():
        parts = []
        for c in ("wrong sheet", "cell missing", "cell present"):
            n = r.get(c, 0)
            parts.append(f"{c}: {r.get('answered|' + c, 0)}/{n}")
        print(f"{m:14s} " + " | ".join(parts))

    print("\n=== discordant questions: A answers, B says NOT FOUND -> B's retrieval outcome ===")
    for a, b in [("GAT", "STC"), ("STC", "GAT"), ("STC-multirow", "STC"), ("STC", "STC-multirow"),
                 ("GAT", "STC-multirow"), ("STC-multirow", "GAT")]:
        if a not in CAT or b not in CAT:
            continue
        qs = [q for q in HAS if not notfound(a, q) and notfound(b, q)]
        c = collections.Counter(CAT[b][q] for q in qs)
        R["discordant"][f"{a} answers, {b} NOT FOUND"] = dict(n=len(qs), **c)
        print(f"{a} answers, {b} NOT FOUND: n={len(qs)}  {b}: {dict(c)}")

    R["per_question_k5"] = CAT
    json.dump(R, open(os.path.join(PV, "provenance.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
