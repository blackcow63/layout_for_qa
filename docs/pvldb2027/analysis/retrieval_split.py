"""Dense-only vs BM25-only vs hybrid RRF, scored with cell provenance (WP3, R4 lexical-bias question).

Re-runs RETRIEVAL ONLY (no generation, no judging) on the rebuilt per-sheet index of build_chunk_maps.py, with
eval_rag's own embedding (e5-base), FAISS, BM25 and RRF functions. The hybrid run is compared with the saved
top-5 of the paper's run as a reproduction check.

  py -3 -u retrieval_split.py stc stc_multirow gat rules oracle
Writes data/benchmark_all/_openpanel/pvldb/retrieval_split.json (merged across calls)
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402  (env, Drive off, dataset guard)
from common import eval_rag as E  # noqa: E402
import provenance as P  # noqa: E402

NAME = {"stc": "STC", "stc_docling": "STC+Docling", "stc_multirow": "STC-multirow", "rules": "Rules roles",
        "gat": "GAT", "oracle": "Oracle"}
EMB = os.path.join(C.OUT, "emb")
os.makedirs(EMB, exist_ok=True)
OUTF = os.path.join(C.OUT, "retrieval_split.json")
R = json.load(open(OUTF, encoding="utf-8")) if os.path.exists(OUTF) else {}
embed = E._load_embed_model()
QS = [P.Q[q] for q in P.QIDS]
CELLS = {q: P.answer_cells(P.Q[q]) for q in P.QIDS}
q_embs = E._embed_texts(embed, [q["question"] for q in QS])

for m in sys.argv[1:]:
    t0 = time.time()
    per_sheet = json.load(open(os.path.join(P.CM, m + ".json"), encoding="utf-8"))
    texts, sheets = [], []
    for sid in C.CORPUS:                      # corpus order, as in the run
        for t in per_sheet.get(sid, []):
            texts.append(t)
            sheets.append(sid)
    h = hashlib.md5("\n\x00".join(texts).encode("utf-8")).hexdigest()[:12]
    ep = os.path.join(EMB, f"{m}_{h}.npy")
    if os.path.exists(ep):
        embs = np.load(ep)
    else:
        embs = E._embed_texts(embed, texts)
        np.save(ep, embs)
    t_emb = time.time() - t0
    fa = E._build_faiss_index(embs)
    bm = E._build_bm25_index(texts)
    out = {"n_chunks": len(texts), "embed_seconds": round(t_emb)}
    saved_same = 0
    for mode in ("vector", "bm25", "hybrid_rrf"):
        res = {f"{x}@{k}": 0 for x in ("sheet", "cell", "paper") for k in (1, 5, 10)}
        for qi, q in enumerate(QS):
            if mode == "vector":
                idx = E._retrieve_vector(fa, q_embs[qi], k=10)
            elif mode == "bm25":
                idx = E._retrieve_bm25(bm, q["question"], k=10)
            else:
                idx = E._retrieve_hybrid_rrf(fa, q_embs[qi], bm, q["question"], k=10)
                saved = [c["text"] for c in P.retrieved(NAME[m], q["id"])[:5]]
                saved_same += [texts[i] for i in idx[:5]] == saved
            for k in (1, 5, 10):
                on = [texts[i] for i in idx[:k] if sheets[i] == q["sheet_id"]]
                res[f"sheet@{k}"] += bool(on)
                res[f"cell@{k}"] += bool(on) and P.covered(CELLS[q["id"]], on, strict=True)
                exp = q.get("expected_answer") or ""
                res[f"paper@{k}"] += any(exp and exp in texts[i] for i in idx[:k])
        out[mode] = {k: v / len(QS) for k, v in res.items()}
    out["hybrid_top5_identical_to_saved"] = saved_same / len(QS)
    out["seconds"] = round(time.time() - t0)
    R[NAME[m]] = out
    json.dump(R, open(OUTF, "w", encoding="utf-8"), indent=1)
    print(f"{NAME[m]:14s} chunks {len(texts)}  " + "  ".join(
        f"{mode}: cell@5 {out[mode]['cell@5']:.3f} sheet@5 {out[mode]['sheet@5']:.3f} paper@5 {out[mode]['paper@5']:.3f}"
        for mode in ("vector", "bm25", "hybrid_rrf")) + f"  | hybrid==saved {saved_same}/480, {out['seconds']}s", flush=True)
