"""Score reader-check answers with the paper's five-model open LLM panel (eval_rag._judge_answer,
same prompt and rubric as the 6,720 panel scores in the paper).

Usage: py -3 judge.py A_text__flash [A_image__flash ...]   (resumable)
Writes data/benchmark_all/_reader_check/<name>.judged.json  {qid: {"score": .., "per_model": {..}}}
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import envsetup  # noqa: E402

envsetup.setup()
ROOT = os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import threading  # noqa: E402

import requests  # noqa: E402
import rag_eval_storage  # noqa: E402

rag_eval_storage.drive_backend_enabled = lambda: False

# eval_rag._call_open uses requests.post(): a new session + TLS context per call, which burns CPU under
# 40 concurrent calls. Reuse one session per thread (same requests, same payload).
_tls = threading.local()


def _post(url, **kw):
    s = getattr(_tls, "s", None)
    if s is None:
        s = _tls.s = requests.Session()
    return s.post(url, **kw)


requests.post = _post
import eval_rag  # noqa: E402

OUT = os.path.join(ROOT, "data", "benchmark_all", "_reader_check")
Q = {q["id"]: q for q in json.load(open(os.path.join(ROOT, "data", "benchmark_all", "_humaneval_fullcorpus",
                                                     "rag_eval_dataset.json"), encoding="utf-8"))["queries"]}

for name in sys.argv[1:]:
    recs = {}
    for line in open(os.path.join(OUT, name + ".jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error") or r["qid"] not in recs:
            recs[r["qid"]] = r
    jp = os.path.join(OUT, name + ".judged.json")
    done = json.load(open(jp, encoding="utf-8")) if os.path.exists(jp) else {}
    todo = [q for q, r in recs.items() if q not in done and not r.get("error")]
    print(name, "to judge:", len(todo), "| errors (not judged):", sum(bool(r.get("error")) for r in recs.values()), flush=True)

    def one(qid):
        return qid, eval_rag._judge_answer(Q[qid]["expected_answer"], (recs[qid].get("answer") or "").strip())

    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (qid, v) in enumerate(ex.map(one, todo), 1):
            if len(v.get("per_model", {})) >= 3:      # keep only answers scored by >= 3 of the 5 judges
                done[qid] = v
            if i % 50 == 0 or i == len(todo):
                json.dump(done, open(jp, "w", encoding="utf-8"))
                print(f"  {i}/{len(todo)}", flush=True)
    json.dump(done, open(jp, "w", encoding="utf-8"))
