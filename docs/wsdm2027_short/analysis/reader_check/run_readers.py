"""Reader check: can a model that reads a WHOLE sheet (as text or as an image) replace chunk reading?

Conditions (each over the 480 benchmark questions):
  A_text / A_image : the answer sheet is given (reader ceiling, no search).
  B_<m>_text / ... : end-to-end; the sheet of the top-1 chunk retrieved by method <m> in the paper's
                     run (382-sheet corpus, unchanged) is given. Needs sheet_map_<m>.json (build_sheet_map.py).

Models: flash = gemini-2.5-flash (the paper's generator, Vertex), pro = gemini-2.5-pro (Vertex),
        qwen = qwen/qwen3.5-397b-a17b (open weights, OpenRouter).

Usage: py -3 run_readers.py --cond A_text --model flash [--limit 10] [--workers 16]
Output (resumable JSONL): data/benchmark_all/_reader_check/<cond>__<model>.jsonl
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import envsetup  # noqa: E402
import sheetio  # noqa: E402

envsetup.setup()
ROOT = sheetio.ROOT
OUT = os.path.join(ROOT, "_reader_check")
PNG = os.path.join(OUT, "png")
DS = json.load(open(os.path.join(ROOT, "_humaneval_fullcorpus", "rag_eval_dataset.json"), encoding="utf-8"))
Q = {q["id"]: q for q in DS["queries"]}

MODELS = {"flash": ("vertex", "gemini-2.5-flash"), "pro": ("vertex", "gemini-2.5-pro"),
          "qwen": ("openrouter", "qwen/qwen3.5-397b-a17b")}

# Same wording as eval_rag._ANSWER_GEN_PROMPT, with "excerpts" -> "spreadsheet".
HEAD = ("You are answering questions about data in spreadsheets.\n"
        "Given the following spreadsheet, answer the question.\n"
        "Include the specific values and numbers from the data that support your answer.\n"
        "If you cannot find the answer in the provided spreadsheet, say \"NOT FOUND\".\n\n")
TEXT_P = HEAD + "Spreadsheet (one line per row; each cell is written as address,value):\n{sheet}\n\nQuestion: {question}\n\nAnswer:"
IMG_P = (HEAD + "The spreadsheet is shown in the {n} image(s) above. Each image is one part of the sheet; "
         "row numbers and column letters are those of the sheet.{trunc}\n\nQuestion: {question}\n\nAnswer:")

_vx = None
_lock = threading.Lock()


def vertex():
    global _vx
    with _lock:
        if _vx is None:
            from google import genai
            from google.genai.types import HttpOptions
            _vx = genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location="global",
                               http_options=HttpOptions(timeout=300_000))
    return _vx


def call(model_key, text, images):
    kind, mid = MODELS[model_key]
    t0 = time.time()
    if kind == "vertex":
        from google.genai.types import GenerateContentConfig, Part, ThinkingConfig
        budget = 0 if model_key == "flash" else 1024          # 2.5-pro cannot switch thinking off
        cfg = GenerateContentConfig(max_output_tokens=1024 + budget, temperature=0,
                                    thinking_config=ThinkingConfig(thinking_budget=budget))
        parts = [Part.from_bytes(data=open(f, "rb").read(), mime_type="image/png") for f in images] + [text]
        r = vertex().models.generate_content(model=mid, contents=parts, config=cfg)
        u = r.usage_metadata
        return (r.text or "").strip(), u.prompt_token_count, u.candidates_token_count, time.time() - t0
    import requests
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(f, "rb").read()).decode()}}
               for f in images] + [{"type": "text", "text": text}]
    body = {"model": mid, "messages": [{"role": "user", "content": content}], "temperature": 0,
            "max_tokens": 1024, "reasoning": {"enabled": False}, "provider": {"sort": "throughput"}}
    r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=300,
                      headers={"Authorization": "Bearer " + os.environ["OPEN_JUDGE_API_KEY"]}, json=body)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    j = r.json()
    if "choices" not in j:
        raise RuntimeError(str(j)[:300])
    u = j.get("usage", {})
    return (j["choices"][0]["message"].get("content") or "").strip(), u.get("prompt_tokens"), u.get("completion_tokens"), time.time() - t0


# C_<m>: the paper's own top-5 chunks of method <m> (saved run details), with eval_rag's generation prompt
# verbatim -> separates "stronger reader" from "whole sheet instead of chunks".
GEN_P = """You are answering questions about data in spreadsheets.
Given the following spreadsheet excerpts, answer the question.
Include the specific values and numbers from the data that support your answer.
If you cannot find the answer in the provided excerpts, say "NOT FOUND".

Spreadsheet excerpts:
{chunks}

Question: {question}

Answer:"""
DETAIL_KEY = {"gat": "graph_row_compact_gat_docling", "stc": "stc"}
_chunks = {}


def chunks_for(m, qid):
    if m not in _chunks:
        import ast
        for d in ("_humaneval", "_humaneval_fullcorpus"):
            for k, rs in json.load(open(os.path.join(ROOT, d, "rag_eval_details.json"), encoding="utf-8")).items():
                if k.split("/")[0] == DETAIL_KEY[m]:
                    _chunks[m] = {}
                    for r in rs:
                        c = r.get("retrieved_chunks") or []
                        c = ast.literal_eval(c) if isinstance(c, str) else c
                        _chunks[m][r["query_id"]] = ([x["text"] for x in c[:5]], r.get("generated_answer"))
    return _chunks[m][qid]


def sheet_for(cond, qid):
    if cond.startswith("C_"):
        return "chunks"
    if cond.startswith("A_"):
        return Q[qid]["sheet_id"]
    m = cond.split("_")[1]
    return json.load(open(os.path.join(OUT, f"sheet_map_{m}.json"), encoding="utf-8"))[qid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.cond}__{a.model}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error"):
                done.add(r["qid"])
    qids = sorted(Q)[: a.limit] if a.limit else sorted(Q)
    todo = [q for q in qids if q not in done]
    image = a.cond.endswith("_image")
    meta = {}
    if image:
        sids = sorted({sheet_for(a.cond, q) for q in todo} - {None})
        meta = sheetio.render_all(sids, PNG)
    print(f"{a.cond} {a.model}: {len(todo)} to do ({len(done)} done)", flush=True)
    wlock = threading.Lock()

    def one(qid):
        q = Q[qid]
        sid = sheet_for(a.cond, qid)
        rec = {"qid": qid, "cond": a.cond, "model": MODELS[a.model][1], "sheet_id": sid,
               "right_sheet": sid == q["sheet_id"]}
        if sid is None:
            rec.update(answer="NOT FOUND", note="no sheet")
        else:
            if a.cond.startswith("C_"):
                texts, paper_answer = chunks_for(a.cond.split("_")[1], qid)
                text, imgs = GEN_P.format(chunks="\n---\n".join(texts), question=q["question"]), []
                rec.update(sheet_id=None, right_sheet=None, paper_answer=paper_answer)
            elif image:
                m = meta[sid]
                trunc = "" if len(m["tiles"]) == m["n_total"] else \
                    f" Only the first {len(m['tiles'])} of {m['n_total']} parts of this large sheet are shown."
                text, imgs = IMG_P.format(n=len(m["files"]), trunc=trunc, question=q["question"]), m["files"]
                rec.update(n_tiles=len(m["files"]), n_tiles_total=m["n_total"],
                           answer_drawn=sid == q["sheet_id"] and sheetio.cells_rendered(m["tiles"], q["source_cells"]))
            else:
                text, imgs = TEXT_P.format(sheet=sheetio.to_text(sid), question=q["question"]), []
            for att in range(4):
                try:
                    ans, tin, tout, dt = call(a.model, text, imgs)
                    rec.update(answer=ans, in_tokens=tin, out_tokens=tout, seconds=round(dt, 1), error=None)
                    break
                except Exception as e:  # noqa: BLE001
                    rec["error"] = str(e)[:400]
                    if "context" in str(e).lower() or "too long" in str(e).lower() or "exceeds" in str(e).lower():
                        break
                    time.sleep(5 * (att + 1))
        with wlock:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    n = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for rec in ex.map(one, todo):
            n += 1
            if n % 40 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  last: {rec['qid']} err={bool(rec.get('error'))}", flush=True)


if __name__ == "__main__":
    main()
