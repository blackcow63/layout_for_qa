"""Load excel_chunker/.env (tolerates 'KEY = value') and materialise the base64 service account as ADC,
the same way eval_rag._bootstrap_adc_from_base64 does. Never prints secret values."""
import atexit
import base64
import json
import os
import tempfile

ENV = os.path.join(os.environ.get("EXCEL_CHUNKER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))), ".env")


def setup():
    for line in open(ENV, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and not os.environ.get(k):
            os.environ[k] = v
    gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if not (gac and os.path.isfile(gac)) and os.environ.get("GCS_SERVICE_ACCOUNT_JSON_BASE64"):
        raw = base64.b64decode(os.environ["GCS_SERVICE_ACCOUNT_JSON_BASE64"])
        fd, path = tempfile.mkstemp(prefix="reader_check_sa_", suffix=".json")
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        atexit.register(lambda: os.path.exists(path) and os.remove(path))
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = path
        os.environ["GOOGLE_CLOUD_PROJECT"] = json.loads(raw)["project_id"]
