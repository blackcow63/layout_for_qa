"""Central configuration. Google Drive / Sheets IDs from environment variables."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# transformers/sentence-transformers must not import the installed tensorflow:
# tensorflow-intel is pinned to numpy<2 and crashes under numpy 2.0.2. Torch only.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

# Windows consoles default to cp1250 here; pipeline log messages contain unicode
# (→, ✓, …) and a bare print() then raises UnicodeEncodeError and kills the run.
# Force utf-8 (replace on failure) so logging can never crash the pipeline.
import sys as _sys  # noqa: E402

for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Override for Vertex AI / gcsfuse: absolute path to a directory that mirrors repo ``data/``
# (labeled/, experiments/, splits/, …). When unset, use ./data under the repo.
_data_root = os.environ.get("EXCEL_CHUNKER_DATA_ROOT", "").strip()
DATA_DIR = Path(_data_root).expanduser().resolve() if _data_root else BASE_DIR / "data"
LABELED_DIR = DATA_DIR / "labeled"
QUEUE_FILE = DATA_DIR / "sheet_queue.json"
TEMP_DIR = DATA_DIR / "tmp"
CREDENTIALS_FILE = BASE_DIR / "credentials" / "service_account.json"
OAUTH_CLIENT_SECRETS = BASE_DIR / "credentials" / "client_secret.json"
OAUTH_TOKEN_FILE = BASE_DIR / "credentials" / "token.json"

GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

SERVICE_ACCOUNT_JSON_ENV = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")

# App password (simple gate to keep out strangers)
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
# Signed session tokens (HMAC). Optional; defaults to deriving key from APP_PASSWORD. Use on HF so login survives container restarts.
SESSION_SIGNING_SECRET = os.environ.get("SESSION_SIGNING_SECRET", "")

# Google Drive folder IDs
# Shared project root (sibling to ``data``, ``labels``, ``rag_eval``) — from prepare_data setup.
DRIVE_ROOT_FOLDER_ID = os.environ.get("DRIVE_ROOT_FOLDER_ID", "")
# If 1 (default): on startup, create/reuse data/labels/rag_eval under DRIVE_ROOT_FOLDER_ID via OAuth
# and fill missing DRIVE_* folder ids in the running process (Hugging Face: set root + OAuth only).
DRIVE_STARTUP_PROVISION = os.environ.get("DRIVE_STARTUP_PROVISION", "1")
DRIVE_UNLABELLED_FOLDER_ID = os.environ.get("DRIVE_UNLABELLED_FOLDER_ID", "")
DRIVE_LABELLED_FOLDER_ID = os.environ.get("DRIVE_LABELLED_FOLDER_ID", "")
DRIVE_ARCHIVED_FOLDER_ID = os.environ.get("DRIVE_ARCHIVED_FOLDER_ID", "")
DRIVE_LABELS_FOLDER_ID = os.environ.get("DRIVE_LABELS_FOLDER_ID", "")
DRIVE_DRAFTS_FOLDER_ID = os.environ.get("DRIVE_DRAFTS_FOLDER_ID", "")
# RAG eval only: Q&A JSON + per-sheet oracle structure labels (not training data).
# Option A: set the folder id explicitly.
DRIVE_RAG_EVAL_FOLDER_ID = os.environ.get("DRIVE_RAG_EVAL_FOLDER_ID", "")
# Option B: set a parent folder id — the app creates (or reuses) a subfolder named ``rag_eval``.
DRIVE_RAG_EVAL_PARENT_FOLDER_ID = os.environ.get("DRIVE_RAG_EVAL_PARENT_FOLDER_ID", "")

# Google Sheet for metadata tracking
METADATA_SHEET_ID = os.environ.get("METADATA_SHEET_ID", "")
METADATA_SHEET_NAME = os.environ.get("METADATA_SHEET_NAME", "metadata")

RAG_EVAL_DATASET = DATA_DIR / "rag_eval_dataset.json"
# If 1 (default): on startup, copy ``data/rag_eval_dataset.json`` from the image to Google Drive (full Q&A + source_cells).
# ``RAG_EVAL_BOOTSTRAP_TO_DRIVE`` is a deprecated alias (same meaning).
RAG_EVAL_SYNC_FROM_IMAGE = os.environ.get(
    "RAG_EVAL_SYNC_FROM_IMAGE",
    os.environ.get("RAG_EVAL_BOOTSTRAP_TO_DRIVE", "1"),
)
RAG_EVAL_CACHE_DIR = DATA_DIR / "rag_eval_cache"
# Human table-structure labels for RAG eval/oracle only — never used for GNN training.
RAG_EVAL_LABELED_DIR = DATA_DIR / "rag_eval_labeled"
# Per-method_base structure-vs-gold metrics (levels 1–4); separate from rag_eval_results.json.
RAG_EVAL_STRUCTURE_METRICS = DATA_DIR / "rag_eval_structure_metrics.json"
# Human ratings of RAG answers (same 1–5 rubric as LLM judge); keyed in-file by "method/strategy::query_id".
RAG_EVAL_HUMAN_JUDGMENTS = DATA_DIR / "rag_eval_human_judgments.json"

# RAG eval: never re-run (overwrite) frozen *chunking method bases* once a valid checkpoint exists,
# even when resume=False — keeps human-judge rows aligned with rag_eval_details.json.
# Keys look like ``pandas/hybrid_rrf``; only the part before ``/`` is matched.
_DEFAULT_RAG_EVAL_FROZEN_METHOD_BASES = frozenset(
    {
        "pandas",
        "pandas_docling",
        "beautifulsoup",
        "lxml",
        "unstructured",
        "naive",
        "single_cell",
        "llamasheets",
        "calamari",
        "stc",
        "stc_docling",
        "sheetcompressor",
    }
)


def rag_eval_frozen_method_bases() -> frozenset[str]:
    """Return chunking method name prefixes frozen against RAG re-evaluation.

    - Env unset: default naive / HTML / row baselines above.
    - ``RAG_EVAL_FROZEN_METHOD_BASES=`` empty, ``none``, ``off``, or ``0``: freeze nothing.
    - Otherwise: comma-separated names, e.g. ``pandas,beautifulsoup`` (case-insensitive).
    """
    raw = os.environ.get("RAG_EVAL_FROZEN_METHOD_BASES")
    if raw is None:
        return _DEFAULT_RAG_EVAL_FROZEN_METHOD_BASES
    s = raw.strip().lower()
    if s in ("", "none", "off", "0"):
        return frozenset()
    return frozenset(x.strip().lower() for x in raw.split(",") if x.strip())

MODELS_DIR = DATA_DIR / "models"
PREDICTIONS_DIR = DATA_DIR / "predictions"
SPLITS_DIR = DATA_DIR / "splits"
EXPERIMENTS_DIR = DATA_DIR / "experiments"

LABELED_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
RAG_EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAG_EVAL_LABELED_DIR.mkdir(parents=True, exist_ok=True)

# ── Vertex AI / GCS (defaults for dashboard; override via .env) ─────────────
GCP_PROJECT_ID = (os.environ.get("GCP_PROJECT_ID") or "example-project").strip()
# Artifact Registry hostname / local defaults (docker push). Match ``gcloud auth configure-docker``.
GCP_REGION = (os.environ.get("GCP_REGION") or "us-central1").strip()
# Vertex Custom Training region (CE zonal GPU table is separate — see vertex_launch docstring).
GCP_VERTEX_TRAINING_REGION = (
    os.environ.get("GCP_VERTEX_TRAINING_REGION") or "us-central1"
).strip()
GCP_GCS_DATA_URI = (os.environ.get("GCP_GCS_DATA_URI") or "gs://example-bucket/data").strip()
GCP_ARTIFACT_REGISTRY_REPO = (os.environ.get("GCP_ARTIFACT_REGISTRY_REPO") or "excel-chunker").strip()
GCP_TRAINING_IMAGE_NAME = (os.environ.get("GCP_TRAINING_IMAGE_NAME") or "excel-chunker-train").strip()
GCP_TRAINING_IMAGE_TAG = (os.environ.get("GCP_TRAINING_IMAGE_TAG") or "latest").strip()
GCP_TRAINING_IMAGE_URI = (os.environ.get("GCP_TRAINING_IMAGE_URI") or "").strip()

# Vertex Custom Training: H100 → a3-highgpu-*; T4/P100 → n1-* (see vertex_launch.py).
#
# A3 machine suffix **1g / 2g / 4g / 8g = number of H100 GPUs on the VM**, not “gigabytes”.
# Each ``NVIDIA_H100_80GB`` has **~80 GB VRAM**. Defaults below use a **full A3 node** (8× H100) for
# multi-GPU training and to align with running **many CustomJobs in parallel** (each job is still
# one worker pool; quota is per concurrent jobs × GPUs). Override with 1g + count 1 for cheaper tests.
#
# us-central1: 1/2/4/8 GPUs → a3-highgpu-1g…8g. europe-west1 H100 forces 8 GPUs (a3-highgpu-8g).
GCP_VERTEX_MACHINE_TYPE = (os.environ.get("GCP_VERTEX_MACHINE_TYPE") or "a3-highgpu-8g").strip()
GCP_VERTEX_ACCELERATOR_TYPE = (
    os.environ.get("GCP_VERTEX_ACCELERATOR_TYPE") or "NVIDIA_H100_80GB"
).strip()
GCP_VERTEX_ACCELERATOR_COUNT = max(
    1,
    int((os.environ.get("GCP_VERTEX_ACCELERATOR_COUNT") or "8").strip() or "8"),
)


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


# Text embeddings (E5, embed_text.py): if False, training only *verifies* ``*_embeddings.npz``
# (no SentenceTransformer work). Use after one-time ``python embed_text.py`` + GCS sync.
EXCEL_CHUNKER_EMBED_ON_TRAIN = _env_bool("EXCEL_CHUNKER_EMBED_ON_TRAIN", True)
# If True, missing/failed embeddings abort training instead of silently using zeros.
EXCEL_CHUNKER_STRICT_EMBEDDINGS = _env_bool("EXCEL_CHUNKER_STRICT_EMBEDDINGS", True)
# If True, ``train_compare._train_one`` runs validation every epoch (slower; full metrics in logs).
EXCEL_CHUNKER_VAL_EVERY_EPOCH = _env_bool("EXCEL_CHUNKER_VAL_EVERY_EPOCH", False)


def gcp_training_image_uri() -> str:
    """Full Artifact Registry Docker image URI for Vertex training workers."""
    if GCP_TRAINING_IMAGE_URI:
        return GCP_TRAINING_IMAGE_URI
    return (
        f"{GCP_REGION}-docker.pkg.dev/{GCP_PROJECT_ID}/"
        f"{GCP_ARTIFACT_REGISTRY_REPO}/{GCP_TRAINING_IMAGE_NAME}:{GCP_TRAINING_IMAGE_TAG}"
    )


def gcp_experiments_uri_for_progress() -> str:
    """GCS prefix for live progress in the dashboard (explicit env or ``.../data/experiments``)."""
    explicit = (os.environ.get("EXCEL_CHUNKER_GCS_EXPERIMENTS_URI") or "").strip()
    if explicit:
        return explicit
    if GCP_GCS_DATA_URI:
        return GCP_GCS_DATA_URI.rstrip("/") + "/experiments"
    return ""


def docker_build_from_dashboard_enabled() -> bool:
    """Allow POST /api/train/gcp-image-build only on trusted machines with Docker (local dev)."""
    v = (os.environ.get("ENABLE_DOCKER_BUILD_FROM_DASHBOARD") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def get_google_credentials():
    """Return service account credentials (works for Sheets; read-only Drive)."""
    from google.oauth2 import service_account

    if SERVICE_ACCOUNT_JSON_ENV:
        info = json.loads(SERVICE_ACCOUNT_JSON_ENV)
        return service_account.Credentials.from_service_account_info(
            info, scopes=GOOGLE_SCOPES
        )
    # Same base64 SA used for Vertex (GCS_SERVICE_ACCOUNT_JSON_BASE64) — reuse for Drive.
    _b64 = os.environ.get("GCS_SERVICE_ACCOUNT_JSON_BASE64", "").strip().strip('"').strip("'")
    if _b64:
        import base64 as _base64
        info = json.loads(_base64.b64decode(_b64))
        return service_account.Credentials.from_service_account_info(
            info, scopes=GOOGLE_SCOPES
        )
    if CREDENTIALS_FILE.exists():
        return service_account.Credentials.from_service_account_file(
            str(CREDENTIALS_FILE), scopes=GOOGLE_SCOPES
        )
    raise FileNotFoundError(
        "No Google credentials found. Place service_account.json in credentials/ "
        "or set GOOGLE_SERVICE_ACCOUNT_JSON env var."
    )


def get_oauth_credentials():
    """Return OAuth2 user credentials for Drive uploads.

    Service accounts can't create files on free Google accounts (no storage
    quota), so Drive write operations must use a real user's OAuth token.
    """
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request

    # Try cached token file
    if OAUTH_TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(OAUTH_TOKEN_FILE), GOOGLE_SCOPES)
        if creds and creds.valid:
            return creds
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            OAUTH_TOKEN_FILE.write_text(creds.to_json())
            return creds

    # Try refresh token from env (for hosted deployments)
    refresh_token = os.environ.get("GOOGLE_OAUTH_REFRESH_TOKEN")
    client_id = os.environ.get("GOOGLE_OAUTH_CLIENT_ID")
    client_secret = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET")
    if refresh_token and client_id and client_secret:
        creds = Credentials(
            token=None,
            refresh_token=refresh_token,
            client_id=client_id,
            client_secret=client_secret,
            token_uri="https://oauth2.googleapis.com/token",
            scopes=GOOGLE_SCOPES,
        )
        creds.refresh(Request())
        return creds

    # Interactive OAuth flow (local development)
    if OAUTH_CLIENT_SECRETS.exists():
        from google_auth_oauthlib.flow import InstalledAppFlow
        flow = InstalledAppFlow.from_client_secrets_file(
            str(OAUTH_CLIENT_SECRETS), GOOGLE_SCOPES
        )
        creds = flow.run_local_server(port=0)
        OAUTH_TOKEN_FILE.write_text(creds.to_json())
        return creds

    raise FileNotFoundError(
        "No OAuth credentials found. Place client_secret.json in credentials/"
    )
