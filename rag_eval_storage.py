"""RAG evaluation storage: Q&A dataset + per-sheet oracle structure labels.

Drive layout (OAuth required for writes):

  * **Explicit folder:** set ``DRIVE_RAG_EVAL_FOLDER_ID`` to the folder id.
  * **Auto folder (recommended with prepare_data setup):** set ``DRIVE_ROOT_FOLDER_ID`` to the
    same project root as ``data`` and ``labels``; the app creates (or reuses) ``rag_eval`` there.
  * **Other auto:** ``DRIVE_RAG_EVAL_PARENT_FOLDER_ID`` creates ``rag_eval`` under that parent.
    If only ``DRIVE_LABELS_FOLDER_ID`` is set, ``rag_eval`` is created next to ``labels``.

  * ``rag_eval_dataset.json`` — all Q&A with ``source_cells`` ``{row, col}`` on each query.
  * Subfolder ``labeled_structure/`` — one JSON per sheet (RAG-only structure labels).

Without a resolvable Drive folder, the same layout is used under ``data/``.

Workbook **metadata** (Google Sheet) is unchanged; rows keep ``status = rag_eval`` as today.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import config
import drive_client

logger = logging.getLogger(__name__)

_DATASET_FILENAME = "rag_eval_dataset.json"
_STRUCTURE_SUBFOLDER = "labeled_structure"

_structure_folder_id_cache: str | None = None

# None = not resolved yet in this process; "" = no Drive folder; non-empty = folder id
_resolved_rag_eval_root_id: str | None = None

_RAG_EVAL_DRIVE_SUBFOLDER_NAME = "rag_eval"


def _resolve_rag_eval_folder_id_auto() -> str | None:
    """Find or create ``rag_eval`` under project root, custom parent, or next to ``labels``."""
    parent = (getattr(config, "DRIVE_RAG_EVAL_PARENT_FOLDER_ID", None) or "").strip()
    if parent:
        try:
            return drive_client.ensure_subfolder(parent, _RAG_EVAL_DRIVE_SUBFOLDER_NAME)
        except Exception as e:
            logger.warning(
                "Could not create rag_eval under DRIVE_RAG_EVAL_PARENT_FOLDER_ID: %s", e
            )
            return None
    root = (getattr(config, "DRIVE_ROOT_FOLDER_ID", None) or "").strip()
    if root:
        try:
            return drive_client.ensure_subfolder(root, _RAG_EVAL_DRIVE_SUBFOLDER_NAME)
        except Exception as e:
            logger.warning(
                "Could not create rag_eval under DRIVE_ROOT_FOLDER_ID: %s", e
            )
            return None
    labels_id = (getattr(config, "DRIVE_LABELS_FOLDER_ID", None) or "").strip()
    if not labels_id:
        return None
    try:
        pars = drive_client.get_immediate_parent_ids(labels_id)
        if not pars:
            logger.warning(
                "DRIVE_LABELS_FOLDER_ID has no parent on Drive; set DRIVE_RAG_EVAL_FOLDER_ID "
                "or DRIVE_RAG_EVAL_PARENT_FOLDER_ID"
            )
            return None
        return drive_client.ensure_subfolder(pars[0], _RAG_EVAL_DRIVE_SUBFOLDER_NAME)
    except Exception as e:
        logger.warning("Auto rag_eval folder (sibling of labels) failed: %s", e)
        return None


def _drive_folder_id() -> str:
    """Effective RAG-eval root folder on Drive (explicit id, or auto-created ``rag_eval``)."""
    global _resolved_rag_eval_root_id
    explicit = (getattr(config, "DRIVE_RAG_EVAL_FOLDER_ID", None) or "").strip()
    if explicit:
        return explicit
    if _resolved_rag_eval_root_id is not None:
        return _resolved_rag_eval_root_id
    resolved = _resolve_rag_eval_folder_id_auto()
    _resolved_rag_eval_root_id = resolved if resolved is not None else ""
    return _resolved_rag_eval_root_id


def drive_backend_enabled() -> bool:
    return bool(_drive_folder_id())


def invalidate_drive_folder_cache() -> None:
    """Call after updating Drive folder ids on ``config`` at runtime (e.g. startup provisioning)."""
    global _structure_folder_id_cache, _resolved_rag_eval_root_id
    _structure_folder_id_cache = None
    _resolved_rag_eval_root_id = None


def _safe_structure_filename(sheet_id: str) -> str:
    return sheet_id.replace("/", "_").replace("\\", "_") + ".json"


def _mirror_dataset_local(ds: dict[str, Any]) -> None:
    config.RAG_EVAL_DATASET.parent.mkdir(parents=True, exist_ok=True)
    with open(config.RAG_EVAL_DATASET, "w", encoding="utf-8") as f:
        json.dump(ds, f, indent=2, ensure_ascii=False)


def ensure_default_rag_eval_dataset_if_missing() -> None:
    """Create empty ``rag_eval_dataset.json`` on Drive (and local), or upload local copy if Drive lacks it."""
    if not drive_backend_enabled():
        return
    root = _drive_folder_id()
    if not root:
        return
    try:
        if drive_client.find_file_id_by_exact_name(root, _DATASET_FILENAME):
            return
        if config.RAG_EVAL_DATASET.exists():
            with open(config.RAG_EVAL_DATASET, encoding="utf-8") as f:
                ds = json.load(f)
            if not isinstance(ds, dict):
                ds = {"queries": [], "held_out_sheets": []}
            ds.setdefault("queries", [])
            ds.setdefault("held_out_sheets", [])
            save_rag_eval_dataset(ds)
            logger.info("Uploaded local %s to Drive (was missing remotely)", _DATASET_FILENAME)
            return
        save_rag_eval_dataset({"queries": [], "held_out_sheets": []})
        logger.info("Seeded default %s on Drive and local", _DATASET_FILENAME)
    except Exception as e:
        logger.warning("Could not seed or sync RAG eval dataset: %s", e)


def sync_bundled_rag_eval_dataset_to_drive() -> None:
    """Copy bundled ``data/rag_eval_dataset.json`` to Google Drive (full queries + ``source_cells`` links).

    The Docker image must include that file: use ``data/*`` + ``!data/rag_eval_dataset.json`` in
    ``.dockerignore`` (do not exclude ``data/`` wholesale or ``*.json`` globally).
    """
    if (getattr(config, "RAG_EVAL_SYNC_FROM_IMAGE", "1") or "1").strip() == "0":
        return
    if not drive_backend_enabled():
        return
    p = config.RAG_EVAL_DATASET
    if not p.exists():
        logger.warning(
            "RAG eval sync skipped: %s not in container — check .dockerignore includes this file",
            p,
        )
        return
    try:
        with open(p, encoding="utf-8") as f:
            local = json.load(f)
    except Exception as e:
        logger.warning("Could not read bundled RAG dataset: %s", e)
        return
    if not isinstance(local, dict):
        return
    queries = local.get("queries") or []
    n_local = len(queries)
    if n_local == 0:
        return
    local.setdefault("held_out_sheets", [])
    if not _drive_folder_id():
        return
    try:
        save_rag_eval_dataset(local)
        logger.info(
            "Synced full RAG eval dataset from image to Google Drive (%d queries)",
            n_local,
        )
    except Exception as e:
        logger.warning("RAG eval dataset sync to Drive failed: %s", e)


def load_rag_eval_dataset() -> dict[str, Any]:
    """Load ``queries`` + ``held_out_sheets`` from Drive (if configured) or local JSON."""
    empty: dict[str, Any] = {"queries": [], "held_out_sheets": []}

    if drive_backend_enabled():
        root = _drive_folder_id()
        try:
            fid = drive_client.find_file_id_by_exact_name(root, _DATASET_FILENAME)
            if fid:
                tmp = str(config.TEMP_DIR / "_pull_rag_eval_dataset.json")
                drive_client.download_file(fid, tmp)
                with open(tmp, encoding="utf-8") as f:
                    ds = json.load(f)
                if not isinstance(ds, dict):
                    ds = empty
                ds.setdefault("queries", [])
                ds.setdefault("held_out_sheets", [])
                _mirror_dataset_local(ds)
                logger.info(
                    "Loaded RAG eval dataset from Drive (%d queries)",
                    len(ds.get("queries", [])),
                )
                return ds
            logger.warning(
                "No %s on Drive yet; using local mirror if present",
                _DATASET_FILENAME,
            )
        except Exception as e:
            logger.warning("Drive read RAG dataset failed (%s); trying local mirror", e)
        if config.RAG_EVAL_DATASET.exists():
            with open(config.RAG_EVAL_DATASET, encoding="utf-8") as f:
                ds = json.load(f)
            if isinstance(ds, dict):
                ds.setdefault("queries", [])
                ds.setdefault("held_out_sheets", [])
                return ds
        ensure_default_rag_eval_dataset_if_missing()
        if config.RAG_EVAL_DATASET.exists():
            with open(config.RAG_EVAL_DATASET, encoding="utf-8") as f:
                ds = json.load(f)
            if isinstance(ds, dict):
                ds.setdefault("queries", [])
                ds.setdefault("held_out_sheets", [])
                return ds
        return empty

    if config.RAG_EVAL_DATASET.exists():
        with open(config.RAG_EVAL_DATASET, encoding="utf-8") as f:
            ds = json.load(f)
        if isinstance(ds, dict):
            ds.setdefault("queries", [])
            ds.setdefault("held_out_sheets", [])
            return ds
    return empty


def save_rag_eval_dataset(ds: dict[str, Any]) -> None:
    """Persist dataset; mirror locally always, upload/replace on Drive when configured."""
    ds.setdefault("queries", [])
    ds.setdefault("held_out_sheets", [])
    _mirror_dataset_local(ds)
    if not drive_backend_enabled():
        return
    root = _drive_folder_id()
    raw = json.dumps(ds, indent=2, ensure_ascii=False).encode("utf-8")
    try:
        drive_client.upload_or_replace_bytes_in_folder(
            root, _DATASET_FILENAME, raw, "application/json"
        )
        logger.info("Saved RAG eval dataset to Drive")
    except Exception as e:
        logger.warning("Drive save RAG dataset failed (local mirror still written): %s", e)


def _labeled_structure_folder_id(allow_create: bool = True) -> str | None:
    """Resolve ``rag_eval/labeled_structure`` folder id. If ``allow_create`` is False, only find (SA read-only)."""
    global _structure_folder_id_cache
    if not drive_backend_enabled():
        return None
    if _structure_folder_id_cache:
        return _structure_folder_id_cache
    root = _drive_folder_id()
    if not root:
        return None
    try:
        fid = drive_client.find_folder_id_by_name(root, _STRUCTURE_SUBFOLDER)
        if fid:
            _structure_folder_id_cache = fid
            return fid
        if not allow_create:
            return None
        _structure_folder_id_cache = drive_client.ensure_subfolder(root, _STRUCTURE_SUBFOLDER)
        return _structure_folder_id_cache
    except Exception as e:
        logger.error("Could not resolve labeled_structure folder: %s", e)
        return None


def _structure_folder_id() -> str | None:
    """Backward-compatible alias: find or create ``labeled_structure`` (writes allowed)."""
    return _labeled_structure_folder_id(allow_create=True)


def has_rag_structure_label(sheet_id: str) -> bool:
    """Whether RAG structure JSON exists locally or on Drive."""
    if (config.RAG_EVAL_LABELED_DIR / f"{sheet_id}.json").exists():
        return True
    if not drive_backend_enabled():
        return False
    sid = _labeled_structure_folder_id(allow_create=False)
    if not sid:
        return False
    fn = _safe_structure_filename(sheet_id)
    try:
        return drive_client.find_file_id_by_exact_name(sid, fn) is not None
    except Exception:
        return False


def load_rag_structure_label(sheet_id: str) -> dict[str, Any] | None:
    """Load one sheet's RAG-only structure JSON (oracle labels). Prefer valid local file, then Drive."""
    fn = _safe_structure_filename(sheet_id)
    local = config.RAG_EVAL_LABELED_DIR / f"{sheet_id}.json"

    if local.exists():
        try:
            with open(local, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Local RAG structure JSON invalid %s: %s", sheet_id, e)

    if drive_backend_enabled():
        sid = _labeled_structure_folder_id(allow_create=False)
        if sid:
            try:
                fid = drive_client.find_file_id_by_exact_name(sid, fn)
                if fid:
                    tmp = str(config.TEMP_DIR / "_pull_rag_struct.json")
                    drive_client.download_file(fid, tmp)
                    with open(tmp, encoding="utf-8") as f:
                        data = json.load(f)
                    config.RAG_EVAL_LABELED_DIR.mkdir(parents=True, exist_ok=True)
                    with open(local, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2, ensure_ascii=False)
                    return data
            except Exception as e:
                logger.warning("Drive load RAG structure %s: %s", sheet_id, e)

    if local.exists():
        try:
            with open(local, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Could not read RAG structure JSON after Drive fallback %s: %s", sheet_id, e)
    return None


def save_rag_structure_label(sheet_id: str, labeled_data: dict[str, Any]) -> None:
    """Write RAG structure label JSON locally and upload to Drive when configured."""
    config.RAG_EVAL_LABELED_DIR.mkdir(parents=True, exist_ok=True)
    local = config.RAG_EVAL_LABELED_DIR / f"{sheet_id}.json"
    with open(local, "w", encoding="utf-8") as f:
        json.dump(labeled_data, f, indent=2, ensure_ascii=False)

    if not drive_backend_enabled():
        return
    struct_fid = _structure_folder_id()
    if not struct_fid:
        return
    fn = _safe_structure_filename(sheet_id)
    raw = json.dumps(labeled_data, indent=2, ensure_ascii=False).encode("utf-8")
    try:
        drive_client.upload_or_replace_bytes_in_folder(
            struct_fid, fn, raw, "application/json"
        )
    except Exception as e:
        logger.warning("Drive save RAG structure failed (local saved): %s", e)


def load_rag_eval_grid_for_sheet(sheet_id: str) -> dict[str, Any] | None:
    """Grid JSON for RAG eval: human RAG structure labels, else raw cache parse."""
    d = load_rag_structure_label(sheet_id)
    if d:
        return d
    cache_fp = config.RAG_EVAL_CACHE_DIR / f"{sheet_id}.json"
    if cache_fp.exists():
        with open(cache_fp, encoding="utf-8") as f:
            return json.load(f)
    return None


def prefetch_rag_eval_from_drive(sheet_ids: list[str] | None = None) -> dict[str, Any]:
    """Download ``rag_eval_dataset.json`` and per-sheet structure JSONs from Drive into ``data/``.

    Call before ``eval_rag.py`` oracle runs (``graph_*_gold``) so grids include human labels.
    Uses the same Drive credentials as the labeler (OAuth or **service account**): share the
    ``rag_eval`` folder (and ``labeled_structure``) with the service account email for read-only pulls.
    """
    ds = load_rag_eval_dataset()
    ids = sheet_ids
    if ids is None:
        ids = list(dict.fromkeys(ds.get("held_out_sheets") or []))
    pulled: list[str] = []
    missing: list[str] = []
    for sid in ids:
        g = load_rag_structure_label(sid)
        if g:
            pulled.append(sid)
        else:
            missing.append(sid)
    return {
        "dataset_queries": len(ds.get("queries", [])),
        "held_out_sheets": len(ds.get("held_out_sheets") or []),
        "structure_labels_pulled": len(pulled),
        "sheet_ids_with_labels": pulled,
        "sheet_ids_missing_structure_json": missing,
    }
