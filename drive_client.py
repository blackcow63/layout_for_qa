"""Google Drive API wrapper for the labeling pipeline.

Handles upload, download, move, and listing of xlsx/json files in Drive folders.
All folder references use Drive folder IDs (not paths).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional

from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload, MediaIoBaseUpload

import logging

import config

_logger = logging.getLogger(__name__)
_service = None


def _get_service(force_new: bool = False):
    """Build Drive service with OAuth credentials (needed for uploads on free accounts)."""
    global _service
    if _service is None or force_new:
        try:
            creds = config.get_oauth_credentials()
        except FileNotFoundError:
            creds = config.get_google_credentials()
        _service = build("drive", "v3", credentials=creds, cache_discovery=False)
    return _service


def list_files(
    folder_id: str,
    mime_filter: Optional[str] = None,
    name_contains: Optional[str] = None,
) -> list[dict[str, str]]:
    """List files in a Drive folder. Returns list of {id, name, mimeType}."""
    svc = _get_service()
    q_parts = [f"'{folder_id}' in parents", "trashed = false"]
    if mime_filter:
        q_parts.append(f"mimeType = '{mime_filter}'")
    if name_contains:
        q_parts.append(f"name contains '{name_contains}'")
    query = " and ".join(q_parts)

    results = []
    page_token = None
    while True:
        resp = (
            svc.files()
            .list(
                q=query,
                fields="nextPageToken, files(id, name, mimeType, createdTime)",
                pageSize=200,
                pageToken=page_token,
                orderBy="createdTime desc",
            )
            .execute()
        )
        results.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return results


def upload_file(
    local_path: str,
    folder_id: str,
    file_name: Optional[str] = None,
    mime_type: str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
) -> str:
    """Upload a local file to a Drive folder. Returns the new file's Drive ID."""
    svc = _get_service()
    name = file_name or Path(local_path).name
    metadata = {"name": name, "parents": [folder_id]}
    media = MediaFileUpload(local_path, mimetype=mime_type, resumable=True)
    created = (
        svc.files()
        .create(body=metadata, media_body=media, fields="id", supportsAllDrives=True)
        .execute()
    )
    return created["id"]


def upload_bytes(
    data: bytes,
    folder_id: str,
    file_name: str,
    mime_type: str = "application/json",
) -> str:
    """Upload raw bytes to a Drive folder. Returns the new file's Drive ID."""
    svc = _get_service()
    metadata = {"name": file_name, "parents": [folder_id]}
    media = MediaIoBaseUpload(io.BytesIO(data), mimetype=mime_type, resumable=True)
    created = (
        svc.files()
        .create(body=metadata, media_body=media, fields="id", supportsAllDrives=True)
        .execute()
    )
    return created["id"]


def download_file(file_id: str, dest_path: str, retries: int = 4) -> str:
    """Download a Drive file to a local path. Retries on transient errors."""
    import time, ssl
    for attempt in range(retries):
        try:
            svc = _get_service(force_new=(attempt > 0))
            request = svc.files().get_media(fileId=file_id, supportsAllDrives=True)
            with open(dest_path, "wb") as f:
                downloader = MediaIoBaseDownload(f, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            return dest_path
        except (ssl.SSLError, ConnectionError, OSError, Exception) as e:
            is_transient = isinstance(e, (ssl.SSLError, ConnectionError, OSError)) or "timed out" in str(e).lower()
            if is_transient and attempt < retries - 1:
                wait = 2 * (attempt + 1)
                _logger.warning("Download retry %d/%d for %s: %s", attempt + 1, retries, file_id, e)
                time.sleep(wait)
            else:
                raise


def move_file(file_id: str, new_folder_id: str) -> None:
    """Move a file to a different Drive folder (removes from current parents)."""
    svc = _get_service()
    current = svc.files().get(fileId=file_id, fields="parents", supportsAllDrives=True).execute()
    old_parents = ",".join(current.get("parents", []))
    svc.files().update(
        fileId=file_id,
        addParents=new_folder_id,
        removeParents=old_parents,
        fields="id, parents",
        supportsAllDrives=True,
    ).execute()


def get_web_link(file_id: str) -> str:
    """Return the web view link for a Drive file."""
    svc = _get_service()
    f = svc.files().get(fileId=file_id, fields="webViewLink").execute()
    return f.get("webViewLink", f"https://drive.google.com/file/d/{file_id}/view")


def delete_file(file_id: str) -> None:
    """Permanently delete a file from Drive."""
    svc = _get_service()
    svc.files().delete(fileId=file_id).execute()


def setup_folder_structure(root_folder_id: str) -> dict[str, str]:
    """Create data/unlabelled, data/labelled, data/archived, labels, rag_eval under root.

    Returns env-style keys for folder IDs. Reuses existing folders.
    """
    svc = _get_service()

    # data/ and labels/ (and rag_eval/) are direct children of the project root folder
    data_folder_id = _find_or_create_folder(svc, "data", root_folder_id)
    labels_folder_id = _find_or_create_folder(svc, "labels", root_folder_id)
    rag_eval_folder_id = _find_or_create_folder(svc, "rag_eval", root_folder_id)

    unlabelled_id = _find_or_create_folder(svc, "unlabelled", data_folder_id)
    labelled_id = _find_or_create_folder(svc, "labelled", data_folder_id)
    archived_id = _find_or_create_folder(svc, "archived", data_folder_id)

    return {
        "DRIVE_UNLABELLED_FOLDER_ID": unlabelled_id,
        "DRIVE_LABELLED_FOLDER_ID": labelled_id,
        "DRIVE_ARCHIVED_FOLDER_ID": archived_id,
        "DRIVE_LABELS_FOLDER_ID": labels_folder_id,
        "DRIVE_RAG_EVAL_FOLDER_ID": rag_eval_folder_id,
    }


def _find_or_create_folder(svc, name: str, parent_id: str) -> str:
    """Find an existing subfolder or create it."""
    query = (
        f"'{parent_id}' in parents and "
        f"name = '{name}' and "
        f"mimeType = 'application/vnd.google-apps.folder' and "
        f"trashed = false"
    )
    resp = svc.files().list(q=query, fields="files(id)").execute()
    files = resp.get("files", [])
    if files:
        return files[0]["id"]

    metadata = {
        "name": name,
        "mimeType": "application/vnd.google-apps.folder",
        "parents": [parent_id],
    }
    created = svc.files().create(body=metadata, fields="id").execute()
    return created["id"]


def find_file_id_by_exact_name(folder_id: str, file_name: str) -> Optional[str]:
    """Return Drive file id if a non-trashed file with exact ``file_name`` exists in ``folder_id``."""
    svc = _get_service()
    esc = file_name.replace("'", "''")
    query = (
        f"'{folder_id}' in parents and name = '{esc}' and trashed = false"
    )
    resp = (
        svc.files()
        .list(q=query, fields="files(id, name)", pageSize=5, supportsAllDrives=True)
        .execute()
    )
    files = resp.get("files", [])
    return files[0]["id"] if files else None


def update_file_bytes(file_id: str, data: bytes, mime_type: str = "application/json") -> None:
    """Replace file content in place (Drive v3)."""
    svc = _get_service()
    media = MediaIoBaseUpload(io.BytesIO(data), mimetype=mime_type, resumable=True)
    svc.files().update(
        fileId=file_id,
        media_body=media,
        fields="id",
        supportsAllDrives=True,
    ).execute()


def upload_or_replace_bytes_in_folder(
    folder_id: str,
    file_name: str,
    data: bytes,
    mime_type: str = "application/json",
) -> str:
    """Create or overwrite a file named ``file_name`` in ``folder_id``. Returns file id."""
    fid = find_file_id_by_exact_name(folder_id, file_name)
    if fid:
        update_file_bytes(fid, data, mime_type)
        return fid
    return upload_bytes(data, folder_id, file_name, mime_type)


def find_folder_id_by_name(parent_folder_id: str, folder_name: str) -> Optional[str]:
    """Return id of an existing subfolder, or None. Read-only (no create) — works with service account."""
    svc = _get_service()
    esc = folder_name.replace("'", "''")
    query = (
        f"'{parent_folder_id}' in parents and "
        f"name = '{esc}' and "
        f"mimeType = 'application/vnd.google-apps.folder' and "
        f"trashed = false"
    )
    resp = (
        svc.files()
        .list(q=query, fields="files(id)", pageSize=5, supportsAllDrives=True)
        .execute()
    )
    files = resp.get("files", [])
    return files[0]["id"] if files else None


def ensure_subfolder(parent_folder_id: str, folder_name: str) -> str:
    """Return Drive folder id for ``folder_name`` under ``parent_folder_id`` (create if missing)."""
    svc = _get_service()
    return _find_or_create_folder(svc, folder_name, parent_folder_id)


def get_immediate_parent_ids(file_or_folder_id: str) -> list[str]:
    """Return parent folder ids for a Drive file or folder (may be empty for special roots)."""
    svc = _get_service()
    meta = (
        svc.files()
        .get(
            fileId=file_or_folder_id,
            fields="parents",
            supportsAllDrives=True,
        )
        .execute()
    )
    return list(meta.get("parents") or [])


def infer_project_root_from_unlabelled(unlabelled_folder_id: str) -> Optional[str]:
    """prepare_data layout: project root / data / unlabelled — returns project root id."""
    data_ids = get_immediate_parent_ids(unlabelled_folder_id)
    if not data_ids:
        return None
    root_ids = get_immediate_parent_ids(data_ids[0])
    return root_ids[0] if root_ids else None
