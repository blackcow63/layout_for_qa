"""Generate text embeddings for labeled spreadsheet cells.

Uses intfloat/multilingual-e5-base (768 dims) for strong multilingual support.
Saves ``*_embeddings.npz`` next to each labeled JSON.

**Training:** By default ``train_compare`` / ``train_gnn`` call
``setup_embeddings_for_training()`` which either generates missing npz or, if
``EXCEL_CHUNKER_EMBED_ON_TRAIN=0``, only checks that npz exist and are newer than
the JSON (no re-embedding on every Vertex job). Precompute once::

    python embed_text.py

then sync ``labeled/*_embeddings.npz`` to GCS and set ``EXCEL_CHUNKER_EMBED_ON_TRAIN=0``
on workers.

Usage:
    python embed_text.py                    # process all labeled files
    python embed_text.py --file label.json  # process a single file
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

import config

MODEL_NAME = "intfloat/multilingual-e5-base"
EMBED_DIM = 768
BATCH_SIZE = 64

_model = None


def cell_value_needs_text_embedding(value: object) -> bool:
    """True for non-empty cell text that is not a plain numeric value (same rule as embed_file)."""
    val = "" if value is None else str(value)
    if not val.strip():
        return False
    try:
        float(val.replace(",", "").replace(" ", "").replace("%", ""))
        return False
    except ValueError:
        return True


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _prepare_text(value: str) -> str:
    """Prepare cell text for embedding. E5 models expect 'query: ' or 'passage: ' prefix."""
    text = value.strip()
    if not text:
        return ""
    return f"passage: {text}"


def embed_file(filepath: Path) -> Path:
    """Generate embeddings for all text cells in a labeled JSON. Returns path to .npz."""
    with open(filepath) as f:
        data = json.load(f)

    cells = data["cells"]

    text_cells = [c for c in cells if cell_value_needs_text_embedding(c.get("value", ""))]

    out_path = filepath.with_name(filepath.stem + "_embeddings.npz")

    if not text_cells:
        np.savez(out_path)
        return out_path

    model = _get_model()

    texts = [_prepare_text(c["value"]) for c in text_cells]
    keys = [f"{c['row']},{c['col']}" for c in text_cells]

    embeddings = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=False, normalize_embeddings=True)

    save_dict = {}
    for key, emb in zip(keys, embeddings):
        save_dict[key] = emb.astype(np.float32)

    np.savez(out_path, **save_dict)
    return out_path


def _labeled_json_files(labeled_dir: Path) -> list[Path]:
    files = sorted(labeled_dir.glob("*.json"))
    return [f for f in files if not f.stem.endswith("_embeddings")]


def needs_embedding_file(json_path: Path) -> bool:
    """True if *_embeddings.npz is missing or older than the labeled JSON."""
    out = json_path.with_name(json_path.stem + "_embeddings.npz")
    if not out.exists():
        return True
    try:
        return json_path.stat().st_mtime > out.stat().st_mtime
    except OSError:
        return True


def verify_embeddings_for_labeled(
    *,
    labeled_dir: Path | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Require every ``labeled/*.json`` to have a same-stem ``*_embeddings.npz`` at least as new as the JSON.

    Raises ``ValueError`` if any file is missing or stale. No model load.
    """
    root = labeled_dir or config.LABELED_DIR
    json_files = _labeled_json_files(root)
    missing: list[str] = []
    stale: list[str] = []
    for fp in json_files:
        out = fp.with_name(fp.stem + "_embeddings.npz")
        if not out.exists():
            missing.append(fp.name)
            continue
        try:
            if fp.stat().st_mtime > out.stat().st_mtime:
                stale.append(fp.name)
        except OSError:
            stale.append(fp.name)
    if missing or stale:
        parts: list[str] = []
        if missing:
            head = ", ".join(missing[:12])
            extra = f" (+{len(missing) - 12} more)" if len(missing) > 12 else ""
            parts.append(f"missing *_embeddings.npz ({len(missing)}): {head}{extra}")
        if stale:
            head = ", ".join(stale[:12])
            extra = f" (+{len(stale) - 12} more)" if len(stale) > 12 else ""
            parts.append(f"stale npz (JSON newer than embeddings, {len(stale)}): {head}{extra}")
        raise ValueError(
            "EXCEL_CHUNKER_EMBED_ON_TRAIN=0 requires precomputed embeddings. " + "; ".join(parts)
        )
    n = len(json_files)
    if n:
        log(f"  [embed] Verified {n} labeled sheet(s): *_embeddings.npz present and up to date.")
    return n


def ensure_embeddings_for_labeled(
    *,
    labeled_dir: Path | None = None,
    log: Callable[[str], None] = print,
    strict: bool | None = None,
) -> dict[str, int | list[str]]:
    """Create or refresh ``*_embeddings.npz`` for every labeled JSON that needs it.

    Call this before ``load_all_graphs`` / training so E5 text features exist.
    Returns ``{"generated": n, "skipped": n, "errors": [...]}``.
    If *strict* is True (default from config) and any file fails, raises ``RuntimeError``.
    """
    if strict is None:
        strict = config.EXCEL_CHUNKER_STRICT_EMBEDDINGS
    root = labeled_dir or config.LABELED_DIR
    json_files = _labeled_json_files(root)
    generated = 0
    skipped = 0
    errors: list[str] = []

    for fp in json_files:
        if not needs_embedding_file(fp):
            skipped += 1
            continue
        try:
            embed_file(fp)
            generated += 1
        except Exception as e:
            errors.append(f"{fp.name}: {e}")

    need_work = generated + len(errors)
    if generated:
        log(f"  [embed] Done: {generated} file(s) written, {skipped} already up to date.")
    elif json_files and need_work == 0:
        log(f"  [embed] All {len(json_files)} labeled file(s) already have up-to-date embeddings.")
    if errors:
        log(f"  [embed] {len(errors)} error(s) during embedding generation.")
        if strict:
            sample = "\n".join(errors[:25])
            more = f"\n... and {len(errors) - 25} more" if len(errors) > 25 else ""
            raise RuntimeError(
                f"Embedding generation failed for {len(errors)} file(s). "
                "Fix the underlying errors or run `python embed_text.py` locally, "
                "then sync `labeled/*_embeddings.npz` to your data bucket.\n"
                f"{sample}{more}"
            )
        log("  [embed] Non-strict: training may use zero vectors where npz is missing.")
    return {"generated": generated, "skipped": skipped, "errors": errors}


def setup_embeddings_for_training(log: Callable[[str], None] = print) -> None:
    """Entry point before graph load: verify-only, or generate missing npz (strict on failure)."""
    if not config.EXCEL_CHUNKER_EMBED_ON_TRAIN:
        verify_embeddings_for_labeled(log=log)
        return
    ensure_embeddings_for_labeled(log=log)


def embed_all() -> None:
    """Process all labeled JSON files in the labeled directory."""
    labeled_dir = config.LABELED_DIR
    json_files = _labeled_json_files(labeled_dir)

    if not json_files:
        print(f"No labeled files found in {labeled_dir}")
        return

    print(f"Loading model: {MODEL_NAME}...")
    _get_model()

    for fp in json_files:
        out = embed_file(fp)
        with open(fp) as f:
            data = json.load(f)
        n_cells = len(data["cells"])
        n_embedded = len(np.load(out, allow_pickle=True).files)
        print(f"{fp.name}: {n_embedded}/{n_cells} cells embedded -> {out.name}")

    print("Done.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate text embeddings for labeled cells")
    parser.add_argument("--file", type=str, help="Process a single labeled JSON file")
    args = parser.parse_args()

    if args.file:
        out = embed_file(Path(args.file))
        print(f"Saved embeddings to {out}")
    else:
        embed_all()
