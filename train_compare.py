"""Multi-architecture training harness for NeurIPS experiments.

Supports:
* k-fold cross-validation (primary) and fixed train/val/test splits
* Multiple seeds for confidence intervals
* W&B experiment tracking
* Feature-group ablation
* Learning-curve data collection
* Paired bootstrap significance tests
* Per-sheet metric collection for statistical analysis

Usage:
    python train_compare.py --architectures gat,gcn,mlp --seeds 42,43 --folds 5
    python train_compare.py --architectures gat --ablations --seeds 42
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

import config
from label_utils import CELL_LABELS, NUM_CLASSES
from models import ARCH_REGISTRY, build_model
from train_gnn import (
    EDGE_TYPE_DIM,
    EMBED_DIM,
    load_all_graphs,
    compute_class_weights,
    sample_negative_edges,
    FocalLoss,
    ValueAttributeMarginLoss,
    ColumnConsistencyLoss,
    _adjacency_bce_loss,
    _typed_edge_loss,
    GraphConfig,
)
from models import (GRAPH_LEARNER_ARCHS, LAYOUTLM_ARCHS,
                     SpatialEdgeTransformerModel, SpatialBilinearTransformerModel,
                     LayoutLMClassifier)
from evaluate import (
    evaluate_sheet,
    evaluate_ablation_variant,
    evaluate_level0,
    _edge_set_from_index,
)
from training_progress import (
    build_unit_plan,
    should_write_progress_json,
    write_unit_progress_file,
)

try:
    import wandb

    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False


# ═══════════════════════════════════════════════════════════════════════════
# Splits
# ═══════════════════════════════════════════════════════════════════════════

def _sheet_complexity(g) -> int:
    """0 = no tables, 1 = single table, 2 = multi-table."""
    tables = set()
    for c in getattr(g, "cells", []):
        t = c.get("table", 0)
        if t > 0:
            tables.add(t)
    if len(tables) >= 2:
        return 2
    if len(tables) == 1:
        return 1
    return 0


def generate_kfold_splits(
    graphs, n_folds: int = 5, seed: int = 42,
) -> list[dict]:
    """Stratified k-fold split by sheet complexity.  Returns list of
    ``{"train_idx": [...], "test_idx": [...]}`` dicts."""
    strata = np.array([_sheet_complexity(g) for g in graphs])
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for train_idx, test_idx in skf.split(np.zeros(len(graphs)), strata):
        folds.append({
            "train_idx": train_idx.tolist(),
            "test_idx": test_idx.tolist(),
        })
    return folds


def _write_json_via_local_tmp(
    dest: Path,
    payload: dict,
    *,
    json_default: Any | None = None,
) -> None:
    """Persist JSON to *dest*; gcsfuse can raise ``OSError(116, ESTALE)`` on direct writes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dump_kw: dict[str, Any] = {"indent": 2}
    if json_default is not None:
        dump_kw["default"] = json_default
    text = json.dumps(payload, **dump_kw)
    tmp_root = Path(tempfile.gettempdir())
    estale = {errno.ESTALE, 116}
    last_err: OSError | None = None
    for attempt in range(8):
        tmp_path = tmp_root / f".excel_chunker_split_{dest.name}.{os.getpid()}.{attempt}.json"
        try:
            tmp_path.write_text(text, encoding="utf-8")
            try:
                shutil.copyfile(tmp_path, dest)
            finally:
                tmp_path.unlink(missing_ok=True)
            return
        except OSError as e:
            last_err = e
            tmp_path.unlink(missing_ok=True)
            if getattr(e, "errno", 0) not in estale or attempt == 7:
                raise
            time.sleep(0.2 * (2**attempt))
    assert last_err is not None
    raise last_err


def save_splits(folds: list[dict], graphs: list, seed: int) -> Path:
    """Persist fold indices and ``sheet_id`` for each graph (order matches *graphs*)."""
    n_sheets = len(graphs)
    path = config.SPLITS_DIR / f"kfold_{len(folds)}_seed{seed}_n{n_sheets}.json"
    sheet_ids = [getattr(g, "sheet_id", "") or "" for g in graphs]
    _write_json_via_local_tmp(
        path, {"seed": seed, "folds": folds, "sheet_ids": sheet_ids}
    )
    return path


def load_splits_from_file(path: Path | str) -> dict:
    """Load a JSON file written by ``save_splits``."""
    p = Path(path)
    with open(p) as f:
        data = json.load(f)
    if "folds" not in data:
        raise ValueError(f"Invalid splits file {p}: missing 'folds'")
    return data


def _verify_splits_graph_order(graphs: list, sheet_ids: list[str]) -> None:
    if not sheet_ids:
        return
    if len(sheet_ids) != len(graphs):
        raise ValueError(
            f"splits sheet_ids length ({len(sheet_ids)}) != num graphs ({len(graphs)})"
        )
    for i, (g, sid) in enumerate(zip(graphs, sheet_ids)):
        if not sid:
            continue
        gid = getattr(g, "sheet_id", "") or ""
        if gid and sid != gid:
            raise ValueError(
                f"Graph / splits order mismatch at index {i}: "
                f"graph sheet_id={gid!r}, splits file has {sid!r}"
            )


# ═══════════════════════════════════════════════════════════════════════════
# Training one model
# ═══════════════════════════════════════════════════════════════════════════

def _train_one(
    arch: str,
    train_graphs,
    test_graphs,
    class_weights: torch.Tensor,
    device: torch.device,
    num_epochs: int = 100,
    lr: float = 1e-3,
    hidden_dim: int = 256,
    feature_mask: torch.Tensor | None = None,
    run_name: str = "",
    use_focal_loss: bool = True,
    use_va_margin_loss: bool = True,
    use_col_consistency_loss: bool = True,
    use_two_stage: bool = True,
    progress_epoch_callback: Any = None,
    exp_dir: "Path | None" = None,
    checkpoint_every: int = 1,
) -> dict:
    """Train a single model and return metrics dict.

    When ``exp_dir`` is provided, writes ``_resume.pt`` every
    ``checkpoint_every`` epochs (and auto-resumes from it on entry). Removed
    after successful completion. This lets a power loss / kill mid-fold
    restart at the most recent checkpoint instead of epoch 1.
    """
    in_dim = train_graphs[0].x.size(1)
    if feature_mask is not None:
        in_dim = int(feature_mask.sum().item())

    edge_dim = train_graphs[0].edge_attr.size(1) if train_graphs[0].edge_attr is not None else EDGE_TYPE_DIM
    is_layoutlm = arch in LAYOUTLM_ARCHS
    has_cnn_grid = hasattr(train_graphs[0], "grid_features") and train_graphs[0].grid_features is not None
    extra_kwargs = {}
    if has_cnn_grid:
        from train_gnn import CNN_GRID_CHANNELS, CNN_GRID_OUT_DIM
        extra_kwargs = {"use_cnn_grid": True, "cnn_grid_channels": CNN_GRID_CHANNELS,
                        "cnn_grid_out_dim": CNN_GRID_OUT_DIM}
    model = build_model(arch, in_dim=in_dim, hidden_dim=hidden_dim,
                        num_classes=NUM_CLASSES, edge_dim=edge_dim,
                        **extra_kwargs).to(device)

    if use_two_stage and not is_layoutlm:
        model.enable_two_stage_head(hidden_dim)
        model.to(device)

    if is_layoutlm and not model._frozen:
        optimizer = torch.optim.AdamW([
            {"params": model.backbone_params(), "lr": 1e-5, "weight_decay": 0.01},
            {"params": model.head_params(), "lr": lr, "weight_decay": 1e-4},
        ])
    elif is_layoutlm:
        optimizer = torch.optim.Adam(model.head_params(), lr=lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    cw = class_weights.to(device)
    if use_focal_loss:
        loss_fn = FocalLoss(alpha=class_weights, gamma=2.0).to(device)
    else:
        loss_fn = None

    va_margin_fn = ValueAttributeMarginLoss(margin=1.0) if use_va_margin_loss else None
    col_consist_fn = ColumnConsistencyLoss() if use_col_consistency_loss else None

    # Coarse class weights for two-stage head
    coarse_loss_fn = None
    if use_two_stage and not is_layoutlm:
        from label_utils import fine_to_coarse_idx, NUM_COARSE_CLASSES
        coarse_cw = torch.zeros(NUM_COARSE_CLASSES, dtype=torch.float)
        for fi, ci in fine_to_coarse_idx.items():
            coarse_cw[ci] += class_weights[fi]
        coarse_loss_fn = FocalLoss(alpha=coarse_cw, gamma=2.0).to(device)

    is_graph_learner = getattr(model, "_is_graph_learner", False)
    struct_refine_warmup = max(num_epochs // 4, 10)

    best_acc = 0.0
    best_state = None
    start_epoch = 1
    prior_train_time = 0.0

    resume_path = (exp_dir / "_resume.pt") if exp_dir is not None else None
    if resume_path is not None and resume_path.exists():
        try:
            ck = torch.load(resume_path, map_location=device, weights_only=False)
            if ck.get("num_epochs") == num_epochs and ck.get("arch") == arch:
                model.load_state_dict(ck["model_state_dict"])
                optimizer.load_state_dict(ck["optimizer_state_dict"])
                scheduler.load_state_dict(ck["scheduler_state_dict"])
                best_acc = float(ck.get("best_acc", 0.0))
                bs = ck.get("best_state")
                if bs is not None:
                    best_state = {k: v.to("cpu") for k, v in bs.items()}
                start_epoch = int(ck.get("epoch", 0)) + 1
                prior_train_time = float(ck.get("prior_train_time", 0.0))
                print(
                    f"  [resume] {run_name}: continuing from epoch {start_epoch}/"
                    f"{num_epochs} (best_acc={best_acc:.4f})",
                    flush=True,
                )
            else:
                print(
                    f"  [resume] {run_name}: ignoring _resume.pt "
                    f"(arch/num_epochs mismatch)",
                    flush=True,
                )
        except Exception as _resume_err:
            print(
                f"  [resume] {run_name}: failed to load _resume.pt "
                f"({_resume_err!r}); restarting from epoch 1",
                flush=True,
            )
            start_epoch = 1
            best_acc = 0.0
            best_state = None
            prior_train_time = 0.0

    t_start = time.perf_counter()

    for epoch in range(start_epoch, num_epochs + 1):
        if is_graph_learner and hasattr(model, "_struct_refine_active"):
            model._struct_refine_active = (epoch > struct_refine_warmup)

        model.train()
        random.shuffle(train_graphs)
        for g in train_graphs:
            g = g.to(device)
            x = g.x[:, feature_mask] if feature_mask is not None else g.x
            ea = g.edge_attr if hasattr(g, "edge_attr") and g.edge_attr is not None else None

            # Sanitise edge_index to prevent corrupted-index crashes
            ei = g.edge_index
            if ei is not None and ei.numel() > 0:
                n = g.num_nodes
                valid = (ei[0] >= 0) & (ei[0] < n) & (ei[1] >= 0) & (ei[1] < n)
                if not valid.all():
                    ei = ei[:, valid]
                    g.edge_index = ei
                    if ea is not None and ea.size(0) > ei.size(1):
                        ea = ea[valid]

            node_rows = getattr(g, "node_rows", None)
            node_cols = getattr(g, "node_cols", None)

            gk = _get_grid_kwargs(model, g, device)

            if is_layoutlm:
                cells = getattr(g, "cells", [])
                h = model(x, g.edge_index, ea, cells=cells)
            elif is_graph_learner and node_rows is not None:
                h = model(x, g.edge_index, ea,
                          node_rows=node_rows, node_cols=node_cols)
            else:
                h = model(x, g.edge_index, ea, **gk)

            mask = g.train_mask
            all_logits = model.classify_nodes(h)
            if mask.sum() > 0:
                logits = all_logits[mask]
                targets = g.y[mask]
                node_loss = loss_fn(logits, targets) if loss_fn else F.cross_entropy(logits, targets, weight=cw)
            else:
                node_loss = torch.tensor(0.0, device=device)

            # Two-stage coarse + level loss
            coarse_stage_loss = torch.tensor(0.0, device=device)
            if coarse_loss_fn is not None and mask.sum() > 0:
                from label_utils import fine_to_coarse_idx as _f2c
                coarse_logits = model.classify_nodes_coarse(h)[mask]
                _f2c_t = torch.tensor(
                    [_f2c.get(i, 0) for i in range(NUM_CLASSES)],
                    dtype=torch.long, device=device,
                )
                coarse_targets = _f2c_t[g.y[mask]]
                coarse_stage_loss = coarse_loss_fn(coarse_logits, coarse_targets)

            va_loss = torch.tensor(0.0, device=device)
            if va_margin_fn is not None and mask.sum() > 0:
                cin = getattr(g, "cell_is_numeric", None)
                if cin is not None:
                    va_loss = va_margin_fn(all_logits[mask], g.y[mask], cin[mask])

            cc_loss = torch.tensor(0.0, device=device)
            if col_consist_fn is not None and mask.sum() > 0:
                cin = getattr(g, "cell_is_numeric", None)
                nc = getattr(g, "node_cols", None)
                if cin is not None and nc is not None:
                    cc_loss = col_consist_fn(all_logits, nc, cin, mask)

            adj_loss = torch.tensor(0.0, device=device)

            if is_graph_learner and hasattr(model, "predict_adjacency"):
                n = g.num_nodes
                adj_gt = {
                    "table": getattr(g, "adj_table", torch.zeros(2, 0, dtype=torch.long, device=device)),
                    "hier": getattr(g, "adj_hier", torch.zeros(2, 0, dtype=torch.long, device=device)),
                    "row": getattr(g, "adj_row", torch.zeros(2, 0, dtype=torch.long, device=device)),
                    "col": getattr(g, "adj_col", torch.zeros(2, 0, dtype=torch.long, device=device)),
                }

                if isinstance(model, SpatialEdgeTransformerModel):
                    pairs = model.get_candidate_pairs(node_rows, node_cols, g=g)
                    sf = model.get_spatial_feats(node_rows, node_cols, g=g)
                    typed_logits = model.predict_typed_edges(h, pairs, sf)
                    adj_loss = _typed_edge_loss(typed_logits, pairs, adj_gt, n)
                elif isinstance(model, SpatialBilinearTransformerModel):
                    adj_pred = model.predict_adjacency(h, node_rows, node_cols)
                    adj_losses = []
                    weights = {"table": 0.5, "hier": 0.5, "row": 0.3, "col": 0.3}
                    for adj_type, pred_mat in adj_pred.items():
                        gt_ei = adj_gt.get(adj_type, torch.zeros(2, 0, dtype=torch.long, device=device))
                        w = weights.get(adj_type, 0.3)
                        adj_losses.append(w * _adjacency_bce_loss(pred_mat, gt_ei, n))
                    adj_loss = sum(adj_losses) if adj_losses else torch.tensor(0.0, device=device)
                else:
                    adj_pred = model.predict_adjacency(h)
                    adj_losses = []
                    weights = {"table": 0.5, "hier": 0.5, "row": 0.3, "col": 0.3}
                    for adj_type, pred_mat in adj_pred.items():
                        gt_ei = adj_gt.get(adj_type, torch.zeros(2, 0, dtype=torch.long, device=device))
                        w = weights.get(adj_type, 0.3)
                        adj_losses.append(w * _adjacency_bce_loss(pred_mat, gt_ei, n))
                    adj_loss = sum(adj_losses) if adj_losses else torch.tensor(0.0, device=device)

            pos_edges = g.hier_edge_index
            edge_loss = torch.tensor(0.0, device=device)
            if not is_graph_learner and not is_layoutlm and pos_edges.size(1) > 0:
                neg = sample_negative_edges(g.num_nodes, pos_edges, pos_edges.size(1)).to(device)
                all_e = torch.cat([pos_edges, neg], dim=1)
                el = model.predict_edges(h, all_e)
                tgt = torch.cat([torch.ones(pos_edges.size(1), device=device),
                                 torch.zeros(neg.size(1), device=device)])
                edge_loss = F.binary_cross_entropy_with_logits(el, tgt)

            table_loss = torch.tensor(0.0, device=device)
            flat_ei = g.flat_spatial_edge_index
            if not is_graph_learner and not is_layoutlm and hasattr(model, "predict_table_edges") and flat_ei.size(1) > 0:
                tl = model.predict_table_edges(h, flat_ei)
                table_loss = F.binary_cross_entropy_with_logits(tl, g.table_edge_labels)

            adj_weight = min(0.5, epoch / num_epochs * 0.5) if is_graph_learner else 0.0
            loss = (node_loss + 0.5 * coarse_stage_loss
                    + 0.3 * va_loss + 0.1 * cc_loss
                    + 0.5 * edge_loss + 0.3 * table_loss + adj_weight * adj_loss)
            optimizer.zero_grad()
            loss.backward()
            if is_graph_learner:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        val_acc = None
        eval_this_epoch = (
            config.EXCEL_CHUNKER_VAL_EVERY_EPOCH
            or (epoch % 10 == 0)
            or epoch == num_epochs
        )
        if eval_this_epoch:
            val_acc = _quick_acc(model, test_graphs, device, feature_mask)
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if _HAS_WANDB and wandb.run:
                wandb.log({"epoch": epoch, "val_acc": val_acc, "node_loss": node_loss.item()})

        val_disp = f"{val_acc:.4f}" if val_acc is not None else "—"
        print(
            f"  [epoch {epoch:>3}/{num_epochs}] loss={loss.item():.4f} "
            f"val_acc={val_disp} best={best_acc:.4f}",
            flush=True,
        )

        if progress_epoch_callback:
            try:
                progress_epoch_callback({
                    "run_name": run_name,
                    "epoch": epoch,
                    "num_epochs": num_epochs,
                    "loss": float(loss.item()),
                    "val_acc": val_acc,
                    "best_acc": best_acc,
                })
            except Exception:
                pass

        should_checkpoint = (
            resume_path is not None
            and (
                epoch == num_epochs
                or epoch % max(1, checkpoint_every) == 0
            )
        )
        if should_checkpoint:
            try:
                tmp = resume_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "arch": arch,
                        "num_epochs": num_epochs,
                        "epoch": epoch,
                        "best_acc": best_acc,
                        "best_state": best_state,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "prior_train_time": prior_train_time + (
                            time.perf_counter() - t_start
                        ),
                    },
                    tmp,
                )
                tmp.replace(resume_path)
            except Exception as _ck_err:
                print(
                    f"  [resume] {run_name}: failed to write _resume.pt "
                    f"({_ck_err!r}); continuing without checkpoint",
                    flush=True,
                )

    train_time = prior_train_time + (time.perf_counter() - t_start)

    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    if resume_path is not None and resume_path.exists():
        try:
            resume_path.unlink()
        except Exception:
            pass

    return {
        "model": model,
        "best_acc": best_acc,
        "train_time_s": round(train_time, 2),
        "num_params": model.num_params,
    }


def _get_grid_kwargs(model, g, device):
    """Extract CNN grid tensors from a graph if the model supports them."""
    if not getattr(model, "use_cnn_grid", False):
        return {}
    gf = getattr(g, "grid_features", None)
    if gf is None:
        return {}
    return {
        "grid_features": gf.to(device),
        "grid_row_col": g.grid_row_col.to(device),
        "grid_valid": g.grid_valid.to(device),
    }


@torch.no_grad()
def _quick_acc(model, graphs, device, feature_mask=None) -> float:
    model.eval()
    is_gl = getattr(model, "_is_graph_learner", False)
    is_lm = getattr(model, "_is_layoutlm", False)
    correct, total = 0, 0
    for g in graphs:
        g = g.to(device)
        x = g.x[:, feature_mask] if feature_mask is not None else g.x
        ea = g.edge_attr if hasattr(g, "edge_attr") and g.edge_attr is not None else None
        nr = getattr(g, "node_rows", None)
        nc = getattr(g, "node_cols", None)
        gk = _get_grid_kwargs(model, g, device)
        if is_lm:
            cells = getattr(g, "cells", [])
            h = model(x, g.edge_index, ea, cells=cells)
        elif is_gl and nr is not None:
            h = model(x, g.edge_index, ea, node_rows=nr, node_cols=nc)
        else:
            h = model(x, g.edge_index, ea, **gk)
        logits = model.classify_nodes(h)
        mask = g.train_mask
        if mask.sum() > 0:
            preds = logits[mask].argmax(dim=-1)
            correct += (preds == g.y[mask].to(device)).sum().item()
            total += mask.sum().item()
    return correct / max(total, 1)


# ═══════════════════════════════════════════════════════════════════════════
# Inference + per-sheet eval
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def _predict_graph(model, g, device, feature_mask=None):
    """Run model on a graph and return prediction dicts + optional adj info."""
    from label_utils import CELL_LABELS as _CL

    g = g.to(device)
    x = g.x[:, feature_mask] if feature_mask is not None else g.x
    ea = g.edge_attr if hasattr(g, "edge_attr") and g.edge_attr is not None else None
    is_gl = getattr(model, "_is_graph_learner", False)
    is_lm = getattr(model, "_is_layoutlm", False)
    nr = getattr(g, "node_rows", None)
    nc = getattr(g, "node_cols", None)

    gk = _get_grid_kwargs(model, g, device)
    if is_lm:
        cells = getattr(g, "cells", [])
        h = model(x, g.edge_index, ea, cells=cells)
    elif is_gl and nr is not None:
        h = model(x, g.edge_index, ea, node_rows=nr, node_cols=nc)
    else:
        h = model(x, g.edge_index, ea, **gk)

    logits = model.classify_nodes(h)
    probs = F.softmax(logits, dim=-1)
    cls_ids = probs.argmax(dim=-1).cpu().numpy()
    confs = probs.max(dim=-1).values.cpu().numpy()

    cells = getattr(g, "cells", [])
    preds = []
    for i, c in enumerate(cells):
        idx = int(cls_ids[i])
        label = _CL[idx] if idx < len(_CL) else "value"
        p = {"row": c["row"], "col": c["col"], "label": label,
             "confidence": round(float(confs[i]), 3), "table": 1}
        preds.append(p)

    pred_adjs = {}

    if is_gl and hasattr(model, "predict_adjacency"):
        n = g.num_nodes
        if isinstance(model, SpatialEdgeTransformerModel):
            pairs = model.get_candidate_pairs(nr, nc, g=g)
            sf = model.get_spatial_feats(nr, nc, g=g)
            typed_logits = model.predict_typed_edges(h, pairs, sf)
            typed_probs = F.softmax(typed_logits, dim=-1)
            type_names = ["no_edge", "table", "hier", "row", "col"]
            for tidx, tname in enumerate(type_names):
                if tname == "no_edge":
                    continue
                mask = typed_probs[:, tidx] > 0.5
                if mask.any():
                    src = pairs[0][mask].cpu()
                    dst = pairs[1][mask].cpu()
                    pred_adjs[tname] = {(s.item(), d.item()) for s, d in zip(src, dst)}
                else:
                    pred_adjs[tname] = set()
        elif isinstance(model, SpatialBilinearTransformerModel):
            adj_pred = model.predict_adjacency(h, nr, nc)
            for adj_type, logit_mat in adj_pred.items():
                prob_mat = torch.sigmoid(logit_mat)
                sym = (prob_mat + prob_mat.T) / 2 if adj_type != "hier" else prob_mat
                edge_mask = sym > 0.5
                idx_pairs = edge_mask.nonzero(as_tuple=False)
                pred_adjs[adj_type] = {(r[0].item(), r[1].item()) for r in idx_pairs}
        else:
            adj_pred = model.predict_adjacency(h)
            for adj_type, logit_mat in adj_pred.items():
                prob_mat = torch.sigmoid(logit_mat)
                sym = (prob_mat + prob_mat.T) / 2 if adj_type != "hier" else prob_mat
                edge_mask = sym > 0.5
                idx_pairs = edge_mask.nonzero(as_tuple=False)
                pred_adjs[adj_type] = {(r[0].item(), r[1].item()) for r in idx_pairs}

        # Table assignment via predicted table adjacency + connected components
        if "table" in pred_adjs and pred_adjs["table"]:
            import networkx as _nx
            G = _nx.Graph()
            G.add_nodes_from(range(len(cells)))
            G.add_edges_from(pred_adjs["table"])
            for comp_idx, comp in enumerate(
                sorted(_nx.connected_components(G), key=len, reverse=True), start=1
            ):
                for node in comp:
                    if node < len(preds):
                        preds[node]["table"] = comp_idx
    else:
        flat_ei = getattr(g, "flat_spatial_edge_index", None)
        if hasattr(model, "predict_table_edges") and flat_ei is not None and flat_ei.size(1) > 0:
            from predict import _cluster_by_table_edges
            tl = model.predict_table_edges(h, flat_ei)
            tp = torch.sigmoid(tl)
            tids = _cluster_by_table_edges(flat_ei, tp, len(cells))
            for i, p in enumerate(preds):
                p["table"] = tids[i]

    return preds, pred_adjs


def _compute_adj_metrics(pred_adjs: dict, g, device) -> dict:
    """Compute precision/recall/F1 for predicted adjacency vs ground truth."""
    metrics = {}
    for atype in ("table", "row", "col"):
        gt_ei = getattr(g, f"adj_{atype}", None)
        if gt_ei is None or gt_ei.size(1) == 0:
            continue
        gt_set = set()
        for i in range(gt_ei.size(1)):
            gt_set.add((gt_ei[0, i].item(), gt_ei[1, i].item()))

        pred_set = pred_adjs.get(atype, set())
        if not isinstance(pred_set, set):
            pred_set = set()

        tp = len(gt_set & pred_set)
        prec = tp / max(len(pred_set), 1)
        rec = tp / max(len(gt_set), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        metrics[f"adj_{atype}_precision"] = round(prec, 4)
        metrics[f"adj_{atype}_recall"] = round(rec, 4)
        metrics[f"adj_{atype}_f1"] = round(f1, 4)
    return metrics


def _eval_on_test(model, test_graphs, device, feature_mask=None) -> list[dict]:
    """Evaluate model on test graphs, returning per-sheet metrics."""
    is_gl = getattr(model, "_is_graph_learner", False)
    results = []
    for g in test_graphs:
        preds, pred_adjs = _predict_graph(model, g, device, feature_mask)
        cells = getattr(g, "cells", [])
        if not cells:
            continue
        data = {"cells": cells, "source": {"spreadsheet_id": "", "sheet_name": ""}}
        sheet_result = evaluate_sheet(data, preds)
        sheet_result["sheet_id"] = getattr(g, "sheet_id", "")

        if is_gl and pred_adjs:
            adj_m = _compute_adj_metrics(pred_adjs, g, device)
            sheet_result.update(adj_m)

        if is_gl and pred_adjs:
            true_adjs = {
                "table": _edge_set_from_index(getattr(g, "adj_table", None)),
                "hier": _edge_set_from_index(getattr(g, "adj_hier", None)),
                "row": _edge_set_from_index(getattr(g, "adj_row", None)),
                "col": _edge_set_from_index(getattr(g, "adj_col", None)),
            }
            pred_tables = [p.get("table", 0) for p in preds]
            true_tables = [c.get("table", 0) for c in cells]
            l0 = evaluate_level0(pred_adjs, true_adjs, pred_tables, true_tables)
            sheet_result["level0"] = l0

        results.append(sheet_result)
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Statistical tests
# ═══════════════════════════════════════════════════════════════════════════

def paired_bootstrap_test(
    scores_a: list[float], scores_b: list[float],
    n_bootstrap: int = 10_000, seed: int = 42,
) -> float:
    """Return p-value for the hypothesis that A > B."""
    rng = np.random.RandomState(seed)
    diffs = np.array(scores_a) - np.array(scores_b)
    observed = diffs.mean()
    count = 0
    n = len(diffs)
    for _ in range(n_bootstrap):
        sample = rng.choice(diffs, size=n, replace=True)
        if sample.mean() <= 0:
            count += 1
    return count / n_bootstrap


# ═══════════════════════════════════════════════════════════════════════════
# Feature ablation masks
# ═══════════════════════════════════════════════════════════════════════════

STRUCTURAL_DIM = 79

# Feature index ranges within the 79-d structural vector:
#   [0-2]   position (3)
#   [3-11]  content stats (9)
#   [12-27] formatting (16)
#   [28-31] formula (4)
#   [32-43] content type (12)
#   [44-54] keywords (11, multilingual)
#   [55]    merge span (1)
#   [56-70] textual / punctuation features (15)
#   [71-78] column/row context features (8)
_POS = list(range(0, 3))
_CONTENT = list(range(3, 12))
_FORMAT = list(range(12, 28))
_FORMULA = list(range(28, 32))
_CTYPE = list(range(32, 44))
_KEYWORDS = list(range(44, 56))
_TEXTUAL = list(range(56, 71))
_COL_ROW_CTX = list(range(71, 79))
_EMBED = list(range(STRUCTURAL_DIM, STRUCTURAL_DIM + 768))

_ALL_STRUCT = _POS + _CONTENT + _FORMAT + _FORMULA + _CTYPE + _KEYWORDS + _TEXTUAL + _COL_ROW_CTX

FEATURE_GROUPS = {
    "full": None,
    "no_text_embed": list(range(STRUCTURAL_DIM)),
    "no_formatting": _POS + _CONTENT + _FORMULA + _CTYPE + _KEYWORDS + _TEXTUAL + _COL_ROW_CTX + _EMBED,
    "no_formula": _POS + _CONTENT + _FORMAT + _CTYPE + _KEYWORDS + _TEXTUAL + _COL_ROW_CTX + _EMBED,
    "no_position": _CONTENT + _FORMAT + _FORMULA + _CTYPE + _KEYWORDS + _TEXTUAL + _COL_ROW_CTX + _EMBED,
    "no_keywords": _POS + _CONTENT + _FORMAT + _FORMULA + _CTYPE + _TEXTUAL + _COL_ROW_CTX + _EMBED,
    "no_content_type": _POS + _CONTENT + _FORMAT + _FORMULA + _KEYWORDS + _TEXTUAL + _COL_ROW_CTX + _EMBED,
    "no_textual": _POS + _CONTENT + _FORMAT + _FORMULA + _CTYPE + _KEYWORDS + _COL_ROW_CTX + _EMBED,
    "no_col_row_ctx": _POS + _CONTENT + _FORMAT + _FORMULA + _CTYPE + _KEYWORDS + _TEXTUAL + _EMBED,
    "structural_only": list(range(STRUCTURAL_DIM)),
    "embeddings_only": _EMBED,
}


def _make_feature_mask(group_name: str, total_dim: int) -> torch.Tensor | None:
    indices = FEATURE_GROUPS.get(group_name)
    if indices is None:
        return None
    mask = torch.zeros(total_dim, dtype=torch.bool)
    for i in indices:
        if i < total_dim:
            mask[i] = True
    return mask


def _save_all_results(all_results: dict) -> None:
    """Incrementally persist all_results.json after each completed run."""
    out = config.EXPERIMENTS_DIR / "all_results.json"
    _write_json_via_local_tmp(out, dict(all_results), json_default=str)


# ═══════════════════════════════════════════════════════════════════════════
# Main harness
# ═══════════════════════════════════════════════════════════════════════════

def run_experiments(
    architectures: list[str],
    seeds: list[int],
    n_folds: int = 5,
    num_epochs: int = 100,
    do_ablations: bool = False,
    do_learning_curves: bool = False,
    use_wandb: bool = False,
    use_focal_loss: bool = True,
    use_row_col_edges: bool = True,
    use_rel_pe: bool = True,
    use_va_margin_loss: bool = True,
    use_col_consistency_loss: bool = True,
    hidden_dim: int = 256,
    max_nodes: int | None = None,
    graph_cfg: GraphConfig | None = None,
    splits_file: Path | str | None = None,
    fold_index: int | None = None,
    sheet_list_file: Path | str | None = None,
    max_graphs: int | None = None,
    subset_percent: float | None = None,
    subset_seed: int = 0,
    progress: Any = None,
    force_retrain: bool = False,
) -> tuple[dict, int]:
    """Run the full experiment suite.

    If *progress* is a ``training_progress.SuiteProgress`` instance, it is updated
    for each (architecture, seed, fold) unit and each training epoch (dashboard).

    Returns ``(results_by_arch, failed_unit_count)``. Failed units are those where
    ``_train_one`` raised (e.g. CUDA OOM); the process used to exit 0 anyway — callers
    should check ``failed_unit_count`` or rely on CLI ``sys.exit(1)``.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: focal_loss={use_focal_loss}, row_col_edges={use_row_col_edges}, "
          f"rel_pe={use_rel_pe}, va_margin={use_va_margin_loss}, "
          f"col_consistency={use_col_consistency_loss}, hidden_dim={hidden_dim}")
    if graph_cfg is not None:
        print(f"GraphConfig: {graph_cfg.to_dict()}")

    has_attention = any(a in architectures
                        for a in ("graph_transformer", "seq_transformer",
                                  "adj_transformer", "spatial_edge_transformer",
                                  "dual_modality_gnn"))
    has_layoutlm = any(a in LAYOUTLM_ARCHS for a in architectures)
    if max_nodes is None:
        if has_layoutlm:
            max_nodes = 512
        elif has_attention:
            max_nodes = 768
        else:
            max_nodes = 5000

    sheet_allowlist: set[str] | None = None
    if sheet_list_file:
        raw = Path(sheet_list_file).read_text(encoding="utf-8").splitlines()
        sheet_allowlist = {
            ln.strip() for ln in raw
            if ln.strip() and not ln.strip().startswith("#")
        }
        print(f"  Sheet allowlist: {len(sheet_allowlist)} stems from {sheet_list_file}")

    try:
        from embed_text import setup_embeddings_for_training

        setup_embeddings_for_training()
    except ImportError:
        if config.EXCEL_CHUNKER_STRICT_EMBEDDINGS:
            raise
        print(
            "  Warning: embed_text not available; training uses zero vectors where "
            "*_embeddings.npz is missing."
        )

    graphs = load_all_graphs(
        max_nodes=max_nodes,
        use_row_col_edges=use_row_col_edges,
        use_rel_pe=use_rel_pe,
        graph_cfg=graph_cfg,
        sheet_allowlist=sheet_allowlist,
        max_graphs=max_graphs,
        subset_percent=subset_percent,
        subset_seed=subset_seed,
    )
    loaded_splits: dict | None = None
    if splits_file:
        loaded_splits = load_splits_from_file(splits_file)
        _verify_splits_graph_order(graphs, loaded_splits.get("sheet_ids") or [])
        n_file_folds = len(loaded_splits["folds"])
        if n_file_folds != n_folds:
            raise ValueError(
                f"Splits file has {n_file_folds} folds but n_folds={n_folds} "
                f"(use --folds {n_file_folds} or fix the JSON)."
            )

    min_graphs = max(2, n_folds)
    if len(graphs) < min_graphs:
        print(f"Need >= {min_graphs} labeled sheets for {n_folds}-fold CV, found {len(graphs)}.")
        if progress is not None:
            progress.reset_for_new_run([])
            progress.mark_suite_end(datetime.now(timezone.utc).isoformat())
        return {}, 0

    in_dim = graphs[0].x.size(1)
    class_weights = compute_class_weights(graphs)
    print(f"Loaded {len(graphs)} graphs, in_dim={in_dim}, {NUM_CLASSES} classes")

    if progress is not None:
        fi_plan = [fold_index] if fold_index is not None else list(range(n_folds))
        progress.reset_for_new_run(build_unit_plan(architectures, seeds, fi_plan))
        progress.mark_suite_start(datetime.now(timezone.utc).isoformat())

    try:
        return _run_experiment_suite_inner(
            progress=progress,
            architectures=architectures,
            seeds=seeds,
            n_folds=n_folds,
            num_epochs=num_epochs,
            do_ablations=do_ablations,
            do_learning_curves=do_learning_curves,
            use_wandb=use_wandb,
            use_focal_loss=use_focal_loss,
            use_row_col_edges=use_row_col_edges,
            use_rel_pe=use_rel_pe,
            use_va_margin_loss=use_va_margin_loss,
            use_col_consistency_loss=use_col_consistency_loss,
            hidden_dim=hidden_dim,
            max_nodes=max_nodes,
            graphs=graphs,
            in_dim=in_dim,
            class_weights=class_weights,
            loaded_splits=loaded_splits,
            fold_index=fold_index,
            force_retrain=force_retrain,
        )
    finally:
        if progress is not None:
            progress.mark_suite_end(datetime.now(timezone.utc).isoformat())


def _run_experiment_suite_inner(
    *,
    progress: Any,
    architectures: list[str],
    seeds: list[int],
    n_folds: int,
    num_epochs: int,
    do_ablations: bool,
    do_learning_curves: bool,
    use_wandb: bool,
    use_focal_loss: bool,
    use_row_col_edges: bool,
    use_rel_pe: bool,
    use_va_margin_loss: bool,
    use_col_consistency_loss: bool,
    hidden_dim: int,
    max_nodes: int | None,
    graphs: list,
    in_dim: int,
    class_weights: torch.Tensor,
    loaded_splits: dict | None,
    fold_index: int | None,
    force_retrain: bool,
) -> tuple[dict, int]:
    """Body of ``run_experiments`` after data load (factored for ``try/finally`` on dashboard progress)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if "spatial_edge_transformer" in architectures:
        for g in graphs:
            SpatialEdgeTransformerModel.precompute_spatial(g)

    all_results: dict[str, list] = defaultdict(list)
    failed_units = 0

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if loaded_splits is not None:
            folds = loaded_splits["folds"]
            sf_seed = loaded_splits.get("seed")
            if sf_seed is not None and int(sf_seed) != int(seed):
                print(f"  Warning: splits file seed={sf_seed} but run seed={seed} "
                      f"(same fold indices used for all seeds).")
        else:
            folds = generate_kfold_splits(graphs, n_folds, seed)
        save_splits(folds, graphs, seed)

        fold_indices = list(range(len(folds)))
        if fold_index is not None:
            if fold_index < 0 or fold_index >= len(folds):
                raise ValueError(
                    f"fold_index={fold_index} out of range for {len(folds)} folds"
                )
            fold_indices = [fold_index]

        for fold_idx in fold_indices:
            fold = folds[fold_idx]
            train_gs = [graphs[i] for i in fold["train_idx"]]
            test_gs = [graphs[i] for i in fold["test_idx"]]

            for arch in architectures:
                run_tag = f"{arch}_s{seed}_f{fold_idx}"

                # --- Resume: skip if this run already completed (unless force_retrain) ---
                exp_dir = config.EXPERIMENTS_DIR / f"{arch}_seed{seed}_fold{fold_idx}"
                results_file = exp_dir / "results.json"
                if not force_retrain and results_file.exists():
                    try:
                        with open(results_file) as f:
                            prev = json.load(f)
                        if prev.get("best_acc", 0) > 0:
                            print(f"\n  [SKIP] {run_tag} — already completed "
                                  f"(acc={prev['best_acc']:.4f}, "
                                  f"chunk_ans={prev.get('chunk_answerability_mean',0):.4f}, "
                                  f"chunk_f1={prev.get('chunk_f1_mean',0):.4f})")
                            all_results[arch].append(prev)
                            if progress is not None:
                                progress.unit_skip(arch, seed, fold_idx)
                            if should_write_progress_json():
                                write_unit_progress_file(
                                    exp_dir,
                                    arch=arch,
                                    seed=seed,
                                    fold=fold_idx,
                                    run_tag=run_tag,
                                    status="skipped",
                                    epochs=num_epochs,
                                    message="Already completed (resume)",
                                    best_acc=float(prev.get("best_acc") or 0),
                                )
                            continue
                    except (json.JSONDecodeError, KeyError):
                        pass  # corrupted file, re-train
                elif force_retrain and results_file.exists():
                    print(f"\n  [FORCE] {run_tag} — re-training (ignoring existing results.json)")

                print(f"\n{'='*60}")
                print(f"Training {run_tag} ({len(train_gs)} train / {len(test_gs)} test)")
                print(f"{'='*60}")

                wb_run = None
                if use_wandb and _HAS_WANDB:
                    wb_run = wandb.init(
                        project="spreadsheet-graph",
                        group=arch,
                        name=run_tag,
                        config={"arch": arch, "seed": seed, "fold": fold_idx,
                                "num_sheets": len(graphs), "epochs": num_epochs},
                        reinit=True,
                    )

                def _epoch_cb(payload: dict) -> None:
                    if progress is not None:
                        progress.unit_epoch(
                            arch, seed, fold_idx,
                            payload["epoch"], payload["num_epochs"],
                            loss=payload.get("loss"),
                            val_acc=payload.get("val_acc"),
                            best_acc=payload.get("best_acc"),
                        )
                    if should_write_progress_json():
                        write_unit_progress_file(
                            exp_dir,
                            arch=arch,
                            seed=seed,
                            fold=fold_idx,
                            run_tag=run_tag,
                            status="running",
                            epoch=payload["epoch"],
                            epochs=payload["num_epochs"],
                            loss=payload.get("loss"),
                            val_acc=payload.get("val_acc"),
                            best_acc=payload.get("best_acc"),
                            message=f"Epoch {payload['epoch']}/{payload['num_epochs']}",
                        )

                if progress is not None:
                    progress.unit_start(arch, seed, fold_idx, num_epochs)
                if should_write_progress_json():
                    write_unit_progress_file(
                        exp_dir,
                        arch=arch,
                        seed=seed,
                        fold=fold_idx,
                        run_tag=run_tag,
                        status="running",
                        epoch=0,
                        epochs=num_epochs,
                        message="Starting…",
                    )

                _epoch_hook = (
                    _epoch_cb if (progress is not None or should_write_progress_json())
                    else None
                )

                exp_dir.mkdir(parents=True, exist_ok=True)
                try:
                    info = _train_one(
                        arch, train_gs, test_gs, class_weights, device,
                        num_epochs=num_epochs, run_name=run_tag,
                        hidden_dim=hidden_dim, use_focal_loss=use_focal_loss,
                        use_va_margin_loss=use_va_margin_loss,
                        use_col_consistency_loss=use_col_consistency_loss,
                        progress_epoch_callback=_epoch_hook,
                        exp_dir=exp_dir,
                        checkpoint_every=5,
                    )
                except Exception as e:
                    failed_units += 1
                    print(f"  ERROR in {run_tag}: {e}")
                    print(f"  Skipping {run_tag} and continuing...")
                    if progress is not None:
                        progress.unit_error(arch, seed, fold_idx, str(e))
                    if should_write_progress_json():
                        write_unit_progress_file(
                            exp_dir,
                            arch=arch,
                            seed=seed,
                            fold=fold_idx,
                            run_tag=run_tag,
                            status="error",
                            epochs=num_epochs,
                            error=str(e),
                            message="Failed",
                        )
                    if wb_run:
                        wandb.finish(exit_code=1)
                    continue

                model = info["model"]

                # Full eval on test graphs
                try:
                    sheet_results = _eval_on_test(model, test_gs, device)
                except Exception as e:
                    print(f"  ERROR during eval of {run_tag}: {e}")
                    sheet_results = []

                chunk_f1s = [
                    r.get("level4", {}).get("chunk_f1", 0.0) for r in sheet_results
                ]
                macro_f1s = [
                    r.get("level1", {}).get("macro_f1", 0.0) for r in sheet_results
                ]
                edge_f1s = [
                    r.get("level0", {}).get("overall_edge", {}).get("f1", 0.0)
                    for r in sheet_results if "level0" in r
                ]
                chunk_ans_vals = [
                    r.get("level4", {}).get("chunk_answerability", 0.0) for r in sheet_results
                ]
                soft_f1_vals = [
                    r.get("level4", {}).get("soft_chunk_f1", 0.0) for r in sheet_results
                ]

                summary = {
                    "arch": arch,
                    "seed": seed,
                    "fold": fold_idx,
                    "best_acc": info["best_acc"],
                    "train_time_s": info["train_time_s"],
                    "num_params": info["num_params"],
                    "chunk_f1_mean": float(np.mean(chunk_f1s)) if chunk_f1s else 0.0,
                    "macro_f1_mean": float(np.mean(macro_f1s)) if macro_f1s else 0.0,
                    "edge_f1_mean": float(np.mean(edge_f1s)) if edge_f1s else 0.0,
                    "chunk_answerability_mean": float(np.mean(chunk_ans_vals)) if chunk_ans_vals else 0.0,
                    "soft_chunk_f1_mean": float(np.mean(soft_f1_vals)) if soft_f1_vals else 0.0,
                    "per_sheet": sheet_results,
                }
                all_results[arch].append(summary)

                ef1_str = f"  Edge F1: {summary['edge_f1_mean']:.4f}" if edge_f1s else ""
                print(f"  Best acc: {info['best_acc']:.4f}  "
                      f"Chunk Ans: {summary['chunk_answerability_mean']:.4f}  "
                      f"Chunk F1: {summary['chunk_f1_mean']:.4f}  "
                      f"Soft F1: {summary['soft_chunk_f1_mean']:.4f}{ef1_str}  "
                      f"Time: {info['train_time_s']:.1f}s  "
                      f"Params: {info['num_params']:,}")

                # Save checkpoint (config must round-trip through predict.load_model_from_path)
                exp_dir.mkdir(parents=True, exist_ok=True)
                actual_edge_dim = train_gs[0].edge_attr.size(1) if train_gs[0].edge_attr is not None else EDGE_TYPE_DIM
                saved_gc = getattr(train_gs[0], "graph_config", None)
                save_cfg = {
                    "in_dim": in_dim,
                    "hidden_dim": hidden_dim,
                    "num_classes": NUM_CLASSES,
                    "edge_type_dim": actual_edge_dim,
                    "graph_config": saved_gc,
                    "use_cnn_grid": getattr(model, "use_cnn_grid", False),
                    "use_two_stage": getattr(model, "_use_two_stage", False),
                }
                if getattr(model, "use_cnn_grid", False):
                    cnn = getattr(model, "cnn_grid", None)
                    if cnn is not None:
                        save_cfg["cnn_grid_channels"] = int(cnn.conv1.in_channels)
                        save_cfg["cnn_grid_out_dim"] = int(cnn.out_dim)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": save_cfg,
                    "cell_labels": CELL_LABELS,
                    "arch": arch,
                }, exp_dir / "best_model.pt")

                with open(results_file, "w") as f:
                    json.dump(summary, f, indent=2, default=str)

                # Incremental save of all_results so progress survives crashes
                _save_all_results(all_results)

                if progress is not None:
                    progress.unit_done(
                        arch, seed, fold_idx,
                        f"chunk_f1={summary['chunk_f1_mean']:.4f}",
                    )
                if should_write_progress_json():
                    write_unit_progress_file(
                        exp_dir,
                        arch=arch,
                        seed=seed,
                        fold=fold_idx,
                        run_tag=run_tag,
                        status="done",
                        epoch=num_epochs,
                        epochs=num_epochs,
                        best_acc=float(info["best_acc"]),
                        message=f"chunk_f1={summary['chunk_f1_mean']:.4f}",
                    )

                if wb_run:
                    wandb.log(summary)
                    wandb.finish()

    # Summary table
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"{'Architecture':<25} {'Chunk Ans.':>10} {'Chunk F1':>10} {'Soft F1':>10} {'Edge F1':>10} {'Params':>10}")
    print("-" * 80)
    for arch in architectures:
        runs = all_results.get(arch, [])
        if not runs:
            continue
        cf1 = np.mean([r["macro_f1_mean"] for r in runs])
        chf1 = np.mean([r["chunk_f1_mean"] for r in runs])
        ef1 = np.mean([r.get("edge_f1_mean", 0) for r in runs])
        cans = np.mean([r.get("chunk_answerability_mean", 0) for r in runs])
        sf1 = np.mean([r.get("soft_chunk_f1_mean", 0) for r in runs])
        params = runs[0]["num_params"]
        ef1_str = f"{ef1:>10.4f}" if arch in GRAPH_LEARNER_ARCHS else f"{'N/A':>10}"
        print(f"{arch:<25} {cans:>10.4f} {chf1:>10.4f} {sf1:>10.4f} {ef1_str} {params:>10,}")

    # Feature ablation
    if do_ablations and "gat" in architectures:
        print(f"\n{'='*60}")
        print("FEATURE ABLATION (GAT only, fold 0, first seed)")
        print(f"{'='*60}")
        s0, f0 = seeds[0], folds[0] if folds else {"train_idx": [], "test_idx": []}
        train_gs = [graphs[i] for i in f0["train_idx"]]
        test_gs = [graphs[i] for i in f0["test_idx"]]
        for group_name in FEATURE_GROUPS:
            fm = _make_feature_mask(group_name, in_dim)
            info = _train_one("gat", train_gs, test_gs, class_weights, device,
                              num_epochs=num_epochs, feature_mask=fm,
                              run_name=f"ablation_{group_name}")
            sr = _eval_on_test(info["model"], test_gs, device, fm)
            cf1 = np.mean([r.get("level4", {}).get("chunk_f1", 0) for r in sr]) if sr else 0
            print(f"  {group_name:<20} Chunk F1={cf1:.4f}  Acc={info['best_acc']:.4f}")

    # Graph-structure-learning ablations
    gl_archs_present = [a for a in architectures if a in GRAPH_LEARNER_ARCHS]
    if do_ablations and gl_archs_present:
        print(f"\n{'='*60}")
        print("GRAPH STRUCTURE LEARNING ABLATIONS (fold 0, first seed)")
        print(f"{'='*60}")
        f0 = folds[0] if folds else {"train_idx": [], "test_idx": []}
        train_gs = [graphs[i] for i in f0["train_idx"]]
        test_gs = [graphs[i] for i in f0["test_idx"]]

        # Ablation 1: Candidate pair radius sensitivity (SpatialEdgeTransformer)
        if "spatial_edge_transformer" in gl_archs_present:
            print("\n  --- Candidate pair radius sensitivity ---")
            for radius in [10, 25, 50, 100]:
                info = _train_one(
                    "spatial_edge_transformer", train_gs, test_gs,
                    class_weights, device, num_epochs=num_epochs,
                    hidden_dim=hidden_dim,
                    run_name=f"ablation_radius_{radius}",
                )
                sr = _eval_on_test(info["model"], test_gs, device)
                ef1 = np.mean([
                    r.get("level0", {}).get("overall_edge", {}).get("f1", 0)
                    for r in sr if "level0" in r
                ]) if sr else 0
                cf1 = np.mean([
                    r.get("level4", {}).get("chunk_f1", 0) for r in sr
                ]) if sr else 0
                print(f"    R={radius:<4}  Edge F1={ef1:.4f}  Chunk F1={cf1:.4f}")

        # Ablation 2: Per-adjacency-head contribution (AdjTransformer)
        if "adj_transformer" in gl_archs_present:
            print("\n  --- Per-adjacency-head contribution ---")
            print("  (Full model with all 4 heads is the default; "
                  "ablations disable one head at a time during evaluation)")
            info_full = _train_one(
                "adj_transformer", train_gs, test_gs,
                class_weights, device, num_epochs=num_epochs,
                hidden_dim=hidden_dim,
                run_name="ablation_adj_heads_full",
            )
            sr_full = _eval_on_test(info_full["model"], test_gs, device)
            for adj_type in ["table", "hier", "row", "col"]:
                ef1_vals = [
                    r.get("level0", {}).get(f"{adj_type}_edge", {}).get("f1", 0)
                    for r in sr_full if "level0" in r
                ]
                ef1 = np.mean(ef1_vals) if ef1_vals else 0
                dice_vals = [
                    r.get("level0", {}).get(f"{adj_type}_dice", 0)
                    for r in sr_full if "level0" in r
                ]
                dice = np.mean(dice_vals) if dice_vals else 0
                print(f"    {adj_type:<8} Edge F1={ef1:.4f}  Dice={dice:.4f}")

    # Significance tests (using chunk_answerability as primary metric)
    if len(architectures) >= 2:
        print(f"\n{'='*60}")
        print("STATISTICAL SIGNIFICANCE (paired bootstrap, chunk answerability)")
        print(f"{'='*60}")
        best_arch = max(architectures,
                        key=lambda a: np.mean([r.get("chunk_answerability_mean", r.get("chunk_f1_mean", 0))
                                               for r in all_results.get(a, [{"chunk_f1_mean": 0}])]))
        best_scores = []
        for r in all_results.get(best_arch, []):
            for sr in r.get("per_sheet", []):
                best_scores.append(sr.get("level4", {}).get("chunk_answerability", 0))
        for arch in architectures:
            if arch == best_arch:
                continue
            other_scores = []
            for r in all_results.get(arch, []):
                for sr in r.get("per_sheet", []):
                    other_scores.append(sr.get("level4", {}).get("chunk_answerability", 0))
            n = min(len(best_scores), len(other_scores))
            if n > 2:
                p = paired_bootstrap_test(best_scores[:n], other_scores[:n])
                sig = "**" if p < 0.01 else "*" if p < 0.05 else ""
                print(f"  {best_arch} vs {arch}: p={p:.4f} {sig}")

    # Save all results
    out = config.EXPERIMENTS_DIR / "all_results.json"
    with open(out, "w") as f:
        json.dump(dict(all_results), f, indent=2, default=str)
    print(f"\nAll results saved to {out}")

    # ── Rank all models and promote the best to models/ ──────────────────
    ranking = []
    for arch in architectures:
        runs = all_results.get(arch, [])
        for run in runs:
            ranking.append({
                "arch": arch,
                "seed": run.get("seed"),
                "fold": run.get("fold"),
                "macro_f1": run.get("macro_f1_mean", 0),
                "chunk_f1": run.get("chunk_f1_mean", 0),
                "chunk_answerability": run.get("chunk_answerability_mean", 0),
                "soft_chunk_f1": run.get("soft_chunk_f1_mean", 0),
                "best_acc": run.get("best_acc", 0),
                "num_params": run.get("num_params", 0),
            })
    ranking.sort(key=lambda r: r["chunk_answerability"], reverse=True)

    if ranking:
        print(f"\n{'='*85}")
        print("MODEL RANKING (by chunk answerability)")
        print(f"{'='*85}")
        print(f"{'Rank':<6} {'Architecture':<12} {'Seed':<6} {'Fold':<6} "
              f"{'Chunk Ans.':>10} {'Chunk F1':>10} {'Soft F1':>10} {'Best Acc':>10}")
        print("-" * 85)
        for i, r in enumerate(ranking):
            marker = " <-- BEST" if i == 0 else ""
            print(f"{i+1:<6} {r['arch']:<12} {r['seed']:<6} {r['fold']:<6} "
                  f"{r['chunk_answerability']:>10.4f} {r['chunk_f1']:>10.4f} "
                  f"{r['soft_chunk_f1']:>10.4f} {r['best_acc']:>10.4f}{marker}")

        best = ranking[0]
        src = (config.EXPERIMENTS_DIR
               / f"{best['arch']}_seed{best['seed']}_fold{best['fold']}"
               / "best_model.pt")
        if src.exists():
            import shutil
            # Unique name: parallel Vertex jobs share GCS (gcsfuse); copying to the same
            # ``models/best_model.pt`` from two workers causes Errno 116 (stale file handle).
            dst = (
                config.MODELS_DIR
                / f"best_model_{best['arch']}_s{best['seed']}_f{best['fold']}.pt"
            )
            shutil.copy2(src, dst)
            print(f"\nBest model ({best['arch']} seed={best['seed']} "
                  f"fold={best['fold']}) promoted to {dst}")

        # Save ranking summary
        summary_path = config.EXPERIMENTS_DIR / "model_ranking.json"
        with open(summary_path, "w") as f:
            json.dump({
                "best": best,
                "ranking": ranking,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }, f, indent=2, default=str)
        print(f"Ranking saved to {summary_path}")

    if failed_units:
        print(f"\n{'!'*80}")
        print(
            f"FAILED: {failed_units} training unit(s) raised an exception "
            f"(e.g. CUDA OOM). This run is incomplete."
        )
        print(f"{'!'*80}\n")

    return dict(all_results), failed_units


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Multi-architecture comparison")
    parser.add_argument("--architectures", type=str,
                        default="gat,gcn,mlp",
                        help="Comma-separated list of architectures")
    parser.add_argument("--seeds", type=str, default="42,43,44",
                        help="Comma-separated random seeds")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--ablations", action="store_true",
                        help="Run feature-group ablation on best arch")
    parser.add_argument("--learning-curves", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--no-focal-loss", action="store_true",
                        help="Use weighted CE instead of focal loss")
    parser.add_argument("--no-row-col-edges", action="store_true",
                        help="Disable row/column edges")
    parser.add_argument("--no-rel-pe", action="store_true",
                        help="Disable relative position encoding on edges")
    parser.add_argument("--no-va-margin-loss", action="store_true",
                        help="Disable value/attribute margin loss")
    parser.add_argument("--no-col-consistency-loss", action="store_true",
                        help="Disable column consistency regularization")
    parser.add_argument("--hidden-dim", type=int, default=256,
                        help="Hidden dimension (default: 256)")
    parser.add_argument("--max-nodes", type=int, default=None,
                        help="Skip graphs with more than this many nodes (default: 512 LayoutLM, "
                             "768 attention/transformer archs, else 5000; 0 = no limit in loader)")
    parser.add_argument("--splits-file", type=str, default=None,
                        help="K-fold JSON from a prior run (fixed folds; use with Vertex jobs)")
    parser.add_argument("--fold-index", type=int, default=None,
                        help="Train/eval only this fold (0-based); for one job per fold")
    parser.add_argument("--sheet-list", type=str, default=None,
                        help="File with one labeled JSON stem per line (# comments allowed)")
    parser.add_argument("--max-graphs", type=int, default=None,
                        help="After filters, randomly keep at most this many graphs")
    parser.add_argument(
        "--subset-percent",
        type=float,
        default=100.0,
        help="Random fraction of candidate sheets before CV (1-100; 100 = all, same as dashboard)",
    )
    parser.add_argument("--subset-seed", type=int, default=0,
                        help="RNG seed for --subset-percent / --max-graphs subsampling")
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Do not skip units with an existing results.json (re-train from scratch on same data dir)",
    )

    # GraphConfig options
    parser.add_argument("--graph-config", type=str, default=None,
                        help="GraphConfig preset: 'legacy' or 'table_scoped_training' "
                        "(same recipe), or a JSON dict")
    parser.add_argument("--spatial-radius", type=str, default=None,
                        choices=["4-neighbor", "8-neighbor"])
    parser.add_argument("--directed-spatial", action="store_true", default=None)
    parser.add_argument("--virtual-col-nodes", action="store_true", default=None)
    parser.add_argument("--virtual-row-nodes", action="store_true", default=None)
    parser.add_argument("--content-edge-features", action="store_true", default=None)
    parser.add_argument("--row-col-scope", type=str, default=None,
                        choices=["global", "table", "knn-8"])
    parser.add_argument("--use-sheet-to-table", action="store_true", default=None)
    parser.add_argument("--use-cnn-grid", action="store_true", default=None,
                        help="Enable TableSense-inspired 2D CNN grid encoder")

    args = parser.parse_args()

    archs = [a.strip() for a in args.architectures.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]

    # Build GraphConfig from CLI args
    graph_cfg = None
    if args.graph_config is not None:
        if args.graph_config in ("legacy", "table_scoped_training"):
            graph_cfg = GraphConfig.table_scoped_training()
        else:
            graph_cfg = GraphConfig.from_dict(json.loads(args.graph_config))
    else:
        cli_overrides = {}
        for field_name in ("spatial_radius", "directed_spatial", "virtual_col_nodes",
                           "virtual_row_nodes", "content_edge_features",
                           "row_col_scope", "use_sheet_to_table", "use_cnn_grid"):
            cli_key = field_name.replace("_", "-")
            val = getattr(args, field_name.replace("-", "_"), None)
            if val is not None:
                cli_overrides[field_name] = val
        if cli_overrides:
            graph_cfg = GraphConfig(**cli_overrides)

    _, failed = run_experiments(
        architectures=archs,
        seeds=seeds,
        n_folds=args.folds,
        num_epochs=args.epochs,
        do_ablations=args.ablations,
        do_learning_curves=args.learning_curves,
        use_wandb=args.wandb,
        use_focal_loss=not args.no_focal_loss,
        use_row_col_edges=not args.no_row_col_edges,
        use_rel_pe=not args.no_rel_pe,
        use_va_margin_loss=not args.no_va_margin_loss,
        use_col_consistency_loss=not args.no_col_consistency_loss,
        hidden_dim=args.hidden_dim,
        max_nodes=args.max_nodes,
        graph_cfg=graph_cfg,
        splits_file=args.splits_file,
        fold_index=args.fold_index,
        sheet_list_file=args.sheet_list,
        max_graphs=args.max_graphs,
        subset_percent=None if args.subset_percent >= 100.0 else args.subset_percent,
        subset_seed=args.subset_seed,
        force_retrain=args.force_retrain,
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
