#!/usr/bin/env python3
"""Per-class F1 with variance across folds, from per-fold ``results.json``.

For every run (arch_seed_fold) we POOL the per-sheet confusion matrices into
one global matrix over the fine (13) / coarse (9) label space, then derive an
EXACT per-class precision/recall/F1 and support for that fold (cells pooled
across all test sheets, so rare classes are weighted by their real instance
counts rather than by noisy per-sheet averaging).

We then report, per architecture and per class:
  * F1 mean +/- sd across runs (the "variance across folds" the reviewer asks for)
  * n runs contributing
  * class support: total gold instances (summed over the folds of ONE seed =
    the whole corpus once) and its share of all cells.

Confusion-matrix row/col order is verified to match the per_class key order
(recall = diag/rowsum, precision = diag/colsum) — checked empirically.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, r"local/excel-chunker\excel_chunker")
from label_utils import CELL_LABELS, COARSE_LABELS  # noqa: E402

NAME_RE = re.compile(r"^(.+)_seed(\d+)_fold(\d+)$")


def pooled_matrix(per_sheet, level_key, labels):
    idx = {l: i for i, l in enumerate(labels)}
    K = len(labels)
    G = [[0.0] * K for _ in range(K)]
    seen = False
    for sheet in per_sheet:
        blk = sheet.get(level_key) or {}
        cm = blk.get("confusion_matrix")
        pc = blk.get("per_class") or {}
        if not cm or not pc:
            continue
        L = list(pc.keys())  # row/col order == per_class key order
        if len(L) != len(cm):
            # defensive: skip malformed
            continue
        for i, li in enumerate(L):
            if li not in idx:
                continue
            for j, lj in enumerate(L):
                if lj not in idx:
                    continue
                G[idx[li]][idx[lj]] += cm[i][j]
        seen = True
    return (G, labels) if seen else (None, labels)


def per_class_from_matrix(G, labels):
    K = len(labels)
    out = {}
    for c in range(K):
        tp = G[c][c]
        rowsum = sum(G[c])              # gold instances of class c (support)
        colsum = sum(G[r][c] for r in range(K))  # predicted as c
        fn = rowsum - tp
        fp = colsum - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[labels[c]] = {
            "precision": prec, "recall": rec, "f1": f1,
            "support": int(round(rowsum)),
        }
    return out


def load_runs(root):
    runs = []
    for p in sorted(glob.glob(os.path.join(root, "*_seed*_fold*", "results.json"))):
        name = os.path.basename(os.path.dirname(p))
        m = NAME_RE.match(name)
        if not m:
            continue
        arch, seed, fold = m.group(1), int(m.group(2)), int(m.group(3))
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"skip {name}: {e}", file=sys.stderr)
            continue
        ps = d.get("per_sheet") or []
        runs.append({"arch": arch, "seed": seed, "fold": fold, "per_sheet": ps,
                     "macro_f1_mean": d.get("macro_f1_mean")})
    return runs


def mean_sd(vals):
    n = len(vals)
    mu = sum(vals) / n
    if n < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in vals) / (n - 1)
    return mu, math.sqrt(var)


def analyze(root, level_key, labels):
    runs = load_runs(root)
    # per run -> per-class stats
    per_arch_f1 = defaultdict(lambda: defaultdict(list))   # arch -> label -> [f1 per run]
    per_arch_macro = defaultdict(list)                     # arch -> [pooled macro f1 per run]
    # corpus support: sum over folds of a SINGLE (first complete) seed per arch
    support_by_arch_seed = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))  # arch->seed->label->supp
    folds_by_arch_seed = defaultdict(lambda: defaultdict(set))
    run_count = defaultdict(int)

    for r in runs:
        G, labs = pooled_matrix(r["per_sheet"], level_key, labels)
        if G is None:
            continue
        pc = per_class_from_matrix(G, labs)
        arch = r["arch"]
        run_count[arch] += 1
        f1s = []
        for lab in labels:
            supp = pc[lab]["support"]
            if supp > 0:  # only classes present in this fold's gold contribute an F1 sample
                per_arch_f1[arch][lab].append(pc[lab]["f1"])
                f1s.append(pc[lab]["f1"])
            support_by_arch_seed[arch][r["seed"]][lab] += supp
        folds_by_arch_seed[arch][r["seed"]].add(r["fold"])
        if f1s:
            per_arch_macro[arch].append(sum(f1s) / len(f1s))

    # choose a reference seed per arch (max folds) for corpus support counts
    corpus_support = {}
    for arch, seeds in support_by_arch_seed.items():
        best_seed = max(seeds, key=lambda s: len(folds_by_arch_seed[arch][s]))
        corpus_support[arch] = (best_seed, len(folds_by_arch_seed[arch][best_seed]),
                                 dict(seeds[best_seed]))
    return per_arch_f1, per_arch_macro, run_count, corpus_support


def fmt(root):
    lines = []
    for level_key, labels, title in [
        ("level2", CELL_LABELS, "FINE (13-class) — model label space"),
        ("level1", COARSE_LABELS, "COARSE (9-class)"),
    ]:
        f1s, macro, nrun, corpus = analyze(root, level_key, labels)
        lines.append(f"\n{'='*78}\n{title}\n{'='*78}")
        for arch in sorted(f1s):
            ref_seed, nfold, supp = corpus[arch]
            total_cells = sum(supp.values()) or 1
            lines.append(f"\n### {arch}   (runs pooled per fold: n={nrun[arch]}; "
                         f"corpus support from seed {ref_seed}, {nfold} folds)")
            mu, sd = mean_sd(macro[arch]) if macro[arch] else (0, 0)
            lines.append(f"    pooled macro-F1 across runs: {mu:.3f} ± {sd:.3f}")
            lines.append(f"    {'class':16s} {'F1 mean':>8s} {'± sd':>7s} {'n':>3s}  "
                         f"{'support':>8s} {'% cells':>8s}")
            # order by support desc for readability
            order = sorted(labels, key=lambda l: -supp.get(l, 0))
            for lab in order:
                vals = f1s[arch].get(lab, [])
                s = supp.get(lab, 0)
                pct = 100.0 * s / total_cells
                if vals:
                    m, d = mean_sd(vals)
                    lines.append(f"    {lab:16s} {m:8.3f} {d:7.3f} {len(vals):3d}  "
                                 f"{s:8d} {pct:7.3f}%")
                else:
                    lines.append(f"    {lab:16s} {'—':>8s} {'':7s} {0:3d}  "
                                 f"{s:8d} {pct:7.3f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", default=r"local/excel-chunker\excel_chunker\_gcs_training_download")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    text = fmt(args.local_dir)
    print(text)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
        print(f"\nWrote {args.out}", file=sys.stderr)
