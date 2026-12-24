# Spreadsheet layout for question answering

[Download the experiment data](https://github.com/blackcow63/layout_for_qa/releases/download/v1.0/layout-qa-data.zip) and extract it in the repository root. Use a short directory path on Windows and enable long paths if necessary.

The benchmark contains 480 questions over a retrieval corpus of 382 sheets. The archive includes the grids, annotations, split, saved retrieval and generation outputs, ratings, training results and selected GAT checkpoint. Workbook identifiers have been pseudonymized and contact information redacted. Some sheet lists sort differently after pseudonymization.

## Reproduce results from saved runs

Use Python 3.11 in a fresh environment. These commands use the CPU and require no API credentials. Run them from the repository root after extraction.

```sh
python -m pip install -r requirements-analysis.txt
cd docs/pvldb2027/analysis
python ladder_compare.py
python paper_tables.py
python extra_splits.py
python ckpt_summary.py
python wp4_analyses.py
python provenance.py
python error_table.py
python layout_table.py
python make_tables.py
```

The scripts overwrite derived JSON summaries in `data/benchmark_all/_openpanel/pvldb/`. The layout breakdown prints to stdout. The table generator writes LaTeX rows to `docs/pvldb2027/paper/tables/`. The benchmark questions are in `data/benchmark_all/rag_eval_dataset.json`.

## Experiment code

The full environment snapshot is in `requirements.lock.txt`. Role training uses `train_compare.py` and `train_gnn.py`. The chunkers and retrieval pipeline are in `chunk_builder.py`, `rag_baselines.py` and `eval_rag.py`. Reader experiments are in `docs/wsdm2027_short/analysis/reader_check/`. Fresh generation and judging require external models and may incur costs. Only the selected GAT weights are bundled.

Archive SHA-256 is `814b32ced7517205bf1d5a728df3fef12cb00225e2560ddcc37ab68e211f81c9`.
