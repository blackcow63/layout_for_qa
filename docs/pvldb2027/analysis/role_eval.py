"""Level-2 (13-class) part of evaluate.evaluate_sheet only.

Same alignment as evaluate.evaluate_sheet (gold cells with a data label, intersected with predicted
positions) and the same evaluate.evaluate_level2 call. Levels 3-4 (table pair metrics) are skipped
because they are quadratic on large sheets and the canonical role metric needs only level 2.
"""
from evaluate import _is_data_label, evaluate_level2


def level2_sheet(labeled_data: dict, predictions: list[dict]) -> dict:
    labeled_map = {(c["row"], c["col"]): c for c in labeled_data["cells"]
                   if _is_data_label(c.get("label", "unlabeled"))}
    pred_map = {(p["row"], p["col"]): p for p in predictions}
    keys = sorted(set(labeled_map) & set(pred_map))
    if not keys:
        return {}
    return {"level2": evaluate_level2([labeled_map[k].get("label", "unlabeled") for k in keys],
                                      [pred_map[k]["label"] for k in keys])}
