"""Write validation comparisons and exploratory paired block-bootstrap intervals."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .train import summarize


def comparison_key(cfg, h):
    return (cfg["seed"], cfg["val_day"], cfg["support"], cfg["smoke"], cfg["epochs"],
            cfg["batch"], cfg["train_limit"], cfg["val_limit"], h)


def cross_fitted_predictions(record, data, horizon):
    index = record["config"]["horizons"].index(int(horizon))
    lp = data["lp"][:, index]
    stocks = data["stocks"]
    pred = np.full(len(stocks), -1)
    for fold in record["validation"][horizon]["classification"]["folds"]:
        select = ~np.isin(stocks, fold["fit_stocks"])
        pred[select] = (lp[select] + fold["offsets"]).argmax(1)
    return pred


def paired_intervals(ref, pred, y, stocks, index, draws=1000, block=500):
    # Resample contiguous row blocks independently within stock; keep model/reference paired.
    grouped = []
    for stock in np.unique(stocks):
        ids = np.flatnonzero(stocks == stock)
        blocks = (index[ids] - index[ids][0]) // block
        _, mapping = np.unique(blocks, return_inverse=True)
        matrices = np.zeros((mapping.max() + 1, 2, 9), dtype=int)
        np.add.at(matrices[:, 0], (mapping, 3 * y[ids] + ref[ids]), 1)
        np.add.at(matrices[:, 1], (mapping, 3 * y[ids] + pred[ids]), 1)
        grouped.append(matrices)
    rng = np.random.default_rng(402)
    sample = np.zeros((draws, 2, 9), dtype=int)
    for matrices in grouped:
        indices = rng.integers(len(matrices), size=(draws, len(matrices)))
        sample += matrices[indices].sum(1)
    cm = sample.reshape(draws, 2, 3, 3)
    row, col = cm.sum(-1), cm.sum(-2)
    trace = np.diagonal(cm, axis1=-1, axis2=-2)
    macro_f1 = (2 * trace / np.maximum(row + col, 1)).mean(-1)
    n = row.sum(-1)
    denom = np.sqrt((n ** 2 - (row ** 2).sum(-1)) * (n ** 2 - (col ** 2).sum(-1)))
    mcc = (trace.sum(-1) * n - (row * col).sum(-1)) / np.maximum(denom, 1)
    return {"delta_mcc_bootstrap_95": np.quantile(mcc[:, 1] - mcc[:, 0], [.025, .975]).tolist(),
            "delta_macro_f1_bootstrap_95": np.quantile(
                macro_f1[:, 1] - macro_f1[:, 0], [.025, .975]).tolist()}


def control_for(task):
    if task in {"HD0", "MH0", "SSL0", "REG0", "REG2"}:
        return None
    if task.startswith("MH"):
        return "MH0"
    if task.startswith("SSL"):
        return "SSL0"
    return "HD0"


def analyze(root):
    summarize(root)
    controls, challengers, graph = {}, [], {}
    for path in sorted(root.glob("*/*/*/*/result.json")):
        record = json.loads(path.read_text())
        if record["status"] != "complete":
            continue
        cfg = record["config"]
        task = cfg["experiment"]
        for h, result in record["validation"].items():
            if "classification" not in result:
                continue
            metrics = result["classification"]
            key = comparison_key(cfg, h)
            if task in {"HD0", "MH0", "SSL0"}:
                controls[task, key] = path, record
            ref = control_for(task)
            if ref is not None:
                challengers.append((task, ref, key, h, path, record))
            if task.startswith("HD") and cfg["val_day"] == 7 and cfg["seed"] == 0 and h == "10":
                graph.setdefault(cfg["smoke"], []).append((task,
                    metrics["calibration_raw"]["nll"], metrics["cross_fitted_offsets"]["mcc"]))
    comparisons = []
    for task, ref, key, h, path, record in challengers:
        control = controls.get((ref, key))
        if control is None:
            continue
        ref_path, base = control
        with np.load(path.parent / "validation.npz") as data, np.load(
                ref_path.parent / "validation.npz") as base_data:
            a, b = record["config"]["horizons"].index(int(h)), base["config"]["horizons"].index(int(h))
            if not np.array_equal(data["indices"], base_data["indices"]) or not np.array_equal(
                    data["labels"][:, a], base_data["labels"][:, b]):
                raise ValueError(f"Mismatched validation endpoints: {task}, {ref}, H{h}")
            c = record["validation"][h]["classification"]
            r = base["validation"][h]["classification"]
            delta = {metric: c["cross_fitted_offsets"][metric] - r["cross_fitted_offsets"][metric]
                     for metric in ("macro_f1", "mcc")}
            paired = {} if record["config"]["smoke"] else paired_intervals(
                cross_fitted_predictions(base, base_data, h), cross_fitted_predictions(record, data, h),
                data["labels"][:, a], data["stocks"], data["indices"])
            comparisons.append(dict(experiment=task, control=ref, horizon=int(h), seed=key[0],
                                    day=key[1], smoke=key[3], delta_macro_f1=delta["macro_f1"],
                                    delta_mcc=delta["mcc"], delta_nll=c["calibration_raw"]["nll"]
                                    - r["calibration_raw"]["nll"], **paired))
    (root / "paired_comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    if comparisons:
        with (root / "paired_comparisons.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=sorted({k for row in comparisons for k in row}))
            writer.writeheader()
            writer.writerows(comparisons)
    if graph:
        fig, axs = plt.subplots(len(graph), 2, figsize=(9, 3 * len(graph)), squeeze=False,
                                layout="constrained")
        for (smoke, rows), (ax_nll, ax_mcc) in zip(sorted(graph.items()), axs):
            title = "Smoke subset" if smoke else "Full validation"
            rows.sort()
            labels, nll, mcc = zip(*rows)
            ax_nll.bar(labels, nll, color="#31678e")
            ax_nll.set_title(title + " · NLL")
            ax_mcc.bar(labels, mcc, color="#2b8069")
            ax_mcc.axhline(0, color="#333333", linewidth=.8)
            ax_mcc.set_title(title + " · cross-fitted decision MCC")
        fig.suptitle("R4 validation · day 7 · H10 · seed 0")
        fig.savefig(root / "r4_validation.png", dpi=175)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    analyze(parser.parse_args().result_root)
