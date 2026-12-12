"""Metrics for the raw distribution and the independently fitted decision rule."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.metrics import (average_precision_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)

CLASSES = ("up", "stationary", "down")
GRID = np.linspace(-1, 3, 81)


def decisions(y, pred):
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return dict(accuracy=float((y == pred).mean()), macro_f1=float(f.mean()),
                mcc=float(matthews_corrcoef(y, pred)),
                confusion=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
                per_class={label: dict(precision=p[i], recall=r[i], f1=f[i], support=int(n[i]))
                           for i, label in enumerate(CLASSES)})


def fit_offsets(lp, y, grid):
    best = (-1., 0., 0.)
    for up in grid:
        u = lp[:, 0] + up
        su = u >= lp[:, 1]
        score = np.maximum(u, lp[:, 1])
        for down in grid:
            pred = np.where(lp[:, 2] + down > score, 2, ~su).astype(int)
            cm = np.bincount(y * 3 + pred, minlength=9).reshape(3, 3)
            f1 = (2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean()
            if f1 > best[0]:
                best = (f1, float(up), float(down))
    return np.array([best[1], 0., best[2]])


def offset_predict(lp, offsets):
    return (lp + offsets).argmax(1)


def temperature_apply(lp, temp):
    z = lp / temp
    return z - logsumexp(z, axis=1, keepdims=True)


def temperature_fit(lp, y):
    return float(minimize_scalar(lambda t: -temperature_apply(lp, t)[np.arange(len(y)), y].mean(),
                                 bounds=(.05, 20), method="bounded").x)


def calibration(lp, y):
    prob = np.exp(lp)
    confidence, pred = prob.max(1), prob.argmax(1)
    ece = 0.
    for k in range(15):
        mask = np.minimum((confidence * 15).astype(int), 14) == k
        if mask.any():
            ece += mask.mean() * abs((pred[mask] == y[mask]).mean() - confidence[mask].mean())
    return dict(nll=float(-lp[np.arange(len(y)), y].mean()), ece_15=float(ece),
                brier=float(((prob - np.eye(3)[y]) ** 2).sum(1).mean()))


def auc(metric, labels, score):
    return float(metric(labels, score)) if len(np.unique(labels)) == 2 else None


def classification(lp, y, groups=None, smoke=False, frozen=None):
    moving = y != 1
    log_move = np.logaddexp(lp[:, 0], lp[:, 2])
    report = dict(argmax=decisions(y, lp.argmax(1)), calibration_raw=calibration(lp, y),
                  movement_roc_auc=auc(roc_auc_score, moving, log_move),
                  movement_pr_auc_ap=auc(average_precision_score, moving, log_move),
                  direction_roc_auc_given_actual_move=auc(
                      roc_auc_score, y[moving] == 0, lp[moving, 0] - lp[moving, 2]))
    if frozen is not None:
        report["frozen_offsets"] = decisions(y, offset_predict(lp, frozen["offsets"]))
        report["calibration_frozen"] = calibration(temperature_apply(lp, frozen["temperature"]), y)
        return report
    grid = GRID[::10] if smoke else GRID
    pred = np.full(len(y), -1)
    calibrated = np.empty_like(lp)
    folds = []
    for fit in (groups <= 2, groups >= 3):
        if not fit.any() or fit.all():
            raise ValueError("Cross-fitting requires validation endpoints from both stock groups")
        offsets = fit_offsets(lp[fit], y[fit], grid)
        temp = temperature_fit(lp[fit], y[fit])
        pred[~fit] = offset_predict(lp[~fit], offsets)
        calibrated[~fit] = temperature_apply(lp[~fit], temp)
        folds.append(dict(fit_stocks=np.unique(groups[fit]).tolist(), offsets=offsets.tolist(),
                          temperature=temp))
    report["cross_fitted_offsets"] = decisions(y, pred)
    report["calibration_cross_fitted"] = calibration(calibrated, y)
    report["folds"] = folds
    report["validation_fitted"] = dict(offsets=fit_offsets(lp, y, grid).tolist(),
                                        temperature=temperature_fit(lp, y))
    return report


def regression(pred, truth, spread):
    error = pred - truth
    rho = spearmanr(pred, truth).statistic if np.ptp(pred) and np.ptp(truth) else None
    trade = np.abs(pred) > spread / 2
    pnl = np.where(trade, np.sign(pred) * truth - spread / 2, 0.)
    return dict(mae_bps=float(np.abs(error).mean()), rmse_bps=float(np.sqrt((error ** 2).mean())),
                spearman=float(rho) if rho is not None else None,
                sign_accuracy=float((np.sign(pred) == np.sign(truth)).mean()),
                trade_coverage=float(trade.mean()), entry_half_spread_proxy_bps=float(pnl.mean()))


def quantile_metrics(pred, truth, spread):
    below = truth[:, None] <= pred
    residual = truth[:, None] - pred
    tau = np.array([.1, .5, .9])
    pinball = np.maximum(tau * residual, (tau - 1) * residual)
    return dict(quantiles=tau.tolist(), marginal_fraction_at_or_below=below.mean(0).tolist(),
                pinball_bps=pinball.mean(0).tolist(),
                central_80_coverage=float((below[:, 2] & (truth >= pred[:, 0])).mean()),
                crossing_rate=float((np.diff(pred, axis=1) < 0).any(1).mean()),
                median=regression(pred[:, 1], truth, spread))
