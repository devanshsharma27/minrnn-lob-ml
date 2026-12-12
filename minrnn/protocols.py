"""
Selectable FI-2010 experimental protocols (added by the 2026-12 data audit).

`minrnn.data.load_fi2010` is NOT modified.  This module offers:

  protocol="historical"  delegates to minrnn.data.load_fi2010 unchanged (bit-identical splits),
                         and can also return the explicit per-window index table for auditing.
  protocol="days7_8_9-10"  (proposed, implementable with the four released files)
                         train = Train_CF_7 (days 1-7), validation = Test_CF_7 (day 8),
                         test  = Test_CF_8 + Test_CF_9 (days 9-10).
                         Windows are built independently inside every segment (never across a file
                         or a candidate stock boundary), and the last `purge` labels of every segment
                         are dropped (their nominal future support would leave the segment).
  protocol="days6_7_8-10"  the originally requested split (train days 1-6, val day 7, test 8-10).
                         Needs day boundaries inside Train_CF_7, which the released four files do not
                         contain.  Pass `day_segments=` (a list of segment dicts recovered from the
                         official earlier folds); otherwise a ValueError explains why it cannot run.

Normalisation (z-score) is always fitted on the training partition only, on the rows that are
actually covered by at least one training window.
"""
import json
import os

import numpy as np
import torch

from .data import HORIZONS, TEST_FILES, TRAIN_FILE, WindowedSplit, _t, load_fi2010
from .features import apply_norm, featurize, fit_norm

FILE_DAYS = {TRAIN_FILE: "1-7", TEST_FILES[0]: "8", TEST_FILES[1]: "9", TEST_FILES[2]: "10"}
LABEL_ROW_K = {10: 1, 20: 2, 30: 3, 50: 5, 100: 10}       # stored-row horizon in the shipped files
PURGE_MODES = ("none", "empirical", "nominal", "conservative")
# Audit finding (results/data_audit/label_support_analysis.json): the shipped label stored at row t is best
# reproduced by a smoothed mid-price change whose reference row is t - s, s = REALIGN_SHIFT[h].  The
# "realigned" option reads the label for a window ending at t from row t + s, so that its empirical support
# becomes [t, t + k]: reference = window end, future = the next k rows (the paper's Eq. 8 orientation).
REALIGN_SHIFT = {10: 1, 20: 1, 30: 2, 50: 4, 100: 9}
LABEL_ALIGNMENTS = ("shipped", "realigned", "forward")
# "forward": labels recomputed from stored mid-prices, strictly forward-looking (paper Eq. 8 on stored rows):
#   l_t = mean(mid[t+1 .. t+k]) / mid[t] - 1,  k = LABEL_ROW_K[h] rows,  computed inside each segment only,
#   up if l_t > theta, down if l_t < -theta, else stationary; theta fitted on TRAINING windows only.


def purge_rows(horizon, mode, alignment="shipped"):
    """Future-support length (stored rows) assumed for the label of `horizon` (10/20/30/50/100).

    empirical    : 1 row  (audit: label predictability saturates once row t+1 is visible)
    nominal      : k rows with k = 1/2/3/5/10 (Ntakaris et al. Eq. 8 applied to stored rows)
    conservative : 10k = 10/20/30/50/100 rows (literature reading: horizon counted in rows)
    """
    if mode not in PURGE_MODES:
        raise ValueError(f"purge mode must be one of {PURGE_MODES}")
    k = LABEL_ROW_K[horizon]
    emp = 1 if alignment == "shipped" else k      # realigned/forward label support = rows t+1..t+k
    return {"none": 0, "empirical": emp, "nominal": k, "conservative": 10 * k}[mode]


class IndexedSplit(WindowedSplit):
    """Same batching as WindowedSplit, but with an explicit list of window end rows."""

    def __init__(self, X, y, T, end_rows):
        self.X, self.T = X, T
        self.windows = X.unfold(0, T, 1)
        self.labels = y[T - 1:]
        self.index = torch.as_tensor(np.asarray(end_rows, dtype=np.int64) - (T - 1))


def candidate_stock_breaks(lob, jump=0.03):
    """HEURISTIC stock boundaries: rows where |log mid change| from the previous row exceeds `jump`.
    These are candidates, not metadata.  Treating them as boundaries can only remove windows."""
    mid = 0.5 * (np.asarray(lob[0], np.float64) + np.asarray(lob[2], np.float64))
    return (np.nonzero(np.abs(np.diff(np.log(mid))) > jump)[0] + 1).tolist()


def segment_windows(n, T, purge, breaks=()):
    """End rows of windows of length T inside [0, n) that do not straddle any break and whose
    label lies at least `purge` rows before the end of its segment.  Returns (ends, seg_id)."""
    cuts = [0] + sorted(b for b in set(breaks) if 0 < b < n) + [n]
    ends, seg = [], []
    for s, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        e = np.arange(a + T - 1, b - purge)
        ends.append(e)
        seg.append(np.full(len(e), s))
    return np.concatenate(ends).astype(np.int64), np.concatenate(seg).astype(np.int64), cuts


def _load(data_dir, name):
    return np.load(os.path.join(data_dir, name))


def load_fi2010_protocol(data_dir, horizon=10, T=100, protocol="historical", purge="conservative",
                         stock_breaks="heuristic", day_segments=None, levels=10, feature_set="raw",
                         return_tables=False, label_alignment="shipped", forward_threshold="match_shipped",
                         train_last_day=6, val_day=7, *, support_horizon=None, return_targets=False,
                         exact_test_only=False, include_test=True):
    """forward_threshold (label_alignment='forward'): 'match_shipped' = training quantile of |l_t| that gives the
    same training stationary share as the shipped labels at this horizon; or a float threshold."""
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {list(HORIZONS)}")
    if label_alignment not in LABEL_ALIGNMENTS:
        raise ValueError(f"label_alignment must be one of {LABEL_ALIGNMENTS}")
    if support_horizon is not None and (support_horizon not in HORIZONS or support_horizon < horizon):
        raise ValueError("Support horizon must be a supported horizon at least as long as the target")
    if protocol == "historical":
        if label_alignment != "shipped":
            raise ValueError("historical protocol is kept exactly as run: label_alignment='shipped' only")
        out = load_fi2010(data_dir, horizon, T, levels=levels, feature_set=feature_set)
        out[3]["protocol"] = "historical"
        return out if not return_tables else (*out, historical_tables(data_dir, horizon, T))
    if protocol == "days6_7_8-10" and day_segments is None:
        raise ValueError("protocol days6_7_8-10 needs day boundaries inside Train_CF_7; the released "
                         "Train/Test_CF_7..9 files do not contain them. Recover them from the official "
                         "earlier folds (Train_CF_1..6 / Test_CF_1..6) and pass day_segments=.")
    if protocol not in ("days7_8_9-10", "days6_7_8-10"):
        raise ValueError(protocol)
    if feature_set in ("f1", "f2", "f3") and protocol != "days6_7_8-10":
        raise ValueError("feature sets f1/f2/f3 use row-to-row differences and rolling statistics; they need "
                         "exact stock x day segments (protocol days6_7_8-10)")
    if protocol == "days6_7_8-10" and not (1 <= train_last_day < val_day <= 7):
        raise ValueError("rolling folds: need 1 <= train_last_day < val_day <= 7 (days 8-10 are test)")

    r = 40 + HORIZONS[horizon]
    P = purge_rows(support_horizon or horizon, purge, label_alignment)
    sh = REALIGN_SHIFT[horizon] if label_alignment == "realigned" else 0
    kf = LABEL_ROW_K[horizon] if label_alignment == "forward" else 0
    parts = {"train": [], "val": [], "test": []}
    if protocol == "days7_8_9-10":
        assign = {TRAIN_FILE: "train", TEST_FILES[0]: "val", TEST_FILES[1]: "test", TEST_FILES[2]: "test"}
        for f in [TRAIN_FILE] + TEST_FILES:
            if not include_test and assign[f] == "test":
                continue
            a = _load(data_dir, f)
            br = candidate_stock_breaks(a) if stock_breaks == "heuristic" else []
            parts[assign[f]].append((f, a, br, None))
    else:   # day_segments: [{"file","start","end","day","stock"(opt),"exact_stock"(opt)}]
        cache, covered = {}, set()
        for sg in sorted(day_segments, key=lambda g: (int(g["day"]), g["file"], g["start"])):
            f = sg["file"]
            d = int(sg["day"])
            part = ("train" if d <= train_last_day else "val" if d == val_day
                    else "test" if d >= 8 else None)      # days between train_last_day and val_day: unused
            if part is None or (part == "test" and (not include_test or
                    (exact_test_only and not sg.get("exact_stock", False)))):
                continue
            if f not in cache:
                cache[f] = _load(data_dir, f)
            covered.add(f)
            sub = cache[f][:, sg["start"]:sg["end"]]
            exact = bool(sg.get("exact_stock", False))
            br = [] if exact or stock_breaks != "heuristic" else candidate_stock_breaks(sub)
            label = f"{f}[{sg['start']}:{sg['end']}] day {d}" + (f" stock {sg['stock']}" if "stock" in sg else "")
            parts[part].append((label, sub, br, d))
        for f in TEST_FILES:
            if not include_test or exact_test_only or f in covered:
                continue
            a = _load(data_dir, f)
            br = candidate_stock_breaks(a) if stock_breaks == "heuristic" else []
            parts["test"].append((f, a, br, None))

    built, tables, targets = {}, {}, {}
    for name, items in parts.items():
        if not items:
            continue
        X, Y, E, RET, mids, spreads, rows, off = [], [], [], [], [], [], [], 0
        for src, a, br, _d in items:
            raw = np.asarray(a[:40]).T.astype(np.float64).reshape(-1, 10, 4)
            n = raw.shape[0]
            ends, seg, cuts = segment_windows(n, T, max(P, sh, kf), br)
            if kf:                     # forward returns computed inside each segment only
                mid = 0.5 * (raw[:, 0, 0] + raw[:, 0, 2])
                ret = np.full(n, np.nan)
                for c0, c1 in zip(cuts[:-1], cuts[1:]):
                    m = mid[c0:c1]
                    if len(m) > kf:
                        cs = np.concatenate([[0.0], np.cumsum(m)])
                        t = np.arange(len(m) - kf)
                        ret[c0 + t] = (cs[t + kf + 1] - cs[t + 1]) / kf / m[t] - 1.0
                RET.append(ret)
                if return_targets:
                    mids.append(mid)
                    spreads.append((raw[:, 0, 0] - raw[:, 0, 2]) / mid)
            y = np.asarray(a[r]).astype(np.int64) - 1
            if sh:                     # label for a window ending at t comes from row t + sh (same segment)
                y2 = np.full(n, -1, np.int64)
                for c0, c1 in zip(cuts[:-1], cuts[1:]):
                    y2[c0:c1 - sh] = y[c0 + sh:c1]
                y = y2
            X.append(featurize(raw, levels, feature_set))
            Y.append(y)
            E.append(ends + off)
            rows.append({"source": src, "offset": off, "n_rows": n, "cuts": cuts,
                         "n_windows": int(len(ends))})
            off += n
        built[name] = (np.concatenate(X), np.concatenate(Y), np.concatenate(E))
        if kf:
            built[name] = built[name] + (np.concatenate(RET),)
            if return_targets:
                targets[name] = {"returns": built[name][-1], "spread": np.concatenate(spreads),
                                 "mid": np.concatenate(mids)}
        tables[name] = rows

    theta = None
    if kf:
        _, ys, es, rs = built["train"]
        rtr = rs[es]
        if forward_threshold == "match_shipped":
            share = float(np.mean(ys[es] == 1))       # shipped training stationary share (same windows)
            theta = float(np.quantile(np.abs(rtr), share))
        else:
            theta = float(forward_threshold)
        for name in built:
            X, _y, e, r_ = built[name]
            y = np.full(len(r_), -1, np.int64)
            ok = ~np.isnan(r_)
            y[ok] = 1
            y[ok & (r_ > theta)] = 0
            y[ok & (r_ < -theta)] = 2
            assert np.all(y[e] >= 0), "forward label missing for an eligible window"
            built[name] = (X, y, e)

    Xa, ya, ea = built["train"]
    covered = np.zeros(len(Xa), bool)
    for e in ea:                      # rows inside at least one training window
        covered[e - T + 1:e + 1] = True
    mu, sd = fit_norm(Xa[covered])
    splits = {}
    for name, (X, y, e) in built.items():
        split = IndexedSplit(_t(apply_norm(X, mu, sd)), _t(y), T, e)
        if name in targets:
            split.targets = targets[name]
        splits[name] = split
    info = {"mu": mu, "sd": sd, "levels": levels, "feature_set": feature_set,
            "n_features": Xa.shape[1], "label_thr": 0.002, "source": "fi2010",
            "protocol": protocol, "purge_mode": purge, "purge_rows": P,
            "label_alignment": label_alignment, "label_shift_rows": sh, "stock_breaks": stock_breaks,
            "forward_k_rows": kf, "forward_threshold": theta,
            "train_days": [1, train_last_day] if protocol == "days6_7_8-10" else None,
            "val_day": val_day if protocol == "days6_7_8-10" else None,
            "segments": tables}
    out = (splits["train"], splits["val"], splits.get("test"), info)
    return out if not return_tables else (*out, tables)


def historical_tables(data_dir, horizon=10, T=100, val_frac=0.2):
    """Explicit window table for the historical protocol, derived from the same arithmetic as
    load_fi2010 (verified against it by tests/test_data_audit.py)."""
    n_train_file = _load(data_dir, TRAIN_FILE).shape[1]
    n_tr = int(n_train_file * (1 - val_frac))
    test_lens = [_load(data_dir, f).shape[1] for f in TEST_FILES]
    return {"train": {"rows": [0, n_tr], "source": TRAIN_FILE, "n_windows": n_tr - T + 1},
            "val": {"rows": [n_tr, n_train_file], "source": TRAIN_FILE,
                    "n_windows": n_train_file - n_tr - T + 1},
            "test": {"rows": [0, sum(test_lens)], "source": "+".join(TEST_FILES),
                     "file_lengths": test_lens, "n_windows": sum(test_lens) - T + 1}}


def load_day_segments(path):
    """Segments written by scripts/data_audit/recover_segments.py (list of dicts, see that script)."""
    with open(path) as f:
        obj = json.load(f)
    return obj["segments"] if isinstance(obj, dict) else obj


def save_segments(path, segments):
    with open(path, "w") as f:
        json.dump(segments, f, indent=1)
