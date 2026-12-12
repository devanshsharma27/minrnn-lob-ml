"""Common-endpoint strict-forward data preparation."""
import re

import numpy as np
import torch

from minrnn.protocols import load_day_segments, load_fi2010_protocol

from .models import SSL_NEXT


def prepare(args, horizons, support):
    segments = load_day_segments(args.segments)
    assert all(s["exact_stock"] for s in segments if s["day"] <= 7)
    base = val = historical = None
    thresholds = []
    for horizon in horizons:
        tr, va, te, info = load_fi2010_protocol(
            args.data, horizon, 100, protocol="days6_7_8-10", day_segments=segments,
            feature_set="f3", label_alignment="forward", purge="conservative",
            train_last_day=args.val_day - 1, val_day=args.val_day,
            support_horizon=support, return_targets=True, exact_test_only=True,
            include_test=args.historical)
        if base is None:
            base, val, historical = tr, va, te
            for split, name in zip((base, val, historical), ("train", "val", "test")):
                if split is None:
                    continue
                split.groups = np.full(len(split.labels), -1, dtype=np.int32)
                for segment in info["segments"][name]:
                    match = re.search(r" stock (\d+)$", segment["source"])
                    stock = int(match[1])
                    start = max(0, segment["offset"] - 99)
                    stop = segment["offset"] + segment["n_rows"] - 99
                    split.groups[start:stop] = stock
                assert (split.groups[split.index.numpy()] >= 0).all()
                split.y = []
                split.returns = []
        thresholds.append(info["forward_threshold"])
        for target, current in zip((base, val, historical), (tr, va, te)):
            if target is None:
                continue
            torch.testing.assert_close(target.index, current.index, rtol=0, atol=0)
            target.y.append(current.labels)
            target.returns.append(torch.from_numpy(current.targets["returns"][99:] * 1e4))
    for split in (base, val, historical):
        if split is None:
            continue
        split.y = torch.stack(split.y, 1)
        split.returns = torch.stack(split.returns, 1).float()
        split.spread = split.targets["spread"][99:] * 1e4
        # Longest purge also guarantees the next state is inside the same stock-day.
        split.next_features = split.X[100:, SSL_NEXT]
        assert torch.isfinite(split.returns[split.index]).all()
    r = base.returns[base.index]
    # Zero is meaningful and often dominant. Estimate scale from genuine movers.
    # Ignore floating-point dust under one millionth of a basis point.
    magnitudes = [col[col > 1e-6] for col in r.abs().T]
    scale = torch.stack([col.quantile(.75).clamp_min(.01) if len(col) else r.new_tensor(.01)
                         for col in magnitudes])
    norm = dict(mu=info["mu"].tolist(), sd=info["sd"].tolist(), thresholds=thresholds,
                scale_bps=scale.tolist(), purge_rows=info["purge_rows"],
                stored_rows=[h // 10 for h in horizons])
    return base, val, historical, norm


def batches(split, indices, batch_size, device):
    for index in indices.split(batch_size):
        x = split.windows[index].transpose(1, 2).contiguous()
        yield index, x.to(device)


def validation_indices(split, limit, seed):
    if not limit or limit >= len(split.index):
        return split.index
    # Uniform fixed sample with preserved file ordering. Identical across methods.
    rng = torch.Generator().manual_seed(seed)
    return split.index[torch.randperm(len(split.index), generator=rng)[:limit].sort().values]
