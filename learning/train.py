"""Run the assigned FI-2010 learning experiments from the repository root."""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn import functional as F

from minrnn.data import TRAIN_FILE, WindowedSplit
from minrnn.features import apply_norm, featurize, valid_rows
from scripts.ablation.macs import count_macs

from .data import batches, prepare, validation_indices
from .evaluate import classification, quantile_metrics, regression
from .models import HORIZONS, MOVEMENT, Forecast, Hierarchy, pinball, ssl_loss

SUITES = {
    "R4": ("HD0", "HD1", "HD2", "HD3", "HD4", "HD5", "HD6"),
    "R5": ("MH0", "MH1", "MH2", "MH3"),
    "R7": ("REG0", "REG1-x0.25", "REG1-x1", "REG1-x4", "REG2"),
    "R11": ("SSL0", "SSL1", "SSL2", "SSL3", "SSL4"),
}
ARCHIVE = Path("results/features_neural_k10_s0/mingru_F3_T100")
FI2010_DIGESTS = {
    "10e026fc8e726663cfd9b545733d7f69c5a2c3a971bacb44ceae49676fcf423f",
    "ceca4ea44c5fa9c4513f36d7b2b0f8557d842723fcf27f3fcf4585a5890c5963",
    "e6026bee2002070362370d003bb06c03ddfb88408d8b8c1d25c69c482c176819",
    "22ad3b3c1ef8bc29cca74a216991234f200642de6f4c10a0bd116281dda53",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_torch(payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def write_json(payload, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def sigmoid_scores(tree, split, index):
    return tree.decision_function(split.windows[index, :, -1][:, MOVEMENT].numpy())


def evaluate_neural(model, split, ids, args, tree=None):
    out = {}
    model.eval()
    with torch.inference_mode():
        for _, x in batches(split, ids, args.batch, args.device):
            if isinstance(model, Hierarchy):
                values = {"head_scores": model(x)}
            else:
                values = model(x, training_heads=model.regressor is not None)
            for k, array in values.items():
                out.setdefault(k, []).append(array.cpu())
    out = {k: torch.cat(v) for k, v in out.items()}
    if "head_scores" in out:
        raw = out.pop("head_scores")
        if tree is not None:
            raw[:, 0] = torch.from_numpy(sigmoid_scores(tree, split, ids))
        out["lp"] = model.log_prob(raw).unsqueeze(1).numpy()
    if "logits" in out:
        out["lp"] = out.pop("logits").log_softmax(-1).numpy()
    return out


def start_optimizer(model, args, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    warm = max(1, int(.1 * steps))

    def schedule(step):
        if step < warm:
            return (step + 1) / warm
        return .5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, schedule)


def external_split(args, norm):
    if args.external is None:
        return None
    manifest = json.loads(args.external.read_text())
    if not manifest.get("provenance") or manifest.get("independent_development_data") is not True:
        raise ValueError("SSL4 requires documented provenance and independent development-only data")
    entries = manifest["segments"]
    if not entries:
        raise ValueError("SSL4 requires at least one independently sourced stock-day")
    all_x, all_groups = [], []
    known = FI2010_DIGESTS | {args.data_hashes[TRAIN_FILE]}

    def fingerprints(book):
        # Rounded top-quote ratio fingerprints are invariant to DecPre price scaling.
        top = book[:, 0, [0, 2]].astype(np.float64)
        ratio = np.round(np.log(top[:, 0] / top[:, 1]), 8)
        return {
            window.tobytes()
            for window in np.lib.stride_tricks.sliding_window_view(ratio, 32)
            if np.ptp(window) > 0
        }

    fi_patterns = set()
    from minrnn.protocols import load_day_segments
    fi_book = np.load(args.data / TRAIN_FILE, mmap_mode="r")[:40].T.reshape(-1, 10, 4)
    for segment in load_day_segments(args.segments):
        if segment["file"] == TRAIN_FILE and segment["day"] < args.val_day:
            fi_patterns.update(fingerprints(fi_book[segment["start"]:segment["end"]]))

    for group, entry in enumerate(entries):
        path = args.external.parent / entry["file"]
        digest = sha(path)
        if digest != entry["sha256"] or digest in known:
            raise ValueError(f"Unverified, duplicated or FI-2010 input: {path.name}")
        known.add(digest)
        raw = np.load(path, allow_pickle=False)
        if (raw.ndim != 3 or raw.shape[1:] != (10, 4) or len(raw) < 100 or
                not np.isfinite(raw).all() or not valid_rows(raw).all()):
            raise ValueError(f"Expected valid [rows, 10, 4] stock-day: {path.name}")
        external_patterns = fingerprints(raw)
        if external_patterns and len(external_patterns & fi_patterns) / len(external_patterns) > .05:
            raise ValueError(f"Potential overlap with FI-2010: {path.name}")
        all_x.append(featurize(raw, 10, "f3"))
        all_groups.extend([group] * len(raw))
    x = torch.from_numpy(apply_norm(np.concatenate(all_x), np.array(norm["mu"]),
                                   np.array(norm["sd"])).astype(np.float32))
    return WindowedSplit(x, torch.zeros(len(x), dtype=torch.long), 100,
                         np.asarray(all_groups))


def pretrain(encoder, task, split, args, folder, config):
    head = nn.Linear(64, 4 if task == "SSL2" else 32 if task == "SSL3" else 40)
    network = nn.ModuleList([encoder, head]).to(args.device)
    n = min(len(split), args.train_limit or len(split))
    opt, sched = start_optimizer(network, args, math.ceil(n / args.batch) * args.ssl_epochs)
    path = folder / "pretrain-last.pt"
    history = []
    if path.exists():
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck["config"] != config:
            raise ValueError("Pretraining resume configuration differs")
        network.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        history = ck["history"]
    for epoch in range(len(history), args.ssl_epochs):
        start = time.perf_counter()
        torch.manual_seed(args.seed + 10000 + epoch)
        order = torch.Generator().manual_seed(args.seed + 10000 + epoch)
        rng = torch.Generator(device=args.device).manual_seed(args.seed + 10000 + epoch)
        ids = split.index[torch.randperm(len(split), generator=order)[:n]]
        train_loss = 0.
        for index, x in batches(split, ids, args.batch, args.device):
            next_features = split.next_features[index].to(args.device) if task == "SSL2" else None
            loss = ssl_loss(encoder, head, task, x, next_features, rng,
                            index.to(args.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.)
            opt.step()
            sched.step()
            train_loss += loss.item() * len(index) / n
        history.append(dict(loss=train_loss, seconds=time.perf_counter() - start))
        atomic_torch(dict(config=config, weights=network.state_dict(),
                          optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                          history=history), path)
    return history


def entropy_weights(labels):
    prior = F.one_hot(labels, 3).float().mean(0)
    entropy = (-(prior * prior.clamp_min(1e-12).log()).sum(-1)).clamp_min(.01)
    weights = entropy.reciprocal()
    return weights / weights.mean()


def objective(model, task, train, scale, args):
    if isinstance(model, Hierarchy):
        return lambda x, i: model.loss(model(x), train.y[i, 0].to(args.device))
    horizon_weights = entropy_weights(train.y[train.index]).to(args.device) if task == "MH2" else None

    def terms(x, i):
        output = model(x)
        ce = ret = None
        if "logits" in output:
            y = train.y[i].to(args.device)
            losses = -output["logits"].log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
            ce = (losses * horizon_weights if horizon_weights is not None else losses).mean()
        if "return" in output:
            ret = F.smooth_l1_loss(output["return"], train.returns[i].to(args.device) / scale)
        return output, ce, ret

    weight = None
    if task.startswith("REG1"):
        rng = torch.Generator().manual_seed(args.seed + 712)
        ids = train.index[torch.randperm(len(train), generator=rng)[:args.batch]]
        i, x = next(batches(train, ids, args.batch, args.device))
        _, ce, ret = terms(x, i)
        shared = model.encoder.embed.weight
        ce_norm = torch.autograd.grad(ce, shared, retain_graph=True)[0].norm().item()
        ret_norm = torch.autograd.grad(ret, shared)[0].norm().item()
        weight = ce_norm / max(ret_norm, 1e-8) * float(task.split("x")[1])

    def loss(x, i):
        output, ce, ret = terms(x, i)
        if task == "REG0":
            return ret
        if task.startswith("REG1"):
            return ce + weight * ret
        if task == "REG2":
            return pinball(output["quantiles"], train.returns[i].to(args.device) / scale)
        if task == "MH3":
            future = train.X[i + 100][:, (43, 49, 53)].to(args.device)
            magnitude = train.returns[i, 0].abs().to(args.device) / scale[0]
            aux = torch.column_stack((magnitude, future))
            return ce + .25 * F.smooth_l1_loss(output["aux"], aux)
        return ce

    loss.regression_weight = weight
    return loss


def score(output, split, ids, scale):
    if "lp" in output:
        y = split.y[ids].numpy()
        return float(-np.take_along_axis(output["lp"], y[..., None], axis=-1).mean())
    truth = split.returns[ids] / scale
    if "return" in output:
        return F.smooth_l1_loss(output["return"], truth).item()
    return pinball(output["quantiles"], truth).item()


def model_for(task, horizons):
    n = len(horizons)
    if task.startswith("HD"):
        return Hierarchy(task)
    if task == "REG0":
        return Forecast(0, returns=n)
    if task == "REG2":
        return Forecast(0, quantiles=n)
    return Forecast(n, returns=n if task.startswith("REG1") else 0,
                    auxiliary=4 if task == "MH3" else 0)


def archived_control(args, model, norm, train, val):
    enabled = (args.reuse_hd0 and not args.smoke and args.seed == 0 and args.val_day == 7
               and args.horizon == 10 and args.epochs == 20 and args.batch == 256)
    if not enabled:
        return None
    payload = json.loads(ARCHIVE.with_suffix(".json").read_text())
    assert payload["select_by"] == "val_nll" and payload["args"]["label_alignment"] == "forward"
    assert args.data_hashes[TRAIN_FILE] == "22ad3b3c1ef8bc29cca74a216991691234f200642de6f4c10a0bd116281dda53"
    assert payload["n_windows"]["train"] == len(train) and payload["n_windows"]["val"] == len(val)
    source_commit = "725c201cedf26ead5ac949f9215bc8c1a998b09e"
    assert (ARCHIVE.with_suffix(".pt")).read_bytes() == subprocess.check_output(
        ["git", "show", f"{source_commit}:{ARCHIVE}.pt"])
    ck = torch.load(ARCHIVE.with_suffix(".pt"), weights_only=False, map_location="cpu")
    np.testing.assert_allclose(norm["mu"], ck["mu"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(norm["sd"], ck["sd"], rtol=1e-5, atol=1e-6)
    model.shared.load_state_dict(ck["model_state"])
    return payload, int(ck["epoch"])


def fit_tree(train, args, folder):
    start = time.perf_counter()
    rng = torch.Generator().manual_seed(args.seed)
    n = min(len(train), args.train_limit or len(train))
    ids = train.index[torch.randperm(len(train), generator=rng)[:n]]
    tree = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=8, early_stopping=False,
                                          random_state=args.seed)
    tree.fit(train.windows[ids, :, -1][:, MOVEMENT].numpy(), train.y[ids, 0].numpy() != 1)
    tmp = folder / "movement.tmp"
    joblib.dump(tree, tmp)
    os.replace(tmp, folder / "movement.joblib")
    return tree, time.perf_counter() - start


def deployment_cost(model, tree):
    if isinstance(model, Hierarchy):
        if hasattr(model, "shared"):
            encoders = [(model.shared, 54)]
        elif model.movement is None:
            encoders = [(model.direction, 54)]
        else:
            width = 7 if model.experiment == "HD5" else 54
            encoders = [(model.movement, width), (model.direction, width)]
        deploy_params = sum(p.numel() for p in model.parameters())
        head_macs = 0
    else:
        encoders = [(model.encoder, 54)]
        deploy_params = model.deployment_parameters()
        head_macs = 64 * sum(head.out_features for head in
                             (model.classifier, model.quantiles,
                              model.regressor if model.classifier is None else None)
                             if head is not None)
    costs = [count_macs(m, T=100, n_features=width) for m, width in encoders]
    result = dict(training_parameters=sum(p.numel() for p in model.parameters()),
                  deployment_neural_parameters=deploy_params,
                  window_linear_conv_macs=sum(x["total"] for x in costs) + head_macs,
                  streaming_linear_conv_macs_per_event=sum(
                      x["streaming_per_event"] for x in costs) + head_macs)
    if tree is not None:
        nodes = [stage[0].nodes for stage in tree._predictors]
        result.update(tree_count=len(nodes), tree_nodes=sum(map(len, nodes)),
                      tree_max_comparisons_per_event=sum(n["depth"].max().item() for n in nodes))
    return result


def reports(output, split, ids, horizons, norm, train, args, frozen=None, ridge=None):
    final = {}
    for j, h in enumerate(horizons):
        key = str(h)
        result = {}
        final[key] = result
        if "lp" in output:
            result["classification"] = classification(
                output["lp"][:, j], split.y[ids, j].numpy(), split.groups[ids], smoke=args.smoke,
                frozen=frozen[key]["classification"]["validation_fitted"] if frozen else None)
        if "return" in output or "quantiles" in output:
            truth = split.returns[ids, j].numpy()
            spread = split.spread[ids.numpy()]
            scale = norm["scale_bps"][j]
            if "return" in output:
                result["regression"] = regression(output["return"][:, j].numpy() * scale, truth, spread)
            else:
                result["quantile"] = quantile_metrics(
                    output["quantiles"][:, j].numpy() * scale, truth, spread)
                unconditional = train.returns[train.index, j].quantile(
                    torch.tensor([.1, .5, .9])).numpy()
                result["unconditional_training_quantile_baseline"] = quantile_metrics(
                    np.broadcast_to(unconditional, (len(truth), 3)), truth, spread)
            result["zero_regression_baseline"] = regression(np.zeros_like(truth), truth, spread)
            result["ridge_regression_baseline"] = regression(ridge[:, j], truth, spread)
    return final


def subset(split, column):
    if split is None:
        return None
    view = SimpleNamespace(**vars(split))
    view.y = split.y[:, column:column + 1]
    view.returns = split.returns[:, column:column + 1]
    return view


def save_predictions(path, output, split, ids):
    np.savez_compressed(path, indices=ids.numpy(), stocks=split.groups[ids],
                        labels=split.y[ids].numpy(), returns_bps=split.returns[ids].numpy(),
                        **{k: np.asarray(v) for k, v in output.items()})


def evaluate_frozen(model, folder, train, historical, norm, completed, args):
    ck = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(ck["weights"])
    tree = joblib.load(folder / "movement.joblib") if (folder / "movement.joblib").is_file() else None
    ids = historical.index
    predictions = evaluate_neural(model, historical, ids, args, tree)
    ridge = None
    if "return" in predictions or "quantiles" in predictions:
        ridge = Ridge(alpha=1.).fit(train.windows[train.index, :, -1].numpy(),
                                    train.returns[train.index].numpy())
        ridge = ridge.predict(historical.windows[ids, :, -1].numpy()).reshape(len(ids), -1)
    results = reports(predictions, historical, ids, ck["config"]["horizons"], norm, train, args,
                      frozen=completed["validation"], ridge=ridge)
    save_predictions(folder / "historical_exact_days8_9.npz", predictions, historical, ids)
    write_json(dict(checkpoint_sha256=sha(folder / "best.pt"), device=args.device,
                    inputs=args.data_hashes, endpoints=len(ids), historical_exact_days_8_9=results),
               folder / "historical.json")


def run(task, horizons, support, data, args, suite):
    train, val, historical, norm = data
    folder = args.output / suite / ("smoke" if args.smoke else "full") / (
        f"day{args.val_day}_seed{args.seed}_H{'-'.join(map(str, horizons))}_P{support}") / task
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(experiment=task, horizons=list(horizons), support=support,
                  data={k: v for k, v in args.data_hashes.items() if not k.startswith("Test")},
                  code=args.code_hashes, external=args.external_hash if task == "SSL4" else None,
                  smoke=args.smoke, val_day=args.val_day, seed=args.seed, epochs=args.epochs,
                  ssl_epochs=args.ssl_epochs if task.startswith("SSL") else None,
                  train_limit=args.train_limit, val_limit=args.val_limit, batch=args.batch,
                  device=args.device, torch=str(torch.__version__),
                  reuse_hd0=args.reuse_hd0 if task == "HD0" else None,
                  gpu_name=torch.cuda.get_device_name() if args.device == "cuda" else None)
    record = folder / "result.json"
    if args.historical:
        if not record.is_file() or json.loads(record.read_text())["status"] != "complete":
            raise ValueError(f"Complete and freeze {task} on development data first")
        old = json.loads(record.read_text())
        if any(old["config"][k] != config[k] for k in
               ("experiment", "horizons", "support", "data", "seed", "val_day", "smoke", "code")):
            raise ValueError(f"Frozen result configuration differs: {folder}")
        evaluate_frozen(model_for(task, horizons).to(args.device), folder, train, historical,
                        norm, old, args)
        return
    if task == "SSL4" and args.external is None:
        write_json(dict(config=config, status="blocked",
                        reason="Independent, provenance-verified development-only data required."),
                   folder / "result.json")
        print("SSL4 pending independent development data", flush=True)
        return
    if record.exists():
        old = json.loads(record.read_text())
        if old["status"] == "complete":
            if old["config"] != config:
                raise ValueError(f"Completed run has different configuration: {folder}")
            print(f"{task} already complete at {folder}", flush=True)
            return
    val_ids = validation_indices(val, args.val_limit, args.seed)
    print(f"{task} H{horizons} train={len(train.index):,} val={len(val_ids):,}", flush=True)
    torch.manual_seed(args.seed)
    model = model_for(task, horizons).to(args.device)
    model_scale = torch.tensor(norm["scale_bps"], device=args.device)
    cpu_scale = model_scale.cpu()
    loss = objective(model, task, train, model_scale, args)
    archive = archived_control(args, model, norm, train, val) if task == "HD0" else None
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    latest = folder / "last.pt"
    tree, tree_seconds = None, 0.
    if task == "HD6":
        tree_path = folder / "movement.joblib"
        if latest.exists() and tree_path.exists():
            tree = joblib.load(tree_path)
        else:
            tree, tree_seconds = fit_tree(train, args, folder)

    prehistory = []
    if task in {"SSL1", "SSL2", "SSL3", "SSL4"} and not latest.exists():
        ssl_data = external_split(args, norm) if task == "SSL4" else train
        prehistory = pretrain(model.encoder, task, ssl_data, args, folder, config)
    n = min(len(train.index), args.train_limit or len(train.index))
    opt, sched = start_optimizer(model, args, math.ceil(n / args.batch) * args.epochs)
    best_score, best_epoch, best_state, history = math.inf, 0, None, []
    order = torch.Generator().manual_seed(args.seed)
    if prehistory:
        torch.manual_seed(args.seed)
    if latest.exists() and archive is None:
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        if ck["config"] != config:
            raise ValueError(f"Resume configuration differs: {folder}")
        model.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        best_score, best_epoch, best_state = ck["best_score"], ck["best_epoch"], ck["best_weights"]
        history, prehistory, tree_seconds = ck["history"], ck["prehistory"], ck["tree_seconds"]
        order.set_state(ck["order_state"])
        torch.set_rng_state(ck["cpu_rng_state"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(ck["gpu_rng_state"])

    if archive is None:
        for epoch in range(len(history) + 1, args.epochs + 1):
            if epoch - 1 - best_epoch >= 5:
                break
            start = time.perf_counter()
            model.train()
            ids = train.index[torch.randperm(len(train.index), generator=order)[:n]]
            total = 0.
            for index, x in batches(train, ids, args.batch, args.device):
                opt.zero_grad(set_to_none=True)
                value = loss(x, index)
                value.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                sched.step()
                total += value.item() * len(index)
            metric = score(evaluate_neural(model, val, val_ids, args, tree), val, val_ids, cpu_scale)
            if not math.isfinite(metric):
                raise FloatingPointError("Nonfinite validation objective")
            if metric < best_score:
                best_score, best_epoch = metric, epoch
                best_state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
            history.append(dict(epoch=epoch, train_loss=total / n, selection_loss=metric,
                                seconds=time.perf_counter() - start))
            atomic_torch(dict(config=config, weights=model.state_dict(), optimizer=opt.state_dict(),
                              scheduler=sched.state_dict(), history=history, prehistory=prehistory,
                              best_score=best_score, best_epoch=best_epoch, best_weights=best_state,
                              tree_seconds=tree_seconds, order_state=order.get_state(),
                              cpu_rng_state=torch.get_rng_state(), gpu_rng_state=
                              torch.cuda.get_rng_state() if args.device == "cuda" else None), latest)
            print(f"{task} epoch {epoch}: train {total / n:.4f} val {metric:.4f} "
                  f"({history[-1]['seconds']:.1f}s)", flush=True)
        model.load_state_dict(best_state)
    else:
        baseline, best_epoch = archive
        history = baseline["history"]

    output = evaluate_neural(model, val, val_ids, args, tree)
    best_score = score(output, val, val_ids, cpu_scale)
    ridge = None
    if archive is not None:
        np.testing.assert_allclose(best_score, baseline["best_val"]["loss"], atol=1e-4)
    if "return" in output or "quantiles" in output:
        order = torch.Generator().manual_seed(args.seed)
        indices = train.index[torch.randperm(len(train.index), generator=order)[:n]]
        ridge = Ridge(alpha=1.).fit(train.windows[indices, :, -1].numpy(),
                                    train.returns[indices].numpy())
    def ridge_predict(split, ids):
        if ridge is None:
            return None
        return ridge.predict(split.windows[ids, :, -1].numpy()).reshape(len(ids), -1)

    validation = reports(output, val, val_ids, horizons, norm, train, args,
                         ridge=ridge_predict(val, val_ids))
    save_predictions(folder / "validation.npz", output, val, val_ids)
    atomic_torch(dict(config=config, weights=model.state_dict(), normalization=norm,
                      validation_fitted={h: r["classification"]["validation_fitted"]
                                         for h, r in validation.items() if "classification" in r}),
                 folder / "best.pt")
    counts = F.one_hot(train.y[train.index], 3).float().mean(0).tolist()
    write_json(dict(config=config, status="complete", best_epoch=best_epoch,
                    selection_loss=best_score, history=history, pretraining=prehistory,
                    train_endpoints=len(train.index), train_per_epoch=n,
                    validation_endpoints=len(val_ids),
                    class_prior=counts, normalization=norm, validation=validation,
                    original_training_device=baseline["args"]["device"] if archive else args.device,
                    run_source=str(ARCHIVE) if archive else "trained",
                    cost=deployment_cost(model, tree), tree_training_seconds=tree_seconds,
                    training_seconds=baseline["train_sec"] if archive else
                    sum(x["seconds"] for x in history + prehistory) + tree_seconds,
                    evaluation_peak_gpu_bytes=torch.cuda.max_memory_allocated()
                    if args.device == "cuda" else 0,
                    regression_weight=getattr(loss, "regression_weight", None)),
               record)


def summarize(root):
    rows = []
    for path in sorted(root.glob("*/*/*/*/result.json")):
        d = json.loads(path.read_text())
        cfg = d["config"]
        base = dict(suite=path.relative_to(root).parts[0], experiment=cfg["experiment"],
                    seed=cfg["seed"], smoke=cfg["smoke"], val_day=cfg["val_day"],
                    support=cfg["support"], status=d["status"])
        if d["status"] != "complete":
            rows.append(base)
            continue
        for h, rec in d["validation"].items():
            raw = rec.get("classification", {}).get("argmax", {})
            cross = rec.get("classification", {}).get("cross_fitted_offsets", {})
            cls = rec.get("classification", {})
            reg = rec.get("regression", rec.get("quantile", {}).get("median", {}))
            rows.append(dict(base, horizon=h, accuracy=raw.get("accuracy"), nll=
                             cls.get("calibration_raw", {}).get("nll"),
                             argmax_f1=raw.get("macro_f1"), argmax_mcc=raw.get("mcc"),
                             offset_f1=cross.get("macro_f1"), offset_mcc=cross.get("mcc"),
                             movement_roc=cls.get("movement_roc_auc"),
                             movement_pr=cls.get("movement_pr_auc_ap"),
                             direction_auc=cls.get("direction_roc_auc_given_actual_move"),
                             mae_bps=reg.get("mae_bps"),
                             params=d["cost"]["deployment_neural_parameters"],
                             seconds=d["training_seconds"]))
    if rows:
        with (root / "comparison.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=SUITES, required=True)
    p.add_argument("--experiment", action="append", help="Default runs the full suite")
    p.add_argument("--data", type=Path, default=Path("data/fi2010"))
    p.add_argument("--segments", type=Path, default=Path("data_official/day_segments.json"))
    p.add_argument("--output", type=Path, default=Path("research-results"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--val-day", type=int, choices=(4, 5, 6, 7), default=7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int, choices=HORIZONS, default=10)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--ssl-epochs", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--train-limit", type=int)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--historical", action="store_true", help="Frozen evaluation on exact historical days 8–9")
    p.add_argument("--external", type=Path, help="Independent source manifest for SSL4")
    p.add_argument("--retrain-hd0", dest="reuse_hd0", action="store_false")
    args = p.parse_args()
    if args.smoke:
        if args.historical:
            p.error("Historical evaluation is reserved for the frozen full run")
        args.train_limit = args.train_limit or 256
        args.val_limit = args.val_limit or 512
        if min(args.train_limit, args.val_limit) < 1:
            p.error("Sample limits must be positive")
    elif args.train_limit or args.val_limit:
        p.error("Subsample limits require --smoke")
    if min(args.epochs, args.ssl_epochs, args.batch, args.threads) < 1:
        p.error("Epochs, batch and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use --device cpu for a smoke run.")
    torch.set_num_threads(args.threads)
    print(f"Device {torch.cuda.get_device_name() if args.device == 'cuda' else 'CPU'}", flush=True)
    args.data_hashes = {path.name: sha(path) for path in [args.data / TRAIN_FILE, args.segments]}
    if args.historical:
        for path in sorted(args.data.glob("Test*.npy")):
            args.data_hashes[path.name] = sha(path)
    paths = [Path("learning") / f"{m}.py" for m in ("train", "data", "models", "evaluate")]
    paths.extend([*Path("minrnn").glob("*.py"), Path("compare_heads.py"),
                  Path("scripts/ablation/macs.py")])
    paths.sort()
    args.code_hashes = {str(path): sha(path) for path in paths}
    args.external_hash = None
    if args.external is not None:
        manifest = json.loads(args.external.read_text())
        args.external_hash = {"manifest": sha(args.external), "segments": {
            entry["file"]: sha(args.external.parent / entry["file"]) for entry in manifest["segments"]}}
    args.output.mkdir(parents=True, exist_ok=True)
    cached = {}
    for task in args.experiment or SUITES[args.suite]:
        if task not in SUITES[args.suite]:
            p.error(f"{task} does not belong to {args.suite}")
        horizons = HORIZONS if task.startswith("MH") or task == "REG2" else (args.horizon,)
        support = max(horizons)
        if horizons not in cached:
            cached[horizons] = prepare(args, horizons, support)
        data = cached[horizons]
        if task == "MH0":
            for j, h in enumerate(horizons):
                norm = dict(data[3], thresholds=[data[3]["thresholds"][j]],
                            stored_rows=[data[3]["stored_rows"][j]],
                            scale_bps=[data[3]["scale_bps"][j]])
                run(task, (h,), support, (*[subset(s, j) for s in data[:3]], norm), args, args.suite)
                summarize(args.output)
        else:
            run(task, horizons, support, data, args, args.suite)
            summarize(args.output)


if __name__ == "__main__":
    main()
