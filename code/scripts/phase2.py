"""Frozen-feature baselines. Run at project root."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import itertools
import statistics
import time

import numpy as np
import torch
from torch import nn

from src.features import CFG, LABELS, OUT, data, dump, features, table


def metrics(y, p):
    matrix = np.bincount(3*y.numpy()+p.argmax(1).numpy(), minlength=9).reshape(3, 3)
    tp = matrix.diagonal()
    pred, true = matrix.sum(0), matrix.sum(1)
    precision, recall = tp/pred.clip(1), tp/true.clip(1)
    f1 = 2*tp/(true+pred).clip(1)
    return dict(acc=float(tp.sum()/len(y)), macro_f1=float(f1.mean())), dict(
        matrix=matrix.tolist(), precision=precision.tolist(), recall=recall.tolist(),
        f1=f1.tolist(), support=true.tolist(), labels=LABELS)


def report(folder, ids, y, p):
    scores, details = metrics(y, p)
    dump(folder/"metrics.json", {**scores, **details})
    table(folder/"predictions.csv", [
        dict(guid=g, truth=LABELS[t], prediction=LABELS[int(row.argmax())],
             confidence=float(row.max()), **dict(zip(LABELS, row.tolist())))
        for g, t, row in zip(ids, y.tolist(), p)])
    return scores


def rank(r):
    return r["macro_f1"], r["acc"], -r["loss"]


def run(key, ids, n, y, x, meta, params, seed, name):
    folder = OUT/key/name
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    h = params["hidden"]
    model = nn.Sequential(nn.Linear(x.size(1), h), nn.GELU(), nn.Dropout(params["dropout"]),
                          nn.Linear(h, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=CFG["wd"])
    loss_fn = nn.CrossEntropyLoss()
    best, history = None, []
    start = time.perf_counter()
    for epoch in range(1, CFG["epochs"]+1):
        model.train()
        for idx in torch.randperm(n, generator=order).split(CFG["batch"]):
            opt.zero_grad(set_to_none=True)
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            train, val = model(x).split([n, len(y)-n])
            tr = metrics(y[:n], train)[0]
            scores = dict(**metrics(y[n:], val)[0], loss=loss_fn(val, y[n:]).item())
            history.append(dict(epoch=epoch, train_loss=loss_fn(train, y[:n]).item(),
                                train_acc=tr["acc"], train_macro_f1=tr["macro_f1"], **scores))
        if best is None or rank(scores) > rank(best):
            best, best_epoch = scores, epoch
            state = copy.deepcopy(model.state_dict())
        elif epoch-best_epoch >= CFG["patience"]:
            break
    elapsed = time.perf_counter()-start
    table(folder/"history.csv", history)
    model.load_state_dict(state)
    with torch.inference_mode():
        xt = x[n:]
        p = model(xt).softmax(1)
        start = time.perf_counter()
        for _ in range(50):
            model(xt).softmax(1)
        inference = (time.perf_counter()-start)*1000/50/len(xt)
    scores = report(folder, ids[n:], y[n:], p)
    assert all(abs(scores[k]-best[k]) < 1e-8 for k in scores)
    count = sum(w.numel() for w in model.parameters())
    row = dict(model=key, run=name, seed=seed, **params, **best, epoch=best_epoch,
               epochs=len(history), train_s=elapsed, head_ms=inference,
               encoder_ms=meta["val_ms_per_example"], trainable=count,
               total=count+meta["encoder_params"], peak_encoder_mib=meta["peak_cuda_mib"],
               head_peak_cuda_mib=0)
    dump(folder/"run.json", row)
    print(key, name, best_epoch, round(best["macro_f1"], 5), round(best["acc"], 5), flush=True)
    return row


def main(key):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids, n, y = data()
    folder = OUT/key
    folder.mkdir(exist_ok=True)
    if key == "E0":
        start = time.perf_counter()
        majority = int(y[:n].bincount().argmax())
        elapsed = time.perf_counter()-start
        start = time.perf_counter()
        p = torch.zeros(len(y)-n, 3)
        p[:, majority] = 1
        infer = (time.perf_counter()-start)*1000/len(p)
        scores = report(folder, ids[n:], y[n:], p)
        dump(folder/"summary.json", dict(model=key, **scores, trainable=0, total=0,
                                          train_s=elapsed, head_ms=infer, peak_encoder_mib=0))
        print(scores)
        return
    x, meta = features(key, ids, n)
    x = (x-x[:n].mean(0))/x[:n].std(0, unbiased=False).clamp_min(1e-6)
    fields = ("lr", "dropout", "hidden")
    grid = list(itertools.product(*(CFG[k] for k in fields)))
    results = []
    for i, values in enumerate(grid):
        results.append(run(key, ids, n, y, x, meta, dict(zip(fields, values)),
                           CFG["screen"], f"grid{i:02d}"))
        table(folder/"search.csv", results)
    selected = max(results, key=rank)
    params = {f: selected[f] for f in fields}
    repeats = [run(key, ids, n, y, x, meta, params, seed, f"seed{seed}") for seed in CFG["repeat"]]
    table(folder/"repeat.csv", repeats)
    summary = dict(model=key, selected=selected, params=params)
    for field in ("macro_f1", "acc", "train_s", "head_ms"):
        values = [r[field] for r in repeats]
        summary[field] = statistics.mean(values)
        summary[field+"_sd"] = statistics.stdev(values)
    dump(folder/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    for model_id in sys.argv[1:]:
        if model_id not in ["E0", *CFG["models"]]:
            raise ValueError(model_id)
        main(model_id)
