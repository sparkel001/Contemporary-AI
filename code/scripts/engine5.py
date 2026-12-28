"""Inference only. The engine is given an ordered allowlist, never a label file."""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import features as base
from src.local_features import pooled
from src.fusion import Fusion
from scripts.intervene41 import predict as masked_predict
import torch
from phase5_common import (L, S, FINAL, BASE, BOTH, VAL, internal, digest, sha, obj, dump,
                           read_p, old, write_p, mean_p, np, write)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def block_stats(features, n):
    assert n == 2720 and features.device.type == "cpu" and features.dtype == torch.float32
    sample = features[:n]
    return sample.mean(0), sample.std(0, unbiased=False).clamp_min(1e-6)


def stat_hash(t):
    return sha(t.numpy().astype("<f4", copy=False).tobytes())


def checkpoint(k, seed):
    if k == FINAL:
        return Path("cache/phase4_2") / f"{k}_{seed}.pt"
    assert k == BASE
    return Path("cache/phase4_1") / f"{k}_{seed}.pt"


def initialize():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available() and base.LABELS == L and base.CFG["repeat"] == S
    train, val = internal()
    ids = train + val
    stats, encoders, heads = {}, {}, {}
    started = clock()
    for key in ("E1", "E3"):
        x, meta = pooled(key, ids)
        spec = meta["spec"]
        directory = Path("cache/models") / key / spec["revision"]
        for file, h in spec["model_files"].items():
            assert digest(directory / file) == h
        mu, sd = block_stats(x, len(train))
        assert torch.isfinite(mu).all() and torch.isfinite(sd).all() and (sd > 0).all()
        stats[key] = (mu, sd)
        encoders[key] = dict(repo=spec["repo"], revision=spec["revision"], files=spec["model_files"],
                             processor=meta["processor"], signature=meta["signature"],
                             cache_sha256=meta["features_sha256"], dimensions=len(mu),
                             mean_sha256=stat_hash(mu), std_sha256=stat_hash(sd))
    restored = obj(Path("phase4_1_results/restoration.json"))
    assert restored["passed"]
    for k in BOTH:
        heads[k] = {}
        for s in S:
            if k == BASE:
                record = next(r for r in restored["models"] if r["key"] == k and r["seed"] == s)
            else:
                record = obj(old(k, s).parent / "run.json")
                assert record["seed"] == s and record["power"] == 1
            path = checkpoint(k, s)
            assert digest(path) == record["sha256"]
            heads[k][str(s)] = dict(path=path.as_posix(), sha256=record["sha256"], epoch=record["epoch"])
    spec = dict(encoders=encoders, heads=heads, splits=base.CFG["splits"], manifest=sha(" ".join(ids).encode()),
                labels=L, seeds=S, torch=str(torch.__version__), pillow=base.pillow,
                transformers=base.transformers.__version__, numpy=np.__version__,
                standardization=dict(source="inner_train_guids.txt", count=len(train), correction=0,
                                     min_std=1e-6, dtype="float32", device="cpu", threads=1))
    print("Verified inner-train statistics, encoder files and six checkpoint digests", flush=True)
    return stats, spec, clock()-started


def restore(k, s, spec):
    ref = spec["heads"][k][str(s)]
    path = checkpoint(k, s)
    assert digest(path) == ref["sha256"]
    item = torch.load(path, map_location="cpu", weights_only=True)
    assert item["seed"] == s
    if k == FINAL:
        assert item["key"] == FINAL and item["epoch"] == ref["epoch"] and item["block"] is None
        assert item["spec"] == {"power": 1} and item["manifest"] == spec["manifest"]
        assert item["signatures"] == {key: d["signature"] for key, d in spec["encoders"].items()}
        assert item["config"] == obj(Path("configs/phase4_2.json"))
        state = item["head"]
    else:
        assert item["model"] == BASE and item["params"]["dropout"] == 0.1
        assert item["config"] == obj(Path("configs/phase3.json"))
        state = item["state"]
    model = Fusion(BASE, 0.1)
    model.load_state_dict(state, strict=True)
    model = model.cuda().requires_grad_(False).eval()
    assert sum(p.numel() for p in model.parameters()) == 201353
    assert not any(p.requires_grad for p in model.parameters())
    return model


@torch.inference_mode()
def extract(key, ids, stats, spec):
    meta = spec["encoders"][key]
    model, processor = base.load(key, Path("cache/models") / key / meta["revision"])
    assert type(processor).__name__ == meta["processor"]
    start = clock()
    width = 128 if key == "E1" else 49
    sequence = torch.zeros(len(ids), width, 768, dtype=torch.float16)
    valid = torch.zeros(len(ids), width, dtype=torch.bool)
    vectors, truncated = [], 0
    for i in range(0, len(ids), 32):
        batch = ids[i:i+32]
        z, local, mask, missing = base.encode(key, model, processor, batch)
        assert local.size(1) <= width and (key != "E3" or local.size(1) == 49)
        block = slice(i, i+len(batch)), slice(0, local.size(1))
        sequence[block] = local.half().cpu()
        valid[block] = mask.cpu() if mask is not None else True
        vectors.append(z.cpu())
        truncated += missing
    mu, sd = stats[key]
    global_x = (torch.cat(vectors) - mu) / sd
    assert valid.any(1).all() and torch.isfinite(global_x).all() and torch.isfinite(sequence).all()
    assert not model.training and all(p.grad is None and not p.requires_grad for p in model.parameters())
    return global_x.cuda(), sequence.cuda(), valid.cuda(), truncated, clock()-start


@torch.inference_mode()
def probabilities(model, xs, mode):
    pieces = []
    for i in range(0, len(xs[0]), 128):
        x = [v[i:i+128] for v in xs]
        if mode == "full":
            z = model(*x)["logits"]
        else:
            assert mode in ("text", "image")
            z = masked_predict(model, x, mode)[0]
            # The absent channel and all local representations are inaccessible.
            check_x = [None] * 5
            keep = 0 if mode == "text" else 1
            check_x[keep] = x[keep]
            assert torch.equal(z, masked_predict(model, check_x, mode)[0])
        pieces.append(z)
    return torch.cat(pieces).softmax(-1).cpu().numpy().astype(np.float64)


def run(ids, root, keys, stats, spec, *, development=False):
    assert len(ids) == len(set(ids)) and (not development or ids == internal()[1])
    timing, outputs = [], {}
    begin = clock()
    def timed(name, fn):
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        out = fn()
        elapsed = clock()-start
        row = dict(task=name, samples=len(ids), seconds=elapsed, ms_per_item=elapsed*1000/len(ids),
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        timing.append(row)
        print(name, len(ids), round(elapsed, 4), "s", flush=True)
        return out
    data = {}
    for key in ("E1", "E3"):
        torch.cuda.empty_cache()
        glob, seq, mask, trunc, sec = timed(key, lambda: extract(key, ids, stats, spec))
        timing[-1].update(truncated=trunc, encoding_seconds=sec)
        data[key] = glob, seq, mask
    t, v = data["E1"], data["E3"]
    xs = [t[0], v[0], t[1], v[1], t[2]]
    checks = []
    for k in keys:
        for s in S:
            model = timed(f"restore_{k}_{s}", lambda: restore(k, s, spec))
            modes = ("full", "text", "image") if development and k == FINAL else ("full",)
            for mode in modes:
                name = k if mode == "full" else k+"_"+mode
                p = timed(f"forward_{name}_{s}", lambda: probabilities(model, xs, mode))
                if development and mode == "full":
                    old_p = read_p(old(k, s), ids)
                    err = np.abs(old_p-p)
                    changed = int((old_p.argmax(1) != p.argmax(1)).sum())
                    print(k, s, "max probability error", err.max(), "changes", changed, flush=True)
                    assert not changed and err.max() <= 1e-6
                    checks.append(dict(model=k, seed=s, count=len(ids), max_error=err.max(),
                                       changed=changed, sha256=spec["heads"][k][str(s)]["sha256"]))
                outputs.setdefault(name, []).append(p)
                write_p(root, name, s, ids, p)
            del model
    for name, ps in outputs.items():
        write_p(root, name, "ensemble", ids, mean_p(ps))
    if development:
        write(root / "restoration.csv", checks)
    dump(root / "costs.json", dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                                   items=len(ids), wall_s=clock()-begin, steps=timing,
                                   peak_mib=max(a["peak_allocated_mib"] for a in timing)))


if __name__ == "__main__":
    # This entry point can only run the inner validation preflight.
    assert len(sys.argv) == 1
    stats, spec, seconds = initialize()
    dump(VAL / "provenance.json", spec)
    dump(VAL / "setup.json", dict(seconds=seconds))
    run(internal()[1], VAL, BOTH, stats, spec, development=True)
