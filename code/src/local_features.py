"""Read phase 2 caches without regeneration. Build separate local-sequence caches."""
import json
import time
from pathlib import Path
import torch
import numpy as np
from src import features as base

C = json.loads(Path("configs/phase3.json").read_text())
ROOT = Path("phase3_results")
ROOT.mkdir(exist_ok=True)
LOCAL = Path("cache/phase3")
LOCAL.mkdir(exist_ok=True, parents=True)


def obj(path):
    return json.loads(path.read_text(encoding="utf8"))


def pooled(key, ids):
    m = obj(base.OUT/key/"features.json")
    spec = m["spec"]
    assert spec["config"] == base.CFG and spec["revision"] == base.CFG["models"][key][1]
    assert spec["code"] == base.sha(Path(base.__file__).read_bytes().replace(b"\r\n", b"\n"))
    assert spec["torch"] == torch.__version__ and spec["transformers"] == base.transformers.__version__
    assert spec["pillow"] == base.pillow
    assert spec["inputs"] == base.sha("".join(base.sha(base.source(key,g).read_bytes()) for g in ids).encode())
    signature = base.sha(json.dumps(spec, sort_keys=True).encode())
    cache = Path(f"cache/{key}-{signature}.npz")
    return base.validate(cache, ids, m, signature), m


def extract(key, ids, n, global_x, meta):
    folder = Path("cache/models")/key/meta["spec"]["revision"]
    for file, digest in meta["spec"]["model_files"].items():
        assert base.sha((folder/file).read_bytes()) == digest
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model, processor = base.load(key,folder)
    torch.cuda.synchronize()
    load_s = time.perf_counter()-start
    before = [p._version for p in model.parameters()]
    batches, masks, timing = [], [], {}
    errors = []
    for part,lo,hi in [("train",0,n),("val",n,len(ids))]:
        start = time.perf_counter()
        for i in range(lo,hi,32):
            stop = min(i+32,hi)
            vec, seq, mask, _ = base.encode(key,model,processor,ids[i:stop])
            assert not seq.requires_grad
            vec = vec.cpu()
            torch.testing.assert_close(vec,global_x[i:stop],atol=2e-5,rtol=2e-5)
            errors.append(float((vec-global_x[i:stop]).abs().max()))
            if mask is not None:
                masks.append(mask.cpu())
            batches.append(seq.half().cpu())
        torch.cuda.synchronize()
        timing[part] = time.perf_counter()-start
    assert before == [p._version for p in model.parameters()]
    assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
    width = max(b.shape[1] for b in batches)
    x = np.zeros((len(ids),width,768),dtype=np.float16)
    valid = np.zeros(x.shape[:2],dtype=bool)
    offset = 0
    for j,b in enumerate(batches):
        size = b.shape[1]
        x[offset:offset+len(b),:size] = b.numpy()
        valid[offset:offset+len(b),:size] = masks[j].numpy() if masks else True
        offset += len(b)
    assert offset == len(ids) and valid.any(1).all() and np.isfinite(x).all()
    path = LOCAL/f"{key}.npz"
    np.savez(path,x=x,valid=valid,ids=np.array(ids))
    report = dict(signature=meta["signature"], pooled_hash=meta["features_sha256"],
                  sha256=base.sha(path.read_bytes()), shape=list(x.shape), batch=32,
                  code=base.sha(Path(__file__).read_bytes().replace(b"\r\n",b"\n")),
                  max_pooled_error=max(errors), frozen=True, extraction_s=timing,
                  val_ms=1000*timing["val"]/(len(ids)-n), load_s=load_s,
                  gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20)
    base.dump(ROOT/f"{key}_local.json",report)
    print(key,report,flush=True)


def sequences(key, ids, meta):
    path = LOCAL/f"{key}.npz"
    report = obj(ROOT/f"{key}_local.json")
    assert report["code"] == base.sha(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))
    assert report["signature"] == meta["signature"] and report["pooled_hash"] == meta["features_sha256"]
    assert report["sha256"] == base.sha(path.read_bytes())
    with np.load(path,allow_pickle=False) as z:
        assert z["ids"].tolist() == ids
        x, valid = torch.from_numpy(z["x"]), torch.from_numpy(z["valid"])
    assert list(x.shape) == report["shape"] and valid.shape == x.shape[:2]
    assert valid.any(1).all() and (key != "E3" or (valid.all() and x.size(1)==49))
    return x, valid


def prepare():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids,n,_ = base.data()
    for k in ("E1","E3"):
        x, m = pooled(k,ids)
        if not (LOCAL/f"{k}.npz").exists() or not (ROOT/f"{k}_local.json").exists():
            extract(k,ids,n,x,m)
        sequences(k,ids,m)


if __name__ == "__main__":
    prepare()
