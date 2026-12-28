"""Phase 2 development data and frozen feature extraction."""
import csv
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path("cache/inductor").resolve()))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import torch
import transformers
from PIL import Image, __version__ as pillow

CFG = json.loads(Path("configs/phase2.json").read_text())
OUT = Path("phase2_results")
OUT.mkdir(exist_ok=True)
PROC = Path("data/processed")
LABELS = CFG["labels"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def split_bytes(b, key):
    if sha(b) != CFG["splits"][key]:
        raise ValueError("Unrecognized internal manifest")
    return b.decode("ascii").splitlines()


def data():
    train, val = [split_bytes((PROC / f"inner_{k}_guids.txt").read_bytes(), k) for k in ("train", "val")]
    ids = train + val
    allowed = set(ids)
    assert len(train) == 2720 and len(val) == 479 and len(allowed) == len(ids)
    tags = {}
    with Path("data/raw/train.txt").open("rb") as f:
        for row in f:
            guid, _, rest = row.partition(b",")
            g = guid.decode("ascii")
            if g in allowed:
                tags[g] = LABELS.index(rest.strip().decode("ascii"))
    return ids, len(train), torch.tensor([tags[g] for g in ids])


def source(key, g):
    return Path("data/raw/data") / (g + ".jpg") if key == "E3" else PROC / "utf8" / (g + ".txt")


def frozen(model):
    model.requires_grad_(False).eval()
    assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
    assert not any(m.training for m in model.modules())
    return model


def load(key, folder):
    from transformers import (RobertaModel, RobertaTokenizer, BertweetTokenizer,
                              CLIPVisionModelWithProjection, CLIPImageProcessor)
    if key == "E3":
        processor = CLIPImageProcessor.from_pretrained(folder, local_files_only=True)
        cls, opts = CLIPVisionModelWithProjection, {}
    else:
        if key == "E1":
            processor = RobertaTokenizer.from_pretrained(folder, local_files_only=True)
        else:
            import emoji
            processor = BertweetTokenizer(vocab_file=str(folder/"vocab.txt"),
                                          merges_file=str(folder/"bpe.codes"), normalization=True)
            check = processor.normalizeTweet("@someone visit https://example.org 😀")
            assert "@USER" in check and "HTTPURL" in check and "😀" not in check
        cls, opts = RobertaModel, {"add_pooling_layer": False}
    model, info = cls.from_pretrained(folder, local_files_only=True, output_loading_info=True, **opts)
    assert not info["missing_keys"] and not info["mismatched_keys"], info
    return frozen(model.cuda()), processor


@torch.inference_mode()
def encode(key, model, processor, guids):
    """Return pooled vectors, last-layer tokens/patches, validity mask and truncation count."""
    if key == "E3":
        images = []
        for g in guids:
            with Image.open(source(key, g)) as im:
                images.append(im.convert("RGB"))
        x = processor(images=images, return_tensors="pt").to("cuda")
        assert tuple(x.pixel_values.shape[1:]) == (3, 224, 224)
        out = model(**x)
        return out.image_embeds, out.last_hidden_state[:, 1:], None, 0
    texts = [source(key, g).read_bytes().decode().strip() for g in guids]
    limit = CFG["max_length"]
    lengths = processor(texts, truncation=False, verbose=False)["input_ids"]
    x = processor(texts, padding=True, truncation=True, max_length=limit,
                  return_special_tokens_mask=True, return_tensors="pt").to("cuda")
    mask = x.pop("special_tokens_mask").eq(0) & x.attention_mask.bool()
    assert mask.any(dim=1).all()
    hidden = model(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state
    pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return pooled, hidden, mask, sum(len(tokens) > limit for tokens in lengths)


def validate(cache, ids, metadata, signature):
    if metadata["signature"] != signature or metadata["guids"] != ids:
        raise ValueError("Stale provenance or GUID mismatch")
    if sha(cache.read_bytes()) != metadata["features_sha256"]:
        raise ValueError("Cache checksum mismatch")
    with np.load(cache, allow_pickle=False) as z:
        assert z["ids"].tolist() == ids and np.isfinite(z["x"]).all()
        assert list(z["x"].shape) == metadata["shape"]
        return torch.from_numpy(z["x"])


def features(key, ids, n):
    repo, rev, files = CFG["models"][key]
    folder = Path("cache/models") / key / rev
    weights = {f: sha((folder/f).read_bytes()) for f in files}
    inputs = [sha(source(key, g).read_bytes()) for g in ids]
    spec = dict(repo=repo, revision=rev, model_files=weights, inputs=sha("".join(inputs).encode()),
                code=sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                torch=torch.__version__, transformers=transformers.__version__, pillow=pillow,
                config=CFG, dtype="fp32", device=torch.cuda.get_device_name())
    signature = sha(json.dumps(spec, sort_keys=True).encode())
    cache = Path(f"cache/{key}-{signature}.npz")
    out = OUT/key
    out.mkdir(exist_ok=True)
    path = out/"features.json"
    if cache.exists() and path.exists():
        meta = json.loads(path.read_text(encoding="utf8"))
        if meta["signature"] == signature:
            return validate(cache, ids, meta, signature), meta
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model, processor = load(key, folder)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    weights_version = [p._version for p in model.parameters()]
    batches, truncated, costs = [], [], {}
    for part, group in (("train", ids[:n]), ("val", ids[n:])):
        start = time.perf_counter()
        for i in range(0, len(group), 32):
            pooled, seq, mask, count = encode(key, model, processor, group[i:i+32])
            assert not pooled.requires_grad and pooled.isfinite().all()
            batches.append(pooled.cpu().numpy())
            truncated.append(count)
        torch.cuda.synchronize()
        costs[part] = time.perf_counter() - start
    assert weights_version == [p._version for p in model.parameters()]
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    x = np.concatenate(batches)
    np.savez(cache, ids=np.array(ids), x=x)
    meta = dict(signature=signature, spec=spec, guids=ids, shape=list(x.shape),
                features_sha256=sha(cache.read_bytes()), truncated=sum(truncated),
                encoder_params=sum(p.numel() for p in model.parameters()), trainable_encoder=0,
                load_s=load_s, extraction_s=costs, peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                val_ms_per_example=1000*costs["val"]/(len(ids)-n), batch=32,
                processor=type(processor).__name__, frozen_verified=True)
    dump(path, meta)
    print(key, x.shape, costs, flush=True)
    return validate(cache, ids, meta, signature), meta
