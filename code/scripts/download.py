import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import shutil
import os
import sys

import requests

models = json.loads(Path("configs/phase2.json").read_text())["models"]


def fetch(url, tmp, size, auth):
    step = 4 * 1024 * 1024

    def chunk(i):
        end = min(i + step, size) - 1
        piece = tmp.with_name(tmp.name + str(i))
        if piece.exists() and piece.stat().st_size == end-i+1:
            return piece
        for attempt in range(6):
            try:
                headers = dict(auth)
                if size > step:
                    headers['Range'] = f'bytes={i}-{end}'
                r = requests.get(url, headers=headers, timeout=(15, 50))
                if r.status_code in (401, 403):
                    raise PermissionError("Hugging Face access required")
                r.raise_for_status()
                if size > step:
                    assert r.headers.get("Content-Range") == f"bytes {i}-{end}/{size}"
                assert len(r.content) == end-i+1
                piece.write_bytes(r.content)
                return piece
            except PermissionError:
                raise
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        with tmp.open('wb') as out:
            for piece in pool.map(chunk, range(0, size, step)):
                out.write(piece.read_bytes())


def download(k):
    token_file = Path.home() / ".cache/huggingface/token"
    token = None
    if k == "E2":
        token = os.getenv("HF_TOKEN") or (token_file.read_text().strip() if token_file.exists() else "")
    auth = {"Authorization": f"Bearer {token}"} if token and k == "E2" else {}
    repo, rev, files = models[k]
    folder = Path("cache/models") / k / rev
    folder.mkdir(parents=True, exist_ok=True)
    base = "https://huggingface.co/"
    for trial in range(5):
        try:
            r = requests.get(f"{base}api/models/{repo}/revision/{rev}?blobs=true", headers=auth, timeout=30)
            r.raise_for_status()
            assert r.json()["sha"] == rev
            meta = {x["rfilename"]: x for x in r.json()["siblings"]}
            for name in files:
                p = folder / name
                item = meta[name]
                tmp = p.with_suffix(p.suffix + ".staging")
                if not p.exists():
                    url = f"{base}{repo}/resolve/{rev}/{name}"
                    local = os.environ.get("BERTWEET_DIR") if k == "E2" else None
                    if local:
                        shutil.copyfile(Path(local)/name, tmp)
                    else:
                        fetch(url, tmp, item["size"], auth)
                source = p if p.exists() else tmp
                assert source.stat().st_size == item["size"], (name, source.stat().st_size, item["size"])
                if "lfs" in item:
                    h = hashlib.sha256()
                    with source.open("rb") as f:
                        for block in iter(lambda: f.read(1024*1024), b""):
                            h.update(block)
                    assert h.hexdigest() == item["lfs"]["sha256"]
                else:
                    b = source.read_bytes()
                    assert hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == item["blobId"]
                if source == tmp:
                    tmp.replace(p)
                print(k, name, item["size"], "verified", flush=True)
            return
        except PermissionError:
            raise
        except Exception as exc:
            print(k, trial, type(exc).__name__, str(exc)[:150], flush=True)
            if trial == 4:
                raise
            time.sleep(3)


if __name__ == "__main__":
    # No implicit network calls and no accidental E2 request in the active workflow.
    requested = sys.argv[1:]
    if not requested or any(k not in models for k in requested):
        raise SystemExit("Specify model IDs explicitly. Active setup: python scripts/download.py E1 E3")
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(download, dict.fromkeys(requested)))
