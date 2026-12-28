import csv
import hashlib
import io
import json
import re
import unicodedata as ud
import warnings
import zipfile

from pathlib import Path

from PIL import Image

RAW = Path("data/raw")
PROC = Path("data/processed")
OUT = Path("outputs")
CFG = json.loads(Path("configs/split_config.yaml").read_text(encoding="utf8"))
LABELS = CFG["labels"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    b = text.encode("utf8")
    if not path.exists() or path.read_bytes() != b:
        path.write_bytes(b)


def table(path, rows, fields=None):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def extract():
    seen = set()
    with zipfile.ZipFile("project5.zip") as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            name = item.filename
            if name in seen or not re.fullmatch(
                r"project5/(train\.txt|test_without_label\.txt|data/[0-9]+\.(jpg|txt))", name
            ):
                raise ValueError(name)
            seen.add(name)
            path = RAW / name[9:]
            path.parent.mkdir(exist_ok=True, parents=True)
            b = z.read(item)
            if path.exists():
                if path.read_bytes() != b:
                    raise ValueError(f"raw differs: {path}")
            else:
                with path.open("xb") as f:
                    f.write(b)
    return {Path(n).stem for n in seen if "/data/" in n}


def roster(name, training):
    lines = (RAW / name).read_bytes().splitlines()
    if lines[0] != b"guid,tag":
        raise ValueError(name)
    rows = {}
    for line in lines[1:]:
        key, _, tail = line.partition(b",")
        guid = key.decode("ascii")
        if not guid.isdigit() or guid in rows:
            raise ValueError(f"{name}: invalid/duplicate {guid}")
        rows[guid] = tail.decode("ascii") if training else None
        if training and rows[guid] not in LABELS:
            raise ValueError(f"invalid label {guid}")
    return rows


def inspect_text(b, row, evidence):
    variants = {}
    for codec in ("utf8", "gbk", "gb18030", "cp1252"):
        try:
            variants[codec] = b.decode(codec)
        except UnicodeDecodeError:
            pass
    row["utf8_fail"] = int("utf8" not in variants)
    row["gbk_fail"] = int("gbk" not in variants)
    row["cp1252_fail"] = int("cp1252" not in variants)
    if not b.isascii():
        evidence.append(dict(guid=row["guid"], raw_hex=b.hex(), **variants))
    codec = next(iter(variants), "")
    s = variants.get(codec, "")
    flags = []
    if not s.strip():
        flags.append("empty_or_undecodable")
    if codec and s.encode(codec) != b:
        flags.append("roundtrip")
    if not b.isascii() and codec == "utf8" and variants.get("gb18030", s) != s:
        flags.append("ambiguous")
    for c in s:
        if (ud.category(c) in ("Cc", "Co", "Cf", "Cn") and c not in "\r\n\t") or c == "\ufffd":
            flags.append(f"U+{ord(c):04X}")
    row.update(codec="ascii" if b.isascii() and b else codec,
               confidence="review" if flags else "high" if b.isascii() else "likely",
               flags=" ".join(sorted(set(flags))), questions=s.count("?"),
               repeated_q=int("??" in s), ellipsis=int("…" in s), raw_text=sha(b))
    g = row["guid"]
    if g in CFG["gb18030_overrides"]:
        row["codec"] = "gb18030"
        row["confidence"] = "uncertain_override"
        s = variants["gb18030"]
    elif flags:
        raise ValueError(f"Unreviewed text {g}: {flags}")
    if s.encode(row["codec"]) != b:
        raise ValueError(f"Conversion failed for {g}")
    count = 0
    if g in CFG["replace_private_use"]:
        count = sum(ud.category(c) == "Co" for c in s)
        s = "".join(" " if ud.category(c) == "Co" else c for c in s)
    row.update(operation="lossy_cleanup" if count else "lossless_transcode",
               replaced=count, processed_sha256=sha(s.encode()))
    save(PROC / "utf8" / (g + ".txt"), s)
    norm = " ".join(ud.normalize("NFKC", s).casefold().split())
    row["text"] = sha(norm.encode()) if norm else ""


def audit():
    for d in (RAW, PROC, OUT):
        d.mkdir(exist_ok=True, parents=True)
    ids = extract()
    train = roster("train.txt", True)
    test = roster("test_without_label.txt", False)
    if train.keys() & test.keys():
        raise ValueError("train/test GUID overlap")
    rows, evidence = {}, []
    for g in sorted(ids | train.keys() | test.keys(), key=int):
        r = dict(guid=g, source="train" if g in train else "test" if g in test else "extra",
                 image="", image_error="", text_error="")
        jpg = RAW / "data" / (g + ".jpg")
        txt = jpg.with_suffix(".txt")
        try:
            b = jpg.read_bytes()
            r["image"] = sha(b)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with Image.open(io.BytesIO(b)) as im:
                    im.verify()
                with Image.open(io.BytesIO(b)) as im:
                    im.load()
                    if im.format != "JPEG":
                        raise ValueError(im.format)
        except Exception as e:
            r["image_error"] = str(e)
        if not txt.exists():
            r["text_error"] = "missing"
        inspect_text(txt.read_bytes() if txt.exists() else b"", r, evidence)
        rows[g] = r
    table(OUT / "files.csv", list(rows.values()))
    table(OUT / "decodings.csv", evidence, ["guid", "raw_hex", "utf8", "gbk", "gb18030", "cp1252"])
    if any(r["image_error"] or r["text_error"] or not r["text"] for r in rows.values()):
        raise ValueError("Review outputs/files.csv before splitting")
    return train, test, rows
