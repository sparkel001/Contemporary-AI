"""Locked blind inference. Neither labels nor the groups table enter this process."""
import re
import subprocess
from datetime import datetime, timezone
from phase5_common import (Path, PROC, SPEC, LOCK, HOLD, TEST, VAL, S, FINAL, BASE, BOTH, L, R,
                           obj, read, digest, dump, sha, predictions, pred_path)
from score5 import splits

SUBMISSION = TEST / "test_without_label.txt"
PROTOCOL = Path("docs/phase5_freeze.md")


def utc():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args])


def frozen_revision():
    rev = git("log", "-1", "--format=%H", "--", SPEC.as_posix()).decode().strip()
    assert rev and git("show", rev+":"+SPEC.as_posix()) == SPEC.read_bytes()
    assert git("show", rev+":"+PROTOCOL.as_posix()) == PROTOCOL.read_bytes()
    cfg = obj(SPEC)
    for name, h in cfg["source_sha256"].items():
        assert sha(Path(name).read_bytes().replace(b"\r\n", b"\n")) == h, name
        assert sha(git("show", rev+":"+name)) == h, name
    return rev


def fill(template, ids, labels):
    lines = template.splitlines(keepends=True)
    assert len(labels) == len(ids) == len(lines)-1
    assert lines[0].rstrip(b"\r\n") == b"guid,tag"
    result = [lines[0]]
    for g, line, label in zip(ids, lines[1:], labels):
        m = re.fullmatch(rb"([0-9]+),([ \t]*)null([ \t]*)(\r\n|\n|\r)?", line)
        assert m and m.group(1).decode("ascii") == g and label in L
        result.append(line.replace(b"null", label.encode("ascii"), 1))
    return b"".join(result)


def main():
    from engine5 import initialize, run
    assert not LOCK.exists() and not HOLD.exists() and not TEST.exists(), "Use score5.py for replay"
    freeze = frozen_revision()
    cfg = obj(SPEC)
    assert cfg["final"] == FINAL and cfg["reference"] == BASE and cfg["ensemble"]["weights"] == [1/3]*3
    stats, actual, init_s = initialize()
    assert actual == cfg["provenance"] == obj(VAL / "provenance.json")
    checks = read(VAL / "restoration.csv")
    assert {(r["model"],int(r["seed"])) for r in checks} == {(k,s) for k in BOTH for s in S}
    assert all(float(r["max_error"]) <= 1e-6 and int(r["changed"]) == 0 for r in checks)
    print("Verified freeze", freeze, flush=True)
    h, t = splits()
    template = Path("data/raw/test_without_label.txt").read_bytes()
    assert template.splitlines() == [b"guid,tag"] + [g.encode("ascii")+b",null" for g in t]
    receipt = dict(freeze=freeze, config=digest(SPEC), protocol=digest(PROTOCOL),
                   holdout_order=digest(PROC/"val_guids.txt"), official_order=digest(PROC/"test_guids.txt"),
                   template=sha(template), files={}, started_utc=utc())
    dump(R / "setup.json", dict(seconds=init_s, provenance=actual))
    for root, ids, keys in [(HOLD,h,BOTH), (TEST,t,[FINAL])]:
        root.mkdir(exist_ok=False)
        run(ids, root, keys, stats, actual)
        for k in keys:
            series = predictions(root, k, ids)
            for s in series:
                path = pred_path(root, k, s)
                receipt["files"][path.as_posix()] = digest(path)
        if root == HOLD:
            receipt["holdout_saved_utc"] = utc()
            dump(HOLD / "blind_sha256.json", dict(receipt))
            print("Saved blind predictions for both models", flush=True)
        else:
            labels = [L[i] for i in series["ensemble"].argmax(1)]
            SUBMISSION.write_bytes(fill(template, t, labels))
            receipt["files"][SUBMISSION.as_posix()] = digest(SUBMISSION)
    receipt.update(sealed_utc=utc())
    dump(LOCK, receipt)
    print("Sealed", len(receipt["files"]), "files before any label association.", flush=True)


if __name__ == "__main__":
    main()
