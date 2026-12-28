"""The only Phase 5 entry point that joins the 801 labels, after the blind prediction commit."""
import time
from phase5_common import (Path, HOLD, TEST, LOCK, FINAL, BOTH, L, S, digest, read, write, dump,
                           predictions, obj)
from predict5 import frozen_revision, git, utc
from score5 import splits, groups, verify_lock, score


def main():
    target = HOLD / "truth.csv"
    assert not target.exists(), "Already joined. Offline reproduction uses score5.py."
    receipt = verify_lock()
    commit = git("log", "-1", "--format=%H", "--", LOCK.as_posix()).decode().strip()
    assert commit and git("show", commit+":"+LOCK.as_posix()) == LOCK.read_bytes()
    assert receipt["freeze"] == frozen_revision()
    assert git("merge-base", "--is-ancestor", receipt["freeze"], commit) == b""
    ids, test = splits()
    for k in BOTH:
        predictions(HOLD, k, ids)
    predictions(TEST, FINAL, test)
    assert obj(HOLD / "blind_sha256.json")["files"] == {
        n:h for n,h in receipt["files"].items() if n.startswith(HOLD.as_posix()+"/")}
    names = groups(ids)
    start = time.perf_counter()
    opened = utc()
    allow = set(ids)
    tags = {}
    with Path("data/raw/train.txt").open("rb") as f:
        for line in f:
            guid, _, value = line.partition(b",")
            g = guid.decode("ascii")
            if g in allow:
                assert g not in tags
                tags[g] = value.strip().decode("ascii")
    assert set(tags) == allow and set(tags.values()) <= set(L)
    write(target, [dict(guid=g, train_group=m, truth=tags[g]) for g,m in zip(ids,names)])
    print("Associated", len(tags), "labels after blind commit", commit, flush=True)
    score()
    dump(HOLD / "evaluation.json", dict(locked_commit=commit, lock_hash=digest(LOCK),
         truth_sha256=digest(target), opened_utc=opened, scored_utc=utc(),
         seconds=time.perf_counter()-start))


if __name__ == "__main__":
    main()
