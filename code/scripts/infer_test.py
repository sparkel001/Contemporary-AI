"""Reproduce test inference from a separate full training run, without a Git dependency."""
from pathlib import Path
from phase5_common import FINAL, L, PROC, LOCK, obj, sha, predictions
from predict5 import fill


def main():
    from engine5 import initialize, run
    ids = (PROC/"test_guids.txt").read_text().splitlines()
    template = Path("data/raw/test_without_label.txt").read_bytes()
    lock = obj(LOCK)
    assert sha(template) == lock["template"]
    assert sha((PROC/"test_guids.txt").read_bytes()) == lock["official_order"]
    stats, provenance, _ = initialize()
    target = Path("reproduced_test")
    target.mkdir(exist_ok=False)
    run(ids, target, [FINAL], stats, provenance)
    p = predictions(target, FINAL, ids)["ensemble"]
    result = fill(template, ids, [L[i] for i in p.argmax(1)])
    (target/"test_without_label.txt").write_bytes(result)
    print("Reproduction SHA-256", sha(result))


if __name__ == "__main__":
    main()
