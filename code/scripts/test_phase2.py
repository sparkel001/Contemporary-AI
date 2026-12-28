"""Offline audit of the active Phase 2 results; no held-out inputs are opened."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import json
import unittest
import tempfile
import statistics

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch

from src.features import (CFG, LABELS, OUT, data, frozen, sha, source, split_bytes, validate)
from scripts.phase2 import rank


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def obj(p):
    return json.loads(p.read_text(encoding="utf8"))


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids, cls.n, cls.y = data()
        cls.keys = [k for k in CFG["models"] if (OUT/k/"summary.json").exists()]
        print("Completed encoders under test:", cls.keys, flush=True)

    def test_isolation(self):
        self.assertEqual(len(set(self.ids)), 3199)
        self.assertFalse(set(self.ids[:self.n]) & set(self.ids[self.n:]))
        with self.assertRaises(ValueError):
            split_bytes(b"invalid manifest", "train")
        self.assertEqual(LABELS, ["positive", "negative", "neutral"])
        self.assertEqual(self.y[:self.n].bincount().tolist(), [1624, 811, 285])
        self.assertEqual(self.y[self.n:].bincount().tolist(), [286, 143, 50])

    def test_frozen_and_alignment(self):
        module = frozen(torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Dropout()))
        self.assertFalse(module.training or any(p.requires_grad for p in module.parameters()))
        for key in self.keys:
            meta = obj(OUT/key/"features.json")
            self.assertTrue(meta["frozen_verified"])
            self.assertEqual(meta["trainable_encoder"], 0)
            sig = sha(json.dumps(meta["spec"], sort_keys=True).encode())
            self.assertEqual(meta["spec"]["config"], CFG)
            self.assertEqual(meta["spec"]["inputs"], sha("".join(
                sha(source(key, g).read_bytes()) for g in self.ids).encode()))
            cache = Path(f"cache/{key}-{sig}.npz")
            x = validate(cache, self.ids, meta, sig)
            self.assertEqual(len(x), len(self.ids))
            for ids, fingerprint in ((self.ids[::-1], sig), (self.ids, "stale")):
                with self.assertRaises(ValueError):
                    validate(cache, ids, meta, fingerprint)
            with self.assertRaises(ValueError):
                validate(cache, self.ids, {**meta, "features_sha256": "damaged"}, sig)

    def test_actual_encoders_and_cache_rows(self):
        from src.features import encode, load
        torch.use_deterministic_algorithms(True)
        for key in self.keys:
            meta = obj(OUT/key/"features.json")
            folder = Path("cache/models")/key/meta["spec"]["revision"]
            model, proc = load(key, folder)
            self.assertFalse(model.training or any(p.requires_grad for p in model.parameters()))
            versions = [p._version for p in model.parameters()]
            with np.load(Path("cache")/(key+"-"+meta["signature"]+".npz")) as z:
                for start in (0, self.n):
                    pooled, tokens, mask, _ = encode(key, model, proc, self.ids[start:start+32])
                    np.testing.assert_allclose(pooled.cpu().numpy(), z["x"][start:start+32],
                                               rtol=2e-5, atol=2e-5)
                    self.assertFalse(tokens.requires_grad)
                    self.assertEqual(tokens.size(0), 32)
                    if key == "E3":
                        self.assertEqual(tokens.size(1), 49)
                    else:
                        self.assertEqual(mask.shape, tokens.shape[:2])
            self.assertEqual(versions, [p._version for p in model.parameters()])
            del model

    def test_tweet_normalization_only(self):
        from transformers import BertweetTokenizer
        with tempfile.TemporaryDirectory(dir="cache") as d:
            vocab, merges = Path(d)/"vocab.txt", Path(d)/"bpe.codes"
            vocab.write_text("test 10\\n")
            merges.write_text("a b 1\\n")
            proc = BertweetTokenizer(vocab_file=str(vocab), merges_file=str(merges), normalization=True)
            self.assertEqual(proc.normalizeTweet("@someone visit https://example.org 😀"),
                             "@USER visit HTTPURL :grinning_face:")

    def test_metrics_and_predictions(self):
        for file in sorted(OUT.glob("E*/**/predictions.csv")):
            rows = read(file)
            self.assertEqual([r["guid"] for r in rows], self.ids[self.n:])
            y = [LABELS.index(r["truth"]) for r in rows]
            self.assertEqual(y, self.y[self.n:].tolist())
            probs = np.array([[float(r[c]) for c in LABELS] for r in rows])
            self.assertTrue(((probs >= 0) & (probs <= 1)).all())
            np.testing.assert_allclose(probs.sum(1), 1, atol=2e-7)
            np.testing.assert_allclose(probs.max(1), [float(r["confidence"]) for r in rows])
            pred = probs.argmax(1)
            self.assertEqual(pred.tolist(), [LABELS.index(r["prediction"]) for r in rows])
            expected = obj(file.parent/"metrics.json")
            np.testing.assert_array_equal(confusion_matrix(y, pred), expected["matrix"])
            pr, rc, f, count = precision_recall_fscore_support(y, pred, zero_division=0)
            for v, col in zip([pr, rc, f, count], ["precision", "recall", "f1", "support"]):
                np.testing.assert_allclose(v, expected[col])
            self.assertAlmostEqual(expected["acc"], accuracy_score(y, pred))
            self.assertAlmostEqual(expected["macro_f1"], f.mean())
            if file.parent.name != "E0":
                self.assertAlmostEqual(obj(file.parent/"run.json")["macro_f1"], f.mean())

    def test_selection(self):
        for k in self.keys:
            base = OUT/k
            summary = obj(base/"summary.json")
            runs = [obj(p/"run.json") for p in sorted(base.glob("grid*"))]
            self.assertEqual(len(runs), 12)
            self.assertEqual(max(runs, key=rank), summary["selected"])
            repeats = [obj(base/f"seed{s}"/"run.json") for s in CFG["repeat"]]
            for r in repeats:
                self.assertEqual({f: r[f] for f in summary["params"]}, summary["params"])
            for field in ("macro_f1", "acc"):
                self.assertAlmostEqual(summary[field], statistics.mean(r[field] for r in repeats))
                self.assertAlmostEqual(summary[field+"_sd"], statistics.stdev(r[field] for r in repeats))
            for r in runs+repeats:
                history = read(base/r["run"]/"history.csv")
                best = max(history, key=lambda h: (float(h["macro_f1"]), float(h["acc"]), -float(h["loss"])))
                self.assertEqual(int(best["epoch"]), r["epoch"])
                self.assertTrue(len(history) == CFG["epochs"] or len(history)-r["epoch"] == CFG["patience"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
