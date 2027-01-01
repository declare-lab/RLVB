import gzip
import json
import hashlib
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from plearn.tasks.tbench.prepare import load_index
from plearn.tasks.tbench.score import PUBLISHED, summarize


class OfflineScoring(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.files = [Path(tmp.name) / f"{i}.jsonl{'.gz' if i % 2 else ''}" for i in range(5)]
        self.tasks = [t["name"] for t in load_index()]

    def write(self, change=None):
        for seed, path in enumerate(self.files):
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "wt") as out:
                for i, name in enumerate(self.tasks):
                    grade = int(i < seed)
                    row = dict(release="2.1", task=name, success=float(grade), seed=seed,
                               correct=bool(grade), reward=grade, verifier_status="ok", method="base")
                    if change and seed == 3 and i == 1:
                        row.update(change)
                    print(json.dumps(row), file=out)

    def test_counts(self):
        self.write()
        scores = summarize(self.files)
        self.assertEqual(scores["solved_by_seed"], [0, 1, 2, 3, 4])
        self.assertAlmostEqual(scores["accuracy_percent"], 1000 / 445)
        with self.assertRaises(ValueError):
            summarize([self.files[0]] * 5)
        with self.assertRaises(ValueError):
            summarize(self.files[:-1])

    def test_full_suite(self):
        self.assertEqual(len(set(self.tasks)), 89)
        self.write()
        self.assertEqual(summarize(self.files)["attempts"], 445)
        self.write({"task": "other"})
        with self.assertRaises(ValueError):
            summarize(self.files)
        self.tasks[5] = "other"
        self.write()
        with self.assertRaisesRegex(ValueError, "names differ"):
            summarize(self.files)

    def test_bad_row_rejects_entire_grid(self):
        for change in [dict(task=self.tasks[0]), dict(task="new"), dict(correct=False),
                       dict(reward=0.5), dict(reward=None), dict(success=None), dict(seed=2),
                       dict(release="2.0"), dict(method="belief"), dict(verifier_status="missing"),
                       dict(needs_review=True), dict(verifier_error="missing"), dict(verifier_timeout=True),
                       dict(error="infrastructure")]:
            with self.subTest(change=change):
                self.write(change)
                with self.assertRaises(ValueError):
                    summarize(self.files)

    def test_published_grades_are_bound_to_exact_files_and_order(self):
        self.files = [p.with_name(f"{i}.jsonl.gz") for i, p in enumerate(self.files)]
        self.write()
        old = self.files[0]
        with gzip.open(old, "rt") as f:
            rows = [json.loads(line) for line in f]
        del rows[0]["verifier_status"]
        with gzip.open(old, "wt") as f:
            for row in rows:
                print(json.dumps(row), file=f)
        with self.assertRaisesRegex(ValueError, "Unverified"):
            summarize(self.files)
        with self.assertRaisesRegex(ValueError, "checksum"):
            summarize(self.files, published="base")
        hashes = [(hashlib.sha256(p.read_bytes()).hexdigest(), int(i == 0)) for i, p in enumerate(self.files)]
        with patch.dict(PUBLISHED, {"fixture": hashes}):
            report = summarize(self.files, published="fixture")
            self.assertEqual(report["rows_without_status"], 1)
            self.assertEqual(report["solved_by_seed"], [0, 1, 2, 3, 4])
            with self.assertRaisesRegex(ValueError, "checksum"):
                summarize(self.files[::-1], published="fixture")
            old.write_bytes(old.read_bytes() + b"x")
            with self.assertRaisesRegex(ValueError, "checksum"):
                summarize(self.files, published="fixture")
