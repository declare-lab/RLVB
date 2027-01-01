import gzip
import json
import tempfile
import unittest
from pathlib import Path

from plearn.tasks.tbench.prepare import load_index
from plearn.tasks.tbench.score import summarize


class OfflineScoring(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.files = [Path(tmp.name) / f"{i}.jsonl{'.gz' if i % 2 else ''}" for i in range(5)]
        self.tasks = [f"example-{i}" for i in range(89)]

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
        with self.assertRaises(ValueError):
            summarize(self.files, subset=True)

    def test_subset(self):
        self.tasks = [t["name"] for t in load_index()]
        self.write()
        self.assertEqual(summarize(self.files, subset=True)["attempts"], 325)
        with self.assertRaises(ValueError):
            summarize(self.files)
        self.write({"task": "other"})
        with self.assertRaisesRegex(ValueError, "names differ"):
            summarize(self.files, subset=True)

    def test_bad_row_rejects_entire_grid(self):
        for change in [dict(task="example-0"), dict(task="new"), dict(correct=False),
                       dict(reward=0.5), dict(reward=None), dict(success=None), dict(seed=2),
                       dict(release="2.0"), dict(method="belief"), dict(verifier_status="missing"),
                       dict(needs_review=True), dict(verifier_error="missing"), dict(verifier_timeout=True),
                       dict(error="infrastructure")]:
            with self.subTest(change=change):
                self.write(change)
                with self.assertRaises(ValueError):
                    summarize(self.files)
