"""Run with python -B test_data8.py; no model, HF access or third-party packages."""

import collections
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import data8


class GradeTest(unittest.TestCase):
    def test_only_final_response(self):
        text = r"<think>\boxed{22}</think>\boxed{32} or \boxed { 007 }"
        self.assertEqual(data8.grade(text, 7, "aime24"), (1, "correct"))
        self.assertEqual(data8.grade(text, 22, "aime24"), (0, "incorrect"))
        self.assertEqual(data8.grade(text, 7, "aime24", True), (0, "truncated"))
        self.assertEqual(data8.grade(r"\boxed{22}", 22, "aime25"), (0, "missing_boundary"))
        self.assertEqual(data8.grade(r"\boxed{22}</think>22", 22, "aime25"), (0, "missing_answer"))
        self.assertEqual(data8.grade(r"</think>\boxed{000}", 0, "aime25"), (1, "correct"))
        self.assertEqual(data8.grade(r"</think>\boxed{999}", "999", "aime24"), (1, "correct"))

    def test_malformed_and_unsafe(self):
        for value in ("1000", "-1", "1.0", "0123a", "2+5", "7 or 8", "1,000",
                      "1" * 10000, "__import__('os').system('false')"):
            with self.subTest(value=value[:40]):
                self.assertEqual(data8.grade(r"</think>\boxed{" + value + "}", 7, "aime24"),
                                 (0, "invalid_format"))
        self.assertEqual(data8.grade(r"</think>\boxed{7", 7, "aime25"), (0, "invalid_format"))
        self.assertEqual(data8.grade(r"</think>\boxed{7}\boxed{", 7, "aime25"), (1, "correct"))
        self.assertEqual(data8.grade(r"</think>\\boxed{7}", 7, "aime25")[0], 0)
        with self.assertRaises(ValueError):
            data8.grade(r"</think>\boxed{7}", "not a number", "aime25")

    def test_non_aime(self):
        value = r"\frac{1+\sqrt{17}}{2}, \frac{1-\sqrt{17}}{2}"
        self.assertEqual(data8.grade(r"</think>\boxed{" + value + "}", value, "hmmt25"),
                         (1, "exact_match"))
        self.assertEqual(data8.grade(r"</think>\boxed{0.5}", r"\frac12", "math500"),
                         (0, "needs_review"))
        self.assertEqual(data8.last_box(r"\boxed{\{1,2\}}"), r"\{1,2\}")


class FixtureTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.raw = Path(d.name)
        self.out = self.raw / "frozen"
        self.rows = {}
        for key, (_, _, field, n) in data8.SOURCES.items():
            self.rows[key] = [
                {field: i if key != "math500" else f"test/{i}.json",
                 "problem": f"Problem {key} {i}",
                 "answer": 0 if key == "aime25" else "007",
                 "solution": "private reference solution"}
                for i in range(n)]
            self.save(key)

    def save(self, key):
        (self.raw / (key + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows[key]), encoding="utf-8")

    @staticmethod
    def order(r):
        return hashlib.sha256(("20261216" + r["unique_id"]).encode()).digest()

    def test_freeze_and_dedup(self):
        ranked = sorted(self.rows["math500"], key=self.order)
        ranked[0]["problem"] = "   Problem  aime24  0\n"
        ranked[2]["problem"] = ranked[1]["problem"]
        self.rows["math500"].reverse()
        self.save("math500")
        with patch.object(data8, "urlopen", side_effect=AssertionError("network used")):
            meta = data8.freeze(self.out, self.raw, offline=True)
            self.assertEqual(data8.freeze(self.out, self.raw), meta)
        body = (self.out / "questions.jsonl").read_bytes()
        questions = [json.loads(line) for line in body.splitlines()]
        self.assertEqual(collections.Counter(r["dataset"] for r in questions),
                         dict(math500=50, aime24=30, aime25=30, hmmt25=30))
        self.assertEqual(len({r["qid"] for r in questions}), 140)
        self.assertEqual(len({r["problem"] for r in questions}), 140)
        self.assertEqual([r["unique_id"] for r in questions[:50]],
                         [r["unique_id"] for r in [ranked[1], *ranked[3:52]]])
        self.assertTrue(all(set(r) == {"dataset", "qid", "unique_id", "answer", "problem"}
                            for r in questions))
        self.assertEqual(len(meta["excluded"]), 2)
        self.assertEqual(hashlib.sha256(body).hexdigest(), meta["questions_sha256"])
        self.assertEqual(json.loads((self.out / "manifest.json").read_bytes()), meta)
        self.rows["aime25"][0]["answer"] = 42
        self.save("aime25")
        with self.assertRaises(FileExistsError):
            data8.freeze(self.out, self.raw)
        self.assertEqual(body, (self.out / "questions.jsonl").read_bytes())

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            data8.freeze(self.out, offline=True, public=True)
        self.rows["aime25"][0]["problem"] = self.rows["aime24"][0]["problem"]
        self.save("aime25")
        with self.assertRaisesRegex(ValueError, "evaluation overlap"):
            data8.freeze(self.out, self.raw)
        self.rows["aime25"][1]["problem_idx"] = 0
        self.save("aime25")
        with self.assertRaisesRegex(ValueError, "duplicate qid"):
            data8.freeze(self.out, self.raw)
        self.rows["aime25"].pop()
        self.save("aime25")
        with self.assertRaisesRegex(ValueError, "expected 30"):
            data8.freeze(self.out, self.raw)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
