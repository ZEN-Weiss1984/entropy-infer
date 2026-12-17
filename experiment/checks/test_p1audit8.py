"""Synthetic tests only. Run with python -B experiment/checks/test_p1audit8.py."""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import p1audit8 as audit


def h(p):
    return -p*math.log(p) - (1-p)*math.log(1-p)


L = math.log(2)
DIFFUSE = h(.75) + .25*L  # P = (.75, .125, .125)


def save_run(root):
    (root / "traces").mkdir(parents=True)
    jobs = []

    def add(dataset, qid, p, H):
        job = dict(dataset=dataset, qid=qid, trace_id=str(len(jobs)), regime=root.name)
        jobs.append(job)
        np.savez_compressed(root / "traces" / (job["trace_id"] + ".npz"), **job,
                            H=np.array(H + [10.], np.float32), p1=np.array(p + [.01], np.float32),
                            valid=np.array([True]*len(p) + [False]))

    if root.name == "primary":
        add("math500", "m", [.25, .5], [2*L, L])
        add("math500", "m", [.625, .75, .875, 1], [h(.625), h(.75), h(.875), 0])
        cut = L
    else:
        add("math500", "m", [.125, .25], [3*L, 2*L])
        add("math500", "m", [.5, .625, .875, 1], [L, h(.625), h(.875), 0])
        cut = 2*L
        add("hmmt25", "z", [.75]*3, [h(.75)]*3)
    add("aime24", "x", [.5, .25, 1, .75], [L, 2*L, 0, DIFFUSE])
    add("aime24", "x", [1], [0])
    add("aime24", "y", [.25]*3, [2*L]*3)
    add("aime25", "x", [.75]*10, [h(.75)]*10)
    add("aime25", "y", [], [])
    (root / "schedule.json").write_text(json.dumps(jobs))
    (root / "calibration.json").write_text(json.dumps(dict(n=2, n_cal=6, p80=float(np.float32(cut)))))
    return jobs


class AuditTest(unittest.TestCase):
    def test_all_cohorts(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            base = Path(tmp)
            for regime in ("primary", "robustness"):
                save_run(base / "runs" / regime)
            with contextlib.redirect_stdout(io.StringIO()):
                audit.main(base)
            out = base / "checks" / "p1audit"
            primary = json.loads((out / "primary_aime.json").read_text())
            rows = list(map(json.loads, (out / "primary_aime.jsonl").read_text().splitlines()))
            robust = json.loads((out / "robustness_aime.json").read_text())
            hmmt = json.loads((out / "robustness_hmmt25.json").read_text())
        self.assertEqual((primary["questions"], primary["traces"], primary["empty"],
                          primary["valid_tokens"], primary["spearman_traces"]), (3, 5, 1, 18, 1))
        self.assertEqual(rows[0]["high_H"], .75)
        self.assertEqual(rows[0]["p1_lt_05"], .25)
        self.assertEqual(primary["calibration"]["p1_p20"], .5)
        self.assertEqual(robust["calibration"]["p1_p20"], .25)
        self.assertEqual(robust["question_equal"]["high_H"]["mean"], 3/8)
        self.assertIsNone(hmmt["question_equal"]["tail_share_high"]["mean"])
        self.assertIsNone(hmmt["question_equal"]["spearman_H_neg_p1"]["mean"])
        q = primary["question_equal"]
        total, binary = L + 9*2*L + DIFFUSE, L + 10*h(.25)
        expected = dict(p1_lt_05=3/8, p1_gt_05=7/12, high_H=11/24, low_p1=5/12,
                        high_given_low=1, low_given_high=10/11, jaccard=10/11, disagreement=1/24,
                        p1_gt_05_given_high=1/11, high_given_p1_gt_05=1/14, spearman_H_neg_p1=.8,
                        H_nats_given_high=total/11, binary_nats_given_high=binary/11,
                        tail_nats_given_high=(total-binary)/11, binary_share_high=binary/total,
                        tail_share_high=1-binary/total)
        for k, v in expected.items():
            self.assertAlmostEqual(q[k]["mean"], v, places=7, msg=k)
        # Only the two AIME24 questions vary under the stratified bootstrap.
        np.testing.assert_allclose(q["high_H"]["ci95"], [.25, 2/3])
        self.assertEqual(q["high_H"]["finite_draws"], 2000)
        self.assertIsNone(q["spearman_H_neg_p1"]["ci95"])

    def test_clipping_and_calibration_drift(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp) / "primary"
            jobs = save_run(root)
            np.savez(root / "traces" / "0.npz", **jobs[0], valid=np.array([True, True]),
                     H=np.zeros(2), p1=np.array([1+1e-8, 1]))
            H, p = audit.load(root, jobs[0])
            np.testing.assert_equal(p, [1, 1])
            with np.errstate(all="raise"):
                vals = audit.measure(H, p, dict(H_p80=0, p1_p20=.5))
            self.assertEqual(vals[audit.FIELDS.index("binary_mass_high")], 0)
            with self.assertRaisesRegex(ValueError, "threshold changed"):
                audit.calibrate(root, jobs)


if __name__ == "__main__":
    unittest.main()
