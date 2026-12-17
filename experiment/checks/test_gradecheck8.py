"""CPU fixtures for gradecheck8.py. No live tokenizer, weights or network."""
from pathlib import Path
import csv
import json
import tempfile
import unittest
from unittest.mock import patch

import gradecheck8 as g


class Codes:
    @staticmethod
    def decode(t, skip_special_tokens=False):
        assert not skip_special_tokens
        return "".join(map(chr, t))


def encode(s):
    return list(map(ord, s))


def boxed(s):
    return r"\boxed{" + s + "}"


class TestValues(unittest.TestCase):
    def test_explicit_terminal(self):
        for text, number, rule in (
            ("m + n = 113", 113, "equality"),
            (r"m + n = \boxed{113}", 113, "equality_nested"),
            (r"m+n = 117 + 256 = \boxed{373}", 373, "equality_nested"),
            (r"\boxed{007}", 7, "nested"), ("x=000", 0, "equality"),
            (r"n=\boxed {999}", 999, "equality_nested"),
        ):
            row = g.audit_answer(r"\boxed{999}</think>"+boxed(text), number, "aime24", False)
            self.assertEqual((row["route"], row["integer"]), (rule, number))
            self.assertEqual((row["primary_reward"], row["audit_reward"]), (0, 1))
            wrong = g.audit_answer("</think>"+boxed(text), (number+1)%1000, "aime25", False)
            self.assertEqual(wrong["integer"], number)
            self.assertEqual(wrong["audit_status"], "incorrect")
            self.assertEqual(wrong["audit_reward"], 0)

    def test_rejects_ambiguous(self):
        for x in ("m=1.0", "x=1000", "x=-1", "x=+1", "x=2 or 3", "x=11, y=1", "x==1",
                  "x!=1", "x>=1", "x=1+2", "m+n=1+1=1", "m+n=2=1", "x=foo=1",
                  r"\boxed{2}\boxed{1}", r"x=\boxed{1}+2", r"\frac{1}{2}", r"x=\boxed{1,2}",
                  r"x=3\text{ or }y=1", "x=１", "x="+"1"*4000, "__import__('os')=1"):
            row = g.audit_answer("</think>"+boxed(x), 1, "aime24", False)
            self.assertEqual(row["route"], "", x[:50])
            self.assertEqual(row["audit_reward"], 0)
        for s in (r"\boxed{m=1}", r"</think>\boxed{m=1", r"</think>m=1",
                  r"</think>\boxed{m=1}\boxed{", r"</think><think>\boxed{m=1}"):
            self.assertEqual(g.audit_answer(s, 1, "aime25", False)["audit_reward"], 0)

    def test_original_unaffected(self):
        for status, text, truncated in (
            ("correct", r"</think>\boxed{007}", False),
            ("incorrect", r"</think>\boxed{m=7}\boxed{008}", False),
            ("truncated", r"</think>\boxed{m=7}", True),
            ("missing_boundary", r"\boxed{m=7}", False),
            ("missing_answer", r"</think> 7", False),
        ):
            row = g.audit_answer(text, 7, "aime25", truncated)
            self.assertEqual(row["primary_status"], status)
            self.assertEqual(row["audit_status"], status)
            self.assertEqual(row["audit_reward"], int(status == "correct"))
            self.assertFalse(row["route"])


class TestRun(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.run = self.base / "runs/primary"
        self.dest = self.base / "checks/grading"
        self.q = [dict(dataset=y, qid=y+str(j), answer="113")
                  for y in ("aime24", "aime25") for j in range(2)]
        (self.base/"data").mkdir()
        keyhash = g.a.write(self.base/"data/questions.jsonl", self.q)
        g.a.write(self.base/"data/manifest.json", dict(questions_sha256=keyhash))
        for regime in g.REGIMES:
            folder = self.base/"runs"/regime
            (folder/"raw").mkdir(parents=True)
            jobs = []
            for row in self.q:
                tid = row["qid"]+"-00"
                job = dict(qid=row["qid"], dataset=row["dataset"], trace_id=tid, regime=regime,
                           seed=9, max_new=28672)
                jobs.append(job)
                # The closing boundary spans the cut; scoring the new suffix alone would fail.
                ids = encode(r"abc</think>\boxed{m+n=113}")
                g.a.write(folder/"raw"/(tid+".json"),
                          dict(job, tokens=ids, truncated=False, status="invalid_format", reward=0))
            g.a.write(folder/"schedule.json", jobs)

    def make_branches(self):
        analysis = self.run / "analysis"
        analysis.mkdir()
        (self.run/"continuations").mkdir()
        pairs, plan, ledger = [], [], []
        for idx, row in enumerate(self.q):
            tid = row["qid"]+"-00"
            for contrast in ("DB", "CA"):
                pid = contrast+str(idx)
                point = dict(trace_id=tid, pos=3, p1=.65, p2=.25, top1=ord("<"), top2=ord("Q"))
                pair = dict(qid=row["qid"], dataset=row["dataset"], pair_id=pid, contrast=contrast,
                            strict=idx%2 == 0, left=dict(point, stable_depth=32,tail_js=.4,tail_cos=.5),
                            right=dict(point, stable_depth=10,tail_js=.1,tail_cos=.1))
                pairs.append(pair)
                for side in ("left", "right"):
                    for arm in (1, 2):
                        for rep in range(8):
                            name = f"{pid}-{side}-{arm}-{rep}"
                            b = dict(key=name, pair_id=pid, qid=row["qid"], trace_id=tid, pos=3,
                                     side=side, arm=arm, rep=rep, forced=point[f"top{arm}"],
                                     seed=len(plan), pilot=True)
                            plan.append(b)
                            if side == "left" and idx != 1:
                                content = r"m+n=\boxed{113}"
                            else:
                                content = "100"
                            suffix = "/think>" + boxed(content)
                            reward, status = g.data8.grade("abc"+chr(b["forced"])+suffix,
                                                           113,row["dataset"])
                            meta = dict(b, reward=reward, status=status, truncated=False)
                            h = g.a.write(self.run/"continuations"/(name+".json"),
                                          dict(meta,tokens=encode(suffix)))
                            ledger.append(dict(meta, n_tokens=len(encode(suffix)), sha256=h))
        digest = g.a.write(analysis/"pairs.jsonl", pairs)
        g.a.write(analysis/"matching.json", dict(sha256=digest,traces_sha256="frozen"))
        g.a.write(self.run/"branches.jsonl", ledger)
        g.a.write(self.run/"branch_plan.json", plan)
        with patch.object(g.a, "index", return_value=({"sha256":"frozen"},[])):
            g.a.effects(self.run, analysis)

    def snapshot(self):
        return {p.relative_to(self.base):g.digest(p.read_bytes())
                for p in (self.base/"runs").rglob("*") if p.is_file()}

    def table(self, file):
        with (self.dest/file).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def test_partial_snapshot(self):
        (self.run/"raw/aime240-00.json").unlink()
        before = self.snapshot()
        g.main(self.base, Codes())
        self.assertEqual(before, self.snapshot())
        self.assertEqual(len(self.table("records.csv")),7)
        self.assertEqual(self.table("effects.csv"),[])
        text = (self.dest/"report.md").read_text(encoding="utf-8")
        self.assertIn("3/4", text)
        self.assertIn("暂不估计", text)

    def test_branch_rescore_and_unchanged_files(self):
        self.make_branches()
        before = self.snapshot()
        g.main(self.base, Codes())
        self.assertEqual(before, self.snapshot())
        self.assertEqual(len(self.table("records.csv")), 8+256)
        self.assertEqual(len(self.table("review.csv")), 8+3*2*8)
        table = self.table("effects.csv")
        main = [e for e in table if e["subset"]=="main" and e["dataset"]=="aime" and
                e["metric"]=="Y" and e["contrast"]=="DB"]
        self.assertEqual({e["rule"]:float(e["estimate"]) for e in main},
                         {"primary":0., "audit":.75, "change":.75})
        self.assertTrue(all(e["lo95"] for e in main))
        expected = (self.dest/"effects.csv").read_bytes()
        g.main(self.base, Codes())
        self.assertEqual((self.dest/"effects.csv").read_bytes(), expected)

    def test_refuses_corruption(self):
        self.make_branches()
        f = next((self.run/"continuations").glob("*.json"))
        f.write_bytes(f.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"checksum"):
            g.main(self.base, Codes())
        self.assertFalse(self.dest.exists())

    def test_refuses_stale_grade(self):
        p = next((self.run/"raw").glob("*.json"))
        g.a.write(p,dict(g.read(p),reward=1))
        with self.assertRaisesRegex(ValueError,"does not reproduce"):
            g.main(self.base, Codes())

    def test_refuses_stale_effects(self):
        self.make_branches()
        p = self.run/"analysis/effects.json"
        frozen = g.read(p)
        frozen["strata"]["DB_aime_main"]["effects"]["Y"]["mean"] = 1
        g.a.write(p,frozen)
        with self.assertRaisesRegex(ValueError,"do not reproduce"):
            g.main(self.base, Codes())


if __name__ == "__main__":
    unittest.main()
