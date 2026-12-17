"""Synthetic end-to-end tests use only temporary paths, no network or model."""
import tempfile
import shutil
import synthesis8
from unittest import TestCase, mock
from pathlib import Path
import run8 as r
from test_analysis8 import sample
import report8


class Engine:
    model = None
    chat_template = "mock"
    def __init__(self):
        self.tokenizer = self
        self.seen = set()
    def prompt(self, problem):
        return [200,100]
    def decode(self, ids, **kwargs):
        return r"...</think> \boxed{1}"
    def generate(self, reqs):
        for q in reqs:
            assert q["seed"] not in self.seen
            self.seen.add(q["seed"])
        return [dict(tokens=[20,21,22,23,24],truncated=False) for q in reqs]


def fake_probe(*args, **kwargs):
    row = sample("math500","x","x")
    for key in ("trace_id","dataset","qid","correct","truncated"):
        del row[key]
    row["js_no_norm"] = row["js"].copy()
    return row


class TestFlow(TestCase):
    def setUp(self):
        # For offline tests use the frozen IDs, with synthetic problem and answer fields.
        # If a local benchmark exists, run the normal integrity checks on it instead.
        if not r.DATA.exists():
            frozen = r.read(r.BASE / "frozen-manifest.json")
            self.assertEqual(frozen["questions_sha256"], r.SHA)
            questions = {v["qid"]:dict(v,problem="What is one?",answer="1") for v in frozen["items"]}
            fixture = mock.patch.object(r, "questions", return_value=questions)
            fixture.start()
            self.addCleanup(fixture.stop)

    def test_plan(self):
        a,b,c = r.plan("primary"),r.plan("robustness"),r.plan("primary",True)
        self.assertEqual((len(a),len(b),len(c)),(580,460,4))
        self.assertEqual(len(set(x["seed"] for x in a+b+c)),1044)
        self.assertTrue(all(x["max_new"]==512 for x in c))
        self.assertEqual(sum(x["dataset"]=="math500" for x in a),100)
        self.assertEqual(sum(x["dataset"]=="hmmt25" for x in b),120)

    def test_full_flow_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"primary"
            plan = r.plan("primary")
            jobs = [next(j for j in plan if j["dataset"]==k) for k in ("math500","aime24","aime25")]
            r.setup(root,jobs)
            engine = Engine()
            r.generate(root,jobs,engine,2)
            r.generate(root,jobs,engine,1)
            with mock.patch.object(r.probe8,"extract",side_effect=fake_probe):
                r.replay(root,jobs,engine)
            cal = r.audit(root,jobs[:1],"calibration")
            r.analysis.main(root,"summarize")
            r.analysis.main(root,"match")
            self.assertEqual(cal["p80"],r.read(root/"analysis/thresholds.json")["p80"])
            tasks = r.branch_plan(root)
            self.assertEqual(len(tasks),128)
            for t in tasks:
                req,pre = r.branch_request(root,t)
                self.assertEqual(pre,[20,21,22,23,24][:t["pos"]]+[t["forced"]])
                self.assertEqual(req["max_new"]+len(pre),28672)
                self.assertEqual(req["prompt_ids"],[200,100]+pre)
            r.branches(root,tasks,engine,16)
            r.branches(root,tasks,None,1)
            self.assertEqual(len(engine.seen),131)
            r.analysis.main(root,"effects")
            report8.main(root)
            self.assertTrue(r.read(root/"analysis/effects.json")["branches_complete"])
            self.assertTrue((root/"analysis/report.md").is_file())
            shutil.copytree(root,root.parent/"robustness")
            synthesis8.summarize(root.parent)
            result=(root.parent/"结论.md").read_text(encoding="utf8")
            self.assertIn("主假设证据不足",result)
            self.assertIn("不足 30 题",result)
            path=root/"raw"/(tasks[0]["trace_id"]+".json")
            path.write_bytes(path.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"action mismatch"):
                r.branch_request(root,tasks[0])
