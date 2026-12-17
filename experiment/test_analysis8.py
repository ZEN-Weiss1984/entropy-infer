"""CPU-only analysis regression tests. No pretrained model or torch required."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import analysis8 as a


def sample(dataset, qid, trace_id):
    c = np.array([10, 15, 31, 35, 28])
    js = (np.arange(1, 37)[None, :] < c[:, None]).astype(np.float32)*.88
    return dict(dataset=dataset, qid=qid, trace_id=trace_id, truncated=False, correct=False,
                H=np.array([0.2, .8, .2, .8, 20]), p1=np.array([.95, .65, .95, .65, .51]),
                p2=np.array([.04, .25, .04, .25, .27]), top1=np.arange(5), top2=np.arange(5)+10,
                pos=np.arange(5), valid=np.arange(5)<4, eligible=np.arange(5)<4,
                kind=np.full(5, 'letter'), tail_js=c/90., tail_cos=c/60.,
                uniform_js=np.full(5, .91), shuffle_c=c, js=js)


class TestAnalysis(unittest.TestCase):
    def test_fp32_interpolation(self):
        values=np.random.default_rng(1).normal(size=17).astype(np.float32)
        th=a.calibration_thresholds(values)
        self.assertEqual(th['p80'],float(np.percentile(values.astype(float),80)))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/'analysis'
        (self.root/'traces').mkdir()
        datasets = ['math500', 'aime24', 'aime25']
        for s in datasets:
            np.savez(self.root/'traces'/f'{s}.npz', **sample(s, 'q0', s))
        (self.root/'expected.json').write_text(json.dumps(datasets))

    def test_depth(self):
        j = np.full((2, 36), .9)
        j[:, -1] = 0.
        j[0, 5] = .5
        j[0, 30:] = .1
        np.testing.assert_array_equal(a.depth(j), [6, 36])
        np.testing.assert_array_equal(a.depth(j, stable=True), [31, 36])
        self.assertAlmostEqual(a.spearman([1, 1, 2], [2, 2, 1]), -1)
        self.assertTrue(np.isnan(a.spearman([1, 1], [1, 2])))

    def test_manifest(self):
        (self.root/'expected.json').write_text('["math500", "aime24", "aime25", "missing"]')
        with self.assertRaisesRegex(ValueError, 'missing'):
            a.main(self.root)
        self.assertFalse((self.out/'summary.json').exists())

    def test_frozen(self):
        self.out.mkdir()
        a.index(self.root, self.out)
        t = sample('math500', 'q0', 'math500')
        t['H'] += .01
        np.savez(self.root/'traces'/'math500.npz', **t)
        with self.assertRaisesRegex(ValueError, 'frozen'):
            a.index(self.root, self.out)

    def test_summary(self):
        a.main(self.root)
        out = json.loads((self.out/'summary.json').read_text())
        self.assertAlmostEqual(out['thresholds']['p80'], .8)
        pooled = out['cohorts']['aime']
        self.assertEqual(pooled['main']['tokens'], [2, 2, 2, 2])
        self.assertEqual(pooled['main']['n_questions'], 2)
        self.assertEqual(pooled['main']['question_equal']['deep_diff']['mean'], 0.)
        self.assertEqual(len([k for k in pooled if '_rho' in k]), 12)
        self.assertEqual(pooled['uniform']['tokens'][2:], [4, 4])

    def test_weights(self):
        rows = [('aime24', '1', np.array([1, 0, 0, 0]), []),
                ('aime24', '1', np.array([0, 9, 0, 0]), []),
                ('aime25', '1', np.array([0, 0, 100, 0]), [])]
        stats = a.aggregate(rows)
        self.assertAlmostEqual(stats['pooled'][0], 1/110)
        self.assertAlmostEqual(stats['question_equal']['A']['mean'], .25)
        self.assertIsNone(stats['question_equal']['C']['ci95'])
        rows.append(('aime25', '2', np.array([0, 0, 1, 0]), []))
        np.testing.assert_allclose(a.aggregate(rows)['question_equal']['C']['ci95'], [2/3, 2/3])

    def test_invalid_trace(self):
        t = sample('aime25', 'q0', 'aime25')
        t['js'][-1, -1] = .01
        np.savez(self.root/'traces'/'aime25.npz', **t)
        with self.assertRaisesRegex(ValueError, 'invalid JSD'):
            a.main(self.root, 'summarize')

    def test_brute_force(self):
        for seed in range(8):
            rng = np.random.default_rng(seed)
            x = rng.random((420, 4))*a.LIMITS*5
            x[:, -1] = x[:, -1].astype(int)
            z, k = rng.integers(4, size=len(x)), rng.integers(2, size=len(x))
            left, right = np.where(z==3)[0], np.where(z==1)[0]
            d = np.abs(x[left, None]-x[right])/a.LIMITS
            ok = (d.max(2)<=1) & (k[left, None] == k[right])
            best = np.where(ok, d.sum(2), np.inf).min()
            i, j = a.nearest(x, k, z, 'DB', rng)
            self.assertAlmostEqual((np.abs(x[i]-x[j])/a.LIMITS).sum(), best)

    def test_branches(self):
        a.main(self.root, 'match')
        pairs = [json.loads(s) for s in (self.out/'pairs.jsonl').read_text().splitlines()]
        self.assertEqual(len(pairs), 4)
        rows = []
        for p in pairs:
            self.assertEqual(p['contrast'], p['left']['cell']+p['right']['cell'])
            for side in ('left', 'right'):
                for arm in (1, 2):
                    for rep in range(8):
                        reward = (arm == 1) if side == 'left' else ((rep < 4) == (arm == 1))
                        rows.append(dict(pair_id=p['pair_id'], side=side, arm=arm, rep=rep, reward=int(reward)))
        path = self.root/'branches.jsonl'
        a.write(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, 'missing'):
            a.main(self.root, 'effects')
        self.assertFalse(json.loads((self.out/'effects.json').read_text())['branches_complete'])
        a.write(path, rows+[rows[0]])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            a.main(self.root, 'effects')
        a.write(path, rows)
        a.main(self.root, 'effects')
        r = json.loads((self.out/'effects.json').read_text())
        self.assertFalse(r['db_meets_coverage'])
        self.assertEqual(r['strata']['DB_aime_main']['effects']['Y']['mean'], 2.)
        self.assertAlmostEqual(r['strata']['CA_aime_main']['effects']['p1p2Y']['mean'], 2*.95*.04)

    def test_report_and_replay(self):
        from xml.etree.ElementTree import parse
        import report8 as report
        a.main(self.root)
        report.main(self.root)
        self.assertFalse((self.out/'branch_effects.svg').exists())
        self.test_branches()
        report.main(self.root)
        for name in ('matching', 'branch_effects', 'aime24', 'aime25', 'math500', 'sensitivity'):
            parse(self.out/f'{name}.svg')
        freeze = lambda: {p.name: report.sha(p) for p in self.out.iterdir()}
        before = freeze()
        for stage in ('summarize', 'match', 'effects'):
            a.main(self.root, stage)
        report.main(self.root)
        self.assertEqual(before, freeze())
        (self.root/'branches.jsonl').write_text('')
        report.main(self.root)
        self.assertNotIn('branch_effects.svg', (self.out/'report.md').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
