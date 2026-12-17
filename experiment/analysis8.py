"""Frozen Qwen3-8B analysis. Run summarize, match (primary only), then effects."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

SEED, REPS, L = 20261216, 2000, 36
AIME = ('aime24', 'aime25')
FIELDS = 'H p1 p2 top1 top2 pos valid eligible kind tail_js tail_cos uniform_js shuffle_c'.split()
LIMITS = np.array([.10, .05, .05, 1024.])
COV = ['H', 'p1', 'margin', 'pos']
CELLS = 'ABCD'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(path, data):
    def dump(row):
        return json.dumps(row, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist())
    text = ''.join(dump(x)+'\n' for x in data) if path.suffix == '.jsonl' else dump(data)+'\n'
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text, encoding='utf8')
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, digest=None):
    data = path.read_bytes()
    if digest is not None:
        digest.update(hashlib.sha256(data).digest())
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        t = {k: f[k] for k in FIELDS + ['js']}
        for k in ('qid', 'dataset', 'trace_id', 'truncated', 'correct'):
            t[k] = f[k].item()
        if 'js_no_norm' in f:
            t['js_no_norm'] = f['js_no_norm']
    n = len(t['H'])
    check(t['dataset'] in (*AIME, 'math500', 'hmmt25') and t['qid'] and t['trace_id'], path)
    check(isinstance(t['truncated'], bool) and isinstance(t['correct'], bool), path)
    check(n > 0 and all(t[k].shape == (n,) for k in FIELDS), path)
    check(all(t[k].dtype.kind == 'b' for k in ['eligible', 'valid']), path)
    check(all(np.isfinite(t[k]).all() for k in FIELDS if k != 'kind'), path)
    check(t['pos'].dtype.kind in 'iu' and (np.diff(t['pos'].astype(float)) > 0).all()
          and t['pos'][0] >= 0, path)
    check((t['top1'] != t['top2']).all() and (t['p1'] >= t['p2']).all()
          and (t['p2'] >= 0).all() and (t['p1'] + t['p2'] <= 1.001).all(), path)
    check((t['H'] >= -1e-5).all() and ((t['shuffle_c'] >= 1) & (t['shuffle_c'] <= L)).all(), path)
    for k, mx in [('uniform_js', 1), ('tail_js', 1), ('tail_cos', 2)]:
        check(((t[k] >= -1e-5) & (t[k] <= mx+1e-5)).all(), f'bad {k}: {path}')
    for j in [t['js']] + ([t['js_no_norm']] if 'js_no_norm' in t else []):
        check(j.shape == (n, L) and j.min() >= -1e-5 and j.max() <= 1.00001
              and np.abs(j[:, -1]).max() <= 1e-6, f'invalid JSD: {path}')
    return t


def calibration_thresholds(values):
    # Identical FP64 interpolation for early freezing, auditing and reporting.
    p = np.percentile(np.asarray(values, dtype=np.float64), [70, 80, 90])
    return dict(zip(['p70','p80','p90'],p.tolist()))


def index(root, out):
    expected = json.loads((root/'expected.json').read_text(encoding='utf8'))
    check(isinstance(expected, list) and expected and len(set(expected)) == len(expected), 'bad expected.json')
    digest = hashlib.sha256()
    paths, cal = {}, []
    for path in sorted((root/'traces').glob('*.npz')):
        t = load(path, digest)
        tid = t['trace_id']
        check(tid not in paths, f'duplicate trace {tid}')
        paths[tid] = (t['dataset'], t['qid'], path)
        if t['dataset'] == 'math500':
            cal.append(t['H'][t['valid']])
    diff = sorted(set(paths) ^ set(expected))
    check(not diff, f'incomplete/unexpected traces ({len(diff)}): {diff[:5]}')
    check(cal and sum(map(len, cal)), 'no valid math500 calibration tokens')
    th = calibration_thresholds(np.concatenate(cal))
    th.update(n_calibration=int(sum(map(len, cal))), n_traces=len(paths), sha256=digest.hexdigest(),
              js_bits=.5, rho=.85, deep_from=31, seed=SEED)
    lock = out/'thresholds.json'
    if lock.exists():
        check(json.loads(lock.read_text(encoding='utf8')) == th, 'frozen run changed, use a new root')
    else:
        write(lock, th)
    return th, sorted(paths.values())


def depth(js, g=.5, stable=False):
    if stable:
        return 1 + np.max(np.where(js > g, np.arange(1, L+1), 0), axis=1)
    return 1 + (js <= g).argmax(1)


def ranks(x):
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - .5*counts)[inv]


def spearman(x, y):
    if len(x) < 2 or not np.ptp(x) or not np.ptp(y):
        return np.nan
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def cells(high, c, r=.85):
    return high.astype(np.int8) + 2*(c >= np.ceil(L*r)).astype(np.int8)


def variants(t, th):
    v = t['valid']
    h, js = t['H'][v].astype(float), t['js'][v]
    high = h >= th['p80']
    c = depth(js)
    yield 'main', high, c, .85
    yield 'stable', high, depth(js, stable=True), .85
    yield 'uniform', high, np.where(t['uniform_js'][v] <= .5, 1, L), .85
    yield 'shuffle', high, t['shuffle_c'][v], .85
    yield 'nat_0.50', high, depth(js, .5/np.log(2)), .85
    if 'js_no_norm' in t:
        yield 'no_norm', high, depth(t['js_no_norm'][v]), .85
    for g in (.25, .5, .75):
        cg = depth(js, g)
        for r in (.8, .85, .9, .95):
            yield f'g{g:.2f}_rho{r:.2f}', high, cg, r
    for p in ('p70', 'p90'):
        yield p, h >= th[p], c, .85
    yield 'within_trace_p80', h >= np.percentile(h, 80), c, .85
    if not t['truncated']:
        yield 'complete_only', high, c, .85


def resample(keys):
    """Per-year fixed sample sizes; each row is a question cluster weight vector."""
    rng = np.random.default_rng(SEED)
    w = np.zeros((REPS+1, len(keys)))
    years = np.array([k[0] for k in keys])
    for year in sorted(set(years)):
        idx = np.where(years == year)[0]
        w[1:, idx] = rng.multinomial(len(idx), np.ones(len(idx))/len(idx), REPS)
    w[0] = 1
    return w


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def average(x, w):
    return divide(w @ np.nan_to_num(x), w @ np.isfinite(x).astype(float))


def estimates(x, labels, supported=True):
    result = {}
    for name, col in zip(labels, x.T):
        valid = col[1:][np.isfinite(col[1:])]
        result[name] = dict(mean=float(col[0]) if np.isfinite(col[0]) else None,
                            ci95=np.percentile(valid, [2.5, 97.5]) if supported and len(valid) >= .95*REPS else None,
                            finite_draws=len(valid))
    return result


def aggregate(rows):
    # [year, question, counts ABCD, optional trace statistics]
    keys = sorted(set((year, q) for year, q, *_ in rows))
    by = defaultdict(list)
    counts = np.stack([r[2] for r in rows])
    for year, q, n, stats in rows:
        frac = n / n.sum()
        by[year, q].append(np.r_[frac, (frac[1]+frac[3])*(frac[2]+frac[3]), stats])
    def mean(a):
        z = np.array(a)
        return divide(np.nansum(z, axis=0), np.isfinite(z).sum(0))
    means = np.stack([mean(by[k]) for k in keys])
    w = resample(keys)
    x = average(means, w)
    a, b, c, d = x[:, :4].T
    hi, lo = divide(d, b+d), divide(c, a+c)
    labels = list(CELLS) + ['independent_D']
    if x.shape[1] > 5:
        labels += ['spearman_H_c', 'spearman_H_tail_js', 'spearman_H_tail_cos']
    labels += ['deep_given_high', 'deep_given_low', 'deep_diff', 'excess_D']
    supported = len(keys) > len(set(k[0] for k in keys))
    return dict(n_questions=len(keys), n_traces=len(rows), supported=supported,
                tokens=counts.sum(0), traces=(counts > 0).sum(0), questions=(means[:, :4] > 0).sum(0),
                pooled=counts.sum(0)/counts.sum(), question_equal=estimates(
                    np.column_stack([x, hi, lo, hi-lo, d-x[:, 4]]), labels, supported))


def summarize(paths, th, out):
    group, meta = defaultdict(lambda: defaultdict(list)), []
    for year, q, path in paths:
        t = load(path)
        v = t['valid']
        meta.append(dict(dataset=year, qid=q, trace_id=t['trace_id'], truncated=t['truncated'],
                         correct=t['correct'], valid=int(v.sum()), tokens=len(v),
                         dtr=float((depth(t['js']) >= 31).mean()), neg_H=-float(t['H'].mean())))
        specs = [('all_response', t['H'].astype(float) >= th['p80'], depth(t['js']), .85)]
        if v.any():
            specs.extend(variants(t, th))
        for name, high, c, r in specs:
            z = cells(high, c, r)
            stats = []
            if name == 'main':
                main = z
                stats = [spearman(t['H'][v], m) for m in (c, t['tail_js'][v], t['tail_cos'][v])]
            for y in ([year, 'aime'] if year in AIME else [year]):
                if name == 'stable':
                    group[y]['transitions'].append(np.bincount(main*4+z, minlength=16))
                group[y][name].append((year, q, np.bincount(z, minlength=4), stats))
    result = {}
    for y, gs in group.items():
        trans = gs.pop('transitions', [])
        result[y] = {k: aggregate(rows) for k, rows in gs.items()}
        result[y]['first_to_stable_ABCD'] = np.sum(trans, 0).reshape(4, 4) if trans else None
        result[y]['empty_thinking'] = len(gs['all_response'])-len(gs['main'])
        result[y]['valid_thinking'] = bool(gs['main'])
        result[y]['no_norm_traces'] = len(gs.get('no_norm', []))
        result[y]['truncated'] = sum(x['truncated'] for x in meta
                                     if x['dataset'] in (AIME if y == 'aime' else [y]))
    write(out/'sequences.jsonl', meta)
    write(out/'summary.json', dict(order=CELLS, thresholds=th, bootstrap=REPS, cohorts=result))


def nearest(x, kind, cell, contrast, rng):
    """Exact L1 search. Current best bounds the position window. Seeded traversal breaks ties."""
    a, b = (CELLS.index(s) for s in contrast)
    best, pair = np.inf, None
    for k in rng.permutation(np.unique(kind)):
        left = rng.permutation(np.flatnonzero((kind == k) & (cell == a)))
        right = rng.permutation(np.flatnonzero((kind == k) & (cell == b)))
        if not len(left) or not len(right):
            continue
        right = right[np.argsort(x[right, 3], kind='stable')]
        pos = x[right, 3]
        for offset in range(0, len(left), 48):
            batch = left[offset:offset+48]
            width = min(best, 1)*1024 + 1e-8
            low = np.searchsorted(pos, x[batch, 3]-width)
            high = np.searchsorted(pos, x[batch, 3]+width, side='right')
            n = high-low
            if not n.sum():
                continue
            ii = np.repeat(batch, n)
            jj = right[np.arange(len(ii))+np.repeat(high-n.cumsum(), n)]
            delta = np.abs(x[ii]-x[jj])/LIMITS
            scores = np.where(delta.max(1) <= 1+1e-10, delta.sum(1), np.inf)
            p = scores.argmin()
            if scores[p] < best:
                best, pair = scores[p], (ii[p], jj[p])
                if best == 0:
                    return pair
    return pair


def balance(arrays):
    if any(not v for v in arrays):
        return None
    a, b = [np.concatenate(v, 0) for v in arrays]
    sd = np.sqrt((a.var(0)+b.var(0))/2)
    diff = a.mean(0)-b.mean(0)
    smd = [float(d/s) if s else (0. if not d else None) for d, s in zip(diff, sd)]
    return dict(mean_diff=diff, smd=smd, imbalance=any(s is None or abs(s) > .10 for s in smd))


def match(paths, th, out):
    check('robust' not in out.parent.name.lower(), 'branches restricted to primary')
    qs, pairs, rng = defaultdict(list), [], np.random.default_rng(SEED)
    before, after = ({c: [[], []] for c in ('DB', 'CA')} for _ in range(2))
    valid = excluded = late = 0
    for year, q, path in paths:
        if year in AIME:
            qs[year, q].append(path)
    check(qs, 'no AIME questions')
    for (year, q), files in qs.items():
        traces = [load(f) for f in files]
        for t in traces:
            valid += int(t['valid'].sum())
            late += int((t['valid'] & (t['pos'] >= 24576)).sum())
        sel = [np.flatnonzero(t['valid'] & t['eligible'] & (t['pos'] < 24576)) for t in traces]
        excluded += sum(int(t['valid'].sum())-len(i) for t, i in zip(traces, sel))
        tid = np.repeat(np.arange(len(traces)), list(map(len, sel)))
        idx = np.concatenate(sel)
        def field(name):
            return np.concatenate([t[name][i] for t, i in zip(traces, sel)])
        c = np.concatenate([depth(t['js'][i]) for t, i in zip(traces, sel)])
        x = np.column_stack([field('H'), field('p1'), field('p1').astype(float)-field('p2'), field('pos')])
        z, kind = cells(x[:, 0] >= th['p80'], c), field('kind')
        def entry(i):
            t, j = traces[tid[i]], idx[i]
            return dict(trace_id=t['trace_id'], cell=CELLS[z[i]], depth=int(c[i]), js=t['js'][j],
                        stable_depth=int(depth(t['js'][j:j+1], stable=True)[0]),
                        **{k: t[k][j].item() for k in FIELDS})
        for contrast in before:
            for h, label in enumerate(contrast):
                if np.any(z == CELLS.index(label)):
                    before[contrast][h].append(x[z == CELLS.index(label)])
            pick = nearest(x, kind, z, contrast, rng)
            if pick is None:
                continue
            i, j = pick
            for h, ix in enumerate(pick):
                after[contrast][h].append(x[ix:ix+1])
            pid = hashlib.sha256(f"{th['sha256']}|{year}|{q}|{contrast}|{i}|{j}".encode()).hexdigest()[:24]
            pairs.append(dict(pair_id=pid, qid=q, dataset=year, contrast=contrast,
                              strict=bool(np.all(np.abs(x[i]-x[j]) <= LIMITS/2)), left=entry(i), right=entry(j)))
    pairs.sort(key=lambda p: (hashlib.sha256(f"{SEED}|{p['dataset']}|{p['qid']}".encode()).digest(), p['contrast']))
    digest = write(out/'pairs.jsonl', pairs)
    write(out/'matching.json', dict(sha256=digest, traces_sha256=th['sha256'],
          n_questions=len(qs), valid=valid, excluded=excluded,
          late=late, late_fraction=late/valid if valid else None, covariates=COV, limits=LIMITS,
          contrasts={k: dict(n=len(after[k][0]), before=balance(before[k]), after=balance(after[k]),
                        by_year={y: sum(p['dataset']==y and p['contrast']==k for p in pairs) for y in AIME})
                        for k in before}))


def scores(rewards, side):
    delta = (rewards[0] - rewards[1]).reshape(2, 4).mean(1)
    y = float(delta.prod())
    return np.array([y, delta.mean(), y*side['p1']*side['p2']])


def effects(root, out):
    path = out/'pairs.jsonl'
    audit = json.loads((out/'matching.json').read_text(encoding='utf8'))
    th, _ = index(root, out)
    check(th['sha256'] == audit['traces_sha256'], 'match inputs changed')
    check(hashlib.sha256(path.read_bytes()).hexdigest() == audit['sha256'], 'pairs changed')
    pairs = {p['pair_id']: p for p in map(json.loads, path.read_text(encoding='utf8').splitlines())}
    check(pairs, 'no matched pairs')
    arms = {pid: {s: np.full((2, 8), np.nan) for s in ('left', 'right')} for pid in pairs}
    source = hashlib.sha256()
    with (root/'branches.jsonl').open('rb') as f:
        for line in f:
            source.update(line)
            row = json.loads(line)
            arm, rep, r = row['arm'], row['rep'], row['reward']
            check(arm in (1, 2) and 0 <= rep < 8 and r in (0, 1), f'invalid branch {row}')
            m = arms[row['pair_id']][row['side']]
            check(np.isnan(m[arm-1, rep]), f'duplicate branch {row}')
            m[arm-1, rep] = r
    missing = sum(int(np.isnan(m).sum()) for sides in arms.values() for m in sides.values())
    check(not missing, f'missing {missing} branch outcomes')
    results, groups = [], defaultdict(list)
    for pid, p in pairs.items():
        a, b = p['left'], p['right']
        l, r = scores(arms[pid]['left'], a), scores(arms[pid]['right'], b)
        delta = l-r
        results.append(dict(pair_id=pid, left=l, right=r, diff=delta))
        for y in [p['dataset'], 'aime']:
            for name, keep in [('main', True), ('strict', p['strict']),
                ('stable', a['stable_depth'] >= 31 > b['stable_depth']),
                ('tail_js', a['tail_js'] > b['tail_js']), ('tail_cos', a['tail_cos'] > b['tail_cos'])]:
                if keep:
                    groups[p['contrast'], y, name].append(((p['dataset'], p['qid']), delta))
    labels = ['Y', 'signed_Q1_minus_Q2', 'p1p2Y']
    stats = {}
    for (contrast, year, name), rows in groups.items():
        keys, vals = zip(*rows)
        supported = len(keys) > len(set(k[0] for k in keys))
        estimates_ = estimates(average(np.stack(vals), resample(keys)), labels, supported)
        stats[f'{contrast}_{year}_{name}'] = dict(questions=len(keys), effects=estimates_)
    primary = stats.get('DB_aime_main', {})
    score_hash = write(out/'pair_scores.jsonl', results)
    write(out/'effects.json', dict(branches_complete=True, n_pairs=len(pairs), order=labels, strata=stats,
          pairs_sha256=audit['sha256'], branches_sha256=source.hexdigest(), scores_sha256=score_hash,
          db_meets_coverage=primary.get('questions', 0) >= 30, bootstrap=REPS))


def main(root, stage='summarize'):
    out = root/'analysis'
    out.mkdir(exist_ok=True)
    if stage == 'effects':
        try:
            effects(root, out)
        except Exception as exc:
            write(out/'effects.json', dict(branches_complete=False, error=str(exc)))
            raise
    else:
        th, paths = index(root, out)
        (match if stage == 'match' else summarize)(paths, th, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=['summarize', 'match', 'effects'], default='summarize')
    opts = parser.parse_args()
    main(opts.root, opts.stage)
