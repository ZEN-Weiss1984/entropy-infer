"""Generate analysis/report.md, CSV and standalone SVGs from a frozen 8B run.

Usage: python report8.py --root <RUN> after analysis8.py --stage summarize.
Only NumPy and the standard library are required, including on a headless node.
"""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import numpy as np
import analysis8 as a

NAMES = {'aime24':'AIME 2024', 'aime25':'AIME 2025', 'aime':'AIME pooled',
         'math500':'MATH-500 calibration', 'hmmt25':'HMMT Feb 2025'}
INK, GRAY, LINE = '#132c46', '#49617a', '#d4dfeb'
COL = dict(zip(a.CELLS, ('#376688', '#ad5c21', '#19826e', '#814f94')))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fmt(x, pct=False):
    return '—' if x is None else (f'{x:.2%}' if pct else f'{x:.5g}')


def est(q, key, pct=False):
    x = q[key]
    interval = x['ci95']
    return fmt(x['mean'], pct) + (' ['+', '.join(fmt(v, pct) for v in interval)+']' if interval else '')


class SVG:
    def __init__(self, title, desc, height):
        self.rows = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" '
                     f'viewBox="0 0 1100 {height}" font-family="Arial, sans-serif">',
                     f'<title>{html.escape(title)}</title>']
        self.box(0, 0, 1100, height, '#ffffff')
        self.text(42, 41, title, 24, bold=True)
        self.text(42, 68, desc, 14, GRAY)

    def text(self, x, y, s, size=13, color=INK, anchor='start', bold=False):
        self.rows.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
                         f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">'
                         f'{html.escape(str(s))}</text>')

    def line(self, x1, y1, x2, y2, color=LINE, width=1, dash='none'):
        self.rows.append(f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" '
                         f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def box(self, x, y, w, h, color):
        self.rows.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    def point(self, x, y, color, radius=5):
        self.rows.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')

    def save(self, path):
        path.write_text('\n'.join(self.rows + ['</svg>']), encoding='utf8')


def distributions(root, out, summary, th):
    """Check the complete trace set while accumulating binned counts in one pass."""
    expected = read(root/'expected.json')
    seen, digest = set(), hashlib.sha256()
    cap = max(4, int(np.ceil(1.2*th['p90'])))
    hist, counts = {}, {}
    for path in sorted((root/'traces').glob('*.npz')):
        t = a.load(path, digest)
        a.check(t['trace_id'] not in seen, 'duplicate trace')
        seen.add(t['trace_id'])
        y, v = t['dataset'], t['valid']
        h, c = t['H'][v].astype(float), a.depth(t['js'][v])
        bins = np.clip(np.floor(h*80/cap).astype(int), 0, 80)
        hh = np.bincount((c-1)*81+bins, minlength=36*81).reshape(36, 81)
        cc = np.bincount(a.cells(h >= th['p80'], c), minlength=4)
        hist[y] = hist.get(y, 0)+hh
        counts[y] = counts.get(y, 0)+cc
    a.check(len(expected) == len(seen) and seen == set(expected) and digest.hexdigest() == th['sha256'],
            'trace inventory changed, refusing stale report')
    if any(y in hist for y in a.AIME):
        counts['aime'] = sum(counts.get(y, 0) for y in a.AIME)
    a.check(summary['thresholds'] == th and set(summary['cohorts']) == set(counts), 'inconsistent summary')
    for y, vector in counts.items():
        got = summary['cohorts'][y].get('main', {}).get('tokens', [0]*4)
        a.check(np.array_equal(vector, got), f'ABCD mismatch {y}')
    with (out/'density.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'first_layer', 'c_over_L', 'H_from_nat', 'H_until_nat_exclusive', 'positions'])
        for y, mat in hist.items():
            for c, b in np.ndindex(mat.shape):
                w.writerow([y, c+1, (c+1)/36, b*cap/80, '' if b==80 else (b+1)*cap/80, mat[c, b]])
    return hist, cap


def density_plot(mat, cap, y, main, th, path):
    n = mat.sum()
    svg = SVG(NAMES[y]+'    |    Entropy and first settling depth',
              f'{n:,} thinking positions. Left: pooled counts on a log scale. Right: equal question weights with 95% intervals.', 498)
    x, bottom, h, w = 75, 398, 288, 486
    svg.text(x, 97, 'First settling layer / 36', 14, bold=True)
    svg.box(x, bottom-h, w, h, '#f4f7fa')
    vmax = np.log1p(mat.max())
    def color(r):
        return '#%02x%02x%02x' % tuple((np.array([211, 233, 240]) - r*np.array([197, 165, 126])).astype(int))
    for layer, b in zip(*np.nonzero(mat)):
        svg.box(x+6*b, bottom-8*(layer+1), 6.1, 8.1, color(np.log1p(mat[layer,b])/vmax))
    for layer in [1, 9, 18, 27, 36]:
        svg.text(x-8, bottom-8*(layer-.5)+4, f'{layer/36:.2f}', anchor='end')
    for b in range(0, 81, 20):
        svg.text(x+6*b, bottom+20, f'{b*cap/80:g}'+('+' if b==80 else ''), anchor='middle')
    svg.text(x+w/2, 443, 'Final entropy (nats)', 13, anchor='middle')
    edge = x+480*th['p80']/cap
    svg.line(edge, bottom-h, edge, bottom, '#ae401c', 1.6, '5 3')
    svg.line(x, bottom-240, x+w, bottom-240, '#ae401c', 1.6, '5 3')
    svg.text(620, 97, 'Cell share', 14, bold=True)
    for i, label in enumerate(('Low / early', 'High / early', 'Low / late', 'High / late')):
        k, row = a.CELLS[i], 138+i*69
        val = main['question_equal'][k]
        svg.text(620, row, k+'   '+label, 15, COL[k], bold=True)
        svg.text(1030, row, f"{val['mean']:.2%}    ·    {main['tokens'][i]:,} positions", 14, anchor='end')
        svg.box(620, row+12, 410, 13, '#eef3f8')
        svg.box(620, row+12, 410*val['mean'], 13, COL[k])
        if val['ci95']:
            lo, hi = [620+410*v for v in val['ci95']]
            svg.line(lo, row+18, hi, row+18, INK, 2)
            for xx in (lo, hi):
                svg.line(xx, row+13, xx, row+23, INK, 2)
    svg.text(620, 421, f"Cutoffs   H >= {th['p80']:.5g} nats    |    c >= 31 of 36", 14)
    svg.text(620, 443, f"{main['n_questions']} questions, {main['n_traces']} traces. Bars use a 0 to 100% scale.", 13, GRAY)
    for j in range(60):
        svg.box(75+2*j, 463, 2, 10, color(j/59))
    svg.text(206, 473, f'1 to {mat.max():,} positions per occupied bin. Last column includes the entire upper tail.', 12, GRAY)
    svg.save(path)


def match_plot(audit, pairs, path):
    svg = SVG('AIME    |    Balance and matched trajectories',
              'Absolute standardized mean differences (SMD) and layer-wise JSD to the final distribution. Bands show the 25th to 75th percentiles.', 662)
    for j, (k, grp) in enumerate(audit['contrasts'].items()):
        y = 99+j*275
        svg.text(44, y, f'{k[0]} vs {k[1]}    |    {grp["n"]} matched questions', 16, bold=True)
        if not grp['n']:
            continue
        svg.text(44, y+28, 'SMD', bold=True)
        vals = [grp[s]['smd'] for s in ('before','after')]
        limit = max(.25, max([abs(v) for row in vals for v in row if v is not None]+[0])*1.12)
        svg.line(160+280*.1/limit, y+37, 160+280*.1/limit, y+200, '#9d4c30', 1.4, '5 3')
        for i, name in enumerate(['Entropy', 'Top-1 prob.', 'Margin', 'Position']):
            row = y+60+40*i
            svg.text(44, row+4, name)
            svg.line(160, row, 440, row)
            for z, c in enumerate((GRAY, COL[k[0]])):
                v = vals[z][i]
                if v is not None:
                    svg.point(160+280*abs(v)/limit, row, c, 7 if z==0 else 4)
                svg.text(493+53*z, row+4, 'NA' if v is None else f'{abs(v):.3f}', 12, c, 'end')
        svg.text(493, y+28, 'Before', 12, GRAY, 'end')
        svg.text(546, y+28, 'After', 12, COL[k[0]], 'end')
        svg.text(160, y+219, '0')
        svg.text(440, y+219, f'{limit:.2f}', anchor='end')
        svg.text(605, y, 'Median JSD (bits)', 15, bold=True)
        x = np.linspace(623, 1037, 36)
        for value in (0, .5, 1):
            yy = y+200-165*value
            svg.line(x[0], yy, x[-1], yy)
            svg.text(613, yy+4, f'{value:g}', anchor='end')
        for i in [1, 6, 12, 18, 24, 31, 36]:
            svg.text(x[i-1], y+219, i, anchor='middle')
        svg.line(x[30], y+35, x[30], y+200, GRAY, 1, '3 4')
        for side, key in zip(('left','right'), k):
            data = [p[side]['js'] for p in pairs if p['contrast']==k]
            lo, med, hi = y+200-165*np.percentile(data, [25,50,75], axis=0)
            area = ' '.join(f'{u:.2f},{v:.2f}' for u,v in zip(np.r_[x,x[::-1]], np.r_[lo,hi[::-1]]))
            svg.rows.append(f'<polygon points="{area}" fill="{COL[key]}" opacity="0.17"/>')
            for i in range(35):
                svg.line(x[i], med[i], x[i+1], med[i+1], COL[key], 2)
            svg.text(924 if side=='left' else 1000, y, key, 15, COL[key], bold=True)
    svg.text(44, 640, 'Dashed balance line: |SMD| = 0.10. Before uses eligible positions. After uses one pair per matched question. NA indicates zero spread.', 13, GRAY)
    svg.save(path)


def grid_plot(groups, path):
    """Plot the prespecified grid on one shared symmetric color scale."""
    entries = [(y, g) for y, g in groups.items() if 'main' in g and y != 'aime']
    svg = SVG('Sensitivity to settling thresholds',
              'Late share among high-entropy positions minus late share among low-entropy positions. Box: primary setting. Gray: undefined.',
              130+178*len(entries))
    for i, (y, g) in enumerate(entries):
        top = 90+178*i
        svg.text(44, top+32, NAMES[y], 15, bold=True)
        svg.text(44, top+56, 'JSD cutoff (bits)', color=GRAY)
        for col, r in enumerate((.80, .85, .90, .95)):
            x = 247+col*198
            svg.text(x+96, top+15, f'Depth fraction {r:.2f}', anchor='middle')
            for row, cut in enumerate((.25, .50, .75)):
                yy = top+25+row*40
                if col == 0:
                    svg.text(x-24, yy+24, f'{cut:.2f}', anchor='end')
                value = g[f'g{cut:.2f}_rho{r:.2f}']['question_equal']['deep_diff']['mean']
                if value is None:
                    color, label = '#d1d5dc', 'NA'
                else:
                    v = np.sqrt(min(1, abs(value)))
                    dark = np.array([36, 90, 143] if value>=0 else [164, 65, 25])
                    color = '#%02x%02x%02x' % tuple((248*(1-v)+dark*v).astype(int))
                    label = f'{value*100:+.2f} pp'
                if (col, row) == (1, 1):
                    svg.box(x-2, yy-2, 196, 40, INK)
                svg.box(x, yy, 192, 36, color)
                svg.text(x+96, yy+24, label, 14, '#fff' if value is not None and abs(value)>.4 else INK, 'middle')
    svg.save(path)


def effects_plot(data, path):
    svg = SVG('AIME    |    Branch effects',
              'Differences between matched positions. Horizontal bars show 95% intervals from the stratified question bootstrap.', 482)
    for j, (key, title) in enumerate([('Y','Squared success gap'), ('p1p2Y','Probability-weighted gap')]):
        start = 252 + j*425
        rows = [(c, y, data['strata'].get(f'{c}_{y}_main')) for c in ('DB','CA') for y in (*a.AIME, 'aime')]
        vals = [r['effects'][key] for c,y,r in rows if r]
        lim = 1.12*max([abs(n) for t in vals for n in (t['ci95'] or [t['mean']])] + [1e-6])
        svg.text(start, 108, title, 16, bold=True)
        def at(v):
            return start + 151 + 151*v/lim
        svg.line(at(0), 121, at(0), 394, GRAY)
        for i, (c,y,row) in enumerate(rows):
            ry = 145+46*i
            if j==0:
                svg.text(44, ry+4, f'{c[0]}−{c[1]}    {NAMES[y]}', 14, COL[c[0]], bold=y=='aime')
                svg.text(232, ry+4, f"n={row['questions'] if row else 0}", 12, GRAY, 'end')
            if row:
                e = row['effects'][key]
                if e['ci95']:
                    svg.line(at(e['ci95'][0]), ry, at(e['ci95'][1]), ry, COL[c[0]], 2)
                svg.point(at(e['mean']), ry, COL[c[0]])
                svg.text(start+380, ry+4, f"{e['mean']:.4g}", 13, INK, 'end')
        for tick in [-lim, 0, lim]:
            svg.text(at(tick), 418, f'{tick:.3g}', 12, GRAY, 'middle')
    svg.text(44, 454, 'Positive values indicate larger consequences at the later-settling position. Forced top-2 alternatives cover one action pair.', 14)
    svg.save(path)


def branches(root, out, md, th):
    if not (out/'matching.json').exists():
        md.append('未发现配对统计。')
        return
    audit = read(out/'matching.json')
    a.check(audit['traces_sha256']==th['sha256'] and sha(out/'pairs.jsonl')==audit['sha256'], 'stale pairs')
    pairs = [json.loads(line) for line in (out/'pairs.jsonl').read_text(encoding='utf8').splitlines()]
    match_plot(audit, pairs, out/'matching.svg')
    md.extend([f"共 {audit['n_questions']} 题，{audit['valid']:,} 个思考位置，剔除 {audit['excluded']:,} 个，其中晚段占全部思考位置 {fmt(audit['late_fraction'],True)}。",
               '', '![配对平衡与分层轨迹](matching.svg)', '', '| 对比 | AIME 24 | AIME 25 | 变量 | 前 SMD | 后 SMD |',
               '|---|---:|---:|---|---:|---:|'])
    for k, grp in audit['contrasts'].items():
        for i, feature in enumerate(a.COV):
            values = [fmt(grp[when]['smd'][i]) if grp[when] else '—' for when in ('before','after')]
            md.append(f"| {k} | {grp['by_year']['aime24']} | {grp['by_year']['aime25']} | {feature} | "+' | '.join(values)+' |')
    md.extend(['', '配对前统计所有符合条件的位置，配对后每题每种对比仅保留一对。若配对后 |SMD| 超过 0.10，须检查半宽卡尺子集。', '', '## 强制改选的后果', ''])
    if not (out/'effects.json').exists():
        md.append('分支效应尚未计算。')
        return
    data = read(out/'effects.json')
    if not data.get('branches_complete'):
        md.append('分支结果不完整，暂不报告效应。')
        return
    if not (len(pairs)==data['n_pairs'] and audit['sha256']==data['pairs_sha256'] and
            (root/'branches.jsonl').is_file() and sha(root/'branches.jsonl')==data['branches_sha256'] and
            (out/'pair_scores.jsonl').is_file() and sha(out/'pair_scores.jsonl')==data['scores_sha256']):
        md.append('配对或分支文件已改变，请重新运行 effects。')
        return
    effects_plot(data, out/'branch_effects.svg')
    coverage = '已达到' if data['db_meets_coverage'] else '未达到'
    md.extend([f"完成 {len(pairs)*32:,} 条独立续写。D−B {coverage} 30 题覆盖门槛，仍须检查分年方向、区间和对照。",
               '', '![分支效应](branch_effects.svg)', '', '| 对比 | 样本 | 题数 | ΔY | Δ(p₁p₂Y) | Δ(Q₁−Q₂) |',
               '|---|---|---:|---:|---:|---:|'])
    for contrast in ('DB', 'CA'):
        for year, name in [*( (y,'main') for y in (*a.AIME,'aime') ), *( ('aime',k) for k in ('strict','stable','tail_js','tail_cos') )]:
            g = data['strata'].get(f'{contrast}_{year}_{name}')
            vals = [est(g['effects'], k) for k in ('Y','p1p2Y','signed_Q1_minus_Q2')] if g else ['—']*3
            md.append(f"| {contrast} | {year} {name} | {g['questions'] if g else 0} | "+' | '.join(vals)+' |')
    md.extend(['', 'Y 是两半独立续写的成功率差乘积。表中均为左组减右组。p₁p₂Y 只衡量前两候选对动作价值方差的贡献。',
               '', 'strict 保留原配对中满足半宽卡尺者，stable 保留持续收敛仍跨深浅界者，tail_js 和 tail_cos 保留相应去末层变化左大于右者。这些筛选改变了可比较题目范围。'])


def main(root):
    out = root/'analysis'
    s, th = read(out/'summary.json'), read(out/'thresholds.json')
    hist, cap = distributions(root, out, s, th)
    md = ['# Qwen3-8B 输出熵与收敛深度', '', f"运行目录 `{root.name}`，共 {th['n_traces']:,} 条轨迹。MATH-500 校准位置共 {th['n_calibration']:,} 个。",
          '', f"高熵阈值 H ≥ {th['p80']:.7g} nat。逐层 JSD 首次 ≤ 0.5 bit 的层号为 c，c ≥ 31 归入晚收敛。",
          '', 'A 低熵早收敛，B 高熵早收敛，C 低熵晚收敛，D 高熵晚收敛。各组执行相同层数，早晚不直接代表实际算力。',
          '', '各轨迹先按位置统计，再按题内轨迹和题目依次等权。条件概率由等权联合占比计算。括号给出按题分层抽样 2,000 次的 95% 区间，缺少数据用破折号表示，重采样无足够变异时省略区间。',
          '', '## 各数据集', '', '| 数据 | 题数 | 总轨迹 | 截断 | 无思考段 | 位置 | ρ(H,c) | 深层率之差（高熵减低熵） |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    groups = {k:s['cohorts'][k] for k in ('aime',*a.AIME,'hmmt25','math500') if k in s['cohorts']}
    for y, g in groups.items():
        m, all_ = g.get('main'), g['all_response']
        q = m['question_equal'] if m else None
        vals = [est(q, k, k=='deep_diff') if q else '—' for k in ('spearman_H_c','deep_diff')]
        md.append(f"| {NAMES[y]} | {all_['n_questions']} | {all_['n_traces']} | {g['truncated']} | {g['empty_thinking']} | {sum(m['tokens']) if m else 0:,} | "+' | '.join(vals)+' |')
    grid_plot(groups, out/'sensitivity.svg')
    md.extend(['', '![深层率差的阈值敏感性](sensitivity.svg)'])
    with (out/'sensitivity.csv').open('w', encoding='utf8', newline='') as f:
        rows = csv.writer(f)
        rows.writerow(['dataset','variant','questions','traces','statistic','estimate','lo95','hi95'])
        for y, g in groups.items():
            if 'main' not in g:
                continue
            for v, result in g.items():
                if isinstance(result, dict) and 'question_equal' in result:
                    for k, z in result['question_equal'].items():
                        rows.writerow([y,v,result['n_questions'],result['n_traces'],k,z['mean'],*(z['ci95'] or ['',''])])
            m, q = g['main'], g['main']['question_equal']
            md.extend(['', '## '+NAMES[y], ''])
            if y in hist:
                density_plot(hist[y], cap, y, m, th, out/f'{y}.svg')
                md.extend([f'![位置密度与四格占比]({y}.svg)', ''])
            md.extend(['| 组 | 位置数 | 轨迹数 | 题数 | 位置汇总 | 题目等权 |','|---|---:|---:|---:|---:|---:|'])
            for i, key in enumerate(a.CELLS):
                md.append(f"| {key} | {m['tokens'][i]:,} | {m['traces'][i]} | {m['questions'][i]} | {fmt(m['pooled'][i],True)} | {est(q,key,True)} |")
            matrix = np.array(g['first_to_stable_ABCD'])
            moved = 1-matrix.trace()/matrix.sum()
            md.extend(['', f"高熵组晚收敛率 {est(q,'deep_given_high',True)}，低熵组 {est(q,'deep_given_low',True)}。D 的轨迹内独立参照为 {est(q,'independent_D',True)}。",
                       '', f"改用持续收敛时 {moved:.2%} 的位置切换组别。H 与晚段相邻层 JSD 的秩相关为 {est(q,'spearman_H_tail_js')}，与余弦距离的秩相关为 {est(q,'spearman_H_tail_cos')}。",
                       '', '| 口径 | 轨迹数 | D 占比 | 深层率之差 |','|---|---:|---:|---:|'])
            for v in ('main','stable','uniform','shuffle','nat_0.50','p70','p90','within_trace_p80','complete_only','all_response','no_norm'):
                if v in g:
                    z = g[v]['question_equal']
                    md.append(f"| {v} | {g[v]['n_traces']} | {est(z,'D',True)} | {est(z,'deep_diff',True)} |")
                else:
                    md.append(f'| {v} | 0 | — | — |')
            md.extend(['', '深层率之差的阈值网格', '', '| JSD 上限 | ρ 0.80 | ρ 0.85 | ρ 0.90 | ρ 0.95 |', '|---|---:|---:|---:|---:|'])
            for cut in (.25,.50,.75):
                vals = [g[f'g{cut:.2f}_rho{r:.2f}']['question_equal']['deep_diff']['mean'] for r in (.8,.85,.9,.95)]
                md.append(f'| {cut:.2f} bit | '+' | '.join(fmt(v,True) for v in vals)+' |')
    md.extend(['', '## AIME 配对与共同支持', ''])
    branches(root, out, md, th)
    md.extend(['', '[分箱数据](density.csv) · [稳健性结果](sensitivity.csv) · [完整统计](summary.json)', '',
               '轨迹 SHA-256', '', f"`{th['sha256']}`", ''])
    (out/'report.md').write_text('\n'.join(md), encoding='utf8')
    print(out/'report.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root)
