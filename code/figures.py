"""Every number, table and figure of the paper, from the saved results. Usage: python figures.py

Writes LaTeX to output/: numbers.tex, tab_*.tex and figures/*.pdf. Numbers for the text are rounded and tables hold the
exact ones."""

import json
import os
import re
from math import floor, log10
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
R = HERE + '/results/'
os.makedirs(HERE + '/output/figures', exist_ok=True)
os.chdir(HERE + '/output')
rng = np.random.default_rng(11)
M = {}
K = ['seed', 'wage', 'gain', 'short_term', 'advantage']
plt.rcParams.update(
    {
        'font.family': 'serif',
        'font.serif': ['STIXGeneral'],
        'mathtext.fontset': 'stix',
        'font.size': 9,
        'axes.titlesize': 9.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'pdf.fonttype': 42,
        'legend.frameon': False,
        'axes.axisbelow': True,
        'grid.color': '#E3E3E3',
        'grid.linewidth': 0.6,
    }
)
# Aubergine, gold and teal: distinct under colour-blindness, and the first two in greyscale
FIRST, SECOND, THIRD, GREY, INK = '#55265C', '#B98324', '#4A8C8C', '#6B6B6B', '#222222'
RAMP = mpl.colors.LinearSegmentedColormap.from_list(
    'aubergine', ['#FBF8FB', '#D9C6DC', '#9F78A5', '#55265C', '#35143B']
)
WAGES, GAINS = (20000, 55000, 90000, 130000, 185000, 250000), (30000, 75000, 150000, 225000)
comma = mpl.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'.replace('-', '−'))


def boot(s, rng=rng):
    s = np.asarray(s, float)
    b = s[rng.integers(len(s), size=(10000, len(s)))].mean(1)
    return s.mean(), *np.quantile(b, [0.025, 0.975])


def by(x, c):
    return boot(x.groupby('seed')[c].mean())


def num(x):
    return ('$-$' if round(x) < 0 else '') + f'{abs(round(x)):,}'


def one(x):
    return ('$-$' if round(x, 1) < 0 else '') + f'{abs(x):.1f}'


def cell(c, f=num):
    return f'{f(c[0])} & [{f(c[1])}, {f(c[2])}]'


def approx(x):
    d = 1 - floor(log10(abs(x)))
    return ('$-$' if x < 0 else '') + '\\$' + f'{abs(round(x, d)):,.0f}'  # two significant digits


def pct(x):
    return f'{100 * x:.0f}\\%'


def err(a, x, e, horizontal=False, **k):
    e = np.array(e)
    d = [e[:, 0] - e[:, 1], e[:, 2] - e[:, 0]]
    k = dict(ms=4.5, lw=1.4, capsize=2.5, elinewidth=1) | k
    a.errorbar(e[:, 0], x, xerr=d, **k) if horizontal else a.errorbar(x, e[:, 0], yerr=d, **k)


def save(f, n):
    f.savefig(f'figures/{n}.pdf')
    plt.close(f)


# ------------------------------------------------------------------ main results
def load(f):
    d = pd.read_csv(R + f + '.csv.gz')
    out = {}
    h = 'household'
    for s, sample in (('sim', 'simulated'), ('hist', 'historical')):
        for m, o in (('deadline', 'optimizer'), ('liquid', 'optimizer_liquid')):
            x = d[d['sample'] == sample].pivot_table(index=K, columns=['policy', 'tax'], values=m)
            out[s, m] = pd.DataFrame(
                dict(
                    opt=x[o, h],
                    flat=x[o, 'flat'],
                    bracket=x[o, h] - x[o, 'flat'],
                    fill=x['fill', h],
                    even=x['even', h],
                    strict=x['strict_fill', h],
                    now=x['now', h],
                    end=x['deadline', h],
                )
            ).reset_index()
    q = d[(d['sample'] == 'simulated') & (d.tax == h) & (d.sd > 1)]
    out['risk'] = {p: q[q.policy == p] for p in ('optimizer', 'fill')}
    return out


S, Q, J = (load(f) for f in ('main_single', 'main_random', 'main_joint'))
s0, j0 = S['sim', 'deadline'], J['sim', 'deadline']
names = dict(
    opt='Optimizer',
    flat='Optimizer under matched flat tax',
    bracket='Bracket value',
    fill='Bracket fill',
    even='Even split',
    strict='Strict bracket fill',
    now='Sell now',
    end='Sell at the deadline',
)
for t, X in (('S', S), ('Q', Q), ('J', J)):
    for s in ('sim', 'hist'):
        for m in ('deadline', 'liquid'):
            for c in names:
                M[t + s + m + c] = approx(X[s, m][c].mean())
    M[t + 'share'] = pct(X['sim', 'deadline'].fill.mean() / X['sim', 'deadline'].opt.mean())
    for p, n in (('optimizer', 'Opt'), ('fill', 'Fill')):
        r = X['risk'][p]
        M[t + 'depart' + n] = pct(len(r) / len(X['sim', 'deadline']))
        M[t + 'mean' + n] = approx(r.deadline.mean())
        M[t + 'sd' + n] = approx(r.sd.mean())
        M[t + 'loss' + n] = pct(r.behind.mean())
M['cases'] = f'{len(s0):,}'
M['randcases'] = f'{len(Q["sim", "deadline"]):,}'
for m in ('deadline', 'liquid'):
    with open(f'tab_{m}.tex', 'w') as f:
        for i, (X, title) in enumerate(
            (
                (S, 'A. Single filers'),
                (J, 'B. Married couples filing jointly'),
                (Q, 'C. Single filers, wages and gains drawn at random'),
            )
        ):
            f.write(
                ('\\addlinespace\n' if i else '') + '\\multicolumn{5}{l}{\\emph{Panel %s}} \\\\\n' % title
            )
            for c, n in names.items():
                f.write(n + ' & ' + ' & '.join(cell(by(X[s, m], c)) for s in ('sim', 'hist')) + ' \\\\\n')
wn = dict(zip(WAGES, 'Twenty FiftyFive Ninety OneThirty OneEightyFive TwoFifty'.split()))
for t, x in (('S', s0), ('J', j0)):
    for w, n in wn.items():
        M[t + 'w' + n] = approx(x[x.wage == w].bracket.mean())
    M[t + 'max'] = approx(x.groupby(['wage', 'gain']).bracket.mean().max())

# ------------------------------------------------------------------ the bound
CUT = dict(single=(65550, 200000, 561600), joint=(131100, 250000, 645900))
steps = lambda st, w: [(d, max(0, c - w)) for d, c in zip((0.15, 0.038, 0.05), CUT[st])]
bound = lambda st, w, g, n=3: sum(d * min((n - 1) * m, max(g - m, 0)) for d, m in steps(st, w))


def vary(st, wages, g):
    """Largest saving when schedules differ by year: tax in the first year less the cheapest division (Proposition 'different schedules')."""
    yr = [steps(st, w) for w in wages]
    one = lambda k: sum(d * max(g - m, 0) for d, m in yr[k])
    seg = []
    for q in yr:
        cut = sorted({m for _, m in q} | {0.0})
        seg += [(sum(d for d, m in q if m <= a), (b - a)) for a, b in zip(cut, cut[1:] + [np.inf])]
    left, tax = g, 0.0
    for rate, width in sorted(seg):
        u = min(left, width)
        tax += rate * u
        left -= u
    return one(0) - tax


assert all(abs(vary(st, [w] * 3, g) - bound(st, w, g)) < 1e-6 for st in CUT for w in WAGES for g in GAINS)
with open('tab_bound.tex', 'w') as f:
    for st, t in (('single', 'Single'), ('joint', 'Married, joint')):
        f.write(('\\addlinespace\n' if st == 'joint' else '') + '\\multicolumn{7}{l}{\\emph{%s}} \\\\\n' % t)
        for w in WAGES:
            f.write(
                f'{w:,} & '
                + ' & '.join(f'{m:,}' if m else '--' for _, m in steps(st, w)[:2])
                + ' & '
                + ' & '.join(f'{bound(st, w, g):,.0f}' for g in GAINS)
                + ' \\\\\n'
            )

# ------------------------------------------------------------------ other experiments
E = pd.read_csv(R + 'planning_paths.csv.gz')
E['balanced'] = E.balanced.astype(bool)
sw = E[E.kind == 'paths']
NS = (4, 8, 16, 32, 64, 128)
val = lambda t, n, b: sw[(sw.tax == t) & (sw.n == n) & (sw.balanced == b)].groupby('seed').value.mean()
with open('tab_noise.tex', 'w') as f:
    for n in NS:
        f.write(
            f'{n} & '
            + ' & '.join(cell(boot(val(t, n, b))) for t in ('household', 'flat') for b in (False, True))
            + ' \\\\\n'
        )
    f.write(
        'Expected path & & & '
        + cell(boot(val('household', 0, True)))
        + ' & & & '
        + cell(boot(val('flat', 0, True)))
        + ' \\\\\n'
    )
for n, nm in ((4, 'Four'), (16, 'Sixteen'), (128, 'Many')):
    for b, bn in ((False, 'raw'), (True, 'bal')):
        M['N' + bn + nm] = approx(val('household', n, b).mean())
        M['Nflat' + bn + nm] = approx(val('flat', n, b).mean())
z = E[E.kind != 'paths'].pivot_table(index=K + ['kind'], columns='tax', values='value').reset_index()
z['b'] = z.household - z.flat
for k in ('deadline', 'liquid', 'next_year', 'only_year'):
    M['L' + k.replace('_', '')] = approx(z[z.kind == k].b.mean())
v = np.array([0.21, 0.18, 0.22, 0.16])
C = 0.65 * np.outer(v, v) + 0.35 * np.diag(v**2)
w = np.array([1 / 3] * 3 + [-1.0])
sig = np.sqrt(w @ C @ w * 519 / 365.25)
M['sigrel'] = f'{100 * sig:.0f}\\%'
M['seSixteen'] = f'{100 * sig / 4:.1f}\\%'
M['seUSD'] = approx(3e5 * sig / 4)
hz = pd.read_csv(R + 'horizon.csv.gz')
hz['bracket'] = hz.household - hz.flat
for n, nm in ((2, 'Two'), (3, 'Three'), (4, 'Four')):
    M['H' + nm] = approx(hz[hz.years == n].bracket.mean())
X = pd.read_csv(R + 'features.csv.gz')
SC = dict(
    base='Main design',
    dividends='Dividends',
    wage_fall='Wages fall',
    wage_rise='Wages rise',
    medicare='Medicare premiums',
    together='Dividends, falling wages\nand Medicare',
)
for sc in SC:
    for st in ('single', 'joint'):
        x = X[(X.scenario == sc) & (X.status == st)]
        k = 'X' + st[0] + sc.replace('_', '')
        M[k] = approx(x.bracket.mean())
        M[k + 'opt'] = approx(x.optimizer.mean())
        M[k + 'share'] = pct(x.fill.mean() / x.optimizer.mean())
with open('tab_ext.tex', 'w') as f:
    for i, (st, t) in enumerate((('single', 'Single'), ('joint', 'Married, joint'))):
        f.write(('\\addlinespace\n' if i else '') + '\\multicolumn{7}{l}{\\emph{%s}} \\\\\n' % t)
        for sc, n in SC.items():
            x = X[(X.scenario == sc) & (X.status == st)]
            f.write(
                n.replace('\n', ' ')
                + ' & '
                + ' & '.join(cell(by(x, c)) for c in ('optimizer', 'bracket', 'fill'))
                + ' \\\\\n'
            )
th = pd.read_csv(R + 'accuracy.csv')
M['Thcases'] = str(len(th))
M['Thshare'] = pct(th.method.mean() / th.exact.mean())
M['Thhit'] = pct(th.search_hit.mean())
M['Thloss'] = approx(th.search_loss.mean())
M['Threlax'] = approx(th.relaxation_gap.mean())
rt = pd.concat([pd.read_csv(R + f'{f}_rates.csv') for f in ('main_single', 'main_joint')])
ry = rt[rt.short_term > 0]
p1 = lambda v: f'{100 * v:.0f}\\%'
M['FlatLmin'], M['FlatLmax'], M['FlatSmin'], M['FlatSmax'] = (
    p1(rt.flat_long.min()),
    p1(rt.flat_long.max()),
    p1(ry.flat_short.min()),
    p1(ry.flat_short.max()),
)
rob = lambda n: pd.read_csv(R + f'robust_{n}.csv.gz')
two = lambda d, c, g=num: ' & '.join(cell(by(d[d.status == st], c), g) for st in ('single', 'joint'))
ct = rob('flat_taxes')
ct['b'] = ct.household - ct.flat
with open('tab_control.tex', 'w') as f:
    for l in ct.level.unique():
        f.write(l + ' & ' + two(ct[ct.level == l], 'b') + ' \\\\\n')
cm = pd.read_csv(R + 'check_matching.csv.gz')
cm['b'] = cm.household - cm['value']
with open('tab_control.tex', 'a') as f:
    own = np.random.default_rng(13)
    ranges = [boot(cm[cm.status == st].groupby('seed').b.mean(), rng=own) for st in ('single', 'joint')]
    f.write('Main, matched on value at the deadline & ' + ' & '.join(cell(c) for c in ranges) + ' \\\\\n')
pl = rob('planning')
with open('tab_planning.tex', 'w') as f:
    for l in pl.level.unique():
        q = pl[pl.level == l]
        f.write(
            l
            + ' & '
            + cell(by(q, 'improvement'))
            + ' & '
            + ('-- & ' if 'Reference' in l else cell(by(q, 'regret')))
            + ' \\\\\n'
        )
mk = rob('markets')
with open('tab_market.tex', 'w') as f:
    for l in mk.level.unique():
        q = mk[mk.level == l]
        f.write(
            l
            + ' & '
            + ' & '.join(
                cell(by(q[q.status == st], 'improvement')) + ' & ' + pct(q[q.status == st].behind.mean())
                for st in ('single', 'joint')
            )
            + ' \\\\\n'
        )
rk = rob('risk')
rk = rk.assign(level=rk.level.astype(int))
with open('tab_risk.tex', 'w') as f:
    for l in (0, 2, 5, 10):
        q = rk[rk.level == l]
        f.write(
            f'{l} & '
            + ' & '.join(
                f"{num(q[q.status == st].improvement.mean())} & {num(q[q.status == st].sd.mean())} & {pct(q[q.status == st].behind.mean())}"
                for st in ('single', 'joint')
            )
            + ' \\\\\n'
        )
sz = rob('size')
sz['b'] = sz.household - sz.flat
with open('tab_size.tex', 'w') as f:
    for v in (3e5, 1e6, 5e6):
        for q in (0.25, 0.75):
            f.write(
                f'{v:,.0f} & {100 * q:.0f}\\% & '
                + ' & '.join(
                    num(sz[(sz.value == v) & (sz.share == q) & (sz.status == st) & (sz.wage == w)].b.mean())
                    for st in ('single', 'joint')
                    for w in (20000, 130000, 400000)
                )
                + ' \\\\\n'
            )
nl, pa = (rob(n) for n in ('known_solution', 'parts'))
with open('tab_null.tex', 'w') as f:
    for l in nl.level.unique():
        f.write(
            l
            + ' & '
            + ' & '.join(
                f"{num(nl[(nl.level == l) & (nl.status == st)].loss.mean())} & {pct(nl[(nl.level == l) & (nl.status == st)].exact.mean())}"
                for st in ('single', 'joint')
            )
            + ' \\\\\n'
        )
for st, t in (('single', 's'), ('joint', 'j')):
    q = pa[pa.status == st]
    M['Q' + t + 'whole'], M['Q' + t + 'part'], M['Q' + t + 'fill'] = (
        approx(q[c].mean()) for c in ('whole', 'parts', 'fill')
    )
    M['Q' + t + 'up'] = pct(q.parts.mean() / q.whole.mean() - 1)
    M['Q' + t + 'fillshare'] = pct(q.fill.mean() / q.parts.mean())
fc, hd = rob('forecasts'), rob('later_sale')
hd['b'] = hd.household - hd.flat
for st, t in (('single', 's'), ('joint', 'j')):
    q = fc[fc.status == st]
    v = lambda l: q[q.level == l].balanced.mean()
    for l, n in (
        ('0.0', 'Zero'),
        ('0.02', 'UpTwo'),
        ('0.05', 'UpFive'),
        ('-0.02', 'DownTwo'),
        ('-0.05', 'DownFive'),
        ('fill', 'Fill'),
    ):
        M['F' + t + n] = approx(v(l))
    h = hd[hd.status == st].groupby('level').b.mean()
    for l, n in (('kept', 'Kept'), ('0', 'Zero'), ('1', 'One'), ('20', 'Twenty')):
        M['H' + t + n] = approx(h[l])
    x = np.load(R + f'markets_{st}.npy')
    M['M' + t + 'mean'], M['M' + t + 'lo'], M['M' + t + 'hi'] = (
        approx(a) for a in (x.mean(), *np.quantile(x, [0.025, 0.975]))
    )
    M['M' + t + 'pos'] = pct((x > 0).mean())
    y = np.load(R + f'paths_{st}.npz')['by_year']
    M['W' + t + 'odd'], M['W' + t + 'even'] = approx(y[::2].mean()), approx(y[1::2].mean())
P = pd.read_csv(
    R + ('large_test' if os.path.exists(R + 'large_test.csv.gz') else 'large_development') + '.csv.gz'
)
I = ['seed', 'holdings', 'accounts', 'path']


def pan(md, base, stag, m, hist):
    q = P[((P.holdings == 12) == stag) & ((P.path >= 64) == hist) & P.method.isin([md, base])].copy()
    q['bp'] = 1e4 * q[m] / q.initial
    q = q.pivot(index=I, columns='method', values='bp')
    own = {'rng': np.random.default_rng(12)} if md == 'integer' else {}
    return boot((q[md] - q[base]).dropna().groupby('seed').mean(), **own)


IP = pd.read_csv(R + 'integer.csv.gz').query("part != 'C'").assign(method='integer')
P = pd.concat(
    [P, IP[['seed', 'holdings', 'accounts', 'method', 'path', 'liquid', 'deadline', 'tax', 'initial']]]
)
rows = [
    ('integer', 'Integer program'),
    ('balanced', 'Algorithm~\\ref{alg:main}, balanced paths'),
    ('independent', 'Algorithm~\\ref{alg:main}, independent paths'),
    ('fill', 'Bracket fill'),
    ('even', 'Even split'),
    ('now', 'Sell now'),
]
pp = {}
with open('tab_panel.tex', 'w') as f:
    for stag, base, t in (
        (False, 'timing', 'Panel A. 32 or 64 lots, against selling when long-term'),
        (
            True,
            'timing_or_loss',
            'Panel B. 48 lots with staggered short-term losses, against selling when long-term or at a loss',
        ),
    ):
        f.write(('\\addlinespace\n' if stag else '') + '\\multicolumn{9}{l}{\\emph{%s}} \\\\\n' % t)
        for md, n in rows:
            if stag and md == 'now':
                continue
            c = pp[stag, md] = [
                pan(md, base, stag, m, h) for m in ('deadline', 'liquid') for h in (False, True)
            ]
            f.write(n + ' & ' + ' & '.join(cell(v, one) for v in c) + ' \\\\\n')
            for v, s in zip(c, ('sim', 'hist')):
                M['P' + ('stag' if stag else 'main') + md + s] = f'{abs(v[0]):.0f}'

# ================================================================== figures
# 1 design
f, a = plt.subplots(figsize=(3.4, 1.75))
a.set(xlim=(0, 128), ylim=(0, 43))
a.axis('off')
f.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, h, t, c, fill='white', size=7.3):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc=fill, ec=c, lw=1.1))
    a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=size, color=INK, linespacing=1.4)


def arr(p, q):
    a.annotate(
        '',
        q,
        p,
        arrowprops=dict(arrowstyle='-|>', lw=0.8, color=GREY, shrinkA=0, shrinkB=0, mutation_scale=7),
    )


box(1, 14, 25, 15, 'One portfolio\nto replace', GREY, '#F5F5F5')
box(38, 26, 28, 13, 'Household tax\n(brackets)', FIRST, '#F3EDF4')
box(38, 4, 28, 13, 'Matched flat tax\n(no brackets)', SECOND, '#FAF3E6')
box(77, 26, 22, 13, 'Gain from\ncoordination', FIRST)
box(77, 4, 22, 13, 'Gain from\ncoordination', SECOND)
box(110, 14, 17, 15, 'Bracket\nvalue', INK, '#F5F5F5')
for p, q in (
    ((26, 23.5), (38, 32)),
    ((26, 19.5), (38, 11)),
    ((66, 32.5), (77, 32.5)),
    ((66, 10.5), (77, 10.5)),
    ((99, 32), (110, 24)),
    ((99, 11), (110, 19)),
):
    arr(p, q)
a.text(105.8, 30.6, '+', ha='center', fontsize=9)
a.text(105.8, 11.2, '−', ha='center', fontsize=9)
save(f, 'design')

# 2 how brackets create value
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.9), layout='constrained')
g = np.linspace(0, 250000, 1001)
for st, w, c, ls, lab in (
    ('single', 20000, FIRST, '-', 'Single, $20,000'),
    ('single', 130000, THIRD, ':', 'Single, $130,000'),
    ('joint', 55000, SECOND, '--', 'Married, $55,000'),
):
    s = steps(st, w)
    base = 0.15 * (s[0][1] == 0)
    ax[0].step(
        g / 1e3, 100 * (base + sum(d * (g > m) for d, m in s if m > 0)), color=c, ls=ls, lw=1.8, label=lab
    )
    ax[1].plot(g / 1e3, [bound(st, w, x) / 1e3 for x in g], color=c, ls=ls, lw=1.8)
ax[0].set(
    xlabel='Gain realized in one year ($ thousand)',
    ylabel='Federal rate on the next dollar (%)',
    title='(a) The rate rises in steps',
    ylim=(-0.7, 21),
)
f.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=3)
ax[1].set(
    xlabel='Total gain ($ thousand)',
    ylabel='Largest saving ($ thousand)',
    title='(b) Saving from splitting over three years',
)
[b.grid(axis='y') for b in ax]
save(f, 'steps')

# 3 one household
X3 = json.load(open(R + 'examples.json'))
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), layout='constrained', sharey=True)
for b, k, t in ((ax[0], 'timing', '(a) Sell when long-term'), (ax[1], 'optimizer', '(b) Coordinated sales')):
    e = X3[k]
    G = np.array(e['gain']) / 1e3
    m = np.array([q[0] for q in e['room']]) / 1e3
    lo = np.minimum(G, m)
    b.bar(range(3), lo, 0.55, color=FIRST, label='Federal rate 0%')
    b.bar(range(3), G - lo, 0.55, bottom=lo + 0.8 * (G > lo), color=SECOND, label='Federal rate 15%')
    b.hlines(m, np.arange(3) - 0.36, np.arange(3) + 0.36, color=INK, lw=1, ls='--', label='Room at 0%')
    b.set(xticks=range(3), xticklabels=[2026, 2027, 2028], title=t + f"\ntotal tax ${sum(e['tax']):,.0f}")
    b.grid(axis='y')
ax[0].set_ylabel('Gain realized ($ thousand)')
ax[1].legend(fontsize=8)
save(f, 'example')
tx = [sum(X3[k]['tax']) for k in ('timing', 'optimizer')]
M['Etax'], M['Eopt'], M['Edv'] = (
    approx(tx[0]),
    approx(tx[1]),
    approx(X3['optimizer']['value'] - X3['timing']['value']),
)

# 4 rounding a continuous plan
pl = {x['label']: x for x in X3['plan']}
f, ax = plt.subplots(1, 3, figsize=(6.4, 1.8), layout='constrained', sharey=True)
for b, k, t in zip(ax, ('h6:LT:gain', 'h3:LT:gain', 'h4:LT:gain'), ('Group A', 'Group B', 'Group C')):
    e = pl[k]
    b.step([0, 1, 2, 2.4], e['cumulative'] + [1], where='post', color=FIRST, lw=1.8)
    b.plot(range(3), e['cumulative'], 'o', color=FIRST, ms=4.5)
    b.axhline(0.5, color=GREY, ls='--', lw=0.9)
    b.plot(e['rounded'], e['cumulative'][e['rounded']], 'o', ms=11, mfc='none', mec=SECOND, mew=1.6)
    b.set(
        xticks=range(3),
        xticklabels=['Date 1', 'Date 2', 'Date 3'],
        title=f"{t}: sell on date {e['rounded'] + 1}",
        ylim=(-0.05, 1.12),
        xlim=(-0.3, 2.4),
    )
ax[0].set_ylabel('Cumulative share sold')
save(f, 'rounding')

# 5 heatmaps
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.75), layout='constrained', sharey=True)
top = max(x.groupby(['wage', 'gain']).bracket.mean().max() for x in (s0, j0))
for b, x, t in ((ax[0], s0, '(a) Single'), (ax[1], j0, '(b) Married, joint')):
    p = x.pivot_table(index='gain', columns='wage', values='bracket').iloc[::-1]
    b.imshow(p, cmap=RAMP, vmin=0, vmax=top, aspect='auto')
    b.set(
        xticks=range(6),
        xticklabels=[w // 1000 for w in WAGES],
        yticks=range(4),
        yticklabels=[g // 1000 for g in p.index],
        xlabel='Household wages ($ thousand)',
        title=t,
    )
    b.spines[:].set_visible(False)
    b.tick_params(length=0)
    for (i, k), v in np.ndenumerate(p.to_numpy()):
        b.text(
            k,
            i,
            f'{v / 1000:.1f}'.replace('-0.0', '0.0').replace('-', '−'),
            ha='center',
            va='center',
            color='white' if v > 0.42 * top else INK,
        )
ax[0].set_ylabel('Embedded gain ($ thousand)')
save(f, 'heatmaps')

# 6 wages and lot age
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), layout='constrained', sharey=False)
wx = np.array(WAGES) / 1e3
for x, c, m, ls, l in ((s0, FIRST, 'o', '-', 'Single'), (j0, SECOND, 's', '--', 'Married, joint')):
    err(ax[0], wx, [by(x[x.wage == w], 'bracket') for w in WAGES], color=c, marker=m, ls=ls, label=l)
    err(
        ax[1],
        np.array([0, 2, 4]),
        [by(x[x.short_term == y], 'bracket') for y in (0, 2, 4)],
        color=c,
        marker=m,
        ls=ls,
        label=l,
    )
ax[0].set(xlabel='Household wages ($ thousand)', ylabel='Bracket value ($)', title='(a) By wages')
ax[1].set(xlabel='Short-term lots, out of six', xticks=(0, 2, 4), title='(b) By holding period')
ax[0].legend()
for b in ax:
    b.grid(axis='y')
    b.axhline(0, color=GREY, lw=0.7)
    b.yaxis.set_major_formatter(comma)
save(f, 'wages')

# 7 theory against measurement
f, b = plt.subplots(figsize=(3.45, 2.7), layout='constrained')
cor = []
for st, x, c, m, l in (('single', s0, FIRST, 'o', 'Single'), ('joint', j0, SECOND, 's', 'Married, joint')):
    q = x.groupby(['wage', 'gain']).bracket.mean().reset_index()
    B = np.array([bound(st, w, g) for w, g in zip(q.wage, q.gain)])
    b.scatter(B / 1e3, q.bracket / 1e3, s=30, color=c, marker=m, edgecolor='white', lw=0.6, label=l, zorder=3)
    cor.append(np.corrcoef(B, q.bracket)[0, 1])
b.plot([0, 24], [0, 24], color=GREY, ls='--', lw=0.9)
b.text(10.6, 11.6, 'equal', color=GREY, fontsize=8, rotation=52)
b.set(
    xlabel='Largest saving, Proposition 2 ($ thousand)', ylabel='Bracket value ($ thousand)', ylim=(-0.6, 14)
)
b.grid()
b.legend(loc='upper left')
save(f, 'theory')
M['corS'], M['corJ'] = (f'{c:.3f}' for c in cor)

# 7b different schedules by year
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.4), layout='constrained')
for b, st, t in ((ax[0], 'single', '(a) Single'), (ax[1], 'joint', '(b) Married, joint')):
    for sc, mult, c, m, l in (
        ('wage_fall', 0.5, FIRST, 'o', 'Wages fall'),
        ('base', 1, THIRD, '^', 'Wages constant'),
        ('wage_rise', 1.5, SECOND, 's', 'Wages rise'),
    ):
        q = X[(X.scenario == sc) & (X.status == st)].groupby(['wage', 'gain']).bracket.mean().reset_index()
        B = np.array(
            [vary(st, [w, max(10000, w * mult), max(10000, w * mult)], g) for w, g in zip(q.wage, q.gain)]
        )
        b.scatter(
            B / 1e3, q.bracket / 1e3, s=26, color=c, marker=m, edgecolor='white', lw=0.6, label=l, zorder=3
        )
        M['V' + st[0] + sc.replace('_', '')] = f'{np.corrcoef(B, q.bracket)[0, 1]:.3f}'
    b.grid()
    b.set(title=t, xlabel='Largest saving, Proposition 3 ($ thousand)')
ax[0].set_ylabel('Bracket value ($ thousand)')
f.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=3)
save(f, 'vary')

# 8 policies
f, ax = plt.subplots(2, 2, figsize=(6.4, 4.1), layout='constrained', sharey=True, sharex='col')
od = ['opt', 'flat', 'fill', 'even']
for i, (X8, st) in enumerate(((S, 'single'), (J, 'married, joint'))):
    for k, (m, t) in enumerate((('deadline', 'Value at the deadline'), ('liquid', 'After liquidation'))):
        b = ax[i, k]
        for s, c, mk, dy, l in (
            ('sim', FIRST, 'o', -0.13, 'Simulated paths'),
            ('hist', SECOND, 's', 0.13, 'Historical replays'),
        ):
            err(b, np.arange(4) + dy, [by(X8[s, m], q) for q in od], True, fmt=mk, color=c, label=l)
        b.axvline(0, color=GREY, lw=0.8)
        b.grid(axis='x')
        b.set_title(f'{t}, {st}')
        b.xaxis.set_major_formatter(comma)
ax[0, 0].set(yticks=range(4), yticklabels=['Optimizer', 'Optimizer,\nflat tax', 'Bracket fill', 'Even split'])
ax[0, 0].invert_yaxis()
[b.set_xlabel('$ over selling when long-term') for b in ax[1]]
f.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
save(f, 'policies')

# 9 risk, 10 replay years
Z = {k: np.load(R + f'paths_{k}.npz') for k in ('single', 'joint')}
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), layout='constrained', sharey=True)
for b, k, t, c in ((ax[0], 'single', '(a) Single', FIRST), (ax[1], 'joint', '(b) Married, joint', SECOND)):
    e, h = Z[k]['edges'] / 1e3, 100 * Z[k]['histogram'] / Z[k]['histogram'].sum()
    mid = (e[1:] + e[:-1]) / 2
    b.bar(mid, h, 1.7, color=np.where(mid < 0, '#B9B9B9', c))
    b.axvline(0, color=INK, lw=0.8)
    b.set(xlabel='Gain over selling when long-term ($ thousand)', title=t, xlim=(-42, 42))
    b.grid(axis='y')
    b.text(-40, b.get_ylim()[1] * 0.82, f'behind\n{h[mid < 0].sum():.0f}% of paths', color=INK, fontsize=8.5)
    b.text(
        40,
        b.get_ylim()[1] * 0.82,
        f'ahead\n{h[mid > 0].sum():.0f}% of paths',
        color=INK,
        fontsize=8.5,
        ha='right',
    )
ax[0].set_ylabel('Share of paths (%)')
save(f, 'risk')
f, b = plt.subplots(figsize=(3.45, 2.4), layout='constrained')
for k, c, m, ls, l in (('single', FIRST, 'o', '-', 'Single'), ('joint', SECOND, 's', '--', 'Married, joint')):
    b.plot(range(2005, 2024), Z[k]['by_year'], color=c, marker=m, ls=ls, ms=4.5, lw=1.5, label=l)
    M['Y' + k[0]] = str(int((Z[k]['by_year'] > 0).sum()))
b.axhline(0, color=GREY, lw=0.8)
b.grid(axis='y')
b.set(xticks=range(2005, 2024, 6), xlabel='Year in which the transition starts', ylabel='Mean gain ($)')
b.yaxis.set_major_formatter(comma)
b.legend()
save(f, 'years')

# 11 horizon
f, b = plt.subplots(figsize=(3.45, 2.4), layout='constrained')
for w, c, m, ls, l in (
    (20000, FIRST, 'o', '-', '$20,000'),
    (55000, SECOND, 's', '--', '$55,000'),
    (130000, THIRD, '^', ':', '$130,000'),
):
    err(
        b,
        np.array([2, 3, 4]),
        [by(hz[(hz.years == n) & (hz.wage == w)], 'bracket') for n in (2, 3, 4)],
        color=c,
        marker=m,
        ls=ls,
        label=l,
    )
b.set(xticks=(2, 3, 4), xlabel='Tax years available', ylabel='Bracket value ($)')
b.grid(axis='y')
b.yaxis.set_major_formatter(comma)
b.legend(title='Wages', loc='upper left')
save(f, 'horizon')

# 12 extensions
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.9), layout='constrained', sharey=True)
for b, st, t in ((ax[0], 'single', '(a) Single'), (ax[1], 'joint', '(b) Married, joint')):
    for c, col, m, dy, l in (
        ('bracket', FIRST, 'o', -0.13, 'Bracket value'),
        ('fill', THIRD, '^', 0.13, 'Gain from bracket fill'),
    ):
        err(
            b,
            np.arange(6) + dy,
            [by(X[(X.scenario == s) & (X.status == st)], c) for s in SC],
            True,
            fmt=m,
            color=col,
            label=l,
        )
    b.grid(axis='x')
    b.set(title=t, xlabel='$')
    b.xaxis.set_major_formatter(comma)
    b.axvline(0, color=GREY, lw=0.8)
ax[0].set(yticks=range(6), yticklabels=SC.values())
ax[0].invert_yaxis()
f.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
save(f, 'extensions')

# 13 noise
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), layout='constrained', sharey=True)
for a_, t, ti in zip(ax, ('household', 'flat'), ('(a) Household tax', '(b) Matched flat tax')):
    for bb, c, m, ls, l in (
        (True, FIRST, 'o', '-', 'Balanced paths'),
        (False, SECOND, 's', '--', 'Independent paths'),
    ):
        err(a_, np.array(NS), [boot(val(t, n, bb)) for n in NS], color=c, marker=m, ls=ls, label=l)
    a_.axhline(0, color=GREY, lw=0.8)
    a_.set_xscale('log', base=2)
    a_.set(xticks=NS, xticklabels=NS, xlabel='Paths used for planning (log scale)', title=ti)
    a_.yaxis.set_major_formatter(comma)
    a_.grid(axis='y')
ax[0].set_ylabel('$ over selling when long-term')
f.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
save(f, 'noise')

# 13b forecast error, 13c holding period
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), layout='constrained')
E5 = (-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10)
q = fc[fc.level != 'fill'].assign(e=lambda d: d.level.astype(float))
for st, c, m, ls, l in (
    ('single', FIRST, 'o', '-', 'Single'),
    ('joint', SECOND, 's', '--', 'Married, joint'),
):
    err(
        ax[0],
        100 * np.array(E5),
        [by(q[(q.status == st) & np.isclose(q.e, e)], 'balanced') for e in E5],
        color=c,
        marker=m,
        ls=ls,
        label=l,
    )
    y = fc[(fc.level == 'fill') & (fc.status == st)].balanced.mean()
    ax[0].axhline(y, color=c, lw=0.9, ls=':')
ax[0].set(
    xlabel='Assumed minus actual legacy return (points a year)',
    ylabel='$ over selling when long-term',
    title='(a) Wrong forecasts',
)
ax[0].legend()
q = hd[hd.level != 'kept'].assign(h=lambda d: d.level.astype(int))
HS = (0, 1, 3, 5, 10, 20)
for st, c, m, ls in (('single', FIRST, 'o', '-'), ('joint', SECOND, 's', '--')):
    err(
        ax[1], np.arange(6), [by(q[(q.status == st) & (q.h == h)], 'b') for h in HS], color=c, marker=m, ls=ls
    )
    ax[1].axhline(hd[(hd.level == 'kept') & (hd.status == st)].b.mean(), color=c, lw=0.9, ls=':')
ax[1].set(
    xticks=range(6),
    xticklabels=HS,
    xlabel='Years until the destination is sold (not to scale)',
    title='(b) Bracket value by holding period',
)
[(b.grid(axis='y'), b.axhline(0, color=GREY, lw=0.8), b.yaxis.set_major_formatter(comma)) for b in ax]
save(f, 'beliefs')

# 14 larger portfolios
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.9), layout='constrained', sharey=True)
for b, stag, t in ((ax[0], False, '(a) 32 or 64 lots'), (ax[1], True, '(b) Staggered losses')):
    for k, c, m, dy, l in (
        (0, FIRST, 'o', -0.13, 'Simulated paths'),
        (1, SECOND, 's', 0.13, 'Historical replays'),
    ):
        err(b, np.arange(5) + dy, [pp[stag, md][k] for md, _ in rows[:5]], True, fmt=m, color=c, label=l)
    b.axvline(0, color=GREY, lw=0.8)
    b.grid(axis='x')
    b.set(title=t, xlabel='Basis points over the timing rule')
    b.xaxis.set_major_formatter(comma)
ax[0].set(
    yticks=range(5),
    yticklabels=[
        'Integer program',
        'Algorithm 1,\nbalanced paths',
        'Algorithm 1,\nindependent paths',
        'Bracket fill',
        'Even split',
    ],
)
ax[0].invert_yaxis()
f.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
save(f, 'panel')

# 15 survey households
SV = pd.read_csv(R + 'survey.csv').set_index(['case', 'group', 'statistic']).sort_index()
sv = lambda case, group, k: tuple(SV.loc[(case, group, k)][['value', 'error']])
GROUPS = ('All households', 'With a gain', 'With a gain and \\$100,000')
share = lambda x: f'{100 * x[0]:.1f} & ({100 * x[1]:.1f})'
with open('tab_survey.tex', 'w') as f:
    line = (
        lambda name, k, c=lambda x: f'{num(x[0])} & ': name
        + ' & '
        + ' & '.join(c(sv('Main', g, k)) for g in GROUPS)
        + ' \\\\\n'
    )
    f.write(line('Households, millions', 'millions', lambda x: f'{x[0]:.1f} & '))
    f.write(line('Households in the sample', 'sample'))
    f.write(line('Median gain, dollars', 'median gain'))
    f.write(line('Mean bound, dollars', 'mean', lambda x: f'{num(x[0])} & ({num(x[1])})'))
    wages_only = [sv('Wages as the only income', g, 'mean') for g in GROUPS]
    f.write(
        'Mean, wages as the only income & '
        + ' & '.join(f'{num(x[0])} & ({num(x[1])})' for x in wages_only)
        + ' \\\\\n'
    )
    f.write(line('Median bound, dollars', 'median'))
    f.write(line('Bound of zero, \\%', 'none', share))
    for v in (500, 1000, 5000):
        f.write(line(f'At least \\${v:,}, \\%', f'at least {v}', share))
    f.write(
        '\\addlinespace\n\\multicolumn{7}{l}{\\emph{At least \\$1,000 under other assumptions, \\%}} \\\\\n'
    )
    for case in pd.read_csv(R + 'survey.csv').case.unique()[1:]:
        f.write(case + ' & ' + ' & '.join(share(sv(case, g, 'at least 1000')) for g in GROUPS) + ' \\\\\n')
for g, n in zip(GROUPS, ('All', 'Gain', 'Large')):
    M['V' + n + 'none'], M['V' + n + 'one'] = pct(sv('Main', g, 'none')[0]), pct(
        sv('Main', g, 'at least 1000')[0]
    )
    M['V' + n + 'five'], M['V' + n + 'mean'] = pct(sv('Main', g, 'at least 5000')[0]), approx(
        sv('Main', g, 'mean')[0]
    )
    M['V' + n + 'mil'] = f"{sv('Main', g, 'millions')[0]:.1f}"
M['Vnostep'] = pct(sv('Main', 'With a gain', 'no step left')[0])
M['Vfits'] = pct(sv('Main', 'With a gain', 'none')[0] - sv('Main', 'With a gain', 'no step left')[0])
M['Vmil'] = f"{sv('Main', 'At least 1000', 'millions')[0]:.1f}"
M['Vold'], M['Voldrate'], M['Vyoungrate'] = (
    pct(sv('Main', *k)[0])
    for k in (
        ('At least 1000', '65 or older'),
        ('65 or older', 'at least 1000'),
        ('under 65', 'at least 1000'),
    )
)
M['Vincome'], M['Vgain'] = (
    approx(sv('Main', 'At least 1000', k)[0]) for k in ('median income', 'median gain')
)
M['Vwages'] = pct(sv('Wages as the only income', 'With a gain', 'at least 1000')[0])
M['Vwagesmean'] = approx(sv('Wages as the only income', 'With a gain', 'mean')[0])
M['Vtwo'], M['Vhalf'] = (
    pct(sv(c, 'With a gain', 'at least 1000')[0]) for c in ('Two years', 'Half of the gain')
)
for k, st, x in (('S', 'single', s0), ('J', 'joint', j0)):
    M['Vratio' + k] = pct(x.bracket.sum() / sum(bound(st, w, q) for w, q in zip(x.wage, x.gain)))
f, b = plt.subplots(figsize=(3.45, 2.5), layout='constrained')
LOW = ('0', '50000', '100000', '200000', '400000', '1000000')
e = np.array([sv('Main', 'income ' + k, 'at least 1000') for k in LOW]) * 100
b.bar(range(6), e[:, 0], 0.6, color=FIRST)
b.errorbar(
    range(6),
    e[:, 0],
    yerr=[np.minimum(1.96 * e[:, 1], e[:, 0]), 1.96 * e[:, 1]],
    fmt='none',
    ecolor=INK,
    elinewidth=1,
    capsize=2.5,
)
b.set(
    xticks=range(6),
    xticklabels=['under\n50', '50–\n100', '100–\n200', '200–\n400', '400–\n1,000', 'over\n1,000'],
)
b.set(xlabel='Income beneath the gain ($ thousand)', ylabel='Share with bound ≥ $1,000 (%)')
b.grid(axis='y')
save(f, 'survey')

# 16 re-planning
RP = pd.read_csv(R + 'replanning.csv.gz')
RP = RP.pivot(
    index=['status', *K, 'setting', 'tax', 'sample'], columns='planner', values='improvement'
).reset_index()
RP['again'], RP['ahead'] = RP['re-planned'] - RP.fixed, RP.anticipating - RP.fixed
SETTINGS = {
    'main': 'Main assumptions',
    'forecast too high': 'Legacy forecast 5 points too high',
    'forecast too low': 'Legacy forecast 5 points too low',
    'wages halve': 'Wages halve unexpectedly',
    'wages rise by half': 'Wages rise by half unexpectedly',
}
rp = lambda st, setting, sample='simulated', tax='household': RP[
    (RP.status == st) & (RP.setting == setting) & (RP['sample'] == sample) & (RP.tax == tax)
]
with open('tab_replan.tex', 'w') as f:
    for i, (st, t) in enumerate((('single', 'Single'), ('joint', 'Married, joint'))):
        f.write(('\\addlinespace\n' if i else '') + '\\multicolumn{7}{l}{\\emph{%s}} \\\\\n' % t)
        for k, n in SETTINGS.items():
            q, h = rp(st, k), rp(st, k, 'historical')
            line = [num(q.fixed.mean()), cell(by(q, 'again')), cell(by(q, 'ahead')), num(h.again.mean())]
            f.write(n + ' & ' + ' & '.join(line) + ' \\\\\n')
for st, t in (('single', 's'), ('joint', 'j')):
    for k, n in (('main', 'main'), ('wages halve', 'fall'), ('wages rise by half', 'rise')):
        q = rp(st, k)
        M['R' + t + n] = approx(q.again.mean())
        M['R' + t + n + 'pct'] = pct(q.again.mean() / q.fixed.mean())
    M['R' + t + 'ahead'] = approx((rp(st, 'main').ahead - rp(st, 'main').again).mean())
    for c, n in (('fixed', 'Fixed'), ('re-planned', 'Again')):
        M['R' + t + 'bracket' + n] = num(rp(st, 'main')[c].mean() - rp(st, 'main', tax='flat')[c].mean())
    changed = pd.read_csv(R + 'replanning.csv.gz').query(
        "status == @st and setting == 'main' and tax == 'household' and sample == 'simulated' and planner == 're-planned'"
    )
    M['R' + t + 'changed'] = pct(changed.changed.mean())

# 17 size, run time and sources of error
SA, SB = pd.read_csv(R + 'scale_size.csv'), pd.read_csv(R + 'scale_sources.csv')
SIZES = (32, 64, 128, 256)
wide = lambda d, sample: d[d['sample'] == sample].pivot(
    index=['lots', 'seed'], columns='planner', values='gain'
)
A17, H17, F17, I17 = wide(SA, 'simulated'), wide(SA, 'historical'), wide(SB, 'fresh'), wide(SB, 'selection')
for d in (F17, I17):
    d['grouping'], d['remaining'] = d['exact, lots'] - d['exact, groups'], d['exact, groups'] - d['algorithm']
    d['search'] = d['algorithm'] - d['rounded']
secs = lambda d, planner, lots, c: d[(d.planner == planner) & (d.lots == lots)][c].dropna().mean()
with open('tab_scale.tex', 'w') as f:
    line = lambda n, c: f.write(n + ' & ' + ' & '.join(c(k) for k in SIZES) + ' \\\\\n')
    part = lambda t: f.write('\\multicolumn{9}{l}{\\emph{%s}} \\\\\n' % t)
    mean = lambda d, c: lambda k: cell(boot(d.loc[k][c]), one)
    part('A. Portfolios with long-term gains, short-term gains and losses')
    line('Algorithm~\\ref{alg:main}', mean(A17, 'algorithm'))
    line('Bracket fill', mean(A17, 'fill'))
    line('Algorithm~\\ref{alg:main}, historical replays', mean(H17, 'algorithm'))
    line('Seconds, Algorithm~\\ref{alg:main}', lambda k: f"{secs(SA, 'algorithm', k, 'total'):.0f} & ")
    f.write('\\addlinespace\n')
    part('B. Long-term gains only')
    line('Integer program, lots', mean(F17, 'exact, lots'))
    line('Integer program, groups', mean(F17, 'exact, groups'))
    line('Algorithm~\\ref{alg:main}', mean(F17, 'algorithm'))
    line('Best rounded plan, no local search', mean(F17, 'rounded'))
    line('Bracket fill', mean(F17, 'fill'))
    line('Seconds, integer program, lots', lambda k: f"{secs(SB, 'exact, lots', k, 'seconds'):.1f} & ")
    line('Seconds, Algorithm~\\ref{alg:main}', lambda k: f"{secs(SB, 'algorithm', k, 'seconds'):.0f} & ")
    f.write('\\addlinespace\n')
    part('C. Shortfall of Algorithm~\\ref{alg:main} on the paths used for selection, portfolios of part B')
    line('Grouping', mean(I17, 'grouping'))
    line('Remaining, after local search', mean(I17, 'remaining'))
    line('Recovered by local search', mean(I17, 'search'))
lead = F17['exact, lots'] - F17['algorithm']
lead = [lead.loc[k].mean() for k in SIZES]
M['Zleadlo'], M['Zleadhi'] = f'{min(lead):.0f}', f'{max(lead):.0f}'
M['Zgap'] = f'{SB.gap.max():.0f}'
M['Zalgsec'] = f"{secs(SA, 'algorithm', 256, 'total'):.0f}"
M['Zalgmax'] = f"{SA[(SA.planner == 'algorithm') & (SA.lots == 256)].total.max():.0f}"
M['Zipsec'], M['Zalgsecb'] = (
    f"{secs(SB, 'exact, lots', 256, 'seconds'):.1f}",
    f"{secs(SB, 'algorithm', 256, 'seconds'):.0f}",
)
M['Zfill'], M['Zexact'] = f"{F17.loc[256]['fill'].mean():.0f}", f"{F17.loc[256]['exact, lots'].mean():.0f}"
M['Zlimit'] = f"{(I17.loc[256]['algorithm'] - I17.loc[256]['algorithm, no limit']).mean():.1f}"

# 18 integer program for all lots
NEW, OLD = pd.read_csv(R + 'integer.csv.gz'), pd.read_csv(R + 'large_test.csv.gz')
key = ['seed', 'holdings', 'accounts', 'path']
old = OLD.pivot(index=key, columns='method', values='deadline').reset_index()
both = NEW.merge(old, on=key)
points = lambda q, a, b: (1e4 * (q[a] - q[b]) / q.initial).groupby(q.seed).mean()
CZ = pd.read_csv(R + 'integer_size.csv').merge(
    SA[SA.planner == 'algorithm'][['seed', 'lots', 'sample', 'gain']], on=['seed', 'lots', 'sample']
)
runs = NEW.drop_duplicates(['part', 'seed', 'holdings', 'accounts'])
with open('tab_integer.tex', 'w') as f:
    for part, base, n, letter in (
        ('A', 'timing', 'A. 32 or 64 lots', 'a'),
        ('B', 'timing_or_loss', 'B. 48 lots, staggered losses', 'b'),
    ):
        line = [n]
        for late, tag in ((False, 'sim'), (True, 'hist')):
            q = both[(both.part == part) & ((both.path >= 64) == late)]
            d = points(q, 'deadline', 'balanced')
            line += [
                one(points(q, 'deadline', base).mean()),
                one(points(q, 'balanced', base).mean()),
                cell(boot(d), one),
            ]
            M['I' + letter + tag] = f'{abs(d.mean()):.1f}'
        line.append(f"{runs[runs.part == part].seconds.mean():.1f}")
        f.write(' & '.join(line) + ' \\\\\n')
        q = both[(both.part == part) & (both.path < 64)]
        sd = (
            lambda a: (1e4 * (q[a] - q[base]) / q.initial)
            .groupby([q.seed, q.holdings, q.accounts])
            .std()
            .mean()
        )
        M['I' + letter + 'sd'], M['I' + letter + 'sdold'] = f"{sd('deadline'):.0f}", f"{sd('balanced'):.0f}"
    for lots in SIZES:
        line = [f'C. {lots} lots']
        for sample in ('simulated', 'historical'):
            q = CZ[(CZ.lots == lots) & (CZ['sample'] == sample)]
            line += [one(q.integer.mean()), one(q.gain.mean()), cell(boot(q.integer - q.gain), one)]
        line.append(f"{runs[(runs.part == 'C') & (runs.holdings == lots // 4)].seconds.mean():.1f}")
        f.write(' & '.join(line) + ' \\\\\n')
check = pd.read_csv(R + 'integer_check.csv')
assert (check.bound > check.best - 0.02).all()
M['Icases'] = f'{len(check):,}'
M['Iright'], M['Iloss'] = (
    pct((check.best - check.value < 1).mean()),
    f'{(check.best - check.value).mean():.0f}',
)
for part, letter in (('A', 'a'), ('B', 'b')):
    q = both[(both.part == part) & (both.path < 64)]
    M['I' + letter + 'fill'] = f"{points(q, 'deadline', 'fill').mean():.1f}"
for stag, letter in ((False, 'a'), (True, 'b')):
    M['I' + letter + 'gain'], M['I' + letter + 'gainhist'] = (
        f'{pp[stag, "integer"][k][0]:.0f}' for k in (0, 1)
    )
M['Igap'], M['Igapmax'] = f'{runs.gap.mean():.1f}', f'{runs.gap.max():.1f}'
M['Isecmax'], M['Iseclarge'] = f'{runs.seconds.max():.0f}', f"{runs[runs.holdings == 64].seconds.mean():.0f}"

# 19 further numbers for the text
for t, name in (('S', 'main_single'), ('J', 'main_joint'), ('Q', 'main_random')):
    d = pd.read_csv(R + name + '.csv.gz').query("tax == 'household'")
    mean = d.groupby(['sample', 'policy']).deadline.mean()
    M['K' + t + 'hist'] = pct(mean['historical', 'fill'] / mean['historical', 'optimizer']).replace(
        '-', '$-$'
    )
    for p, n in (('optimizer', 'Opt'), ('fill', 'Fill')):
        q = d[(d['sample'] == 'simulated') & (d.policy == p)]
        M['K' + t + 'goes' + n], M['K' + t + 'all' + n] = pct((q.sd > 1).mean()), pct(q.behind.mean())
ci = pd.read_csv(R + 'check_independent.csv.gz')
ci['gap'] = (ci.balanced - ci.balanced_flat) - (ci.independent - ci.independent_flat)
cl = pd.read_csv(R + 'check_liquidation.csv.gz')
for st, t in (('single', 'S'), ('joint', 'J')):
    M['K' + t + 'gap'] = num(ci[ci.status == st].gap.mean())
    q = cl[cl.status == st][['plus0', 'plus5', 'plus10', 'plus15']].mean()
    M['K' + t + 'liq'] = num((q - q.plus0).abs().max())
cs = pd.read_csv(R + 'check_state.csv')
M['Kstate'], M['Kstateb'] = num(cs.main.mean()), num(cs.alternative.mean())
for v, n in ((3e5, 'small'), (1e6, 'mid'), (5e6, 'large')):
    own = np.random.default_rng(14)
    half = [
        np.diff(boot(q.groupby('seed').b.mean(), rng=own)[1:])[0] / 2
        for _, q in sz[sz['value'] == v].groupby(['status', 'share', 'wage'])
    ]
    M['Ksize' + n] = approx(max(half))

with open('numbers.tex', 'w') as f:
    for k, v in M.items():
        assert re.fullmatch('[A-Za-z]+', k), k
        f.write('\\newcommand{\\n%s}{%s}\n' % (k, v))
