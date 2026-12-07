"""Thesis Chapter 5: Turkish tables and figures from the IEEE Access R1 results (no hand-typed numbers).

Table numbers come from results/r1/summary/tables.json (written by scripts/r1/make_tables.py);
per-split values for the figures are recomputed from the same result files with the same metric code.

    python scripts/thesis_ch5.py
Output: Thesis/tablolar/*.tex, Thesis/sekiller/b_*.pdf
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = json.load(open(ROOT / 'results/r1/summary/tables.json'))
TAB, FIG = ROOT / 'Thesis/tablolar', ROOT / 'Thesis/sekiller'
TAB.mkdir(exist_ok=True)
CL = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
TR = {'Peloid': 'Peloid', 'Ooid': 'Ooid', 'Broken ooid': 'Kırık ooid', 'Intraclast': 'İntraklast'}
COL = {'Peloid': '#4C72B0', 'Ooid': '#DD8452', 'Broken ooid': '#55A868', 'Intraclast': '#C44E52'}
DEV = [f'seed_{i:03d}' for i in range(10)]
FIN = [f'seed_{i:03d}' for i in range(20, 30)]

TIMES = '/System/Library/Fonts/Supplemental/Times New Roman.ttf'
font_manager.fontManager.addfont(TIMES)
plt.rcParams.update({'font.family': font_manager.FontProperties(fname=TIMES).get_name(), 'mathtext.fontset': 'stix'})
KOMMA = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '−'))


def n(v, d=1):
    return f'{v:.{d}f}'.replace('.', ',')


def ms(x):
    return f'{n(x[0])} $\\pm$ {n(x[1])}'


def fp(p):
    return '--' if p is None else n(p, 3 if p < 0.1 else 2)


REC = 'Peloid & Ooid & Kırık ooid & İntraklast'

TABLE_TITLES = {
    'b_baselines': 'Flat modeller ile hiyerarşik modelin karşılaştırılması',
    'b_oversampling': 'Oversampling faktörünün hiyerarşik modelin başarımına etkisi',
    'b_curriculum': 'Hiyerarşik modelde eğitim planlarının karşılaştırılması',
    'b_esik': 'Doğrulama kümelerinde seçilen karar eşikleri ve test başarımı',
    'b_patch': 'Centroid ve whole-grain patch yöntemlerinin karşılaştırılması',
    'b_nihai': 'Modellerin on nihai bölümlemedeki test sonuçları',
    'b_karisiklik': 'Nihai modelin birleştirilmiş karışıklık matrisi',
}


def table(name, caption, label, cols, head, rows, wide=True):
    body = '\n'.join(r + r' \\' for r in rows)
    tab = f'\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}'
    if wide:
        tab = f'\\resizebox{{\\textwidth}}{{!}}{{%\n{tab}%\n}}'
    (TAB / f'{name}.tex').write_text(f'% scripts/thesis_ch5.py ile üretilmiştir; elle değiştirmeyin.\n'
                                     f'\\begin{{table}}[ht]\n\\centering\n\\caption[{TABLE_TITLES[name]}]{{{caption}}}\n\\label{{{label}}}\n'
                                     f'{tab}\n\\end{{table}}\n')


def rec(d):
    return ' & '.join(ms(d[c]) for c in CL)


def split_table(name, caption, label, labels, head, top, recs):
    """Two stacked blocks (overall metrics, then per-class recall) so wide tables need no shrinking."""
    pad = ' &' * (4 - head.count('&') - 1)
    rows = [f'{lab} & {t}{pad}' for lab, t in zip(labels, top)]
    rows += [f'\\midrule\n & \\multicolumn{{4}}{{c}}{{Recall (\\%)}}',
             f'\\cmidrule(l){{2-5}}\n & {REC}', '\\midrule\n' + f'{labels[0]} & {recs[0]}']
    rows += [f'{lab} & {r}' for lab, r in zip(labels[1:], recs[1:])]
    table(name, caption, label, 'lcccc', f'Model & {head}{pad}', rows, wide=False)


# ------------------------------------------------------------------ tables
b = T['baselines']
BL = [('Flat Cross-entropy', 'Flat, cross-entropy (CE)'),
      ('Flat Class-weighted cross-entropy', 'Flat, class-weighted CE'),
      ('Flat Focal loss', 'Flat, focal loss'),
      ('Flat Cross-entropy + oversampling', 'Flat, CE + oversampling'),
      ('Flat Focal loss + oversampling', 'Flat, focal loss + oversampling'),
      ('Flat SMOTE on features + logistic regression', 'Flat, SMOTE + lojistik regresyon'),
      ('Hierarchical Focal + 15$\\times$ oversampling + curriculum', 'Hiyerarşik, UBMK yapılandırması'),
      ('Hierarchical Class-weighted BCE', 'Hiyerarşik, class-weighted BCE')]
split_table('b_baselines',
      'Flat modeller ile hiyerarşik modelin centroid patch kullanılarak karşılaştırılması '
      '(on geliştirme bölümlemesi, ortalama $\\pm$ standart sapma). '
      'Tablonun alt bölümünde sınıf bazında recall değerleri sunulmaktadır. '
      'UBMK yapılandırması focal loss, 15$\\times$ oversampling ve dört evreli curriculum içermektedir. '
      '$p$ değerleri, BA açısından UBMK yapılandırmasıyla yapılan eşleştirilmiş Wilcoxon karşılaştırmalarına aittir',
      'tab:b_baselines', [lab for _, lab in BL], 'BA & Macro-F1 & $p$',
      [f'{ms(b[k]["ba"])} & {ms(b[k]["f1"])} & {fp(b[k]["p_vs_hier_paper"])}' for k, _ in BL],
      [rec(b[k]) for k, _ in BL])

o = T['oversampling']
table('b_oversampling',
      'Oversampling faktörünün hiyerarşik modelin başarımına etkisi '
      '(focal loss, curriculum, centroid patch; on geliştirme bölümlemesi). '
      '$K$, her kırık ooidin örnekleme havuzundaki tekrar sayısıdır. '
      'Batch sütunu, epoch uzunluğu havuz büyüklüğüne göre belirlendiğinde kullanılan batch sayısını göstermektedir. '
      'Sabit uzunluk koşulunda tüm $K$ değerleri için 27 batch kullanılmıştır. '
      'Kırık ooid sütunu sabit uzunluk koşulundaki recall değerlerini, Fark sütunu ise eğitim ve doğrulama BA değerleri arasındaki farkı vermektedir. '
      '$p$ değerleri, sabit uzunluk koşulunda $K = 15$ ile yapılan BA karşılaştırmalarına aittir',
      'tab:b_oversampling', 'ccccccc', '$K$ & Batch & BA (doğal) & BA (sabit) & Kırık ooid & Fark & $p$',
      [f'{K} & {o[f"K{K}"]["batches"]} & {ms(o[f"K{K}"]["natural"]["ba"])} & {ms(o[f"K{K}"]["fixed"]["ba"])} & '
       f'{ms(o[f"K{K}"]["fixed"]["Broken ooid"])} & {n(o[f"K{K}"]["gap_fixed"])} & {fp(o[f"K{K}"]["p_fixed_vs_K15"])}'
       for K in [1, 5, 10, 15, 20, 30]], wide=False)

c = T['curriculum']
CU = [('paper', 'Dört evre (1--4)'), ('joint', 'Joint training'), ('noP1', '1. evre olmadan'),
      ('noP2', '2. evre olmadan'), ('noP3', '3. evre olmadan'), ('noP4', '4. evre olmadan')]


def evre(ph):
    return '--' if not ph else ', '.join(f'{q[1:]} ({ph.count(q)})' for q in sorted(set(ph)))


table('b_curriculum',
      'Hiyerarşik modelde eğitim planlarının karşılaştırılması '
      '(focal loss, 15$\\times$ oversampling, centroid patch; on geliştirme bölümlemesi). '
      'Kırık ooid sütunu recall değerlerini, Daha iyi sütunu ise dört evreli plandan daha yüksek BA elde edilen bölümleme sayısını göstermektedir. '
      '$p$ değerleri, dört evreli planla yapılan Wilcoxon karşılaştırmalarına aittir. '
      'Son sütun, doğrulama BA değeri en yüksek checkpoint\'in kaydedildiği evreyi ve parantez içinde ilgili bölümleme sayısını vermektedir',
      'tab:b_curriculum', 'lccccl', 'Eğitim planı & BA & Kırık ooid & Daha iyi & $p$ & En iyi checkpoint',
      [f'{lab} & {ms(c[k]["ba"])} & {ms(c[k]["Broken ooid"])} & '
       f'{"--" if c[k]["better_on"] is None else str(c[k]["better_on"]) + "/10"} & {fp(c[k]["p_vs_paper"])} & '
       f'{evre(None if k == "joint" else c[k]["best_phases"])}' for k, lab in CU], wide=False)

th = T['thresholds']
d0 = [json.load(open(ROOT / f'results/r1/e2/{s}.json'))['tta'] for s in DEV]
rows = [f'{i + 1} & ' + ' & '.join(n(t, 2) for t in e['selected_thresholds']) +
        f' & {n(e["test_default"]["balanced_accuracy"] * 100)} & {n(e["test_selected"]["balanced_accuracy"] * 100)}'
        for i, e in enumerate(d0)]
rows.append(f'\\midrule\n\\multicolumn{{4}}{{l}}{{Ortalama $\\pm$ standart sapma}} & {ms(th["default"])} & {ms(th["tuned"])}')
table('b_esik',
      'Doğrulama kümelerinde seçilen karar eşikleri ve geliştirme bölümlemesinin test kümelerinde elde edilen BA değerleri '
      '(focal loss, oversampling ve curriculum ile eğitilen hiyerarşik model). '
      '$t_1$, $t_2$ ve $t_3$, sırasıyla 1., 2. ve 3. aşama başlıklarının karar eşikleridir',
      'tab:b_esik', 'cccccc', 'Bölümleme & $t_1$ & $t_2$ & $t_3$ & BA (0,5) & BA (seçilen)', rows, wide=False)

pa = T['patches']
PA = [('Flat Centroid', 'Flat, centroid'), ('Flat Whole grain', 'Flat, whole-grain'),
      ('Hierarchical Centroid', 'Hiyerarşik, centroid'), ('Hierarchical Whole grain', 'Hiyerarşik, whole-grain')]
split_table('b_patch',
      'Centroid ve whole-grain patch yöntemlerinin karşılaştırılması '
      '(class-weighted loss; on geliştirme bölümlemesi). '
      'P$\\to$İ, test kümesi başına intraklast olarak sınıflandırılan ortalama peloid sayısını göstermektedir. '
      '$p$ değerleri, aynı modelin centroid patch kullanılarak elde edilen BA değerleriyle yapılan Wilcoxon karşılaştırmalarına aittir',
      'tab:b_patch', [lab for _, lab in PA], 'BA & Macro-F1 & P$\\to$İ & $p$',
      [f'{ms(pa[k]["ba"])} & {ms(pa[k]["f1"])} & {n(pa[k]["pel_int"][0])} & {fp(pa[k]["p_vs_centroid"])}' for k, _ in PA],
      [rec(pa[k]) for k, _ in PA])

f = T['final']
FI = [('final', 'Nihai model'), ('flat_new', 'Flat, whole-grain, class-weighted CE'),
      ('paper', 'UBMK yapılandırması'), ('flat_paper', 'Flat, centroid, cross-entropy')]
split_table('b_nihai',
      'Geliştirme sürecinde kullanılmayan on nihai bölümlemedeki test sonuçları '
      '(ortalama $\\pm$ standart sapma; tüm modellerde TTA). '
      'Nihai model: whole-grain patch, class-weighted BCE ve joint training ile eğitilen hiyerarşik model. '
      'UBMK yapılandırması: centroid patch, focal loss, 15$\\times$ oversampling ve curriculum ile eğitilen hiyerarşik model. '
      'Tablonun alt bölümünde sınıf bazında recall değerleri sunulmaktadır. '
      '$p$ değerleri, BA açısından nihai modelle yapılan eşleştirilmiş Wilcoxon karşılaştırmalarına aittir',
      'tab:b_nihai', [lab for _, lab in FI], 'BA & OA & Macro-F1 & $p$',
      [f'{ms(f[k]["ba"])} & {ms(f[k]["oa"])} & {ms(f[k]["f1"])} & {fp(f[k]["p_vs_final"])}' for k, _ in FI],
      [rec(f[k]) for k, _ in FI])

cm, pr = np.array(T['confusion']['cm']), T['confusion']['precision']
table('b_karisiklik',
      'Nihai modelin on nihai bölümlemedeki test tahminleri birleştirilerek oluşturulan karışıklık matrisi. '
      'Satırlar gerçek sınıfları, sütunlar tahmin edilen sınıfları göstermektedir. '
      'Son satırda her sınıfa ait tahminlerin precision değeri verilmiştir',
      'tab:b_karisiklik', 'lcccc', f'Gerçek $\\backslash$ Tahmin & {REC}',
      [f'{TR[cl]} & ' + ' & '.join(f'{v:,}'.replace(',', '.') for v in cm[i]) for i, cl in enumerate(CL)] +
      ['\\midrule\nPrecision (\\%) & ' + ' & '.join(n(v) for v in pr)], wide=False)


# ------------------------------------------------------------------ per-split values (same metric code as make_tables.py)
def test_cm(path):
    d = json.load(open(ROOT / path))
    d = d.get('best', d)
    t = d['test_with_tta'] if 'test_with_tta' in d else d['test']['tta']
    return np.array(t['confusion_matrix'], float)


def recall(path, seeds):
    r = np.array([np.diag(m) / m.sum(1) for m in (test_cm(path.format(s=s)) for s in seeds)]) * 100
    return r  # (splits, 4)


def ba(path, seeds=DEV):
    return recall(path, seeds).mean(1)


# self-check: per-split values reproduce the published means
assert abs(ba('results/r1/e9/{s}/new.json', FIN).mean() - f['final']['ba'][0]) < 1e-6
assert abs(ba('results/r1/e3/{s}/hier_wce.json').mean() - b['Hierarchical Class-weighted BCE']['ba'][0]) < 1e-6

e2 = [json.load(open(ROOT / f'results/r1/e2/{s}.json'))['tta'] for s in DEV]
CMP = [  # (etiket, a, b): a - b
    ('Flat, class-weighted CE\n− UBMK yapılandırması', ba('results/r1/e3/{s}/flat_wce.json'), ba('results/r1/e3/{s}/hierarchical.json')),
    ('Hiyerarşik, class-weighted BCE\n− UBMK yapılandırması', ba('results/r1/e3/{s}/hier_wce.json'), ba('results/r1/e3/{s}/hierarchical.json')),
    ('Hiyerarşik − flat\n(ikisi de class-weighted)', ba('results/r1/e3/{s}/hier_wce.json'), ba('results/r1/e3/{s}/flat_wce.json')),
    ('Oversampling: $K = 30$ − $K = 15$', ba('results/r1/e4/{s}/os30_fb27.json'), ba('results/r1/e5/{s}/paper.json')),
    ('Joint training − dört evreli\ncurriculum', ba('results/r1/e5/{s}/joint.json'), ba('results/r1/e5/{s}/paper.json')),
    ('Seçilen eşikler − 0,5', np.array([e['test_selected']['balanced_accuracy'] for e in e2]) * 100,
     np.array([e['test_default']['balanced_accuracy'] for e in e2]) * 100),
    ('Whole-grain − centroid\n(flat)', ba('results/r1/e8/{s}/flat_wce_fitall.json'), ba('results/r1/e3/{s}/flat_wce.json')),
    ('Whole-grain − centroid\n(hiyerarşik)', ba('results/r1/e8/{s}/hier_wce_fitall.json'), ba('results/r1/e3/{s}/hier_wce.json')),
]
fig, ax = plt.subplots(figsize=(6.4, 5.0))
rng = np.random.default_rng(0)
for i, (lab, a, r) in enumerate(CMP):
    d = a - r; y = len(CMP) - 1 - i
    ax.scatter(d, y + rng.uniform(-0.13, 0.13, len(d)), s=16, color='#4C72B0', alpha=0.55, lw=0)
    ax.scatter(d.mean(), y, marker='D', s=46, color='black', zorder=3)
    ax.text(14.6, y, f'{(d > 0).sum()}/10', va='center', ha='right', fontsize=9)
ax.axvline(0, color='0.4', lw=0.9, ls='--')
ax.set_yticks(range(len(CMP))); ax.set_yticklabels([c[0] for c in CMP][::-1], fontsize=9)
ax.set_xlabel('BA farkı (yüzde puan)', fontsize=10); ax.xaxis.set_major_formatter(KOMMA)
ax.set_xlim(-12, 15); ax.grid(axis='x', alpha=0.25)
ax.text(14.6, len(CMP) - 0.35, 'daha iyi', ha='right', fontsize=8, color='0.3')
fig.tight_layout(); fig.savefig(FIG / 'b_gelistirme_farklar.pdf', bbox_inches='tight'); plt.close(fig)

# final splits: paired per-split values of the four models
FM = [('new', 'Nihai\nmodel'), ('flat_new', 'Flat,\nwhole-grain'), ('paper', 'UBMK\nyapılandırması'), ('flat_paper', 'Flat CE,\ncentroid')]
R = {k: recall(f'results/r1/e9/{{s}}/{k}.json', FIN) for k, _ in FM}
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
for ax, (title, get) in zip(axes, [('Balanced accuracy (%)', lambda r: r.mean(1)), ('Kırık ooid recall (%)', lambda r: r[:, 2])]):
    v = np.array([get(R[k]) for k, _ in FM])
    for j in range(v.shape[1]):
        ax.plot(range(4), v[:, j], color='0.75', lw=0.7, zorder=1)
    for i in range(4):
        ax.scatter(np.full(10, i), v[i], s=14, color='#4C72B0', alpha=0.7, lw=0, zorder=2)
        ax.scatter(i, v[i].mean(), marker='D', s=40, color='black', zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels([m[1] for m in FM], fontsize=8.5)
    ax.set_title(title, fontsize=10); ax.yaxis.set_major_formatter(KOMMA); ax.grid(axis='y', alpha=0.25)
fig.tight_layout(); fig.savefig(FIG / 'b_nihai_bolmeler.pdf', bbox_inches='tight'); plt.close(fig)


# PR curves of the final model, pooled over the ten final splits
def scores(l):
    s1, s2, s3 = (1 / (1 + np.exp(-l[:, i])) for i in range(3))
    return {'Peloid': s1, 'Ooid': (1 - s1) * s2 * s3, 'Broken ooid': (1 - s1) * s2 * (1 - s3), 'Intraclast': (1 - s1) * (1 - s2)}


Z = [np.load(ROOT / f'results/r1/e9/{s}/new.test_logits.npz') for s in FIN]
y = np.concatenate([z['y'] for z in Z]); sc = scores(np.concatenate([z['logits_tta'] for z in Z]))
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
for i, (cl, ax) in enumerate(zip(CL, axes.flat)):
    t = (y == i).astype(int)
    p_, r_, _ = precision_recall_curve(t, sc[cl])
    ap = [average_precision_score((z['y'] == i).astype(int), scores(z['logits_tta'])[cl]) for z in Z]
    ax.plot(r_, p_, color=COL[cl], lw=1.8); ax.fill_between(r_, p_, alpha=0.12, color=COL[cl])
    ax.axhline(t.mean(), color='0.6', lw=0.9, ls='--')
    ax.set_title(f'{TR[cl]} (N = {t.sum():,}'.replace(',', '.') + f', AP = {n(np.mean(ap), 2)} ± {n(np.std(ap, ddof=1), 2)})', fontsize=10)
    ax.set_xlabel('Recall', fontsize=9); ax.set_ylabel('Precision', fontsize=9)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05); ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(KOMMA); ax.yaxis.set_major_formatter(KOMMA)
fig.tight_layout(); fig.savefig(FIG / 'b_pr_egrileri.pdf', bbox_inches='tight'); plt.close(fig)
print('ok')
