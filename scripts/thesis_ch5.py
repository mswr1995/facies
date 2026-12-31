"""Thesis Chapter 5: Turkish tables and figures from the IEEE Access R1 results (no hand-typed numbers).

Table numbers come from results/r1/summary/tables.json (written by scripts/r1/make_tables.py);
per-split values for the figures are recomputed from the same result files with the same metric code.

    python scripts/thesis_ch5.py
Use --charts-only to keep existing seed-42 and Grad-CAM panels. The pilot panel
uses the sibling faciesnet notebook when available. Run from the repository root.
Output: Thesis/tablolar/*.tex, Thesis/sekiller/b_*.pdf
"""
import json
import os
import sys
import io
import base64
from PIL import Image
from matplotlib.patches import Polygon, Rectangle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE','1')
from scripts.thesis_ch5_examples import seed42, cam_examples, torch
from generate_figures import SOURCE_PX_PER_UM
torch.set_num_threads(4)
T = json.load(open(ROOT / 'results/r1/summary/tables.json'))
TAB, FIG = ROOT / 'Thesis/tablolar', ROOT / 'Thesis/sekiller'
TAB.mkdir(exist_ok=True)
CL = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
TR = {'Peloid': 'Peloid', 'Ooid': 'Ooid', 'Broken ooid': 'Kırık ooid', 'Intraclast': 'İntraklast'}
COL = {'Peloid': '#4C72B0', 'Ooid': '#DD8452', 'Broken ooid': '#55A868', 'Intraclast': '#C44E52'}
DEV = [f'seed_{i:03d}' for i in range(10)]
FIN = [f'seed_{i:03d}' for i in range(20, 30)]

TIMES = '/System/Library/Fonts/Supplemental/Times New Roman.ttf'
if not Path(TIMES).exists(): TIMES=font_manager.findfont('DejaVu Serif')
font_manager.fontManager.addfont(TIMES)
plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"font.size":11,'font.family': font_manager.FontProperties(fname=TIMES).get_name(), 'mathtext.fontset': 'stix'})
KOMMA = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '−'))


def n(v, d=1):
    return f'{v:.{d}f}'.replace('.', ',')


def ms(x):
    return f'{n(x[0])} $\\pm$ {n(x[1])}'


def fp(p):
    return '--' if p is None else n(p, 3)


REC = 'Peloid & Ooid & Kırık ooid & İntraklast'

TABLE_TITLES = {
    'b_baselines': 'Flat modeller ile hiyerarşik modelin karşılaştırılması',
    'b_oversampling': 'Oversampling faktörünün hiyerarşik modelin başarımına etkisi',
    'b_curriculum': 'Hiyerarşik modelde eğitim planlarının karşılaştırılması',
    'b_esik': 'Doğrulama kümelerinde seçilen karar eşikleri ve test başarımı',
    'b_patch': 'Centroid ve whole-grain patch yöntemlerinin karşılaştırılması',
    'b_ilktablo':'İlk test kümesinde sınıflandırma başarımı',
    'b_seyrek': 'Kırık ooid ve intraklastlarda dört modelin recall ve precision değerleri',
    'b_nihai': 'Nihai değerlendirmede dört modelin başarımı',
}


def table(name, caption, label, cols, head, rows, wide=True, note=None):
    body = '\n'.join(r + r' \\' for r in rows)
    tab = f'\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}'
    if wide:
        tab = f'\\resizebox{{\\textwidth}}{{!}}{{%\n{tab}%\n}}'
    if note:
        tab += r'\par\vspace{4bp}\raggedright\tablonotu{' + note + '}'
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
BL = [('Flat Cross-entropy', 'Flat, CE'),
      ('Flat Class-weighted cross-entropy', 'Flat, ağırlıklı CE'),
      ('Flat Focal loss', 'Flat, focal loss'),
      ('Flat Cross-entropy + oversampling', 'Flat, CE + oversampling'),
      ('Flat Focal loss + oversampling', 'Flat, focal loss + oversampling'),
      ('Flat SMOTE on features + logistic regression', 'SMOTE + lojistik regresyon'),
      ('Hierarchical Focal + 15$\\times$ oversampling + curriculum', 'UBMK modeli'),
      ('Hierarchical Class-weighted BCE', 'Hiyerarşik, ağırlıklı BCE')]
table('b_baselines',
      r'Centroid patch ile eğitilen modellerin geliştirme aşamasındaki on test kümesinde elde edilen sonuçları (\%, ortalama $\pm$ standart sapma). Son iki sütun ilgili sınıfın recall değerini gösterir. OS, oversampling uygulanan modelleri belirtir',
      'tab:b_baselines','lcccc','Model & BA & Macro-F1 & Kırık ooid & İntraklast',
      [lab.replace(' + oversampling',' + OS')+' & '+' & '.join(ms(b[k][key]) for key in ['ba','f1','Broken ooid','Intraclast']) for k,lab in BL])

o = T['oversampling']
table('b_oversampling',
      'Oversampling faktörünün hiyerarşik modelin başarımına etkisi '
      '(focal loss, dört evreli eğitim, centroid patch, on farklı veri ayrımı). '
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
CU = [('paper', 'Dört evre (1--4)'), ('joint', 'Birlikte eğitim'), ('noP1', '1. evre olmadan'),
      ('noP2', '2. evre olmadan'), ('noP3', '3. evre olmadan'), ('noP4', '4. evre olmadan')]


table('b_curriculum',
      r'Hiyerarşik modelde eğitim planlarının karşılaştırılması. Kırık ooid sütununda recall (\%), son sütunda dört evreli plana göre BA farkına ilişkin $p$ değeri verilmiştir',
      'tab:b_curriculum','lccc',r'Eğitim planı & BA (\%) & Kırık ooid & $p$',
      [f'{lab} & {ms(c[k]["ba"])} & {ms(c[k]["Broken ooid"])} & {fp(c[k]["p_vs_paper"])}' for k,lab in CU],wide=False)

th = T['thresholds']
d0 = [json.load(open(ROOT / f'results/r1/e2/{s}.json'))['tta'] for s in DEV]
rows = [f'{i:03d} & ' + ' & '.join(n(t, 2) for t in e['selected_thresholds']) +
        f' & {n(e["test_default"]["balanced_accuracy"] * 100)} & {n(e["test_selected"]["balanced_accuracy"] * 100)}'
        for i, e in enumerate(d0)]
rows.append(f'\\midrule\n\\multicolumn{{4}}{{l}}{{Ortalama $\\pm$ standart sapma}} & {ms(th["default"])} & {ms(th["tuned"])}')
table('b_esik',
      'UBMK modeli için doğrulama kümelerinde seçilen eşikler ve geliştirme deneylerindeki test BA değerleri '
      '(yüzde). '
      '$t_1$, $t_2$ ve $t_3$, sırasıyla 1., 2. ve 3. aşama sınıflandırıcılarının karar eşikleridir',
      'tab:b_esik', 'cccccc', 'Seed & $t_1$ & $t_2$ & $t_3$ & BA (0,5) & BA (seçilen)', rows, wide=False)

pa = T['patches']
PA = [('Flat Centroid', 'Flat, centroid'), ('Flat Whole grain', 'Flat, whole-grain'),
      ('Hierarchical Centroid', 'Hiyerarşik, centroid'), ('Hierarchical Whole grain', 'Hiyerarşik, whole-grain')]
split_table('b_patch',
      'Centroid ve whole-grain patch yöntemlerinin karşılaştırılması '
      '(sınıf ağırlıklı kayıp, on farklı veri ayrımı). '
      'P$\\to$İ, test kümesi başına intraklast olarak sınıflandırılan ortalama peloid sayısını göstermektedir. '
      '$p$ değerleri, aynı modelin centroid patch kullanılarak elde edilen BA değerleriyle yapılan Wilcoxon karşılaştırmalarına aittir',
      'tab:b_patch', [lab for _, lab in PA], 'BA & Macro-F1 & P$\\to$İ & $p$',
      [f'{ms(pa[k]["ba"])} & {ms(pa[k]["f1"])} & {n(pa[k]["pel_int"][0])} & {fp(pa[k]["p_vs_centroid"])}' for k, _ in PA],
      [rec(pa[k]) for k, _ in PA])

f = T['final']
FI = [('final', 'Nihai model'), ('flat_new', 'Flat, whole-grain'),
      ('paper', 'UBMK modeli'), ('flat_paper', 'Flat, centroid')]
split_table('b_nihai',
      r'Nihai değerlendirmede dört modelin on test kümesindeki başarımı (\%, ortalama $\pm$ standart sapma). Her modelin BA değeri nihai modelinkiyle karşılaştırılmıştır',
      'tab:b_nihai', [lab for _, lab in FI], 'BA & OA & Macro-F1 & $p$',
      [f'{ms(f[k]["ba"])} & {ms(f[k]["oa"])} & {ms(f[k]["f1"])} & {fp(f[k]["p_vs_final"])}' for k, _ in FI],
      [rec(f[k]) for k, _ in FI])

cm, pr = np.array(T['confusion']['cm']), T['confusion']['precision']
# ------------------------------------------------------------------ per-split values (same metric code as make_tables.py)
def test_cm(path):
    d = json.load(open(ROOT / path))
    d = d.get('best', d)
    t = d['test_with_tta'] if 'test_with_tta' in d else d['test']['tta']
    return np.array(t['confusion_matrix'], float)


def rare_class_table():
    rows = []
    for key, label in FI:
        run = 'new' if key == 'final' else key
        # Pool counts before dividing. Prediction totals vary between splits.
        counts = sum(test_cm(f'results/r1/e9/{seed}/{run}.json') for seed in FIN)
        assert np.array_equal(counts.sum(axis=1), [4600, 420, 60, 210])
        values = []
        for i in (2, 3):
            tp = counts[i, i]
            values.extend([n(100 * tp / counts[i].sum()), n(100 * tp / counts[:, i].sum())])
        rows.append(' & '.join([label, *values]))
    table('b_seyrek',
          r'Kırık ooid ve intraklastlarda recall ve precision değerleri (\%). '
          'Her model için on nihai test kümesindeki tahminler birleştirilmiştir',
          'tab:b_seyrek', 'lcccc',
          r'& \multicolumn{2}{c}{Kırık ooid} & \multicolumn{2}{c}{İntraklast} \\'
          '\n' r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}'
          '\nModel & Recall & Precision & Recall & Precision', rows, wide=False)


rare_class_table()


def recall(path, seeds):
    r = np.array([np.diag(m) / m.sum(1) for m in (test_cm(path.format(s=s)) for s in seeds)]) * 100
    return r  # (splits, 4)


def ba(path, seeds=DEV):
    return recall(path, seeds).mean(1)


# self-check: per-split values reproduce the published means
assert abs(ba('results/r1/e9/{s}/new.json', FIN).mean() - f['final']['ba'][0]) < 1e-6
assert abs(ba('results/r1/e3/{s}/hier_wce.json').mean() - b['Hierarchical Class-weighted BCE']['ba'][0]) < 1e-6

def scores(l):
    s1, s2, s3 = (1 / (1 + np.exp(-l[:, i])) for i in range(3))
    return {'Peloid': s1, 'Ooid': (1 - s1) * s2 * s3, 'Broken ooid': (1 - s1) * s2 * (1 - s3), 'Intraclast': (1 - s1) * (1 - s2)}


Z = [np.load(ROOT / f'results/r1/e9/{s}/new.test_logits.npz') for s in FIN]
y = np.concatenate([z['y'] for z in Z]); sc = scores(np.concatenate([z['logits_tta'] for z in Z]))
fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.3))
for i, (cl, ax) in enumerate(zip(CL, axes.flat)):
    t = (y == i).astype(int)
    p_, r_, _ = precision_recall_curve(t, sc[cl])
    ap = [average_precision_score((z['y'] == i).astype(int), scores(z['logits_tta'])[cl]) for z in Z]
    print(cl, np.mean(ap),np.std(ap,ddof=1))
    ax.plot(r_, p_, color=COL[cl], lw=1.8); ax.fill_between(r_, p_, alpha=0.12, color=COL[cl])
    ax.axhline(t.mean(), color='0.6', lw=0.9, ls='--')
    ax.set_title(f'{TR[cl]} (AP = {n(np.mean(ap), 2)} ± {n(np.std(ap, ddof=1), 2)})', fontsize=11)
    ax.set_xlabel('Recall', fontsize=11); ax.set_ylabel('Precision', fontsize=11)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05); ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(KOMMA); ax.yaxis.set_major_formatter(KOMMA)
fig.tight_layout(); fig.savefig(FIG / 'b_pr_egrileri.pdf', bbox_inches='tight'); plt.close(fig)


# All comparisons below use saved TTA predictions, except the published seed-42 ablation.
ink,teal,rust,grey = '#203b55','#00766e','#b34324','#dbe4e9'
names=list(TR.values())
geo={g['grain_id']:g for g in json.load(open('results/r1/final/grain_geometry.json'))}
scale={g['grain_id']:g['scale'] for g in json.load(open('data/processed/patches_fitall/crop_info.json'))['grains']}

def save(fig,key):
    fig.savefig(FIG/f'b_{key}.pdf',bbox_inches='tight',pad_inches=.05,dpi=300)
    plt.close(fig)

def route(z):
    a,b,c=z['logits_tta'].T
    return np.where(a>0,0,np.where(b<=0,3,np.where(c>0,1,2)))

def show(ax,gid,whole=True,bar=True):
    file=Path('data/processed')/('patches_fitall' if whole else 'patches')/f'grain_{gid:06d}.png'
    arr=np.array(Image.open(file).convert('RGB'))
    ax.imshow(arr,interpolation='nearest')
    ax.axis('off')
    if bar:
        width=50*SOURCE_PX_PER_UM[geo[gid]['image']]*(scale[gid] if whole else 1)
        assert width<90, (gid,width)
        ax.plot([91-width,91],[90,90],color='w',lw=2,solid_capstyle='butt')
    return arr

early=json.load(open('results/thesis/phase_b_seed42.json'))
rows=[]
first_models = [
    ('flat_baseline', False, 'Flat, CE', 'Birlikte', False, 'Flat, CE'),
    ('exp7_fresh', False, 'Hiyerarşik', 'Dört evre', False, 'Dört evre, OS yok'),
    ('exp8_fresh', False, 'Hiyerarşik', 'Birlikte', True, 'Birlikte, OS'),
    ('exp8_fresh', True, 'Hiyerarşik', 'Birlikte', True, 'Birlikte, OS ve TTA'),
    ('exp_combined', True, 'UBMK modeli', 'Dört evre', True, 'UBMK modeli'),
]
for run,tta,lab,plan,os_used,_ in first_models:
    mat=np.array(early[run]['tta' if tta else 'no_tta']['confusion_matrix'])
    rates=mat.diagonal()/mat.sum(1)
    rows.append(f"{lab} & {plan} & {'Var' if os_used else 'Yok'} & {'Var' if tta else 'Yok'} & {n(100*rates.mean())} & {mat[2,2]}/{mat[2].sum()}")
table('b_ilktablo',r'İlk test kümesinde sınıflandırma başarımı (seed 42). Son sütunda doğru tanınan kırık ooid sayısının toplam kırık ooid sayısına oranı verilmiştir',
      'tab:b_ilktablo','llcccc',r'Model & Eğitim & Oversampling & TTA & BA (\%) & Kırık ooid',rows,wide=False,
      note=r'Oversampling (OS) uygulanan deneylerde $K=15$ alınmıştır. İkinci, üçüncü ve dördüncü satırlarda model seçiminde doğrulama kümesindeki genel doğruluk, UBMK modelinde ise BA kullanılmıştır. Üçüncü ve dördüncü satırlar aynı modelin TTA uygulanmadan ve uygulanarak elde edilen sonuçlarıdır.')

# Original plots archived by the pilot notebook. Preserve contours from its filtered-mask panel.
nb=Path('../faciesnet/notebooks/04_sam_integration.ipynb')
if nb.exists():
    cell=json.loads(nb.read_text())['cells'][16]
    data=next(o['data']['image/png'] for o in cell['outputs'] if 'image/png' in o.get('data',{}))
    panel=np.array(Image.open(io.BytesIO(base64.b64decode(data))).convert('RGB'))
    assert panel.shape[:2]==(1190,1550)
    orig=panel[33:584,10:745]
    sam=panel[629:1180,806:1541]
    shapes=json.load(open('data/raw/GN10-ES0086.json'))['shapes']
    fig,axes=plt.subplots(1,3,figsize=(8,2.7))
    for ax,im,title in zip(axes,[orig,sam,orig],['Özgün görüntü','SAM sınırları','Uzman çizimleri']):
        ax.imshow(im,extent=(0,1204,903,0))
        ax.axis('off')
        ax.set_title(title,fontsize=12)
    for shape in shapes:
        if shape['shape_type']=='polygon':
            axes[2].add_patch(Polygon(shape['points'],fill=False,color='#78fff0',lw=.8))
    # Same field and magnification in all three panels.
    for ax in axes:
        ax.set(xlim=(380,990),ylim=(650,40))
        ax.plot([820,960],[619,619],color='white',lw=2)
    fig.subplots_adjust(wspace=.03)
    save(fig,'sam')
elif not (FIG/'b_sam.pdf').exists():
    raise FileNotFoundError(nb)

def compare(a,b): return ba('results/r1/'+a+'/{s}/'+b+'.json')
w=compare('e3','flat_wce')
h=compare('e3','hier_wce')
cmp=[
    ('Ağırlıklı CE − CE (flat)',w-compare('e3','flat_ce')),
    ('Whole-grain − centroid (flat)',compare('e8','flat_wce_fitall')-w),
    ('Whole-grain − centroid (hiyerarşik)',compare('e8','hier_wce_fitall')-h),
    ('Hiyerarşik − flat (ağırlıklı, centroid)',h-w),
    ('Birlikte eğitim − dört evre',compare('e5','joint')-compare('e5','paper')),
    ('Ayarlanan eşikler − sabit eşikler',np.array([(d['test_selected']['balanced_accuracy']-d['test_default']['balanced_accuracy'])*100 for d in d0]))]
fig,ax=plt.subplots(figsize=(8,3.55))
ax.axvline(0,color=ink,ls='--',lw=1)
for j,(lab,d) in enumerate(cmp):
    print(lab,d.mean(),sum(d>0))
    ax.scatter(d,j+np.linspace(-.14,.14,10),s=24,c='#87aabe',lw=0)
    ax.scatter(d.mean(),j,s=52,marker='D',c=ink)
    ax.text(1.025,j,f'{sum(d>0)}/10',transform=ax.get_yaxis_transform(),va='center')
ax.set_yticks(range(len(cmp)),[x[0] for x in cmp])
ax.set_ylim(len(cmp)-.5,-.5)
ax.set_xlabel('BA farkı (yüzde puan)')
ax.grid(axis='x',alpha=.2)
fig.tight_layout()
save(fig,'gelistirme_farklar')

ks=[1,5,10,15,20,30]
fig,axes=plt.subplots(1,2,figsize=(7.8,3.4))
for ax,key,title in zip(axes,['ba','Broken ooid'],['BA (%)','Kırık ooid recall (%)']):
    for shift,cond,color,marker,lab in [(-.45,'natural',ink,'o','Değişken'),(.45,'fixed',rust,'s','Sabit (27 batch)')]:
        mu,sd=np.array([o[f'K{k}'][cond][key] for k in ks]).T
        ax.errorbar(np.array(ks)+shift,mu,yerr=sd,fmt=marker+'-',lw=1.1,capsize=3,color=color,label=lab,ms=5)
    ax.set_xticks(ks)
    ax.set_title(title)
    ax.set_xlabel('Tekrar sayısı (K)')
    ax.grid(axis='y',alpha=.25)
axes[1].set_ylim(0,100)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
fig.tight_layout(rect=(0,.10,1,1))
save(fig,'tekrar')

# Refresh the clipping table from the independently verified paired predictions.
from scripts.thesis_verify_crops import OUT as crop_results, write_table as write_crop_table
write_crop_table(json.loads((crop_results / 'summary.json').read_text()))

# Within-split changes of predictions on the same true ooids
changes=np.zeros((4,4),int)
for s in DEV:
    x=np.load(f'results/r1/e3/{s}/hier_wce.test_logits.npz')
    z=np.load(f'results/r1/e8/{s}/hier_wce_fitall.test_logits.npz')
    assert all(np.array_equal(x[k],z[k]) for k in ['grain_ids','y'])
    a,bp=route(x),route(z)
    oo=x['y']==1
    np.add.at(changes,(a[oo],bp[oo]),1)
    if s==DEV[0]:
        fig,axes=plt.subplots(2,4,figsize=(7.6,4.35))
        for j,(u,v) in enumerate([(0,1),(3,1),(1,1),(1,2)]):
            gid=x['grain_ids'][oo&(a==u)&(bp==v)][0]
            print('ooid',gid,names[u],names[v])
            for row,lab in enumerate([u,v]):
                ax=axes[row,j]
                show(ax,gid,bool(row))
                ax.set_title(names[lab],color=teal if lab==1 else rust)
                if j==0:
                    ax.text(-.09,.5,['Centroid','Whole-grain'][row],rotation=90,ha='center',va='center',transform=ax.transAxes)
        fig.subplots_adjust(wspace=.04,hspace=.27)
        save(fig,'patch_tahmin')
print('ooid transitions',changes)

fig,axes=plt.subplots(1,2,figsize=(7.5,3.3),sharey=True)
final=ba('results/r1/e9/{s}/new.json',FIN)
for ax,k,lab in zip(axes,['paper','flat_new'],['UBMK modeli','Flat, whole-grain']):
    comp=ba(f'results/r1/e9/{{s}}/{k}.json',FIN)
    print(k,'wins',sum(final>comp),final.mean()-comp.mean())
    for lo,hi in zip(comp,final):
        ax.plot([0,1],[lo,hi],'-o',color=teal if hi>lo else rust,lw=1,ms=4,alpha=.78)
    ax.set_xticks([0,1],[lab,'Nihai model'])
    ax.set_xlim(-.18,1.18)
    ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('BA (%)')
fig.tight_layout()
save(fig,'nihai_bolmeler')

total=np.zeros((4,4),int)
gids=sorted(i for i,g in geo.items() if g['label']=='Broken ooid')
matrix=np.full((10,len(gids)),-1)
for j,z in enumerate(Z):
    pi=route(z)
    assert len(set(z['grain_ids']))==529
    assert np.array_equal(np.bincount(4*z['y']+pi,minlength=16).reshape(4,4),test_cm(f'results/r1/e9/{FIN[j]}/new.json'))
    np.add.at(total,(z['y'],pi),1)
    for gid,actual,predicted in zip(z['grain_ids'],z['y'],pi):
        assert CL[actual]==geo[gid]['label']
        if actual==2: matrix[j,gids.index(gid)]=predicted
assert np.array_equal(total,cm)
print('broken: repeated, mixed, never tested',sum((matrix>=0).sum(0)>1),sum((matrix==2).any(0)&((matrix>=0)&(matrix!=2)).any(0)),sum((matrix<0).all(0)))
fig,ax=plt.subplots(figsize=(8.6,4.0))
for (i,j),v in np.ndenumerate(matrix):
    ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor={-1:'#eef1f4',2:teal,1:rust,3:ink}[v],edgecolor='white',lw=1))
    if v>=0: ax.text(j,i,{2:'K',1:'O',3:'İ'}[v],ha='center',va='center',color='white',fontsize=12)
ax.set(xlim=(-.5,28.5),ylim=(9.5,-.5),ylabel='Veri ayrımı',xlabel='Kırık ooid (tane numarası)')
ax.set_xticks(range(29),gids,rotation=90,fontsize=12)
ax.set_yticks(range(10),[s[-3:] for s in FIN])
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
fig.tight_layout()
save(fig,'kirik')

fig,(ax,side)=plt.subplots(1,2,figsize=(8.5,3.9),gridspec_kw={'width_ratios':[1.4,1]})
frac=100*cm/cm.sum(1)[:,None]
ax.imshow(frac,cmap='Blues',vmin=0,vmax=100,aspect='auto')
for (i,j),count in np.ndenumerate(cm):
    ax.text(j,i,f'{count:,}'.replace(',','.')+f'\n%{n(frac[i,j])}',color='white' if frac[i,j]>55 else ink,ha='center',va='center',fontsize=11)
ax.set_yticks(range(4),names)
ax.set_xticks(range(4),['Peloid','Ooid','Kırık\nooid','İntraklast'],fontsize=10)
ax.set(xlabel='Tahmin',ylabel='Gerçek sınıf')
for i,(r,p) in enumerate(zip(frac.diagonal(),pr)):
    side.plot([p,r],[i,i],color=grey,lw=3)
    for sign,value,marker,co,lab in [(-1,r,'o',ink,'Recall'),(1,p,'D',rust,'Precision')]:
        side.scatter(value,i,marker=marker,c=co,s=35,label=lab if i==0 else None)
        side.text(value,i+sign*.22,n(value),color=co,va='center',ha='center',fontsize=10)
side.set(ylim=(3.5,-.5),xlim=(0,107),yticks=[],xlabel='Başarım (%)')
side.grid(axis='x',alpha=.2)
side.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.0),frameon=False,handletextpad=.1,columnspacing=1)
fig.tight_layout()
save(fig,'matris')

errors=T['errors']
# Each test appearance contributes once, including repeated grains across splits.
groups = {key: [] for key in ('0.28', '0.55--0.58', '1.54')}
for z in Z:
    for gid, actual, pred in zip(z['grain_ids'], z['y'], route(z)):
        if actual == 0:
            g = geo[gid]
            r = SOURCE_PX_PER_UM[g['image']]
            key = '0.28' if r < .4 else '1.54' if r > 1 else '0.55--0.58'
            groups[key].append((2*np.sqrt(g['area_px']/np.pi)/r, pred == 3))

fig, ax = plt.subplots(figsize=(7, 3.8))
for i, (k, observations) in enumerate(groups.items()):
    diameter, wrong = np.array(observations).T
    median = np.median(diameter)
    assert np.isclose(median, errors[k]['median_diam_um'])
    for j, (key, label, color) in enumerate([('small','Ortancanın altında',teal),
                                              ('large','Ortanca ve üzeri',ink)]):
        mask = diameter < median if j == 0 else diameter >= median
        count = f'{mask.sum():,}'.replace(',', '.')
        value = errors[k][key]
        assert np.isclose(100*wrong[mask].mean(), value)
        x = i + (.2 if j else -.2)
        ax.bar(x, value, width=.37, color=color, label=label if i == 0 else None)
        ax.text(x, value+1, n(value)+'\n'+f'(n={count})', ha='center', fontsize=11)
ax.set(ylim=(0,70),ylabel='Hata oranı (%)',xlabel='Uzamsal çözünürlük (piksel/µm)')
ax.set_xticks(range(3),['0,28','0,55–0,58','1,54'])
ax.legend(frameon=False,loc='upper left')
fig.tight_layout()
save(fig,'cozunurluk')

# Assign every error to the first point of divergence in the decision tree.
stages=np.zeros((4,3),int)
paths=[(1,),(0,1,1),(0,1,0),(0,0)]
for (a,b),count in np.ndenumerate(cm):
    if a!=b:
        k=next(k for k,(u,v) in enumerate(zip(paths[a],paths[b])) if u!=v)
        stages[a,k]+=count
print(stages)
assert stages.sum()==cm.sum()-cm.trace()
fig,ax=plt.subplots(figsize=(7.8,2.85))
ax.set(xlim=(-.55,3.55),ylim=(-.32,3.36))
ax.axis('off')
for j,label in enumerate(['Peloid ayrımı','İntraklast ayrımı','Sağlam ve kırık ooid ayrımı']):
    x=j*1.41
    ax.text(x,2.95,f'{j+1}. aşama',ha='center',color=ink,weight='bold',fontsize=12)
    ax.text(x,2.51,label,ha='center',fontsize=10)
    ax.text(x,1.81,f'{stages[:,j].sum()} hata',ha='center',color='white',fontsize=13,
            bbox=dict(boxstyle='round,pad=.4',fc=ink,ec='none'))
    if j<2:
        ax.annotate('',(x+1.12,1.9),(x+.29,1.9),arrowprops=dict(arrowstyle='->',color=ink))
    for k,i in enumerate(np.flatnonzero(stages[:,j])):
        ax.text(x,.98-k*.48,f'{names[i]}   {stages[i,j]}',ha='center',color=COL[CL[i]])
save(fig,'asama')

# Correct and incorrect classifications of distinct test grains. Use the same split throughout.
fig,axes=plt.subplots(2,4,figsize=(8,4.7))
z=Z[1]  # 021 contains errors in both directions
for j,(a,b) in enumerate([(0,0),(0,3),(3,3),(3,0)]):
    selected=z['grain_ids'][(z['y']==a)&(route(z)==b)]
    assert len(selected)>=2
    print('examples',a,b,selected[:2])
    for i,gid in enumerate(selected[:2]):
        ax=axes[i,j]
        show(ax,gid)
        m=geo[gid]
        r=SOURCE_PX_PER_UM[m['image']]
        d=2*np.sqrt(m['area_px']/np.pi)/r
        ax.text(.5,-.05,f'{d:.0f} µm   /   {n(r,2)} px/µm',ha='center',va='top',fontsize=10,transform=ax.transAxes)
    axes[0,j].set_title(names[a]+' → '+names[b],fontsize=10.5,color=teal if a==b else rust)
fig.subplots_adjust(wspace=.04,hspace=.22)
save(fig,'ornekler')

if '--charts-only' not in sys.argv:
    ids,preds=seed42()
    fig, axes = plt.subplots(2, 6, figsize=(8.6, 3.35), gridspec_kw={'height_ratios':[1, 1.56]})
    for j, gid in enumerate(ids):
        show(axes[0,j], gid, False)
        axes[0,j].set_title(str(gid), fontsize=14, color=ink)
        ax = axes[1,j]
        ax.axis('off')
        for k, (*_, lab) in enumerate(first_models):
            b = preds[k][j]
            y_pos = .9 - .2*k
            if j == 0:
                ax.text(-.09, y_pos, lab, ha='right', va='center', fontsize=13)
            if b == 2:
                ax.add_patch(Rectangle((0, y_pos-.09), 1, .18, fc='#def1ed', ec='none'))
            ax.text(.5, y_pos, 'Sağlam ooid' if b == 1 else names[b], ha='center',
                    va='center', color=teal if b == 2 else rust, fontsize=13,
                    weight='bold' if b == 2 else 'normal')
    fig.subplots_adjust(left=.01, right=.99, top=.9, bottom=.01, hspace=.04, wspace=.045)
    save(fig,'ilk')
    fig,axes=plt.subplots(4,4,figsize=(6.3,6.8))
    examples=cam_examples()
    for i,(g,m) in enumerate(examples):
        row,col=i//2,2*(i%2)
        for k in range(2):
            ax=axes[row,col+k]
            im=show(ax,g['grain_id'],bar=False)
            if k:
                mask=im.sum(2)>0
                share=m[mask].sum()/m.sum()
                stage='stage1' if g['pred']=='Peloid' else 'stage2'
                assert np.isclose(share,g['cam_in_mask']['layer3'][stage],atol=.001)
                ax.imshow(m,cmap='inferno',alpha=.8,vmin=0,vmax=m.max())
                ax.contour(mask,levels=[.5],colors='white',linewidths=.55)
            if row==0: ax.set_title('Grad-CAM' if k else 'Tane')
        if col==0:
            axes[row,0].text(-.1,.5,TR[g['true']]+' → '+TR[g['pred']],ha='right',va='center',transform=axes[row,0].transAxes)
    fig.subplots_adjust(wspace=.03,hspace=.05)
    save(fig,'gradcam')
